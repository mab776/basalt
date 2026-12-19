// src/models/mistral5/control_vector.cpp - mab776: --control-vector-scaled for Mistral 5 Nano.  The file is a GGUF
// (general.architecture "controlvector", controlvector.model_hint "mistral5") written by our converter from a published
// abliteration (OpenUncensored's abliteration_edit.safetensors, mrfakename's abliteration-edit.npz):
//   m5.dir.<unit>.<m|f>  F32 [k][n_embd]  k unit directions that the unit's mixer (m) or FFN (f) writes lose
//   m5.s.<unit>.<m|f>    F32 [k]          their strengths (the edit is W' = W - B diag(s) B^T W)
// `unit` counts the release's blocks (0..39): a mixer and the FFN that follows it; the dense MLP blocks of the pack's own
// list belong to the unit of the mixer before them.  The kernel is kernels/cvec.cu, the hook Session::body.
#include "models/mistral5/model.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace basalt::models::mistral5 {

bool Mistral5Model::load_cvec(const model::LoadRequest& req, std::string& err) {
    if (req.cvec_files.empty()) return true;
    if (req.cvec_files.size() != 1) {
        err = "--control-vector-scaled: one file for Mistral 5";
        return false;
    }
    const auto& [path, scale] = req.cvec_files.front();
    if (tp2_) {   // 0.11: tensor mode splits every write over two cards; the tables live on one
        err = "--control-vector-scaled: not with --gpu-mode tensor";
        return false;
    }
    const int64_t E = pack_.geo.n_embd;
    int units = 0;
    cvec_.unit_of.assign(blocks().size(), 0);
    for (size_t i = 0; i < blocks().size(); ++i) {
        if (blocks()[i].b.kind != Kind::Mlp) ++units;   // a mixer opens its unit
        cvec_.unit_of[i] = units - 1;
    }
    const int sites = 2 * units;
    std::vector<float> dirs, str;
    std::vector<int> ks((size_t) sites, 0);
    int kmax = 0;
    try {
        basalt::GgufFile f(path);
        const basalt::MetaValue* arch = f.get("general.architecture");
        if (arch == nullptr || arch->s != "controlvector") {
            err = path + ": not a control vector GGUF (general.architecture is not 'controlvector')";
            return false;
        }
        const basalt::MetaValue* hint = f.get("controlvector.model_hint");
        if (hint == nullptr || hint->s != "mistral5") {
            err = path + ": not made for mistral5 (controlvector.model_hint)";
            return false;
        }
        for (const basalt::TensorInfo& t : f.tensors()) {
            if (t.name.rfind("m5.dir.", 0) != 0) continue;
            char* end = nullptr;
            const long u = std::strtol(t.name.c_str() + 7, &end, 10);
            if (end == t.name.c_str() + 7 || *end != '.' || (end[1] != 'm' && end[1] != 'f') || end[2] != '\0' || u < 0 || u >= units) {
                err = path + ": " + t.name + ": the name is m5.dir.<unit>.<m|f>, units 0.." + std::to_string(units - 1);
                return false;
            }
            const int site = (int) u * 2 + (end[1] == 'f' ? 1 : 0);
            if (t.type != 0 || t.elements() % (uint64_t) E != 0 || t.elements() == 0 || t.elements() / (uint64_t) E > (uint64_t) kCvecMaxRank) {
                err = path + ": " + t.name + " must be k x " + std::to_string((long long) E) + " f32, k <= " + std::to_string(kCvecMaxRank);
                return false;
            }
            const int k = (int) (t.elements() / (uint64_t) E);
            const std::string sname = "m5.s." + t.name.substr(7);
            const basalt::TensorInfo* st = nullptr;
            for (const basalt::TensorInfo& c : f.tensors())
                if (c.name == sname) st = &c;
            if (st == nullptr || st->type != 0 || st->elements() != (uint64_t) k) {
                err = path + ": " + sname + " must be " + std::to_string(k) + " f32";
                return false;
            }
            kmax = std::max(kmax, k);
            ks[(size_t) site] = k;
        }
        if (kmax == 0) {
            err = path + ": no m5.dir.<unit>.<m|f> tensors";
            return false;
        }
        dirs.assign((size_t) sites * kmax * E, 0.f);
        str.assign((size_t) sites * kmax, 0.f);
        cvec_.has.assign((size_t) sites, 0);
        int steered = 0;
        for (const basalt::TensorInfo& t : f.tensors()) {
            if (t.name.rfind("m5.dir.", 0) != 0) continue;
            char* end = nullptr;
            const long u = std::strtol(t.name.c_str() + 7, &end, 10);
            const int site = (int) u * 2 + (end[1] == 'f' ? 1 : 0);
            const int k = ks[(size_t) site];
            const float* src = reinterpret_cast<const float*>(f.tensor_data(t));
            std::memcpy(dirs.data() + (size_t) site * kmax * E, src, (size_t) k * E * 4);
            const std::string sname = "m5.s." + t.name.substr(7);
            for (const basalt::TensorInfo& c : f.tensors())
                if (c.name == sname) {
                    const float* ss = reinterpret_cast<const float*>(f.tensor_data(c));
                    for (int j = 0; j < k; ++j) str[(size_t) site * kmax + j] = scale * ss[j];
                }
            cvec_.has[(size_t) site] = 1;
            ++steered;
        }
        basalt::log::info("basalt mistral5", "control vector %s: %d sites over %d units, rank %d, strength x%g", path.c_str(), steered, units, kmax,
                          (double) scale);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    cudaSetDevice(device_);
    cvec_.dirs = static_cast<float*>(device_buf(dirs.size() * 4));
    cvec_.s = static_cast<float*>(device_buf(str.size() * 4));
    if (cvec_.dirs == nullptr || cvec_.s == nullptr) {
        err = "out of device memory for the control vector";
        return false;
    }
    cvec_.k = kmax;
    if (cudaMemcpy(cvec_.dirs, dirs.data(), dirs.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(cvec_.s, str.data(), str.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "the control vector did not copy to the card";
        return false;
    }
    return true;
}

}  // namespace basalt::models::mistral5
