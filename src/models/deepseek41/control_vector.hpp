// src/models/deepseek41/control_vector.hpp - mab776: --control-vector-scaled for DeepSeek-V4.1 (the loader of
// models/qwen4exp/cli/control_vectors.cpp, over this model's geometry; the kernel is kernels/cvec.cu).
#pragma once

#include "basalt/model/adapter.hpp"

#include <cstdint>
#include <string>

namespace basalt::models::deepseek41 {

/// Reads every file of `req.cvec_files` (llama.cpp's `controlvector` GGUF: `direction.<l>` tensors of n_embd f32, layer 0 has none),
/// scales and sums them, and uploads the tables to the CURRENT device.  False with `err` on a bad file.
bool load_control_vectors(const model::LoadRequest& req, int64_t n_layers, int64_t n_embd, int64_t hc, std::string& summary, std::string& err);

}  // namespace basalt::models::deepseek41
