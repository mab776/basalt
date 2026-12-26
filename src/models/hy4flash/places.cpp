// src/models/hy4flash/places.cpp - see places.hpp.
#include "models/hy4flash/places.hpp"

#include <string>

namespace basalt::models::hy4flash {

adapter::Places adapter_places(int n_layers, int n_dense, int n_embd) {
    adapter::Places p;
    p.archs = {"hy4flash"};
    p.list.resize((size_t) place_of(n_layers, At::Attn));
    for (int l = 0; l < n_layers; ++l) {
        const std::string blk = "blk." + std::to_string(l) + ".";
        const auto put = [&](At at, const char* tensor) {
            adapter::Place& q = p.list[(size_t) place_of(l, at)];
            q.layer = l;
            q.in = q.out = n_embd;
            q.gguf = {{blk + tensor + ".output", 0, 0, 0, 0, {}, {}}};
        };
        put(At::Attn, "attn_output");
        put(At::Down, l < n_dense ? "ffn_down" : "ffn_down_shexp");
        if (l >= n_dense) put(At::Routed, "ffn_routed_up");
    }
    return p;
}

}  // namespace basalt::models::hy4flash
