// src/models/hy4flash/places.hpp - what an adapter may change in a Hy4-flash model: a step on the output of each matrix that
// writes the residual, before the layer's post-norm (a projection edit W' = W - s B B^T W is such a step, exactly).
#pragma once

#include "basalt/adapter/adapter.hpp"

namespace basalt::models::hy4flash {

/// A layer's places: the attention's output projection, the dense MLP's down or the shared expert's, and routed_up.
enum class At : int { Attn, Down, Routed, kCount };
inline int place_of(int layer, At at) { return layer * (int) At::kCount + (int) at; }

adapter::Places adapter_places(int n_layers, int n_dense, int n_embd);

}  // namespace basalt::models::hy4flash
