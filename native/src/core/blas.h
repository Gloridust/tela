#pragma once

#include <cstddef>

namespace tela::core {

inline constexpr std::size_t k_default_blas_workspace_bytes = std::size_t(4) << 20;  // dead-wiring-ok: Wave M0 shared primitive

}  // namespace tela::core
