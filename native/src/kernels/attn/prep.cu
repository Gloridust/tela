#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"
#include "kernels/attn/rows.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/pdl.cuh"

#include "core/check.h"
#include "core/math.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>

namespace tela::attn {
namespace {

constexpr int k_prep_warps = 8;
constexpr int k_prep_threads = k_prep_warps * 32;

__global__ void __launch_bounds__(k_prep_threads, 4) prepare_qk_kernel(TELA_GRID_CONSTANT QkPrepArgs a) {
  tela::kernels::pdl_wait();
  const int warp = int(threadIdx.x) >> 5;
  const int lane = int(threadIdx.x) & 31;
  const int row = int(blockIdx.x);
  const int slot = int(blockIdx.y) * k_prep_warps + warp;
  if (slot < 2 * a.heads) {
    const bool is_q = slot < a.heads;
    const int h = is_q ? slot : (slot - a.heads);
    const int limit = is_q ? a.q_rows : a.k_rows;
    if (row < limit) {
      __nv_bfloat16* base = is_q ? a.q : a.k;
      const __nv_bfloat16* norm = is_q ? a.q_norm : a.k_norm;
      const long long row_stride = is_q ? a.q_row_stride : a.k_row_stride;
      __nv_bfloat16* ptr = base + std::int64_t(row) * row_stride + std::int64_t(h) * a.head_stride + 4 * lane;

      float x[4];
      unpack_bf16x4(*reinterpret_cast<const uint2*>(ptr), x);
      apply_norm_rope(x, norm, a.rope, a.eps, row, lane);
      *reinterpret_cast<uint2*>(ptr) = pack_bf16x4(x);
    }
  }
  tela::kernels::pdl_launch_dependents();
}

}  // namespace

void prepare_qk(const QkPrepArgs& args, cudaStream_t stream) {
  TELA_CHECK(args.heads > 0, "attn::prepare_qk: heads must be positive");
  TELA_CHECK(args.head_dim == head_dim,
             "attn::prepare_qk: unsupported head_dim " + std::to_string(args.head_dim));
  TELA_CHECK(args.q_rows >= 0 && args.k_rows >= 0, "attn::prepare_qk: row counts must be non-negative");
  TELA_CHECK(std::isfinite(args.eps) && args.eps >= 0.f, "attn::prepare_qk: eps must be finite and non-negative");
  const int q_rows = args.q_rows;
  const int k_rows = args.k_rows > 0 ? args.k_rows : args.q_rows;
  if (q_rows == 0 && k_rows == 0) return;
  TELA_CHECK(args.q && args.k && args.q_norm && args.k_norm && args.rope,
             "attn::prepare_qk: null q, k, norm, or rope pointer");
  TELA_CHECK(args.head_stride >= 0 && args.q_row_stride >= 0 && args.k_row_stride >= 0,
             "attn::prepare_qk: strides must be non-negative");

  QkPrepArgs norm = args;
  norm.k_rows = k_rows;
  if (norm.head_stride == 0) norm.head_stride = head_dim;
  const long long min_row_stride = 1LL * args.heads * norm.head_stride;
  if (norm.q_row_stride == 0) norm.q_row_stride = min_row_stride;
  if (norm.k_row_stride == 0) norm.k_row_stride = min_row_stride;
  TELA_CHECK(norm.head_stride >= head_dim, "attn::prepare_qk: head stride smaller than head_dim");
  TELA_CHECK(norm.q_row_stride >= min_row_stride && norm.k_row_stride >= min_row_stride,
             "attn::prepare_qk: row stride smaller than heads * head_stride");
  TELA_CHECK((norm.head_stride % 4) == 0 && (norm.q_row_stride % 4) == 0 && (norm.k_row_stride % 4) == 0,
             "attn::prepare_qk: strides must be multiples of 4 elements for 8-byte vectorized access");
  TELA_CHECK(tela::kernels::is_aligned8(norm.q) && tela::kernels::is_aligned8(norm.k) &&
                 tela::kernels::is_aligned8(norm.q_norm) && tela::kernels::is_aligned8(norm.k_norm) &&
                 tela::kernels::is_aligned16(norm.rope),
             "attn::prepare_qk: q, k, norm must be 8-byte aligned and rope 16-byte aligned");
  if (norm.q_rows > 0 && norm.k_rows > 0) {
    const std::size_t row_elems = std::size_t(norm.heads - 1) * std::size_t(norm.head_stride) + std::size_t(head_dim);
    const std::size_t row_bytes = row_elems * sizeof(__nv_bfloat16);
    const std::size_t q_bytes =
        (std::size_t(norm.q_rows - 1) * std::size_t(norm.q_row_stride) + row_elems) * sizeof(__nv_bfloat16);
    const std::size_t k_bytes =
        (std::size_t(norm.k_rows - 1) * std::size_t(norm.k_row_stride) + row_elems) * sizeof(__nv_bfloat16);
    bool interleaved_disjoint = false;
    if (norm.q_row_stride == norm.k_row_stride) {
      const std::size_t stride_bytes = std::size_t(norm.q_row_stride) * sizeof(__nv_bfloat16);
      const std::uintptr_t qa = reinterpret_cast<std::uintptr_t>(norm.q);
      const std::uintptr_t ka = reinterpret_cast<std::uintptr_t>(norm.k);
      const std::size_t diff = qa >= ka ? (qa - ka) : (ka - qa);
      const std::size_t rem = diff % stride_bytes;
      interleaved_disjoint = rem >= row_bytes && (stride_bytes - rem) >= row_bytes;
    }
    TELA_CHECK(!overlaps(norm.q, q_bytes, norm.k, k_bytes) || interleaved_disjoint,
               "attn::prepare_qk: q and k buffers must not overlap");
  }

  const dim3 grid(std::uint32_t(std::max(norm.q_rows, norm.k_rows)),
                  std::uint32_t(div_up(2 * norm.heads, k_prep_warps)));
  CUDA_CHECK(tela::kernels::pdl_launch(prepare_qk_kernel, grid, dim3(k_prep_threads), 0, stream,
                                       tela::kernels::device_supports_pdl(), norm));
}

}  // namespace tela::attn
