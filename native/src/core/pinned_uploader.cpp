#include "core/pinned_uploader.h"

#include "core/capacity.h"
#include "core/check.h"
#include "core/checked.h"
#include "core/math.h"
#include "core/perf.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tela {
namespace {

bool can_direct_into(const void* dst, std::size_t off, std::size_t bytes, std::size_t align) noexcept {
  const std::size_t mask = align - 1;
  return ((reinterpret_cast<std::uintptr_t>(dst) | off | bytes) & mask) == 0;
}

std::size_t current_ram_owned_bytes() noexcept {
  const auto lim = cuda::memory_ledger().inspect({admission::ResourceKind::ram, 0});
  return lim ? lim->account.owned_bytes + lim->account.pending_owned_bytes : 0;
}

template <class CopyT>
std::vector<std::size_t> sort_indices(std::span<const CopyT> copies) {
  std::vector<std::size_t> order;
  order.reserve(copies.size());
  for (std::size_t i = 0; i < copies.size(); ++i) {
    if (copies[i].src.bytes > 0) order.push_back(i);
  }
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    const auto& sa = copies[a].src;
    const auto& sb = copies[b].src;
    if (sa.file != sb.file) return reinterpret_cast<std::uintptr_t>(sa.file) < reinterpret_cast<std::uintptr_t>(sb.file);
    return sa.offset_bytes < sb.offset_bytes;
  });
  return order;
}

template <class CopyT>
std::size_t coalesce_span(std::span<const CopyT> copies, const std::vector<std::size_t>& order, std::size_t start_idx,
                          std::size_t max_span_bytes, std::size_t& span_start, std::size_t& span_end) noexcept {
  const auto& first = copies[order[start_idx]].src;
  span_start = first.offset_bytes;
  span_end = first.offset_bytes + first.bytes;
  std::size_t j = start_idx + 1;
  while (j < order.size()) {
    const auto& next = copies[order[j]].src;
    if (next.file != first.file) break;
    if (next.offset_bytes > span_end + PinnedUploader::k_coalesce_gap_bytes) break;
    const std::size_t cand_end = std::max(span_end, next.offset_bytes + next.bytes);
    if (cand_end - span_start > max_span_bytes) break;
    span_end = cand_end;
    ++j;
  }
  return j;
}

}

std::vector<PinnedUploader::StagingOption> PinnedUploader::plan_staging_options(
    std::size_t requested_slot_bytes) noexcept {
  std::vector<StagingOption> opts;
  const std::size_t req = align_slot_bytes(requested_slot_bytes);
  opts.push_back(StagingOption{k_ring_slots, req});
  std::size_t cur = req;
  while (cur > k_min_slot_bytes) {
    const std::size_t next = std::max(k_min_slot_bytes, align_slot_bytes(cur / 2));
    if (next >= cur) break;
    opts.push_back(StagingOption{k_ring_slots, next});
    cur = next;
  }
  const std::size_t min_slot = std::min(req, k_min_slot_bytes);
  if constexpr (k_ring_slots > 2) opts.push_back(StagingOption{2, min_slot});
  return opts;
}

bool PinnedUploader::should_retry_pin(const PinRetryState& cur, const PinRetryState& last_fail,
                                      std::size_t min_ring_bytes) noexcept {
  if (cur.ram_budget != last_fail.ram_budget || cur.pin_limit != last_fail.pin_limit) return true;
  if (last_fail.pin_owned >= min_ring_bytes && cur.pin_owned <= last_fail.pin_owned - min_ring_bytes) return true;
  if (last_fail.ram_owned >= min_ring_bytes && cur.ram_owned <= last_fail.ram_owned - min_ring_bytes) return true;
  return false;
}

std::size_t PinnedUploader::readahead_reserve_bytes(std::size_t avail_ram_bytes,
                                                    std::size_t headroom_bytes) noexcept {
  constexpr std::size_t k_max_reserve_bytes = std::size_t(4) << 30;
  const std::size_t usable = vram::sat_sub(avail_ram_bytes, headroom_bytes);
  return std::min(usable / 8u, k_max_reserve_bytes);
}

int PinnedUploader::plan_readahead_slots(std::size_t piece_bytes, std::size_t tier2_piece_count,
                                         std::size_t avail_ram_bytes, std::size_t headroom_bytes,
                                         std::optional<std::size_t> ram_cap_remaining_bytes) noexcept {
  if (piece_bytes == 0 || tier2_piece_count < 2u) return 0;
  const std::size_t usable = vram::sat_sub(avail_ram_bytes, headroom_bytes);
  std::size_t budget = (usable * 3u) / 4u;
  if (ram_cap_remaining_bytes.has_value()) {
    budget = std::min(budget, (*ram_cap_remaining_bytes * 3u) / 4u);
  }
  const std::size_t slot_stride = slot_alloc_bytes(piece_bytes);
  if (slot_stride == 0u) return 0;
  const std::size_t slots = std::min<std::size_t>(
      {static_cast<std::size_t>(k_max_readahead_slots), tier2_piece_count, budget / slot_stride});
  return slots >= 2u ? static_cast<int>(slots) : 0;
}

int PinnedUploader::default_io_threads(std::size_t slot_bytes) noexcept {
  return os::plan_io_threads(os::effective_cpu_count(), os::probe_host_budget(), staging_pin_bytes(slot_bytes));
}

PinnedUploader::PinnedUploader(const char* note_tag, std::size_t slot_bytes, int threads)
    : note_tag_(note_tag ? note_tag : "uploader_unpinned"),
      slot_bytes_(align_slot_bytes(slot_bytes)),
      threads_(threads > 0 ? threads : default_io_threads(slot_bytes_)) {
  try {
    for (int t = 1; t < threads_; ++t) workers_.emplace_back([this, t] { worker_loop(t); });
  } catch (const std::exception&) {
    stop_workers();
    threads_ = 1;
    stop_ = false;
    const std::string detail = note_tag_ + ": worker_thread_failed";
    perf::state().note("uploader_worker_thread_failed", detail.c_str());
  }
}

PinnedUploader::~PinnedUploader() noexcept { release(); }

bool PinnedUploader::prepare_gpu() {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  return ensure_gpu();
}

bool PinnedUploader::ensure_gpu() {
  if (ready_.load(std::memory_order_acquire)) return true;
  const std::vector<StagingOption> options = plan_staging_options(slot_bytes_);
  const std::size_t min_ring_bytes = staging_pin_bytes(options.back().slot_bytes, options.back().slots);
  const os::HostCapacity cap = os::host_capacity();
  const PinRetryState cur{
      os::currently_pinned_bytes(),
      current_ram_owned_bytes(),
      os::host_ram_budget_bytes(),
      cap.pin_limit_bytes,
  };
  if (init_failed_ && !should_retry_pin(cur, last_fail_, min_ring_bytes)) {
    return false;
  }

  const std::size_t headroom_bytes = cap.pin_headroom_bytes;
  for (const StagingOption& opt : options) {
    const std::size_t alloc_bytes = slot_alloc_bytes(opt.slot_bytes);
    bool ok = true;
    try {
      for (int i = 0; i < opt.slots; ++i) {
        buf_[static_cast<std::size_t>(i)] = try_pin(alloc_bytes, headroom_bytes);
        if (!buf_[static_cast<std::size_t>(i)] || !buf_[static_cast<std::size_t>(i)]->is_pinned()) {
          ok = false;
          break;
        }
        done_[static_cast<std::size_t>(i)] = gpu::Event::create(cudaEventDisableTiming);
      }
    } catch (const std::exception&) {
      ok = false;
    }
    if (ok) {
      slot_ = 0;
      active_slots_.store(opt.slots, std::memory_order_release);
      active_slot_bytes_.store(opt.slot_bytes, std::memory_order_release);
      pinned_bytes_.store(staging_pin_bytes(opt.slot_bytes, opt.slots), std::memory_order_release);
      init_failed_ = false;
      ready_.store(true, std::memory_order_release);
      if (active_slots() < k_ring_slots || active_slot_bytes() < slot_bytes_) {
        const std::string detail = note_tag_ + ": slots=" + std::to_string(active_slots()) +
                                   " slot_mib=" + std::to_string(active_slot_bytes() >> 20);
        perf::state().note("uploader_staging_degraded", detail.c_str());
      }
      return true;
    }
    clear_gpu_buffers();
  }

  init_failed_ = true;
  last_fail_ = PinRetryState{
      os::currently_pinned_bytes(),
      current_ram_owned_bytes(),
      os::host_ram_budget_bytes(),
      os::host_capacity().pin_limit_bytes,
  };
  if (!unpinned_noted_) {
    unpinned_noted_ = true;
    const std::string detail = note_tag_ + ": pinned_alloc_failed";
    perf::state().note("uploader_unpinned", detail.c_str());
  }
  return false;
}

std::size_t PinnedUploader::host_bounce_limit() const noexcept {
  if (host_bounce_) return host_bounce_payload_bytes_;
  std::size_t payload = std::min(k_host_bounce_bytes, slot_bytes_);
  if (const auto ram = cuda::memory_ledger().inspect({admission::ResourceKind::ram, 0}); ram && ram->account.cap_bytes) {
    const std::size_t rem = vram::sat_sub(*ram->account.cap_bytes, ram->account.owned_bytes);
    if (rem > 2 * k_direct_align_bytes) {
      const std::size_t max_pay = ((rem - 2 * k_direct_align_bytes) / k_direct_align_bytes) * k_direct_align_bytes;
      if (max_pay >= (std::size_t(64) << 10) && max_pay < payload) payload = max_pay;
    }
  }
  return std::max(payload, k_direct_align_bytes);
}

std::byte* PinnedUploader::ensure_host_bounce() {
  if (!host_bounce_) {
    const std::size_t payload = host_bounce_limit();
    host_bounce_ = Pinned::unpinned(payload + 2 * k_direct_align_bytes);
    host_bounce_payload_bytes_ = payload;
  }
  return host_bounce_->data();
}

std::byte* PinnedUploader::acquire_slot() {
  const auto idx = static_cast<std::size_t>(slot_);
  if (in_flight_[idx]) {
    done_[idx].sync();
    in_flight_[idx] = false;
  }
  return buf_[idx]->data();
}

void PinnedUploader::record_or_sync_slot(cudaStream_t stream) noexcept {
  const auto idx = static_cast<std::size_t>(slot_);
  const int n = std::max(1, active_slots_.load(std::memory_order_relaxed));
  try {
    done_[idx].record(stream);
    in_flight_[idx] = true;
    slot_ = (slot_ + 1) % n;
  } catch (...) {
    gpu::drain_stream(stream);
    in_flight_[idx] = false;
  }
}

void PinnedUploader::submit_slot(cudaStream_t stream) {
  const auto idx = static_cast<std::size_t>(slot_);
  const int n = std::max(1, active_slots_.load(std::memory_order_relaxed));
  try {
    done_[idx].record(stream);
  } catch (...) {
    gpu::drain_stream(stream);
    in_flight_[idx] = false;
    throw;
  }
  in_flight_[idx] = true;
  slot_ = (slot_ + 1) % n;
}

void PinnedUploader::run_copy(std::byte* dst, const std::byte* src, std::size_t bytes) {
  run_job({JobKind::copy_warm, dst, src, nullptr, 0, bytes, 64});
}

void PinnedUploader::run_direct(std::byte* dst, const os::MappedFile* file, std::size_t file_off, std::size_t bytes,
                                std::size_t align) {
  run_job({JobKind::read_direct, dst, nullptr, file, file_off, bytes, align});
}

void PinnedUploader::run_cached(std::byte* dst, const os::MappedFile* file, std::size_t file_off, std::size_t bytes) {
  run_job({JobKind::read_cached, dst, nullptr, file, file_off, bytes, 64});
}

PinnedUploader::FilePlan PinnedUploader::plan_read(const os::MappedFile* file, std::size_t file_off,
                                                   std::size_t bytes, bool bypass_page_cache) noexcept {
  if (!file || bytes == 0) return {};
  if (!bypass_page_cache && file->prefers_cached_read() && file->prefers_cached_read_cold()) {
    return {JobKind::read_cached, 0};
  }
  if (!bypass_page_cache && file->is_cached(file_off, bytes)) {
    return {file->prefers_cached_read() ? JobKind::read_cached : JobKind::copy_warm, 0};
  }
  if (!bypass_page_cache && file->prefers_cached_read_cold()) {
    return {JobKind::read_cached, 0};
  }
  const std::size_t align = file->direct_align_bytes();
  if (align > 0 && align <= k_direct_align_bytes && is_pow2(align)) {
    return {JobKind::read_direct, align};
  }
  return {file->prefers_cached_read() ? JobKind::read_cached : JobKind::copy_warm, 0};
}

std::size_t PinnedUploader::fill_from_file(std::byte* dst, const os::MappedFile* file, std::size_t span_start,
                                           std::size_t span_bytes, FilePlan plan) {
  if (plan.kind == JobKind::read_direct) {
    const std::size_t aligned_off = span_start & ~(plan.align - 1);
    const std::size_t read_len = round_up((span_start - aligned_off) + span_bytes, plan.align);
    run_direct(dst, file, aligned_off, read_len, plan.align);
    return aligned_off;
  }
  if (plan.kind == JobKind::read_cached) {
    run_cached(dst, file, span_start, span_bytes);
    return span_start;
  }
  run_copy(dst, file->data() + span_start, span_bytes);
  return span_start;
}

void PinnedUploader::read_host_chunk(std::byte* dst, const os::MappedFile* file, std::size_t file_off,
                                     std::size_t bytes, FilePlan plan) {
  if (plan.kind == JobKind::copy_warm) {
    run_copy(dst, file->data() + file_off, bytes);
  } else if (plan.kind == JobKind::read_cached) {
    run_cached(dst, file, file_off, bytes);
  } else if (can_direct_into(dst, file_off, bytes, plan.align)) {
    run_direct(dst, file, file_off, bytes, plan.align);
  } else {
    std::byte* bounce = ensure_host_bounce();
    const std::size_t base_off = fill_from_file(bounce, file, file_off, bytes, plan);
    run_copy(dst, bounce + (file_off - base_off), bytes);
  }
}

void PinnedUploader::upload(void* dst_dev, const ByteSource& src, cudaStream_t stream) {
  if (src.bytes == 0) return;
  const DevCopy item{dst_dev, src};
  upload_batch(std::span<const DevCopy>(&item, 1), stream);
}

void PinnedUploader::upload_streamed(void* dst_dev, const Copy& copy, cudaStream_t stream) {
  if (copy.bytes == 0) return;
  if (!copy.file || !copy.file->prefers_cached_read()) {
    upload(dst_dev, copy.host, copy.bytes, stream);
    return;
  }
  const auto offset = copy.file->offset_of(copy.host, copy.bytes);
  if (!offset) throw std::invalid_argument("upload_streamed: source outside checkpoint");
  if (readahead_active_slots_.load(std::memory_order_acquire) > 0) {
    const DevCopy item{dst_dev, {copy.host, copy.bytes, copy.file, *offset}};
    upload_batch(std::span<const DevCopy>(&item, 1), stream);
    return;
  }
  std::lock_guard<std::mutex> op_lock(op_mu_);
  if (ensure_gpu()) {
    upload_staged(dst_dev, {copy.host, copy.bytes, copy.file, *offset}, stream);
    return;
  }

  upload_bounce(dst_dev, copy.file, *offset, copy.bytes, stream);
}

void PinnedUploader::upload_bounce(void* dst_dev, const os::MappedFile* file, std::size_t file_offset,
                                   std::size_t bytes, cudaStream_t stream) {
  auto* dst = static_cast<std::byte*>(dst_dev);
  std::byte* bounce = ensure_host_bounce();
  for (std::size_t off = 0; off < bytes;) {
    const std::size_t chunk = std::min(host_bounce_payload_bytes_, bytes - off);
    const std::size_t file_off = file_offset + off;
    const FilePlan plan = plan_read(file, file_off, chunk);
    const std::size_t base_off = fill_from_file(bounce, file, file_off, chunk, plan);
    CUDA_CHECK(cudaMemcpyAsync(dst + off, bounce + (file_off - base_off), chunk, cudaMemcpyHostToDevice, stream));
    gpu::sync_setup(stream);
    off += chunk;
  }
}

void PinnedUploader::upload_staged(void* dst_dev, const ByteSource& src, cudaStream_t stream) {
  auto* dst = static_cast<std::byte*>(dst_dev);
  const std::size_t cap = active_slot_bytes_.load(std::memory_order_relaxed);
  for (std::size_t off = 0; off < src.bytes;) {
    const std::size_t chunk = std::min(cap, src.bytes - off);
    std::byte* slot_buf = acquire_slot();
    std::size_t delta = 0;
    if (src.file) {
      const std::size_t file_off = src.offset_bytes + off;
      const FilePlan plan = plan_read(src.file, file_off, chunk);
      const std::size_t base_off = fill_from_file(slot_buf, src.file, file_off, chunk, plan);
      delta = file_off - base_off;
    } else {
      run_copy(slot_buf, src.data + off, chunk);
    }
    CUDA_CHECK(cudaMemcpyAsync(dst + off, slot_buf + delta, chunk, cudaMemcpyHostToDevice, stream));
    submit_slot(stream);
    off += chunk;
  }
}

void PinnedUploader::upload_batch(std::span<const DevCopy> copies, cudaStream_t stream) {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  const std::vector<std::size_t> order = sort_indices(copies);
  if (order.empty()) return;
  if (!ensure_gpu()) {
    bool needs_sync = false;
    for (std::size_t idx : order) {
      const DevCopy& c = copies[idx];
      if (c.src.file && c.src.file->prefers_cached_read()) {
        upload_bounce(c.dst_dev, c.src.file, c.src.offset_bytes, c.src.bytes, stream);
        continue;
      }
      needs_sync = true;
      CUDA_CHECK(cudaMemcpyAsync(c.dst_dev, c.src.ptr(), c.src.bytes, cudaMemcpyHostToDevice, stream));
    }
    if (needs_sync) gpu::sync_setup(stream);
    return;
  }

  const std::size_t cap = active_slot_bytes_.load(std::memory_order_relaxed);
  if (readahead_active_slots_.load(std::memory_order_acquire) > 0) {
    ReadaheadPin pin = try_acquire_readahead(copies, order);
    if (pin.base != nullptr) {
      struct PinReleaseGuard {
        PinnedUploader* uploader;
        ReadaheadPin* pin;
        ~PinReleaseGuard() noexcept { uploader->release_readahead(*pin); }
      } guard{this, &pin};
      for (std::size_t i = 0; i < order.size();) {
        const DevCopy& first = copies[order[i]];
        const std::byte* first_ptr =
            first.src.file ? find_readahead_ptr(pin, first.src.file, first.src.offset_bytes, first.src.bytes)
                           : first.src.data;
        if (first.src.bytes > cap) {
          upload_staged(first.dst_dev, ByteSource{first_ptr, first.src.bytes, nullptr, 0}, stream);
          ++i;
          continue;
        }
        std::byte* slot_buf = acquire_slot();
        std::size_t used = 0;
        bool queued = false;
        try {
          while (i < order.size()) {
            const DevCopy& item = copies[order[i]];
            if (item.src.bytes > cap) break;
            const std::size_t aligned_used = round_up(used, std::size_t(16));
            if (aligned_used + item.src.bytes > cap) break;
            const std::byte* src_ptr =
                item.src.file ? find_readahead_ptr(pin, item.src.file, item.src.offset_bytes, item.src.bytes)
                              : item.src.data;
            run_copy(slot_buf + aligned_used, src_ptr, item.src.bytes);
            CUDA_CHECK(cudaMemcpyAsync(item.dst_dev, slot_buf + aligned_used, item.src.bytes,
                                       cudaMemcpyHostToDevice, stream));
            used = aligned_used + item.src.bytes;
            queued = true;
            ++i;
          }
        } catch (...) {
          if (queued) record_or_sync_slot(stream);
          throw;
        }
        if (queued) submit_slot(stream);
      }
      return;
    }
  }

  for (std::size_t i = 0; i < order.size();) {
    const DevCopy& first = copies[order[i]];
    if (!first.src.file) {
      if (first.src.bytes > cap) {
        upload_staged(first.dst_dev, first.src, stream);
        ++i;
        continue;
      }
      std::byte* slot_buf = acquire_slot();
      std::size_t used = 0;
      bool queued = false;
      try {
        while (i < order.size()) {
          const DevCopy& item = copies[order[i]];
          if (item.src.file != nullptr) break;
          const std::size_t aligned_used = round_up(used, std::size_t(16));
          if (aligned_used + item.src.bytes > cap) break;
          run_copy(slot_buf + aligned_used, item.src.data, item.src.bytes);
          CUDA_CHECK(cudaMemcpyAsync(item.dst_dev, slot_buf + aligned_used, item.src.bytes,
                                     cudaMemcpyHostToDevice, stream));
          used = aligned_used + item.src.bytes;
          queued = true;
          ++i;
        }
      } catch (...) {
        if (queued) record_or_sync_slot(stream);
        throw;
      }
      if (queued) submit_slot(stream);
      continue;
    }

    if (first.src.bytes > cap) {
      upload_staged(first.dst_dev, first.src, stream);
      ++i;
      continue;
    }

    std::byte* slot_buf = acquire_slot();
    std::size_t used = 0;
    bool queued = false;
    try {
      while (i < order.size()) {
        const DevCopy& cur = copies[order[i]];
        if (!cur.src.file || cur.src.bytes > cap) break;
        std::size_t span_start = 0, span_end = 0;
        const std::size_t j = coalesce_span(copies, order, i, cap, span_start, span_end);
        const std::size_t span_bytes = span_end - span_start;
        const FilePlan plan = plan_read(cur.src.file, span_start, span_bytes);
        const std::size_t align = (plan.kind == JobKind::read_direct) ? plan.align : std::size_t(16);
        const std::size_t aligned_used = round_up(used, align);
        const std::size_t read_len =
            (plan.kind == JobKind::read_direct)
                ? round_up((span_start - (span_start & ~(plan.align - 1))) + span_bytes, plan.align)
                : span_bytes;
        if (queued && aligned_used + read_len > cap) break;
        const std::size_t base_off = fill_from_file(slot_buf + aligned_used, cur.src.file, span_start, span_bytes, plan);
        for (std::size_t k = i; k < j; ++k) {
          const DevCopy& item = copies[order[k]];
          CUDA_CHECK(cudaMemcpyAsync(item.dst_dev, slot_buf + aligned_used + (item.src.offset_bytes - base_off),
                                     item.src.bytes, cudaMemcpyHostToDevice, stream));
          queued = true;
        }
        used = aligned_used + read_len;
        i = j;
      }
    } catch (...) {
      if (queued) record_or_sync_slot(stream);
      throw;
    }
    if (queued) submit_slot(stream);
  }
}

void PinnedUploader::download_chunks(const void* src_dev, std::size_t bytes, cudaStream_t stream,
                                     DownloadChunkFn on_chunk, void* ctx) {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  if (bytes == 0) return;
  if (!src_dev || !on_chunk) throw std::invalid_argument("PinnedUploader::download_chunks: null argument");
  const auto* src = static_cast<const std::byte*>(src_dev);
  if (!ensure_gpu()) {
    std::byte* bounce = ensure_host_bounce();
    for (std::size_t off = 0; off < bytes;) {
      const std::size_t chunk = std::min(host_bounce_payload_bytes_, bytes - off);
      CUDA_CHECK(cudaMemcpyAsync(bounce, src + off, chunk, cudaMemcpyDeviceToHost, stream));
      gpu::sync_setup(stream);
      on_chunk(ctx, bounce, chunk);
      off += chunk;
    }
    return;
  }
  drain_locked();
  const int nslots = std::max(1, active_slots_.load(std::memory_order_relaxed));
  const std::size_t cap = active_slot_bytes_.load(std::memory_order_relaxed);
  std::array<std::size_t, k_ring_slots> pending{};
  auto flush_slot = [&](int s) {
    const auto idx = static_cast<std::size_t>(s);
    if (!in_flight_[idx]) return;
    done_[idx].sync();
    in_flight_[idx] = false;
    const std::size_t n = std::exchange(pending[idx], 0);
    if (n > 0) on_chunk(ctx, buf_[idx]->data(), n);
  };
  try {
    for (std::size_t off = 0; off < bytes;) {
      const int s = slot_;
      flush_slot(s);
      const std::size_t chunk = std::min(cap, bytes - off);
      CUDA_CHECK(cudaMemcpyAsync(buf_[static_cast<std::size_t>(s)]->data(), src + off, chunk,
                                 cudaMemcpyDeviceToHost, stream));
      pending[static_cast<std::size_t>(s)] = chunk;
      submit_slot(stream);
      off += chunk;
    }
    for (int k = 0; k < nslots; ++k) {
      flush_slot((slot_ + k) % nslots);
    }
  } catch (...) {
    drain_locked();
    throw;
  }
}

void PinnedUploader::download(void* dst_host, const void* src_dev, std::size_t bytes, cudaStream_t stream) {
  if (bytes == 0) return;
  if (!dst_host || !src_dev) throw std::invalid_argument("PinnedUploader::download: null pointer");
  struct CopyCtx {
    PinnedUploader* self;
    std::byte* dst;
    std::size_t off;
  } ctx{this, static_cast<std::byte*>(dst_host), 0};
  download_chunks(
      src_dev, bytes, stream,
      [](void* raw, const std::byte* data, std::size_t n) {
        auto* c = static_cast<CopyCtx*>(raw);
        c->self->run_copy(c->dst + c->off, data, n);
        c->off += n;
      },
      &ctx);
}

void PinnedUploader::read_host(void* dst_host, const ByteSource& src) {
  if (src.bytes == 0) return;
  const HostCopy item{dst_host, src};
  read_host_batch(std::span<const HostCopy>(&item, 1));
}

void PinnedUploader::read_host_batch(std::span<const HostCopy> copies) {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  const std::vector<std::size_t> order = sort_indices(copies);
  if (order.empty()) return;
  for (std::size_t i = 0; i < order.size();) {
    const HostCopy& first = copies[order[i]];
    if (!first.src.file) {
      run_copy(static_cast<std::byte*>(first.dst_host), first.src.data, first.src.bytes);
      ++i;
      continue;
    }

    const std::size_t bounce_cap = host_bounce_limit();
    if (first.src.bytes > bounce_cap) {
      auto* dst = static_cast<std::byte*>(first.dst_host);
      const os::MappedFile* file = first.src.file;
      for (std::size_t off = 0; off < first.src.bytes;) {
        const std::size_t chunk = std::min(bounce_cap, first.src.bytes - off);
        const std::size_t file_off = first.src.offset_bytes + off;
        read_host_chunk(dst + off, file, file_off, chunk, plan_read(file, file_off, chunk));
        off += chunk;
      }
      ++i;
      continue;
    }

    std::size_t span_start = 0, span_end = 0;
    const std::size_t j = coalesce_span(copies, order, i, bounce_cap, span_start, span_end);
    const std::size_t span_bytes = span_end - span_start;
    const os::MappedFile* file = first.src.file;
    const FilePlan plan = plan_read(file, span_start, span_bytes);
    if (j == i + 1) {
      read_host_chunk(static_cast<std::byte*>(first.dst_host), file, first.src.offset_bytes, first.src.bytes, plan);
    } else if (plan.kind == JobKind::copy_warm) {
      for (std::size_t k = i; k < j; ++k) {
        const HostCopy& item = copies[order[k]];
        run_copy(static_cast<std::byte*>(item.dst_host), item.src.ptr(), item.src.bytes);
      }
    } else {
      std::byte* bounce = ensure_host_bounce();
      const std::size_t base_off = fill_from_file(bounce, file, span_start, span_bytes, plan);
      for (std::size_t k = i; k < j; ++k) {
        const HostCopy& item = copies[order[k]];
        run_copy(static_cast<std::byte*>(item.dst_host), bounce + (item.src.offset_bytes - base_off), item.src.bytes);
      }
    }
    i = j;
  }
}

void PinnedUploader::drain_locked() noexcept {
  for (std::size_t i = 0; i < buf_.size(); ++i) {
    if (in_flight_[i] && done_[i]) {
      done_[i].sync_nothrow();
      in_flight_[i] = false;
    }
  }
}

void PinnedUploader::drain() noexcept {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  drain_locked();
}

void PinnedUploader::run_slice(const Job& j, int tid, int nthreads) {
  const std::size_t t = static_cast<std::size_t>(tid);
  const std::size_t nt = static_cast<std::size_t>(nthreads);
  if (j.kind == JobKind::read_direct) {
    const std::size_t units = j.bytes / j.align;
    const std::size_t begin = ((units * t) / nt) * j.align;
    const std::size_t end = (tid + 1 == nthreads) ? j.bytes : ((units * (t + 1)) / nt) * j.align;
    if (end > begin) j.file->read_direct(j.file_off + begin, j.dst + begin, end - begin);
    return;
  }
  constexpr std::size_t k_line = 64;
  const std::size_t units = (j.bytes + k_line - 1) / k_line;
  const std::size_t begin = std::min(j.bytes, ((units * t) / nt) * k_line);
  const std::size_t end = (tid + 1 == nthreads) ? j.bytes : std::min(j.bytes, ((units * (t + 1)) / nt) * k_line);
  if (end <= begin) return;
  if (j.kind == JobKind::read_cached) j.file->read_cached(j.file_off + begin, j.dst + begin, end - begin);
  else os::copy_stream(j.dst + begin, j.src + begin, end - begin);
}

void PinnedUploader::run_job(const Job& job) {
  if (job.bytes == 0) return;
  int active_threads = threads_;
  if (job.kind == JobKind::read_direct) {
    if (!os::prefers_parallel_direct()) {
      run_slice(job, 0, 1);
      return;
    }
    const std::size_t max_slices = job.bytes / k_parallel_min_bytes;
    if (max_slices < 2 || workers_.empty()) {
      run_slice(job, 0, 1);
      return;
    }
    active_threads = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(threads_), max_slices));
  } else {
    const std::size_t min_parallel = (job.kind == JobKind::copy_warm) ? k_parallel_min_bytes : k_min_chunk_bytes;
    if (job.bytes < min_parallel || workers_.empty()) {
      run_slice(job, 0, 1);
      return;
    }
  }
  {
    std::lock_guard<std::mutex> lock(mu_);
    job_ = job;
    job_threads_ = active_threads;
    job_err_ = nullptr;
    pending_ = active_threads - 1;
    ++gen_;
  }
  cv_.notify_all();
  std::exception_ptr main_err;
  try {
    run_slice(job, 0, active_threads);
  } catch (...) {
    main_err = std::current_exception();
  }
  std::exception_ptr worker_err;
  {
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [this] { return pending_ == 0; });
    worker_err = std::exchange(job_err_, nullptr);
  }
  if (main_err) std::rethrow_exception(main_err);
  if (worker_err) std::rethrow_exception(worker_err);
}

void PinnedUploader::worker_loop(int tid) {
  std::uint64_t seen = 0;
  for (;;) {
    Job j{};
    int active_t = 1;
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [&] { return stop_ || gen_ != seen; });
      if (stop_) return;
      seen = gen_;
      j = job_;
      active_t = job_threads_;
    }
    if (tid >= active_t) continue;
    std::exception_ptr err;
    try {
      run_slice(j, tid, active_t);
    } catch (...) {
      err = std::current_exception();
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (err && !job_err_) job_err_ = err;
    if (--pending_ == 0) done_cv_.notify_one();
  }
}

void PinnedUploader::start_readahead(const Pieces& pieces) {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  stop_readahead();
  if (pieces.copies.size() < 2u) return;

  std::size_t total_tier2_bytes = 0;
  for (const auto& piece_copies : pieces.copies) {
    for (const Copy& copy : piece_copies) {
      if (copy.file && copy.bytes > 0) total_tier2_bytes += copy.bytes;
    }
  }
  if (total_tier2_bytes == 0) return;

  const os::HostCapacity cap = os::host_capacity();
  const os::HostBudget budget = os::probe_host_budget(false);
  const bool bypass_page_cache = (total_tier2_bytes > budget.avail_bytes);

  std::vector<ReadaheadPiece> plan;
  plan.reserve(pieces.copies.size());
  std::size_t max_buf_bytes = 0;
  for (const auto& piece_copies : pieces.copies) {
    std::vector<DevCopy> file_items;
    file_items.reserve(piece_copies.size());
    for (const Copy& copy : piece_copies) {
      if (!copy.file || copy.bytes == 0) continue;
      const auto offset = copy.file->offset_of(copy.host, copy.bytes);
      if (!offset) continue;
      file_items.push_back(DevCopy{nullptr, ByteSource{copy.host, copy.bytes, copy.file, *offset}});
    }
    if (file_items.empty()) continue;

    const std::vector<std::size_t> order = sort_indices(std::span<const DevCopy>(file_items));
    ReadaheadPiece rp{};
    std::size_t cursor = 0;
    for (std::size_t i = 0; i < order.size();) {
      std::size_t span_start = 0;
      std::size_t span_end = 0;
      const std::size_t next_i = coalesce_span(std::span<const DevCopy>(file_items), order, i,
                                               std::numeric_limits<std::size_t>::max(), span_start, span_end);
      const os::MappedFile* file = file_items[order[i]].src.file;
      const std::size_t span_bytes = span_end - span_start;
      const FilePlan fp = plan_read(file, span_start, span_bytes, bypass_page_cache);
      const std::size_t align = (fp.kind == JobKind::read_direct) ? fp.align : std::size_t(16);
      const std::size_t aligned_off =
          (fp.kind == JobKind::read_direct) ? (span_start & ~(align - 1)) : span_start;
      const std::size_t read_len =
          (fp.kind == JobKind::read_direct) ? round_up((span_start - aligned_off) + span_bytes, align) : span_bytes;
      const std::size_t buf_off = round_up(cursor, align);
      cursor = buf_off + read_len;
      rp.spans.push_back(ReadaheadSpan{file, span_start, span_end, aligned_off, read_len, buf_off, align, fp.kind});
      i = next_i;
    }
    rp.buf_bytes = cursor;
    max_buf_bytes = std::max(max_buf_bytes, rp.buf_bytes);
    plan.push_back(std::move(rp));
  }

  if (plan.size() < 2u || max_buf_bytes == 0) return;

  std::size_t existing_ra_bytes = 0;
  for (const ReadaheadSlot& s : ra_slots_) {
    if (s.buf) existing_ra_bytes += s.buf->size();
  }
  std::optional<std::size_t> ram_cap_rem;
  if (const auto ram = cuda::memory_ledger().inspect({admission::ResourceKind::ram, 0});
      ram && ram->account.cap_bytes) {
    const std::size_t used = ram->account.owned_bytes + ram->account.pending_owned_bytes;
    ram_cap_rem = vram::sat_add(vram::sat_sub(*ram->account.cap_bytes, used), existing_ra_bytes);
  }
  const int target_slots = plan_readahead_slots(
      max_buf_bytes, plan.size(), vram::sat_add(budget.avail_bytes, existing_ra_bytes), cap.pin_headroom_bytes,
      ram_cap_rem);
  if (target_slots < 2) return;

  const std::size_t alloc_bytes = align_slot_bytes(max_buf_bytes);
  const bool need_realloc = (static_cast<int>(ra_slots_.size()) < target_slots || ra_slot_cap_bytes_ < alloc_bytes);
  if (need_realloc) {
    ra_slots_.clear();
    ra_slot_cap_bytes_ = 0;
    try {
      ra_slots_.reserve(static_cast<std::size_t>(target_slots));
      for (int i = 0; i < target_slots; ++i) {
        ReadaheadSlot slot{};
        slot.buf = Pinned::unpinned(alloc_bytes);
        ra_slots_.push_back(std::move(slot));
      }
      ra_slot_cap_bytes_ = alloc_bytes;
    } catch (...) {
      if (ra_slots_.size() < 2u) {
        ra_slots_.clear();
        ra_slot_cap_bytes_ = 0;
        return;
      }
      ra_slot_cap_bytes_ = alloc_bytes;
    }
  }
  const int usable_slots = std::min(target_slots, static_cast<int>(ra_slots_.size()));
  if (usable_slots < 2) return;

  if (!ra_thread_.joinable()) {
    ra_io_threads_ = std::min(4, std::max(1, threads_));
    try {
      ra_job_stop_ = false;
      for (int t = 1; t < ra_io_threads_; ++t) {
        ra_workers_.emplace_back([this, t] { readahead_worker_loop(t); });
      }
      ra_shutdown_ = false;
      ra_thread_ = std::thread([this] { readahead_loop(); });
    } catch (const std::exception&) {
      stop_readahead_threads();
      ra_slots_.clear();
      ra_slot_cap_bytes_ = 0;
      return;
    }
  }

  {
    std::lock_guard<std::mutex> lock(ra_mu_);
    ra_plan_ = std::move(plan);
    ra_num_slots_ = usable_slots;
    ra_head_ = 0;
    ra_tail_ = 0;
    ra_stop_req_ = false;
    ra_active_ = true;
    for (ReadaheadSlot& s : ra_slots_) {
      s.piece_idx = -1;
      s.ready = false;
      s.failed = false;
    }
  }
  readahead_active_slots_.store(usable_slots, std::memory_order_release);
  ra_cv_prod_.notify_one();
}

void PinnedUploader::stop_readahead() noexcept {
  readahead_active_slots_.store(0, std::memory_order_release);
  std::unique_lock<std::mutex> lock(ra_mu_);
  ra_stop_req_ = true;
  ra_active_ = false;
  ra_cv_prod_.notify_all();
  ra_cv_cons_.notify_all();
  ra_cv_stop_.wait(lock, [this] { return !ra_in_flight_ && ra_readers_ == 0; });
  ra_head_ = 0;
  ra_tail_ = 0;
  ra_num_slots_ = 0;
  ra_plan_.clear();
  for (ReadaheadSlot& s : ra_slots_) {
    s.piece_idx = -1;
    s.ready = false;
    s.failed = false;
  }
  ra_stop_req_ = false;
}

void PinnedUploader::run_readahead_job(const Job& job) {
  if (job.bytes == 0) return;
  int active_threads = ra_io_threads_;
  if (job.kind == JobKind::read_direct) {
    if (!os::prefers_parallel_direct()) {
      run_slice(job, 0, 1);
      return;
    }
    const std::size_t max_slices = job.bytes / k_parallel_min_bytes;
    if (max_slices < 2u || ra_workers_.empty()) {
      run_slice(job, 0, 1);
      return;
    }
    active_threads = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(ra_io_threads_), max_slices));
  } else {
    const std::size_t min_parallel = (job.kind == JobKind::copy_warm) ? k_parallel_min_bytes : k_min_chunk_bytes;
    if (job.bytes < min_parallel || ra_workers_.empty()) {
      run_slice(job, 0, 1);
      return;
    }
  }
  {
    std::lock_guard<std::mutex> lock(ra_job_mu_);
    ra_job_ = job;
    ra_job_threads_ = active_threads;
    ra_job_err_ = nullptr;
    ra_job_pending_ = active_threads - 1;
    ++ra_job_gen_;
  }
  ra_job_cv_.notify_all();
  std::exception_ptr main_err;
  try {
    run_slice(job, 0, active_threads);
  } catch (...) {
    main_err = std::current_exception();
  }
  std::exception_ptr worker_err;
  {
    std::unique_lock<std::mutex> lock(ra_job_mu_);
    ra_job_done_cv_.wait(lock, [this] { return ra_job_pending_ == 0; });
    worker_err = std::exchange(ra_job_err_, nullptr);
  }
  if (main_err) std::rethrow_exception(main_err);
  if (worker_err) std::rethrow_exception(worker_err);
}

void PinnedUploader::readahead_worker_loop(int tid) {
  std::uint64_t seen = 0;
  for (;;) {
    Job j{};
    int active_t = 1;
    {
      std::unique_lock<std::mutex> lock(ra_job_mu_);
      ra_job_cv_.wait(lock, [&] { return ra_job_stop_ || ra_job_gen_ != seen; });
      if (ra_job_stop_) return;
      seen = ra_job_gen_;
      j = ra_job_;
      active_t = ra_job_threads_;
    }
    if (tid >= active_t) continue;
    std::exception_ptr err;
    try {
      run_slice(j, tid, active_t);
    } catch (...) {
      err = std::current_exception();
    }
    std::lock_guard<std::mutex> lock(ra_job_mu_);
    if (err && !ra_job_err_) ra_job_err_ = err;
    if (--ra_job_pending_ == 0) ra_job_done_cv_.notify_one();
  }
}

void PinnedUploader::readahead_loop() {
  constexpr std::size_t k_ra_chunk_bytes = std::size_t(128) << 20;
  for (;;) {
    int piece_idx = -1;
    int slot_idx = -1;
    std::byte* slot_base = nullptr;
    const ReadaheadPiece* piece = nullptr;
    {
      std::unique_lock<std::mutex> lock(ra_mu_);
      ra_cv_prod_.wait(lock, [this] {
        if (ra_shutdown_) return true;
        if (!ra_active_ || ra_stop_req_ || ra_num_slots_ < 2) return false;
        if (ra_tail_ >= static_cast<int>(ra_plan_.size())) return false;
        if ((ra_tail_ - ra_head_) >= ra_num_slots_) return false;
        const int cand_slot = ra_tail_ % ra_num_slots_;
        return ra_slots_[static_cast<std::size_t>(cand_slot)].piece_idx == -1;
      });
      if (ra_shutdown_) return;
      piece_idx = ra_tail_;
      slot_idx = piece_idx % ra_num_slots_;
      ReadaheadSlot& s = ra_slots_[static_cast<std::size_t>(slot_idx)];
      s.piece_idx = piece_idx;
      s.ready = false;
      s.failed = false;
      slot_base = s.buf->data();
      piece = &ra_plan_[static_cast<std::size_t>(piece_idx)];
      ++ra_tail_;
      ra_in_flight_ = true;
    }

    bool failed = false;
    bool cancelled = false;
    try {
      for (const ReadaheadSpan& span : piece->spans) {
        if (readahead_active_slots_.load(std::memory_order_acquire) == 0) {
          cancelled = true;
          break;
        }
        std::size_t off = 0;
        while (off < span.read_len) {
          if (readahead_active_slots_.load(std::memory_order_acquire) == 0) {
            cancelled = true;
            break;
          }
          const std::size_t chunk = std::min(k_ra_chunk_bytes, span.read_len - off);
          std::byte* dst = slot_base + span.buf_off + off;
          if (span.kind == JobKind::read_direct) {
            run_readahead_job({JobKind::read_direct, dst, nullptr, span.file, span.aligned_off + off, chunk, span.align});
          } else if (span.kind == JobKind::read_cached) {
            run_readahead_job({JobKind::read_cached, dst, nullptr, span.file, span.aligned_off + off, chunk, 64});
          } else {
            run_readahead_job({JobKind::copy_warm, dst, span.file->data() + span.aligned_off + off, nullptr, 0, chunk, 64});
          }
          off += chunk;
        }
        if (cancelled) break;
      }
    } catch (...) {
      failed = true;
    }

    {
      std::lock_guard<std::mutex> lock(ra_mu_);
      if (!cancelled && slot_idx >= 0 && static_cast<std::size_t>(slot_idx) < ra_slots_.size()) {
        ReadaheadSlot& s = ra_slots_[static_cast<std::size_t>(slot_idx)];
        if (s.piece_idx == piece_idx) {
          if (piece_idx < ra_head_) {
            s.piece_idx = -1;
            s.ready = false;
            s.failed = false;
          } else {
            s.ready = !failed;
            s.failed = failed;
          }
        }
      }
      ra_in_flight_ = false;
    }
    ra_cv_cons_.notify_all();
    ra_cv_stop_.notify_all();
  }
}

bool PinnedUploader::readahead_piece_covers(const ReadaheadPiece& piece, std::span<const DevCopy> copies,
                                            const std::vector<std::size_t>& order) const noexcept {
  bool has_file = false;
  for (std::size_t idx : order) {
    const ByteSource& src = copies[idx].src;
    if (!src.file) continue;
    has_file = true;
    const std::size_t end = src.offset_bytes + src.bytes;
    bool covered = false;
    for (const ReadaheadSpan& span : piece.spans) {
      if (span.file == src.file && src.offset_bytes >= span.span_start && end <= span.span_end) {
        covered = true;
        break;
      }
    }
    if (!covered) return false;
  }
  return has_file;
}

const std::byte* PinnedUploader::find_readahead_ptr(const ReadaheadPin& pin, const os::MappedFile* file,
                                                    std::size_t file_off, std::size_t bytes) const noexcept {
  const std::size_t end = file_off + bytes;
  for (const ReadaheadSpan& span : pin.piece->spans) {
    if (span.file == file && file_off >= span.span_start && end <= span.span_end) {
      return pin.base + span.buf_off + (file_off - span.aligned_off);
    }
  }
  return nullptr;
}

PinnedUploader::ReadaheadPin PinnedUploader::try_acquire_readahead(std::span<const DevCopy> copies,
                                                                   const std::vector<std::size_t>& order) {
  std::unique_lock<std::mutex> lock(ra_mu_);
  if (!ra_active_ || ra_stop_req_ || ra_num_slots_ < 2) return {};

  const int plan_size = static_cast<int>(ra_plan_.size());
  const int search_end = std::min(plan_size, ra_head_ + ra_num_slots_ + 2);
  int matched = -1;
  for (int k = ra_head_; k < search_end; ++k) {
    if (readahead_piece_covers(ra_plan_[static_cast<std::size_t>(k)], copies, order)) {
      matched = k;
      break;
    }
  }
  if (matched < 0) return {};

  if (matched > ra_head_) {
    for (int skip = ra_head_; skip < matched; ++skip) {
      ReadaheadSlot& s = ra_slots_[static_cast<std::size_t>(skip % ra_num_slots_)];
      if (s.piece_idx == skip && (s.ready || s.failed)) {
        s.piece_idx = -1;
        s.ready = false;
        s.failed = false;
      }
    }
    ra_head_ = matched;
    if (ra_tail_ < matched) ra_tail_ = matched;
    ra_cv_prod_.notify_one();
  }

  const int slot_idx = matched % ra_num_slots_;
  ra_cv_cons_.wait(lock, [&] {
    if (!ra_active_ || ra_stop_req_) return true;
    const ReadaheadSlot& s = ra_slots_[static_cast<std::size_t>(slot_idx)];
    return s.piece_idx == matched && (s.ready || s.failed);
  });
  if (!ra_active_ || ra_stop_req_) return {};
  const ReadaheadSlot& s = ra_slots_[static_cast<std::size_t>(slot_idx)];
  if (s.piece_idx != matched || !s.ready || s.failed) {
    if (s.piece_idx == matched) {
      ra_slots_[static_cast<std::size_t>(slot_idx)].piece_idx = -1;
      ra_slots_[static_cast<std::size_t>(slot_idx)].ready = false;
      ra_slots_[static_cast<std::size_t>(slot_idx)].failed = false;
      if (ra_head_ == matched) ++ra_head_;
      ra_cv_prod_.notify_one();
    }
    return {};
  }

  ++ra_readers_;
  readahead_hits_.fetch_add(1u, std::memory_order_relaxed);
  return ReadaheadPin{s.buf->data(), &ra_plan_[static_cast<std::size_t>(matched)], slot_idx, matched};
}

void PinnedUploader::release_readahead(ReadaheadPin& pin) noexcept {
  if (pin.slot_index < 0) return;
  {
    std::lock_guard<std::mutex> lock(ra_mu_);
    if (static_cast<std::size_t>(pin.slot_index) < ra_slots_.size()) {
      ReadaheadSlot& s = ra_slots_[static_cast<std::size_t>(pin.slot_index)];
      if (s.piece_idx == pin.piece_idx) {
        s.piece_idx = -1;
        s.ready = false;
        s.failed = false;
      }
    }
    if (ra_head_ == pin.piece_idx) ++ra_head_;
    --ra_readers_;
  }
  pin = {};
  ra_cv_prod_.notify_one();
  ra_cv_stop_.notify_all();
}

void PinnedUploader::stop_readahead_threads() noexcept {
  stop_readahead();
  if (ra_thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lock(ra_mu_);
      ra_shutdown_ = true;
    }
    ra_cv_prod_.notify_all();
    ra_thread_.join();
  }
  {
    std::lock_guard<std::mutex> lock(ra_job_mu_);
    ra_job_stop_ = true;
  }
  ra_job_cv_.notify_all();
  for (auto& w : ra_workers_) {
    if (w.joinable()) w.join();
  }
  ra_workers_.clear();
}

void PinnedUploader::clear_gpu_buffers() noexcept {
  drain_locked();
  for (std::size_t i = 0; i < buf_.size(); ++i) {
    done_[i].reset();
    buf_[i].reset();
  }
  slot_ = 0;
  active_slots_.store(0, std::memory_order_release);
  active_slot_bytes_.store(0, std::memory_order_release);
  pinned_bytes_.store(0, std::memory_order_release);
  ready_.store(false, std::memory_order_release);
}

void PinnedUploader::release_gpu_locked() noexcept {
  clear_gpu_buffers();
  init_failed_ = false;
  unpinned_noted_ = false;
  last_fail_ = {};
}

void PinnedUploader::release_gpu() noexcept {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  release_gpu_locked();
}

void PinnedUploader::stop_workers() noexcept {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  for (auto& w : workers_)
    if (w.joinable()) w.join();
  workers_.clear();
}

void PinnedUploader::release_staging_locked() noexcept {
  stop_readahead();
  ra_slots_.clear();
  ra_slot_cap_bytes_ = 0;
  release_gpu_locked();
  host_bounce_.reset();
  host_bounce_payload_bytes_ = 0;
}

void PinnedUploader::release_staging() noexcept {
  std::lock_guard<std::mutex> op_lock(op_mu_);
  release_staging_locked();
}

void PinnedUploader::release() noexcept {
  stop_readahead_threads();
  std::lock_guard<std::mutex> op_lock(op_mu_);
  stop_workers();
  release_staging_locked();
}

}
