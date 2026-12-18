// Test fixture for the rank-local mHC row shards in K3 v3 checkpoints.
#pragma once
#include <cstdlib>
#include <filesystem>
#include <string>

#include "common/check.h"
#include "dspark/dspark.h"
#include "weights/loader.h"

namespace dspark_test {
inline std::string peer_path(const std::string& dir, int rank) {
  const auto prefix = (std::filesystem::path(dir) / ("rank" + std::to_string(rank))).string();
  if (std::filesystem::exists(prefix + ".dsw")) return prefix + ".dsw";
  return prefix + ".mtp.dsw";
}

// The three ranks in the emulator share one read-only projection allocation. Rank-0 benchmarks
// also need the two peer shards, even though their runtime collectives use stand-ins.
class WholeProjections {
  static constexpr size_t elements = (size_t)model::kMix * model::kHcDim;
  static constexpr size_t bytes = 2 * dspark::kBlocks * elements * sizeof(float);
  static_assert(bytes % dsw::kAlign == 0 && dspark::kHcRowsRank * model::kHcDim * sizeof(float) % dsw::kAlign == 0);
  float* all_ = nullptr;

 public:
  WholeProjections(const dsw::WeightFile& first, const std::string& dir) {
    auto* host = static_cast<float*>(std::aligned_alloc(dsw::kAlign, bytes));
    if (!host) die("mHC fixture: host allocation failed");
    auto load = [&](const dsw::WeightFile& file, int rank) {
      if (file.header().version != 3 || file.header().world != dspark::kRanks || file.header().rank != rank)
        die("mHC fixture: expected K3 v3 rank %d", rank);
      const int start = model::hcfn_lo(rank), rows = model::hcfn_n(rank);
      for (int b = 0; b < dspark::kBlocks; ++b)
        for (int h = 0; h < 2; ++h) {
          const auto name = "mtp." + std::to_string(b) + (h ? ".hc_ffn_fn" : ".hc_attn_fn");
          const auto* t = file.find(name);
          const size_t n = (size_t)rows * model::kHcDim * sizeof(float);
          if (!t || t->dtype != dsw::DType::F32 || t->layout != dsw::Layout::Natural || t->ndim != 2 ||
              t->shape[0] != rows || t->shape[1] != model::kHcDim || t->slice_start != start ||
              t->slice_len != rows || t->bytes != n)
            die("mHC fixture: unexpected %s rank %d shard", name.c_str(), rank);
          file.read_checked(name, host + (2 * b + h) * elements + (size_t)start * model::kHcDim, n);
        }
    };
    load(first, 0);
    for (int rank = 1; rank < dspark::kRanks; ++rank)
      load(dsw::WeightFile(peer_path(dir, rank), rank, dspark::kRanks), rank);
    CUDA_CHECK(cudaMalloc(&all_, bytes));
    CUDA_CHECK(cudaMemcpy(all_, host, bytes, cudaMemcpyHostToDevice));
    std::free(host);
  }
  WholeProjections(const WholeProjections&) = delete;
  WholeProjections& operator=(const WholeProjections&) = delete;
  ~WholeProjections() { cudaFree(all_); }
  void bind(dspark::Weights& w) const {
    for (int b = 0; b < dspark::kBlocks; ++b) {
      w.b[b].attn_fn_all = all_ + 2 * b * elements;
      w.b[b].ffn_fn_all = all_ + (2 * b + 1) * elements;
    }
  }
};
}  // namespace dspark_test
