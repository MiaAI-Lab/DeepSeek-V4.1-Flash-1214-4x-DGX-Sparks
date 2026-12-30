// Batched device-to-device copies for independent buffers via cudaMemcpyBatchAsync (CUDA 13+).
// Falls back cleanly to per-copy cudaMemcpyAsync on older drivers or single-entry batches.
// Never use for ordered or overlapping copies (such as KV block relocation in bind_blocks()).
#pragma once
#include <cstddef>
#include <vector>
#include <cuda_runtime.h>
#include "common/check.h"

namespace model {

struct D2DBatch {
  std::vector<void*> dsts;
  std::vector<const void*> srcs;
  std::vector<size_t> sizes;

  void reserve(size_t n) {
    dsts.reserve(n);
    srcs.reserve(n);
    sizes.reserve(n);
  }
  void add(void* dst, const void* src, size_t n) {
    if (!n) return;
    dsts.push_back(dst);
    srcs.push_back(src);
    sizes.push_back(n);
  }
  void flush(cudaStream_t st) {
    const size_t n = dsts.size();
    if (!n) return;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    static const bool use_batch = []() {
      int drv = 0;
      return cudaDriverGetVersion(&drv) == cudaSuccess && drv >= 13000;
    }();
    if (use_batch && n > 1) {
      cudaMemcpyAttributes attr{};
      attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
      size_t attr_idx = 0;
      const cudaError_t e = cudaMemcpyBatchAsync(dsts.data(), srcs.data(), sizes.data(), n, &attr, &attr_idx, 1, st);
      if (e == cudaSuccess) return;
      cudaGetLastError();  // clear and fall back cleanly
    }
#endif
    for (size_t i = 0; i < n; ++i)
      CUDA_CHECK(cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], cudaMemcpyDeviceToDevice, st));
  }
};

}  // namespace model
