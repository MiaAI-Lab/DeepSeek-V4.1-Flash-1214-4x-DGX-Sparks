// Typed two-pass scratch arena for prefill temporaries with disjoint lifetimes.
// Pass 0 (measuring) computes aligned high-water marks across resettable phases.
// Pass 1 (binding) assigns typed pointers from one backing buffer when enabled,
// or delegates directly to the per-buffer allocator when reuse is off.
#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>

namespace model::detail {

struct ScratchArena {
  static constexpr size_t kAlign = 256;
  static constexpr size_t align(size_t bytes) { return (bytes + kAlign - 1) & ~(kAlign - 1); }

  bool measuring = true;
  size_t cursor = 0;
  size_t peak = 0;
  size_t separate = 0;
  uint8_t* base = nullptr;

  size_t mark() const { return cursor; }
  void reset(size_t pos) {
    assert(pos <= peak);
    cursor = pos;
  }

  void begin_bind(uint8_t* backing) {
    assert(!backing || reinterpret_cast<uintptr_t>(backing) % kAlign == 0);
    measuring = false;
    cursor = 0;
    base = backing;
  }

  template <class T, class FallbackAlloc>
  void bind(T*& ptr, size_t count, FallbackAlloc&& fallback) {
    const size_t n = align(count * sizeof(T));
    if (measuring) {
      separate += n;
      cursor += n;
      peak = std::max(peak, cursor);
    } else if (base) {
      assert(cursor + n <= peak);
      ptr = reinterpret_cast<T*>(base + cursor);
      cursor += n;
    } else {
      ptr = fallback(count);
    }
  }
};

}  // namespace model::detail
