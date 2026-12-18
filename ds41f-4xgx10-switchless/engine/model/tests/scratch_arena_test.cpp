#include "model/scratch_arena.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

using model::detail::ScratchArena;

#define CHECK(x)                                                                         \
  do {                                                                                   \
    if (!(x)) {                                                                          \
      std::fprintf(stderr, "scratch_arena_test failed at line %d: %s\n", __LINE__, #x); \
      return 1;                                                                          \
    }                                                                                    \
  } while (0)

int main() {
  ScratchArena a;
  float *p0 = nullptr, *p1 = nullptr;
  uint16_t* p2 = nullptr;
  uint8_t *p3 = nullptr, *p4 = nullptr;
  auto layout = [&](auto& ar, auto&& alloc_f, auto&& alloc_u16, auto&& alloc_u8) {
    ar.bind(p0, 100, alloc_f);  // 400 -> 512
    const size_t m = ar.mark();
    ar.bind(p1, 500, alloc_f);  // 2000 -> 2048 (end 2560)
    ar.reset(m);
    ar.bind(p2, 200, alloc_u16);  // 400 -> 512 (end 1024)
    ar.reset(0);
    ar.bind(p3, 1024, alloc_u8);  // 1024 (end 1024)
    ar.reset(0);
    ar.bind(p4, 3000, alloc_u8);  // 3000 -> 3072 (dominates peak)
  };
  auto die_f = [](size_t) -> float* { std::abort(); };
  auto die_u16 = [](size_t) -> uint16_t* { std::abort(); };
  auto die_u8 = [](size_t) -> uint8_t* { std::abort(); };
  layout(a, die_f, die_u16, die_u8);
  CHECK(a.peak == 3072);
  CHECK(a.separate == 512 + 2048 + 512 + 1024 + 3072);

  alignas(ScratchArena::kAlign) uint8_t buf[3072] = {};
  a.begin_bind(buf);
  layout(a, die_f, die_u16, die_u8);
  CHECK(reinterpret_cast<uintptr_t>(p0) % ScratchArena::kAlign == 0);
  CHECK(reinterpret_cast<uintptr_t>(p1) % ScratchArena::kAlign == 0);
  CHECK(reinterpret_cast<uintptr_t>(p2) % ScratchArena::kAlign == 0);
  CHECK(reinterpret_cast<uintptr_t>(p3) % ScratchArena::kAlign == 0);
  CHECK(reinterpret_cast<uintptr_t>(p4) % ScratchArena::kAlign == 0);
  CHECK(reinterpret_cast<uint8_t*>(p0) == buf);
  CHECK(reinterpret_cast<uint8_t*>(p1) == buf + 512);
  CHECK(reinterpret_cast<uint8_t*>(p2) == buf + 512);
  CHECK(p3 == buf && p4 == buf);

  // Disabled mode: invokes per-type fallback allocators directly with exact counts.
  ScratchArena b;
  size_t f_cnt = 0, u16_cnt = 0, u8_cnt = 0;
  float f_dummy = 0;
  uint16_t u16_dummy = 0;
  uint8_t u8_dummy = 0;
  b.begin_bind(nullptr);
  layout(b,
         [&](size_t n) { f_cnt += n; return &f_dummy; },
         [&](size_t n) { u16_cnt += n; return &u16_dummy; },
         [&](size_t n) { u8_cnt += n; return &u8_dummy; });
  CHECK(f_cnt == 600 && u16_cnt == 200 && u8_cnt == 4024);
  std::puts("scratch_arena_test passed");
}
