// Single-GPU memcheck of real Model allocations without a checkpoint or ring.
// The full, draft-enabled hardware test is bench/k3-dynamic/probe.py.
#include "model/model.h"

#include <array>
#include <cstdio>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); return 1; } } while (0)
int main() {
  using namespace model;
  Options options{};
  options.max_ctx = 32768;
  options.slots = 4;
  options.kv_blocks = 16;
  Model m(0, options);
  m.state_reserve(64u << 20);
  std::array<int32_t, kMaxSlots> live{};
  BlockMap layout{};
  std::array<std::vector<int32_t>, 4> expected;
  for (int s = 0; s < 4; ++s) {
    layout[s] = {uint8_t(3*s), 3};
    m.bind_blocks(layout, live.data(), s);
    expected[s].assign(8192, 100 + s);
    m.set_tokens(0, 8192, expected[s].data());
    live[s] = s + 1;
  }
  for (int delta : {1, 4, 2, 0}) {
    for (int s = 0; s < 4; ++s) layout[s].first = 3*s + delta;
    m.bind_blocks(layout, live.data(), delta % 4);
    for (int s = 0; s < 4; ++s) {
      CHECK(m.history(s) == expected[s]);
      CHECK(m.block_run(s) == layout[s] && m.slot_ctx(s) == 12288);
    }
  }
  m.use_slot(2);
  m.state_save(3, 0, 8192);
  m.state_snap_end(3, 8192);
  for (int pos : {256, 768, 1024, 2048}) m.state_snap(3, pos);
  m.drain();
  CHECK(m.state_info(3).saved == 8192 && m.state_info(3).end_pos == 8192);
  m.state_trim_live(3, 1024, 128);
  const auto info = m.state_info(3);
  CHECK(info.saved == 0 && info.end_pos == -1);
  CHECK(info.snaps == std::vector<int>({768, 1024, 2048}));
  m.state_save(3, 0, 8192);
  m.state_load(3, 8192);
  m.drain();
  CHECK(m.state_info(3).saved == 8192);
  m.state_free(3);
  CHECK(m.state_bytes() == 0);
  live[1] = 0;
  layout[1] = {};
  layout[0] = {0, 8};
  layout[2] = {8, 3};
  layout[3] = {11, 3};
  m.bind_blocks(layout, live.data(), 0);
  CHECK(m.slot_ctx(0) == 32768);
  for (int s : {0, 2, 3}) CHECK(m.history(s) == expected[s]);
  layout[1] = {14, 2};
  m.bind_blocks(layout, live.data(), 1);
  CHECK(m.history(1).empty());
  std::puts("KV relocation and snapshot retention passed");
}
