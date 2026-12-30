#include "model/prefill_plan.h"
#include "server/execution_contract.h"
#include <cstring>
#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed: %s\n", #expr); return 1; } } while (0)
int main() {
  using P = model::PrefillPlan::Projection;
  model::PrefillMode m;
  CHECK(!m.plan(3072, 1024, true, true, 0, false).split_ffn);
  CHECK(m.plan(7680, 2560, true, true, 19, false).projection == P::defer_last);
  CHECK(m.plan(7680, 2560, true, true, 20, false).projection == P::immediate);
  CHECK(m.plan(7680, 2560, true, true, 19, true).projection == P::immediate);
  CHECK(m.plan(7679, 2560, true, true, 0, false).split_ffn);
  CHECK(!m.plan(6400, 2560, true, true, 0, false).split_ffn);
  CHECK(!m.plan(7680, 2560, false, true, 0, false).split_ffn);
  m.ab_wo = true;
  CHECK(m.plan(6144, 2048, true, true, 10, false).projection == P::defer_all);
  m.up96 = false;
  CHECK(!m.plan(7680, 2560, true, true, 0, false).split_ffn);
  CHECK(!m.pairs(0, 64));
  m.local_pair = true;
  CHECK(m.pairs(8, 64) && !m.pairs(8, 65) && !m.pairs(2, 64) && !m.pairs(0, 62));
  for (size_t rows : {1, 7, 16, 127, 128, 129, 145, 512, 6144, 7680, 9216, 12672}) {
    const size_t q = ((rows + 2) / 3 + 7) & ~size_t(7);
    for (size_t ctx : {16384, 131072, 1048576}) {
      const size_t scans = 128 * ctx, moe = rows * 80000;
      for (bool probe : {false, true}) {
        const auto a = model::PrefillScratch::layout(rows, q, scans, moe, probe);
        CHECK(a.q + rows * model::kQ * 2 <= a.o && a.o + rows * model::kQ * 2 <= a.part);
        CHECK(a.q + rows * model::kQ * 2 <= a.keys);
        CHECK(a.keys + std::max(scans, q * model::kPoolBlocks * 8) * 2 <= a.bkeys);
        CHECK(a.engram_kv + 3 * q * model::kEngramN * 2 <= a.engram_part);
        CHECK(a.engram_part + 3 * q * model::kEngramPartBytes <= a.bytes);
        CHECK(a.bkeys + scans / 4 <= a.bytes && a.part + 8 * q * model::kDim <= a.bytes);
        CHECK(a.bytes >= moe && (!probe || (a.q >= moe && a.part + 8 * q * model::kDim <= a.keys &&
                                          a.bkeys + scans / 4 <= a.engram_kv)));
      }
    }
  }
  for (int rows = 1; rows <= 16384; ++rows) {
    for (int mode = 0; mode < 3; ++mode) {
      const bool ced = mode != 0, replay = mode == 2;
      int limit = mode == 1 ? 20 : model::kLayers;
      for (int layer = replay ? 20 : 0; layer < limit;) {
        int end = model::next_slice_end(ced, replay, layer, rows);
        CHECK(end > layer && end <= limit && !model::engram_layer(end));
        if (mode == 1 && rows >= 4096) CHECK(end - layer <= 2);
        layer = end;
      }
    }
  }
  CHECK(model::next_slice_end(true, false, 0, 512) == 7);
  CHECK(model::next_slice_end(true, false, 7, 512) == 15);
  char a[] = "DSGB10_AR_BULK=1", b[] = "DSGB10_DSPARK_SKIP_ZERO=0";
  char head[] = "DSGB10_KEY_FILE=ignored", other[] = "HOME=/some/path";
  char* first[] = {a, b, head, nullptr};
  char* second[] = {other, b, a, nullptr};
  const auto base = srv::execution_contract(1, 42, first);
  CHECK(!base.difference(srv::execution_contract(1, 42, second)));
  CHECK(base.difference(srv::execution_contract(2, 42, second)));
  CHECK(base.difference(srv::execution_contract(1, 43, second)));
  second[2] = nullptr;
  CHECK(base.difference(srv::execution_contract(1, 42, second)));
  second[2] = a;
  b[sizeof b - 2] = '1';
  CHECK(base.difference(srv::execution_contract(1, 42, second)));

  // Issue #74 item 4: DSGB10_REUSE_EXACT>=2 defaults woa_fp8 off unless DSGB10_PF_WOA_FP8 overrides it.
  CHECK(model::PrefillMode::from_env([](const char*) -> const char* { return nullptr; }).woa_fp8);
  CHECK(model::PrefillMode::from_env([](const char* k) -> const char* {
          return std::strcmp(k, "DSGB10_REUSE_EXACT") == 0 ? "1" : nullptr;
        }).woa_fp8);
  CHECK(!model::PrefillMode::from_env([](const char* k) -> const char* {
           return std::strcmp(k, "DSGB10_REUSE_EXACT") == 0 ? "2" : nullptr;
         }).woa_fp8);
  CHECK(model::PrefillMode::from_env([](const char* k) -> const char* {
          if (std::strcmp(k, "DSGB10_REUSE_EXACT") == 0) return "2";
          if (std::strcmp(k, "DSGB10_PF_WOA_FP8") == 0) return "1";
          return nullptr;
        }).woa_fp8);
}
