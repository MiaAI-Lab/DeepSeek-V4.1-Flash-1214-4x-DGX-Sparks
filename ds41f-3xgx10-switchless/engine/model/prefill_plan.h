// K3 prefill choices are fixed before graph capture. The policy is independent
// of CUDA so tests can cover tail chunks, disabled paths and resource limits.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdlib>

#include "model/config.h"

namespace model {
// All offsets are bytes. Preserve q while scoring index keys. Once top-k is
// selected, the attention output and projection partials replace those scores.
// Engram pack/combine and the FFN each run outside that interval on st. The
// asynchronous Engram all-gather and the persistent top-k live outside scratch.
// A wave probe overlaps phases, so its regions must be disjoint instead.
struct PrefillScratch {
  size_t q, o, part, keys, bkeys, engram_kv, engram_part, bytes;
  static constexpr size_t aligned(size_t n) { return (n + 255) & ~size_t(255); }

  static PrefillScratch layout(size_t m, size_t per_rank, size_t scan_words,
                               size_t moe_bytes, bool overlap) {
    const size_t padded = kRanks * per_rank;
    const size_t q_bytes = aligned(m * kQ * 2);
    const size_t part_bytes = aligned(std::max(kRanks, 4) * per_rank * kDim * 2);
    const size_t score_bytes = aligned(std::max(scan_words, per_rank * kPoolBlocks * 8) * 2);
    PrefillScratch a{};
    a.q = overlap ? aligned(moe_bytes) : 0;
    a.o = a.q + q_bytes;
    a.part = a.o + q_bytes;
    const size_t end_attn = a.part + part_bytes;
    a.keys = overlap ? end_attn : a.o;
    a.bkeys = a.keys + score_bytes;
    const size_t end_index = a.bkeys + aligned(scan_words / 8 * 2);
    a.engram_kv = overlap ? end_index : 0;
    a.engram_part = a.engram_kv + aligned(padded * kEngramN * 2);
    const size_t end_engram = a.engram_part + aligned(padded * kEngramPartBytes);
    a.bytes = std::max({end_attn, end_index, end_engram, moe_bytes});
    return a;
  }
};

// Keep the original small-read, exact and replay cuts. A large CED chunk
// amortizes MoE reads but must still let decode run between short slices.
// The budget approximates the original 512 rows x 8 layers. Engram on
// layers 1 and 14 consumes a gather issued by the preceding FFN. Never
// yield in the middle of that pair, even when only one layer fits.
constexpr int next_slice_end(bool ced, bool replay, int begin, int rows) {
  if (replay) return begin < 30 ? 30 : kLayers;
  if (!ced) return std::min(kLayers, (begin / 10 + 1) * 10);
  if (rows <= 512) return begin < 7 ? 7 : (begin < 15 ? 15 : 20);
  const int end = std::min(20, begin + std::max(1, 4096 / rows));
  return end + int(engram_layer(end));
}

struct PrefillPlan {
  enum class Projection { immediate, defer_last, defer_all };
  bool split_ffn;
  Projection projection;
};

enum class TerminalFfn { full, compact_last, skip };

struct PrefillMode {
  int toa = -1;
  bool split = true, dmr = true, up96 = true, attn64 = true;
  bool ab_wo = false, ab_wob3 = true, sum4 = true, ab_ragged = true;
  bool strided = true, local_pair = false, pack_qkv = true, wpf_fuse = true;
  bool wqb_overlap = true, idx_overlap = false, woa_fp8 = true, woa_pq = true;
  bool ldsm = true, sh_overlap = false, engram_dedup = true;
  bool local_wob = true, last39 = true, skip39 = true, small_opt = true;

  static constexpr bool has_wave_probe(int mask, int layer) {
    return layer >= 0 && layer < 32 && ((static_cast<uint32_t>(mask) >> layer) & 1u) != 0;
  }

  bool pairs(int pos, int rows) const {
    return local_pair && (pos & 7) == 0 && rows >= 64 && (rows & 1) == 0;
  }

  // Incomplete rank groups are allowed when only the last rank's second half
  // carries padding (kRanks * q - rows < q / 2). A delayed projection belongs
  // to exactly one producer (attention) or consumer (split FFN).
  PrefillPlan plan(int rows, int q, bool dmr_ready, bool token_owner, int layer, bool probe) const {
    using Projection = PrefillPlan::Projection;
    const bool shape_ok = ab_ragged ? (rows <= kRanks * q && (kRanks * q - rows) < (q / 2)) : (rows == kRanks * q);
    const bool ab = split && dmr && up96 && dmr_ready && shape_ok && q >= 1360 && q % 2 == 0;
    if (!ab || !token_owner || !attn64 || probe || layer >= 20)
      return {ab, Projection::immediate};
    if (ab_wo) return {true, Projection::defer_all};
    return {true, ab_wob3 && sum4 ? Projection::defer_last : Projection::immediate};
  }
};

inline const PrefillMode& prefill_mode() {
  static const PrefillMode mode = [] {
    PrefillMode m;
    auto flag = [](const char* key, bool& value) {
      if (const char* v = std::getenv(key)) value = std::atoi(v) != 0;
    };
    if (const char* v = std::getenv("DSGB10_PF_TOA")) m.toa = std::atoi(v);
    flag("DSGB10_PF_AB_FFN", m.split);
    flag("DSGB10_PF_W2_DMR", m.dmr);
    flag("DSGB10_PF_UP96", m.up96);
    flag("DSGB10_PF_ATTN64", m.attn64);
    flag("DSGB10_PF_AB_WO", m.ab_wo);
    flag("DSGB10_PF_AB_WOB3", m.ab_wob3);
    flag("DSGB10_PF_AB_RAGGED", m.ab_ragged);
    flag("DSGB10_PF_SUM4_FUSE", m.sum4);
    flag("DSGB10_PF_IDX_STRIDE", m.strided);
    flag("DSGB10_PF_LOCAL_PAIR", m.local_pair);
    flag("DSGB10_PF_PACK_QKV", m.pack_qkv);
    flag("DSGB10_PF_WPF_FUSE", m.wpf_fuse);
    flag("DSGB10_PF_WQB_OV", m.wqb_overlap);
    flag("DSGB10_PF_IDX_OVERLAP", m.idx_overlap);
    flag("DSGB10_PF_WOA_FP8", m.woa_fp8);
    flag("DSGB10_PF_WOA_PQ", m.woa_pq);
    flag("DSGB10_PF_LDSM_A", m.ldsm);
    flag("DSGB10_PF_SH_OVERLAP", m.sh_overlap);
    flag("DSGB10_PF_ENGRAM_DEDUP", m.engram_dedup);
    flag("DSGB10_PF_LOCAL_WOB", m.local_wob);
    flag("DSGB10_PF_LAST39", m.last39);
    flag("DSGB10_PF_SKIP39", m.skip39);
    flag("DSGB10_PF_SMALL_OPT", m.small_opt);
    return m;
  }();
  return mode;
}
}  // namespace model
