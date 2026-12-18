// DeepSeek-V4.1-Flash at TP=comm::kRanks (3 on K3) on GB10: the shapes and the per-layer roles the runner needs.
// Everything here is fixed by the checkpoint (config.json) and DESIGN.md decision 1.
#pragma once
#include <cstdint>

#include "comm/ring_config.h"
#include "common/shard.h"

namespace model {

constexpr int kRanks = comm::kRanks;
constexpr int kLayers = 40;
constexpr int kDim = 5120;
constexpr int kHc = 4;                      // residual copies (mHC)
constexpr int kHcDim = kHc * kDim;          // 20480
constexpr int kMix = 24;                    // (2 + hc) * hc mixes per sublayer
constexpr int kVocab = 129280;
// Uneven uniform-prefix ceiling cuts (common/shard.h): ranks 0..kRanks-2 hold k*Part, last rank holds remainder.
constexpr int kVocabPart = shard::part_max(kVocab, 64, kRanks);  // 43136 (43136 / 43136 / 43008 at TP=3)
constexpr int vocab_lo(int r) { return shard::begin(kVocab, 64, r, kRanks); }
constexpr int vocab_n(int r) { return shard::count(kVocab, 64, r, kRanks); }
static_assert(kRanks != 3 || (kVocabPart == 43136 && vocab_n(0) == 43136 && vocab_n(1) == 43136 && vocab_n(2) == 43008),
              "TP=3 vocab cut");
// Rows per step, at most (docs/batching.md, B4): one session's decode (1), verify (<= 6) or prefill-by-steps
// rows (<= kMaxSessRows), or several sessions' runs of consecutive rows (Model::launch_batch) up to 16. The
// step buffers, the StepIn / SampleOut rings, the sampler's grid and the graphs are sized by it; a graph is
// captured on first use, so unused row counts cost nothing.
constexpr int kMaxRows = 64;
// wide64 (docs/wide64.md): steps of 1..kDecodeRows rows run the decode kernels as before (bit for bit); steps of
// kDecodeRows + 1 .. kMaxRows rows (several sessions' rows, launch_batch) run the wide body: the dense projections as
// prefill GEMMs, the MoE as moe_prefill, the attention side in groups of kDecodeRows rows.
constexpr int kDecodeRows = 16;
constexpr int kMaxSlots = 16;               // session slots (Options::slots): live sessions' states, at most
// Rows of one session in a step, at most, whatever kMaxRows is: the attention kernels' contract for a
// step's slot table. attn::decode_prep's fused compressor emit and carry race across CTAs at 16 rows of
// one session (the step runs kv_write and compressor_emit, safe at 16, but the contract holds for any
// caller), and attn can check only steps without a table: the model checks every step it builds
// (next_in, launch_batch). The one-session spec graph's switch has this many bodies.
constexpr int kMaxSessRows = 8;
// Entries a drafted batch step (B3) takes at most, whatever the slots: its graph's if nodes and memory grow
// with them, and past 8 sessions a step of kMaxRows rows leaves no room for a draft each.
constexpr int kMaxSpecEnts = 8;
// Physical session units (Options::big_slots): a slot of the full context is kUnitMul units of the small
// slots' size laid end to end, so every kernel's slot * stride addressing stays uniform (a slot table holds
// units, the server's slots stay logical: cancel bits, Cmd::live).
constexpr int kMaxUnits = 64;
constexpr int kUnitMul = 8;

// attention, per rank (max_part for transport/scratch sizing; *_lo / *_n for exact rank slice)
constexpr int kQLora = 1280;
constexpr int kQaPart = shard::part_max(kQLora, 64, kRanks);  // 448 (448 / 448 / 384 at TP=3)
constexpr int qa_lo(int r) { return shard::begin(kQLora, 64, r, kRanks); }
constexpr int qa_n(int r) { return shard::count(kQLora, 64, r, kRanks); }
static_assert(kRanks != 3 || (kQaPart == 448 && qa_n(0) == 448 && qa_n(1) == 448 && qa_n(2) == 384), "TP=3 qa cut");

constexpr int kHead = 512;
constexpr int kKvPart = shard::part_max(kHead, 64, kRanks);    // 192 (192 / 192 / 128 at TP=3)
constexpr int kv_lo(int r) { return shard::begin(kHead, 64, r, kRanks); }
constexpr int kv_n(int r) { return shard::count(kHead, 64, r, kRanks); }
static_assert(kRanks != 3 || (kKvPart == 192 && kv_n(0) == 192 && kv_n(1) == 192 && kv_n(2) == 128), "TP=3 kv cut");

constexpr int kCompPart = shard::part_max(kHead, 64, kRanks);  // 192 (192 / 192 / 128 at TP=3)
constexpr int comp_lo(int r) { return shard::begin(kHead, 64, r, kRanks); }
constexpr int comp_n(int r) { return shard::count(kHead, 64, r, kRanks); }

constexpr int kTotalHeads = 64;
constexpr int kHeads = shard::part_max(kTotalHeads, 8, kRanks);  // max query heads per rank: 24 (24 / 24 / 16)
constexpr int heads_lo(int r) { return shard::begin(kTotalHeads, 8, r, kRanks); }
constexpr int heads_n(int r) { return shard::count(kTotalHeads, 8, r, kRanks); }
static_assert(kRanks != 3 || (kHeads == 24 && heads_n(0) == 24 && heads_n(1) == 24 && heads_n(2) == 16), "TP=3 heads cut");
constexpr int kQ = kHeads * kHead;                                    // max wq_b rows per rank: 12288
constexpr int q_lo(int r) { return heads_lo(r) * kHead; }
constexpr int q_n(int r) { return heads_n(r) * kHead; }

constexpr int kOGroupRows = 1024;                                     // wo_a rows per 8-head group
constexpr int kOPart = (kHeads / 8) * kOGroupRows;                    // max wo_a rows = wo_b cols: 3072 (3072/3072/2048)
constexpr int opart_lo(int r) { return (heads_lo(r) / 8) * kOGroupRows; }
constexpr int opart_n(int r) { return (heads_n(r) / 8) * kOGroupRows; }
constexpr int kWoaK = 4096;                                           // wo_a input per group (8 heads x 512)
constexpr int kIdxHeads = 32, kIdxDim = 128;                          // indexer (replicated)
constexpr int kIdxQ = kIdxHeads * kIdxDim;                            // 4096
constexpr int kIdxTopk = 512;
constexpr int kPoolBlocks = 2048;                                     // layer 20's candidate pool (blocks of 8)

// MoE (2304 / 3 = 768 exact, 384 / 3 = 128 exact)
constexpr int kExperts = 384, kGatePart = kExperts / kRanks;  // gate: 128 rows per rank
static_assert(kExperts % kRanks == 0, "experts must divide by kRanks");
constexpr int kTopK = 6;
constexpr float kRouteScale = 1.5f;
constexpr int kInterTotal = 2304;
constexpr int kInterPart = kInterTotal / kRanks;              // 768 intermediate columns per rank
static_assert(kInterTotal % kRanks == 0, "intermediate must divide by kRanks");

constexpr float kNormEps = 1e-20f;

// Engram (layers 1 and 14): 24 rows of 256 e4m3 + 8 ue8m0 per position; wkv per rank is 5 segments
// of engram_n(rank) output rows (1728 / 1728 / 1664 at TP=3), transported padded to kEngramSeg = 1728.
constexpr int kEngramCols = 24, kEngramRow = 264, kEngramK = kEngramCols * 256;  // 6144
constexpr int kEngramSeg = shard::part_max(kDim, 64, kRanks);               // 1728 (1728 / 1728 / 1664)
constexpr int engram_lo(int r) { return shard::begin(kDim, 64, r, kRanks); }
constexpr int engram_n(int r) { return shard::count(kDim, 64, r, kRanks); }
static_assert(kRanks != 3 || (kEngramSeg == 1728 && engram_n(0) == 1728 && engram_n(1) == 1728 && engram_n(2) == 1664),
              "TP=3 engram cut");
constexpr int kEngramN = 5 * kEngramSeg;                                         // max wkv rows: 8640
constexpr int kEngramPartBytes = 8 * 4 + kEngramSeg * 2;  // per row: 4 dots, 4 key sums of squares, padded value slice

// mHC fn rows (24 rows cut into 8/8/8 in .dsw, gathered to full [24][20480] at bind)
constexpr int kHcFnRows = shard::part_max(kMix, 8, kRanks);
constexpr int hcfn_lo(int r) { return shard::begin(kMix, 8, r, kRanks); }
constexpr int hcfn_n(int r) { return shard::count(kMix, 8, r, kRanks); }
static_assert(kRanks != 3 || (kHcFnRows == 8 && hcfn_n(0) == 8 && hcfn_n(1) == 8 && hcfn_n(2) == 8), "TP=3 hc_fn cut");

// Layer roles (config.json: compress_ratios, kv_source_layers, index_source_layers).
constexpr int ratio_of(int L) { return L < 2 ? 0 : L < 20 ? 2 : 1; }
constexpr bool kv_src(int L) { return L == 2 || L == 8 || L == 14 || L == 20; }
constexpr int kv_source(int L) { return L < 2 ? -1 : L < 8 ? 2 : L < 14 ? 8 : L < 20 ? 14 : 20; }
constexpr bool idx_src(int L) { return kv_src(L) || (L >= 24 && L % 4 == 0); }
// The index layer whose top-k this layer attends with (itself when it is one).
constexpr int index_source(int L) { return L < 2 ? -1 : L < 20 ? kv_source(L) : 20 + (L - 20) / 4 * 4; }
constexpr bool reindex(int L) { return L > 20 && idx_src(L); }  // scores only layer 20's pool
constexpr bool engram_layer(int L) { return L == 1 || L == 14; }
constexpr int engram_index(int L) { return L == 1 ? 0 : 1; }
// Per-step index results: one slot per index source, in layer order; compressed caches: one per kv source.
constexpr int kIdxSlots = 8;
constexpr int idx_slot(int L) { return L == 2 ? 0 : L == 8 ? 1 : L == 14 ? 2 : L == 20 ? 3 : 4 + (L - 24) / 4; }
constexpr int kKvSlots = 4;
constexpr int kv_slot(int L) { return L == 2 ? 0 : L == 8 ? 1 : L == 14 ? 2 : 3; }

}  // namespace model
