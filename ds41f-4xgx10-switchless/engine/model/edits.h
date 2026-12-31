// Run-time refusal edits (docs/refusal-edits.md): the variants a request can choose, their edit files (DSEDIT v1,
// tools/edits/dsedit.py) and what the model's kernels need of them on this rank. One set of stock weights serves
// every variant; a row's variant decides which corrections its projections get (kernels/edit.h).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "model/config.h"

namespace model {

// Variant ids, as the front-end's SUBMIT carries them (fe::kFlagVariantShift) and StepIn::edit_var holds them.
enum : int32_t { kVarStock = 0, kVarAblit = 1, kVarDerisked = 2, kVars = 3 };
const char* variant_name(int v);  // "stock", "ablit", "derisked"; "?" otherwise
int variant_by_name(const std::string& s);  // -1: none

// One variant's file, parsed and checked against the model's shapes. kind 1: y -= s Q (Q^T y) on layers.L.attn.wo_b
// (scale[L][0]) and layers.L.ffn.shared_experts.w2 (scale[L][1]); kind 2: y += sigma[L] u_L (v_L^T x) on
// layers.L.attn.wo_b, x its input.
struct EditFile {
  enum : uint32_t { kProj = 1, kRank1 = 2 };
  std::string path, meta;
  uint32_t kind = 0, dim = 0, in_dim = 0, layers = 0, k = 0;
  uint64_t digest = 0;            // FNV-1a 64 of the whole file
  std::vector<float> Q, scale;    // kProj: [dim][k], [layers][2]
  std::vector<float> sigma, U, V;  // kRank1: [layers], [layers][dim], [layers][in_dim]
  // the sites it edits: projections that get a correction, by layer (0: attention's wo_b, 1: the shared expert's w2)
  bool edits(int L, int site) const;
  int sites() const;  // the edited (layer, site) pairs: the per-row count the debug check expects of a full pass
};
// Reads and checks path; dies naming the file and what is wrong.
EditFile read_edit_file(const std::string& path);
// From bytes (tests): false with the reason in *why.
bool parse_edit_file(const std::vector<uint8_t>& b, EditFile* f, std::string* why);
uint64_t edit_fnv(const void* p, size_t n, uint64_t h = 0xcbf29ce484222325ull);  // FNV-1a 64 (the standard basis)

// P = W2^T Q for this rank's shared-expert w2 (the decode MoE's correction from the w2 input, kernels/edit.h):
// w2 in the L1 tiled layout [kDim][kInterTile] e4m3, its scales natural [kDim / 32][kInterTile / 32] ue8m0, Q
// [kDim][k]; P [kInterTile][k], rows from kInterPart on zero (the padding the kernels' h holds as zeros).
void shared_w2_proj(const uint8_t* w2_tiled, const uint8_t* s2, const float* Q, int k, float* P);

}  // namespace model
