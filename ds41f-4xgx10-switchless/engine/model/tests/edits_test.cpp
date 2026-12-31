// Host-only checks of the run-time refusal edits' host side (docs/refusal-edits.md): the published edit files parse
// with the digests tools/edits/data/FNV1A64 gives and the site counts the debug check expects, damaged files are
// refused, the kernels' e4m3 / ue8m0 helpers decode exactly, and the shared expert's W2^T Q is the dequantised
// weights' from the tiled layout. No GPU.
//   edits_test [DATA_DIR]   (default: tools/edits/data of this source tree; tools/edits/fetch.sh puts the files there)
// Exits 77 (skipped) when the files are not there.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "kernels/edit.h"
#include "model/edits.h"
#include "weights/layout.h"

#ifndef DSGB10_EDIT_DATA
#define DSGB10_EDIT_DATA "tools/edits/data"
#endif

namespace {
int fails = 0;
void check(bool ok, const char* what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
  fails += !ok;
}
std::vector<uint8_t> slurp(const std::string& p) {
  std::vector<uint8_t> b;
  FILE* f = std::fopen(p.c_str(), "rb");
  if (!f) return b;
  uint8_t buf[1 << 16];
  for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) b.insert(b.end(), buf, buf + n);
  std::fclose(f);
  return b;
}
}  // namespace

int main(int argc, char** argv) {
  using namespace model;
  const std::string dir = argc > 1 ? argv[1] : DSGB10_EDIT_DATA;
  const std::string fa = dir + "/ablit-mrfakename-3c7192a4.dsedit", fd = dir + "/derisked-blackfrost-492de513.dsedit";
  if (!std::ifstream(fa).good() || !std::ifstream(fd).good()) {
    std::printf("SKIP: the edit files are not in %s (fetch them: tools/edits/fetch.sh)\n", dir.c_str());
    return 77;
  }

  // the published files
  {
    const std::vector<uint8_t> b = slurp(fa);
    EditFile f;
    std::string why;
    const bool ok = !b.empty() && parse_edit_file(b, &f, &why);
    if (!ok) std::printf("      %s: %s\n", fa.c_str(), b.empty() ? "missing" : why.c_str());
    check(ok, "ablit file parses");
    check(ok && f.kind == EditFile::kProj && f.k == 2 && f.layers == kLayers, "ablit: a rank-2 projection over 40 layers");
    check(ok && f.digest == 0x3d4c4800ee1b2a5cull, "ablit: digest 3d4c4800ee1b2a5c (tools/edits/data/FNV1A64)");
    check(ok && f.sites() == 80, "ablit: 80 edited sites (wo_b and shared w2 of every layer)");
    check(ok && std::fabs(f.scale[0] - 1.6f) < 1e-6f && std::fabs(f.scale[79] - 1.6f) < 1e-6f, "ablit: s = 1.6");
    if (ok) {  // damage: one payload byte, the size, the shape
      std::vector<uint8_t> c = b;
      c[c.size() - 9] ^= 1;
      EditFile g;
      check(!parse_edit_file(c, &g, &why) && why.find("checksum") != std::string::npos, "a flipped payload byte is refused");
      c = b;
      c.pop_back();
      check(!parse_edit_file(c, &g, &why), "a truncated file is refused");
      c = b;
      c[13] = 0;  // dim 5120 = 0x1400: its second byte
      check(!parse_edit_file(c, &g, &why) && why.find("dim") != std::string::npos, "another model's dim is refused");
      c = b;
      c[0] = 'X';
      check(!parse_edit_file(c, &g, &why), "a bad magic is refused");
    }
  }
  {
    const std::vector<uint8_t> b = slurp(fd);
    EditFile f;
    std::string why;
    const bool ok = !b.empty() && parse_edit_file(b, &f, &why);
    if (!ok) std::printf("      %s: %s\n", fd.c_str(), b.empty() ? "missing" : why.c_str());
    check(ok, "derisked file parses");
    check(ok && f.kind == EditFile::kRank1 && f.in_dim == (uint32_t)(kOPart * kRanks), "derisked: rank-1 on wo_b (8192 in)");
    check(ok && f.digest == 0x0acb747788d64615ull, "derisked: digest 0acb747788d64615 (tools/edits/data/FNV1A64)");
    check(ok && f.sites() == 24, "derisked: 24 edited sites");
    bool layers = ok;
    for (int L = 0; ok && L < kLayers; ++L) layers &= f.edits(L, 0) == (L >= 14 && L <= 37) && !f.edits(L, 1);
    check(layers, "derisked: exactly layers 14..37's wo_b");
  }
  check(variant_by_name("ablit") == kVarAblit && variant_by_name("derisked") == kVarDerisked &&
            variant_by_name("stock") == kVarStock && variant_by_name("x") == -1 && std::strcmp(variant_name(2), "derisked") == 0,
        "variant names");

  // the kernels' FP8 helpers (kernels/edit.h, host side)
  {
    bool ok = dsk::edit_e4m3(0x38) == 1.0f && dsk::edit_e4m3(0xb8) == -1.0f && dsk::edit_e4m3(0x7e) == 448.0f &&
              dsk::edit_e4m3(0x01) == std::ldexp(1.0f, -9) && dsk::edit_e4m3(0x08) == std::ldexp(1.0f, -6) &&
              dsk::edit_e4m3(0x00) == 0.0f && std::isnan(dsk::edit_e4m3(0x7f)) && std::isnan(dsk::edit_e4m3(0xff));
    for (int b = 0; b < 256 && ok; ++b) {  // monotone over the positive codes, odd in the sign bit
      if ((b & 0x7f) == 0x7f) continue;
      ok &= dsk::edit_e4m3(b | 0x80) == -dsk::edit_e4m3(b & 0x7f);
      if ((b & 0x7f) > 0 && (b & 0x7f) < 0x7f && !(b & 0x80)) ok &= dsk::edit_e4m3(b) > dsk::edit_e4m3(b - 1);
    }
    ok &= dsk::edit_ue8m0(127) == 1.0f && dsk::edit_ue8m0(130) == 8.0f && dsk::edit_ue8m0(120) == std::ldexp(1.0f, -7);
    check(ok, "e4m3 / ue8m0 decode");
  }

  // W2^T Q from the L1 tiled weights against the natural ones, in double
  {
    std::mt19937 rng(7);
    constexpr int N = kDim, K = kInterTile, KB = K / 32, k = 2;
    std::vector<uint8_t> nat((size_t)N * K), til((size_t)N * K), sc((size_t)N / 32 * KB);
    for (auto& w : nat) {
      uint8_t v = (uint8_t)(rng() & 0xff);
      if ((v & 0x7f) == 0x7f) v ^= 1;  // no NaN
      w = v;
    }
    for (int i = 0; i < N; ++i)  // the columns past kInterPart are the padding: zero weights
      for (int j = kInterPart; j < K; ++j) nat[(size_t)i * K + j] = 0;
    for (auto& s : sc) s = (uint8_t)(110 + rng() % 12);
    dsw::l1_tile(nat.data(), til.data(), N, K);
    std::vector<float> Q((size_t)N * k);
    for (auto& q : Q) q = std::ldexp((float)((int)(rng() % 2001) - 1000), -10);
    std::vector<float> P((size_t)K * k);
    shared_w2_proj(til.data(), sc.data(), Q.data(), k, P.data());
    double err = 0, mag = 0;
    for (int j = 0; j < K; ++j)
      for (int c = 0; c < k; ++c) {
        double ref = 0;
        for (int i = 0; i < N; ++i)
          ref += (double)dsk::edit_e4m3(nat[(size_t)i * K + j]) * std::ldexp(1.0, sc[(size_t)(i / 32) * KB + j / 32] - 127) *
                 Q[(size_t)i * k + c];
        err = std::max(err, std::fabs(ref - P[(size_t)j * k + c]));
        mag = std::max(mag, std::fabs(ref));
      }
    bool pad = true;
    for (int j = kInterPart; j < K; ++j) pad &= P[(size_t)j * k] == 0.f && P[(size_t)j * k + 1] == 0.f;
    std::printf("      W2^T Q: max |err| %.3g of max |P| %.3g\n", err, mag);
    check(err <= 1e-6 * mag && mag > 0, "shared_w2_proj = W2^T Q of the dequantised natural weights");
    check(pad, "shared_w2_proj: the padding rows are zero");
  }
  std::printf("%s: %d failure(s)\n", fails ? "FAIL" : "PASS", fails);
  return fails ? 1 : 0;
}
