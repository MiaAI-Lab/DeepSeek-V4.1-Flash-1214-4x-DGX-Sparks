// Edit files (edits.h, tools/edits/dsedit.py): parsing, checks, and the shared expert's W2^T Q.
#include "model/edits.h"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "common/check.h"
#include "weights/layout.h"

namespace model {

namespace {
constexpr char kMagic[8] = {'D', 'S', 'E', 'D', 'I', 'T', '0', '1'};
constexpr size_t kHdr = 64;
template <class T>
T get(const uint8_t* p) {
  T v;
  std::memcpy(&v, p, sizeof v);
  return v;
}
float e4m3(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  float v = e == 0 ? std::ldexp((float)m, -9) : std::ldexp(1.0f + m / 8.0f, e - 7);
  if (e == 15 && m == 7) v = NAN;
  return (b & 0x80) ? -v : v;
}
}  // namespace

const char* variant_name(int v) {
  static const char* const n[kVars] = {"stock", "ablit", "derisked"};
  return v >= 0 && v < kVars ? n[v] : "?";
}
int variant_by_name(const std::string& s) {
  for (int v = 0; v < kVars; ++v)
    if (s == variant_name(v)) return v;
  return -1;
}

uint64_t edit_fnv(const void* p, size_t n, uint64_t h) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
  return h;
}

bool EditFile::edits(int L, int site) const {
  if (L < 0 || L >= (int)layers) return false;
  if (kind == kProj) return site >= 0 && site < 2 && scale[(size_t)L * 2 + site] != 0.f;
  return site == 0 && sigma[L] != 0.f;
}
int EditFile::sites() const {
  int n = 0;
  for (int L = 0; L < (int)layers; ++L) n += edits(L, 0) + edits(L, 1);
  return n;
}

bool parse_edit_file(const std::vector<uint8_t>& b, EditFile* f, std::string* why) {
  auto fail = [&](const std::string& m) {
    *why = m;
    return false;
  };
  if (b.size() < kHdr) return fail("shorter than its header");
  if (std::memcmp(b.data(), kMagic, 8) != 0) return fail("not a DSEDIT01 file");
  const uint8_t* h = b.data();
  f->kind = get<uint32_t>(h + 8), f->dim = get<uint32_t>(h + 12), f->in_dim = get<uint32_t>(h + 16);
  f->layers = get<uint32_t>(h + 20), f->k = get<uint32_t>(h + 24);
  const uint32_t meta_len = get<uint32_t>(h + 28);
  const uint64_t plen = get<uint64_t>(h + 32), pfnv = get<uint64_t>(h + 40);
  for (int i = 48; i < 64; ++i)
    if (h[i]) return fail("reserved header bytes are not zero");
  if (f->dim != (uint32_t)kDim) return fail("dim " + std::to_string(f->dim) + ", the model's is " + std::to_string(kDim));
  if (f->layers != (uint32_t)kLayers) return fail("layers " + std::to_string(f->layers));
  const size_t meta_pad = ((size_t)meta_len + 7) / 8 * 8;
  if (b.size() < kHdr + meta_pad || b.size() - kHdr - meta_pad != plen) return fail("its size does not match its header");
  const uint8_t* p = b.data() + kHdr + meta_pad;
  if (edit_fnv(p, plen) != pfnv) return fail("payload checksum mismatch (a damaged file)");
  f->meta.assign(reinterpret_cast<const char*>(b.data() + kHdr), meta_len);
  auto floats = [&](std::vector<float>& v, size_t n, size_t& at) {
    v.resize(n);
    std::memcpy(v.data(), p + at, n * 4);
    at += n * 4;
  };
  size_t at = 0;
  if (f->kind == EditFile::kProj) {
    if (f->in_dim != 0 || f->k < 1 || f->k > 8) return fail("bad projection shape (k " + std::to_string(f->k) + ")");
    if (plen != 4ull * (f->dim * f->k + 2 * f->layers)) return fail("payload size");
    floats(f->Q, (size_t)f->dim * f->k, at);
    floats(f->scale, (size_t)f->layers * 2, at);
    // the kernels apply y -= s Q (Q^T y), the edit's projector only when Q^T Q = I
    for (uint32_t a = 0; a < f->k; ++a)
      for (uint32_t c = 0; c < f->k; ++c) {
        double d = 0;
        for (uint32_t i = 0; i < f->dim; ++i) d += (double)f->Q[(size_t)i * f->k + a] * f->Q[(size_t)i * f->k + c];
        if (std::fabs(d - (a == c)) > 1e-4) return fail("Q's columns are not orthonormal (Q^T Q - I = " + std::to_string(d - (a == c)) + ")");
      }
    for (float s : f->scale)
      if (!std::isfinite(s)) return fail("a scale is not finite");
  } else if (f->kind == EditFile::kRank1) {
    if (f->in_dim != (uint32_t)(kOPart * kRanks) || f->k != 1)
      return fail("bad rank-1 shape (in_dim " + std::to_string(f->in_dim) + ", wo_b's is " + std::to_string(kOPart * kRanks) + ")");
    if (plen != 4ull * (f->layers + (size_t)f->layers * f->dim + (size_t)f->layers * f->in_dim)) return fail("payload size");
    floats(f->sigma, f->layers, at);
    floats(f->U, (size_t)f->layers * f->dim, at);
    floats(f->V, (size_t)f->layers * f->in_dim, at);
    for (uint32_t L = 0; L < f->layers; ++L) {
      if (!std::isfinite(f->sigma[L])) return fail("sigma of layer " + std::to_string(L) + " is not finite");
      if (f->sigma[L] == 0.f) continue;
      double nu = 0, nv = 0;
      for (uint32_t i = 0; i < f->dim; ++i) nu += (double)f->U[(size_t)L * f->dim + i] * f->U[(size_t)L * f->dim + i];
      for (uint32_t i = 0; i < f->in_dim; ++i) nv += (double)f->V[(size_t)L * f->in_dim + i] * f->V[(size_t)L * f->in_dim + i];
      if (std::fabs(nu - 1) > 1e-4 || std::fabs(nv - 1) > 1e-4) return fail("u or v of layer " + std::to_string(L) + " is not unit");
    }
  } else {
    return fail("unknown kind " + std::to_string(f->kind));
  }
  f->digest = edit_fnv(b.data(), b.size());
  return true;
}

EditFile read_edit_file(const std::string& path) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) die("edits: cannot open %s: %s", path.c_str(), std::strerror(errno));
  std::vector<uint8_t> b;
  uint8_t buf[1 << 16];
  for (size_t n; (n = std::fread(buf, 1, sizeof buf, fp)) > 0;) b.insert(b.end(), buf, buf + n);
  std::fclose(fp);
  if (b.size() > (64u << 20)) die("edits: %s: %zu bytes, more than an edit file holds", path.c_str(), b.size());
  EditFile f;
  std::string why;
  if (!parse_edit_file(b, &f, &why)) die("edits: %s: %s", path.c_str(), why.c_str());
  f.path = path;
  return f;
}

void shared_w2_proj(const uint8_t* w2_tiled, const uint8_t* s2, const float* Q, int k, float* P) {
  constexpr int N = kDim, K = kInterTile, KB = kInterTile / 32;
  std::vector<uint8_t> nat((size_t)N * K);
  dsw::l1_untile(w2_tiled, nat.data(), N, K);
  float lut[256];
  for (int b = 0; b < 256; ++b) lut[b] = e4m3((uint8_t)b);
  std::vector<double> acc((size_t)K * k, 0.0);
  for (int i = 0; i < N; ++i) {
    const uint8_t* row = nat.data() + (size_t)i * K;
    const uint8_t* srow = s2 + (size_t)(i / 32) * KB;
    for (int j = 0; j < kInterPart; ++j) {
      const double w = (double)lut[row[j]] * std::ldexp(1.0, (int)srow[j / 32] - 127);
      for (int c = 0; c < k; ++c) acc[(size_t)j * k + c] += w * Q[(size_t)i * k + c];
    }
  }
  for (size_t i = 0; i < acc.size(); ++i) {
    if (!std::isfinite(acc[i])) die("edits: the shared expert's w2 has a non-finite weight");
    P[i] = (float)acc[i];
  }
}

}  // namespace model
