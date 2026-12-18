// GLP (GGUF Layer Projection) fail-closed GGUF v3 reader and CUDA kernels.
#include "model/glp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <variant>

#include "attn/launch.h"
#include "comm/ring.h"
#include "common/check.h"

namespace model::glp {
namespace {

// ---- Self-contained FIPS 180-4 SHA-256 ---------------------------------------------------------

struct Sha256 {
  uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  uint8_t buf[64]{};
  size_t blen = 0;
  uint64_t total = 0;

  static inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

  void compress(const uint8_t blk[64]) {
    static constexpr uint32_t k[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = ((uint32_t)blk[4 * i] << 24) | ((uint32_t)blk[4 * i + 1] << 16) | ((uint32_t)blk[4 * i + 2] << 8) |
             (uint32_t)blk[4 * i + 3];
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ (~e & g);
      const uint32_t t1 = hh + S1 + ch + k[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      hh = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
  }

  void update(const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    total += n;
    while (n > 0) {
      if (blen == 0 && n >= 64) {
        compress(p);
        p += 64;
        n -= 64;
      } else {
        const size_t take = std::min(n, 64 - blen);
        std::memcpy(buf + blen, p, take);
        blen += take;
        p += take;
        n -= take;
        if (blen == 64) {
          compress(buf);
          blen = 0;
        }
      }
    }
  }

  std::array<uint8_t, 32> finish() {
    const uint64_t bits = total * 8;
    const uint8_t pad = 0x80;
    update(&pad, 1);
    const uint8_t zero = 0;
    while (blen != 56) update(&zero, 1);
    uint8_t lenb[8];
    for (int i = 0; i < 8; ++i) lenb[i] = (uint8_t)(bits >> (56 - 8 * i));
    update(lenb, 8);
    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
      out[4 * i] = (uint8_t)(h[i] >> 24);
      out[4 * i + 1] = (uint8_t)(h[i] >> 16);
      out[4 * i + 2] = (uint8_t)(h[i] >> 8);
      out[4 * i + 3] = (uint8_t)(h[i]);
    }
    return out;
  }
};

// ---- GGUF v3 parser ----------------------------------------------------------------------------

enum GgufType : uint32_t {
  kGgufU8 = 0,
  kGgufI8 = 1,
  kGgufU16 = 2,
  kGgufI16 = 3,
  kGgufU32 = 4,
  kGgufI32 = 5,
  kGgufF32 = 6,
  kGgufBool = 7,
  kGgufString = 8,
  kGgufArray = 9,
  kGgufU64 = 10,
  kGgufI64 = 11,
  kGgufF64 = 12,
};

struct GgufVal {
  uint32_t kind = 0;
  int64_t i64 = 0;
  uint64_t u64 = 0;
  double f64 = 0.0;
  bool b = false;
  std::string str;
};

struct Cursor {
  const uint8_t* data;
  size_t len;
  size_t off = 0;
  std::string path;
  std::string err;

  bool fail(const std::string& msg) {
    if (err.empty()) err = path + ": " + msg;
    return false;
  }

  bool take_bytes(void* dst, size_t n) {
    if (n > len - off) return fail("truncated GGUF at byte " + std::to_string(off));
    if (n > 0) std::memcpy(dst, data + off, n);
    off += n;
    return true;
  }

  template <class T>
  bool take(T* v) {
    return take_bytes(v, sizeof(T));
  }

  bool take_string(std::string* out) {
    uint64_t n = 0;
    if (!take(&n)) return false;
    if (n > len - off) return fail("truncated GGUF string at byte " + std::to_string(off));
    out->assign(reinterpret_cast<const char*>(data + off), (size_t)n);
    off += (size_t)n;
    // Basic UTF-8 validity check
    const auto* s = reinterpret_cast<const uint8_t*>(out->data());
    for (size_t i = 0; i < out->size();) {
      const uint8_t c = s[i];
      if (c < 0x80) {
        ++i;
      } else if ((c & 0xe0) == 0xc0 && i + 1 < out->size() && (s[i + 1] & 0xc0) == 0x80 && c >= 0xc2) {
        i += 2;
      } else if ((c & 0xf0) == 0xe0 && i + 2 < out->size() && (s[i + 1] & 0xc0) == 0x80 && (s[i + 2] & 0xc0) == 0x80) {
        i += 3;
      } else if ((c & 0xf8) == 0xf0 && i + 3 < out->size() && (s[i + 1] & 0xc0) == 0x80 && (s[i + 2] & 0xc0) == 0x80 &&
                 (s[i + 3] & 0xc0) == 0x80 && c <= 0xf4) {
        i += 4;
      } else {
        return fail("GGUF string is not valid UTF-8");
      }
    }
    return true;
  }

  bool take_scalar(uint32_t kind, GgufVal* out) {
    out->kind = kind;
    switch (kind) {
      case kGgufU8: {
        uint8_t v;
        if (!take(&v)) return false;
        out->u64 = v;
        out->i64 = v;
        return true;
      }
      case kGgufI8: {
        int8_t v;
        if (!take(&v)) return false;
        out->i64 = v;
        return true;
      }
      case kGgufU16: {
        uint16_t v;
        if (!take(&v)) return false;
        out->u64 = v;
        out->i64 = v;
        return true;
      }
      case kGgufI16: {
        int16_t v;
        if (!take(&v)) return false;
        out->i64 = v;
        return true;
      }
      case kGgufU32: {
        uint32_t v;
        if (!take(&v)) return false;
        out->u64 = v;
        out->i64 = v;
        return true;
      }
      case kGgufI32: {
        int32_t v;
        if (!take(&v)) return false;
        out->i64 = v;
        return true;
      }
      case kGgufF32: {
        float v;
        if (!take(&v)) return false;
        out->f64 = v;
        return true;
      }
      case kGgufBool: {
        uint8_t v;
        if (!take(&v)) return false;
        out->b = v != 0;
        return true;
      }
      case kGgufString:
        return take_string(&out->str);
      case kGgufU64: {
        uint64_t v;
        if (!take(&v)) return false;
        out->u64 = v;
        out->i64 = (int64_t)v;
        return true;
      }
      case kGgufI64: {
        int64_t v;
        if (!take(&v)) return false;
        out->i64 = v;
        return true;
      }
      case kGgufF64: {
        double v;
        if (!take(&v)) return false;
        out->f64 = v;
        return true;
      }
      default:
        return fail("unknown GGUF value type " + std::to_string(kind));
    }
  }

  bool take_value(uint32_t kind, GgufVal* out) {
    if (kind == kGgufArray) {
      uint32_t item = 0;
      uint64_t count = 0;
      if (!take(&item) || !take(&count)) return false;
      if (item == kGgufArray) return fail("nested GGUF arrays are not supported");
      out->kind = kGgufArray;
      for (uint64_t i = 0; i < count; ++i) {
        GgufVal dummy;
        if (!take_scalar(item, &dummy)) return false;
      }
      return true;
    }
    return take_scalar(kind, out);
  }
};

bool is_int_kind(uint32_t k) {
  return k == kGgufU8 || k == kGgufI8 || k == kGgufU16 || k == kGgufI16 || k == kGgufU32 || k == kGgufI32 ||
         k == kGgufU64 || k == kGgufI64;
}

bool parse_direction_layer(const std::string& name, int* layer_out) {
  constexpr const char* kPrefix = "direction.";
  if (name.rfind(kPrefix, 0) != 0) return false;
  const std::string tail = name.substr(10);
  if (tail.empty()) return false;
  int v = 0;
  for (char c : tail) {
    if (c < '0' || c > '9') return false;
    if (v > 100000) return false;
    v = v * 10 + (c - '0');
  }
  *layer_out = v;
  return true;
}

bool parse_layer_list(const std::string& text, std::vector<int>* out) {
  out->clear();
  size_t i = 0;
  while (i < text.size()) {
    const size_t comma = text.find(',', i);
    const size_t end = comma == std::string::npos ? text.size() : comma;
    size_t a = i, b = end;
    while (a < b && (text[a] == ' ' || text[a] == '\t' || text[a] == '\n' || text[a] == '\r')) ++a;
    while (b > a && (text[b - 1] == ' ' || text[b - 1] == '\t' || text[b - 1] == '\n' || text[b - 1] == '\r')) --b;
    if (a < b) {
      int v = 0;
      for (size_t k = a; k < b; ++k) {
        if (text[k] < '0' || text[k] > '9') return false;
        if (v > 100000) return false;
        v = v * 10 + (text[k] - '0');
      }
      out->push_back(v);
    }
    if (comma == std::string::npos) break;
    i = comma + 1;
  }
  std::sort(out->begin(), out->end());
  return true;
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s)
    if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
  return s;
}

// ---- CUDA kernel helpers -----------------------------------------------------------------------

constexpr int kThreads = 320;
constexpr int kWarps = kThreads / 32;  // 10
constexpr int kVec = 8;
constexpr int kChunks = kDim / (kThreads * kVec);  // 2
constexpr int kSpan = kChunks * kVec;              // 16
static_assert(kDim == kThreads * kChunks * kVec, "GLP geometry matches kDim=5120");

__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ void wait_prev() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void launch_dependents() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ uint4 pack8_bf16(const float f[8]) {
  uint4 o;
  uint32_t* w = reinterpret_cast<uint32_t*>(&o);
#pragma unroll
  for (int j = 0; j < 4; ++j) w[j] = (uint32_t)f2bf(f[2 * j]) | ((uint32_t)f2bf(f[2 * j + 1]) << 16);
  return o;
}

__device__ __forceinline__ void unpack8_bf16(uint4 u, float out[8]) {
  const uint32_t* w = reinterpret_cast<const uint32_t*>(&u);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    out[2 * j] = bf2f((uint16_t)(w[j] & 0xffffu));
    out[2 * j + 1] = bf2f((uint16_t)(w[j] >> 16));
  }
}

__device__ __forceinline__ void load_dir16(const float* __restrict__ dir, int tx, float ds[kSpan]) {
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int col = (c * kThreads + tx) * kVec;
    const float4 a = *reinterpret_cast<const float4*>(dir + col);
    const float4 b = *reinterpret_cast<const float4*>(dir + col + 4);
    ds[c * 8 + 0] = a.x;
    ds[c * 8 + 1] = a.y;
    ds[c * 8 + 2] = a.z;
    ds[c * 8 + 3] = a.w;
    ds[c * 8 + 4] = b.x;
    ds[c * 8 + 5] = b.y;
    ds[c * 8 + 6] = b.z;
    ds[c * 8 + 7] = b.w;
  }
}

// Site 1 standalone: project direction off sub[r] in place.
template <bool kPdl>
__global__ void __launch_bounds__(kThreads)
    k_glp_steer_sub(uint16_t* __restrict__ sub, const float* __restrict__ dir, const float* __restrict__ alpha,
                    const int32_t* __restrict__ mask) {
  const int r = blockIdx.x;
  const int tx = threadIdx.x;
  const bool active = !mask || mask[r] != 0;
  float ds[kSpan];
  if (active) load_dir16(dir, tx, ds);
  if constexpr (kPdl) wait_prev();
  if (!active) {
    if constexpr (kPdl) launch_dependents();
    return;
  }
  __shared__ float partial[kWarps];
  __shared__ float scale_s;

  float hs[kSpan];
  uint16_t* sr = sub + (size_t)r * kDim;
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int col = (c * kThreads + tx) * kVec;
    unpack8_bf16(*reinterpret_cast<const uint4*>(sr + col), hs + c * 8);
  }
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < kSpan; ++i) acc += hs[i] * ds[i];
  acc = warp_reduce_sum(acc);
  if ((tx & 31) == 0) partial[tx >> 5] = acc;
  __syncthreads();
  if (tx == 0) {
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) tot += partial[w];
    scale_s = alpha[0] * tot;
  }
  __syncthreads();
  const float sc = scale_s;
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int col = (c * kThreads + tx) * kVec;
    float out[8];
#pragma unroll
    for (int v = 0; v < 8; ++v) out[v] = hs[c * 8 + v] - sc * ds[c * 8 + v];
    *reinterpret_cast<uint4*>(sr + col) = pack8_bf16(out);
  }
  if constexpr (kPdl) launch_dependents();
}

// Site 1 decode fused: project sub[r] -> hc_post into mid[r] -> hc_pre into yraw[r].
template <bool kPdl>
__global__ void __launch_bounds__(kThreads)
    k_glp_attn_fold(uint16_t* __restrict__ sub, const uint16_t* __restrict__ x, const float* __restrict__ post,
                    const float* __restrict__ comb, const float* __restrict__ pre, uint16_t* __restrict__ mid,
                    uint16_t* __restrict__ yraw, const float* __restrict__ dir, const float* __restrict__ alpha,
                    const int32_t* __restrict__ mask) {
  const int r = blockIdx.x;
  const int tx = threadIdx.x;
  const bool active = !mask || mask[r] != 0;
  float ds[kSpan];
  if (active) load_dir16(dir, tx, ds);
  if constexpr (kPdl) wait_prev();
  if (!active) {
    if constexpr (kPdl) launch_dependents();
    return;
  }
  __shared__ float partial[kWarps];
  __shared__ float scale_s;

  float hs[kSpan];
  uint16_t* sr = sub + (size_t)r * kDim;
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int col = (c * kThreads + tx) * kVec;
    unpack8_bf16(*reinterpret_cast<const uint4*>(sr + col), hs + c * 8);
  }
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < kSpan; ++i) acc += hs[i] * ds[i];
  acc = warp_reduce_sum(acc);
  if ((tx & 31) == 0) partial[tx >> 5] = acc;
  __syncthreads();
  if (tx == 0) {
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) tot += partial[w];
    scale_s = alpha[0] * tot;
  }
  __syncthreads();
  const float sc = scale_s;

  float po[kHc], pr[kHc], cb[kHc * kHc];
#pragma unroll
  for (int j = 0; j < kHc; ++j) {
    po[j] = post[r * kHc + j];
    pr[j] = yraw ? pre[r * kHc + j] : 0.f;
  }
#pragma unroll
  for (int j = 0; j < kHc * kHc; ++j) cb[j] = comb[r * kHc * kHc + j];

  const uint16_t* xr = x + (size_t)r * kHcDim;
  uint16_t* mr = mid + (size_t)r * kHcDim;
  uint16_t* yr = yraw ? (yraw + (size_t)r * kDim) : nullptr;

#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int col = (c * kThreads + tx) * kVec;
    float sv[8];
#pragma unroll
    for (int v = 0; v < 8; ++v) sv[v] = bf2f(f2bf(hs[c * 8 + v] - sc * ds[c * 8 + v]));
    *reinterpret_cast<uint4*>(sr + col) = pack8_bf16(sv);

    float xv[kHc][8];
#pragma unroll
    for (int m = 0; m < kHc; ++m) unpack8_bf16(*reinterpret_cast<const uint4*>(xr + (size_t)m * kDim + col), xv[m]);

    float yv[kHc][8];
#pragma unroll
    for (int m = 0; m < kHc; ++m) {
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        float a = __fadd_rn(__fmul_rn(cb[m], xv[0][v]), __fmul_rn(cb[4 + m], xv[1][v]));
        a = __fadd_rn(a, __fmul_rn(cb[8 + m], xv[2][v]));
        a = __fadd_rn(a, __fmul_rn(cb[12 + m], xv[3][v]));
        yv[m][v] = bf2f(f2bf(__fadd_rn(__fmul_rn(po[m], sv[v]), a)));
      }
      *reinterpret_cast<uint4*>(mr + (size_t)m * kDim + col) = pack8_bf16(yv[m]);
    }
    if (yr) {
      float av[8];
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        float q = __fadd_rn(__fmul_rn(pr[0], yv[0][v]), __fmul_rn(pr[1], yv[1][v]));
        q = __fadd_rn(q, __fmul_rn(pr[2], yv[2][v]));
        av[v] = __fadd_rn(q, __fmul_rn(pr[3], yv[3][v]));
      }
      *reinterpret_cast<uint4*>(yr + col) = pack8_bf16(av);
    }
  }
  if constexpr (kPdl) launch_dependents();
}

// Site 2 decode: project folded residual x[r][4][kDim] in place and optionally recompute yraw[r] = hc_pre(x'[r], pre[r]).
template <bool kMean, bool kPdl>
__global__ void __launch_bounds__(kThreads)
    k_glp_ffn_post(uint16_t* __restrict__ x, const float* __restrict__ pre, uint16_t* __restrict__ yraw,
                   const float* __restrict__ dir, const float* __restrict__ alpha, const int32_t* __restrict__ mask) {
  const int r = blockIdx.x;
  const int tx = threadIdx.x;
  const bool active = !mask || mask[r] != 0;
  float ds[kSpan];
  if (active) load_dir16(dir, tx, ds);
  if constexpr (kPdl) wait_prev();
  if (!active) {
    if constexpr (kPdl) launch_dependents();
    return;
  }
  __shared__ float partial[kHc][kWarps];
  __shared__ float scale_s[kHc];

  float hs[kHc][kSpan];
  uint16_t* xr = x + (size_t)r * kHcDim;
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int col = (c * kThreads + tx) * kVec;
#pragma unroll
    for (int m = 0; m < kHc; ++m)
      unpack8_bf16(*reinterpret_cast<const uint4*>(xr + (size_t)m * kDim + col), hs[m] + c * 8);
  }
  if constexpr (kMean) {
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < kSpan; ++i) {
      const float sum = ((hs[0][i] + hs[1][i]) + hs[2][i]) + hs[3][i];
      acc += (sum * 0.25f) * ds[i];
    }
    acc = warp_reduce_sum(acc);
    if ((tx & 31) == 0) partial[0][tx >> 5] = acc;
    __syncthreads();
    if (tx < kHc) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) tot += partial[0][w];
      scale_s[tx] = alpha[0] * tot;
    }
  } else {
#pragma unroll
    for (int m = 0; m < kHc; ++m) {
      float acc = 0.f;
#pragma unroll
      for (int i = 0; i < kSpan; ++i) acc += hs[m][i] * ds[i];
      acc = warp_reduce_sum(acc);
      if ((tx & 31) == 0) partial[m][tx >> 5] = acc;
    }
    __syncthreads();
    if (tx < kHc) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) tot += partial[tx][w];
      scale_s[tx] = alpha[0] * tot;
    }
  }
  __syncthreads();

  float sc[kHc], pr[kHc];
#pragma unroll
  for (int m = 0; m < kHc; ++m) {
    sc[m] = scale_s[m];
    pr[m] = (yraw && pre) ? pre[r * kHc + m] : 0.f;
  }
  uint16_t* yr = (yraw && pre) ? (yraw + (size_t)r * kDim) : nullptr;

#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int col = (c * kThreads + tx) * kVec;
    float yv[kHc][8];
#pragma unroll
    for (int m = 0; m < kHc; ++m) {
#pragma unroll
      for (int v = 0; v < 8; ++v) yv[m][v] = bf2f(f2bf(hs[m][c * 8 + v] - sc[m] * ds[c * 8 + v]));
      *reinterpret_cast<uint4*>(xr + (size_t)m * kDim + col) = pack8_bf16(yv[m]);
    }
    if (yr) {
      float av[8];
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        float q = __fadd_rn(__fmul_rn(pr[0], yv[0][v]), __fmul_rn(pr[1], yv[1][v]));
        q = __fadd_rn(q, __fmul_rn(pr[2], yv[2][v]));
        av[v] = __fadd_rn(q, __fmul_rn(pr[3], yv[3][v]));
      }
      *reinterpret_cast<uint4*>(yr + col) = pack8_bf16(av);
    }
  }
  if constexpr (kPdl) launch_dependents();
}

// Site 2 prefill fused: out[r] = steer(hc_post(sub[r], res[r], post[r], comb[r])) in one pass.
template <bool kMean>
__global__ void __launch_bounds__(kThreads)
    k_glp_hc_post_steer(const uint16_t* __restrict__ sub, const uint16_t* __restrict__ res,
                        const float* __restrict__ post, const float* __restrict__ comb, uint16_t* __restrict__ out,
                        const float* __restrict__ dir, const float* __restrict__ alpha) {
  const int r = blockIdx.x;
  const int tx = threadIdx.x;
  __shared__ float partial[kHc][kWarps];
  __shared__ float scale_s[kHc];

  float po[kHc], cb[kHc * kHc];
#pragma unroll
  for (int m = 0; m < kHc; ++m) po[m] = post[r * kHc + m];
#pragma unroll
  for (int j = 0; j < kHc * kHc; ++j) cb[j] = comb[r * kHc * kHc + j];

  float ds[kSpan];
  load_dir16(dir, tx, ds);

  float hs[kHc][kSpan];
  const uint16_t* sr = sub + (size_t)r * kDim;
  const uint16_t* rr = res + (size_t)r * kHcDim;
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int col = (c * kThreads + tx) * kVec;
    float sv[8], xv[kHc][8];
    unpack8_bf16(*reinterpret_cast<const uint4*>(sr + col), sv);
#pragma unroll
    for (int m = 0; m < kHc; ++m) unpack8_bf16(*reinterpret_cast<const uint4*>(rr + (size_t)m * kDim + col), xv[m]);
#pragma unroll
    for (int m = 0; m < kHc; ++m) {
#pragma unroll
      for (int v = 0; v < 8; ++v) {
        float a = __fadd_rn(__fmul_rn(cb[m], xv[0][v]), __fmul_rn(cb[4 + m], xv[1][v]));
        a = __fadd_rn(a, __fmul_rn(cb[8 + m], xv[2][v]));
        a = __fadd_rn(a, __fmul_rn(cb[12 + m], xv[3][v]));
        hs[m][c * 8 + v] = bf2f(f2bf(__fadd_rn(__fmul_rn(po[m], sv[v]), a)));
      }
    }
  }

  if constexpr (kMean) {
    float acc = 0.f;
#pragma unroll
    for (int i = 0; i < kSpan; ++i) {
      const float sum = ((hs[0][i] + hs[1][i]) + hs[2][i]) + hs[3][i];
      acc += (sum * 0.25f) * ds[i];
    }
    acc = warp_reduce_sum(acc);
    if ((tx & 31) == 0) partial[0][tx >> 5] = acc;
    __syncthreads();
    if (tx < kHc) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) tot += partial[0][w];
      scale_s[tx] = alpha[0] * tot;
    }
  } else {
#pragma unroll
    for (int m = 0; m < kHc; ++m) {
      float acc = 0.f;
#pragma unroll
      for (int i = 0; i < kSpan; ++i) acc += hs[m][i] * ds[i];
      acc = warp_reduce_sum(acc);
      if ((tx & 31) == 0) partial[m][tx >> 5] = acc;
    }
    __syncthreads();
    if (tx < kHc) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) tot += partial[tx][w];
      scale_s[tx] = alpha[0] * tot;
    }
  }
  __syncthreads();

  float sc[kHc];
#pragma unroll
  for (int m = 0; m < kHc; ++m) sc[m] = scale_s[m];
  uint16_t* dst = out + (size_t)r * kHcDim;
#pragma unroll
  for (int c = 0; c < kChunks; ++c) {
    const int col = (c * kThreads + tx) * kVec;
#pragma unroll
    for (int m = 0; m < kHc; ++m) {
      float yv[8];
#pragma unroll
      for (int v = 0; v < 8; ++v) yv[v] = hs[m][c * 8 + v] - sc[m] * ds[c * 8 + v];
      *reinterpret_cast<uint4*>(dst + (size_t)m * kDim + col) = pack8_bf16(yv);
    }
  }
}

}  // namespace

std::string hex32(const std::array<uint8_t, 32>& d) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string s(64, '0');
  for (size_t i = 0; i < 32; ++i) {
    s[2 * i] = kHex[d[i] >> 4];
    s[2 * i + 1] = kHex[d[i] & 0xf];
  }
  return s;
}

bool read_file(const std::string& path, float alpha_override, FileInfo* out, std::string* err) {
  auto fail = [&](const std::string& msg) {
    if (err) *err = msg;
    return false;
  };
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return fail(path + ": cannot open file");
  const std::streamsize fsz = f.tellg();
  if (fsz <= 0 || fsz > (256ll << 20)) return fail(path + ": bad file size " + std::to_string((long long)fsz));
  std::vector<uint8_t> data((size_t)fsz);
  f.seekg(0, std::ios::beg);
  if (!f.read(reinterpret_cast<char*>(data.data()), fsz)) return fail(path + ": short read");

  Cursor cur{data.data(), data.size(), 0, path, ""};
  uint8_t magic[4]{};
  if (!cur.take_bytes(magic, 4)) return fail(cur.err);
  if (std::memcmp(magic, "GGUF", 4) != 0) return fail(path + ": not a GGUF file");
  uint32_t version = 0;
  uint64_t tensor_count = 0, key_count = 0;
  if (!cur.take(&version) || !cur.take(&tensor_count) || !cur.take(&key_count)) return fail(cur.err);
  if (version != 3) return fail(path + ": GGUF version " + std::to_string(version) + ", expected 3");
  if (tensor_count == 0 || tensor_count > 1024 || key_count > 4096)
    return fail(path + ": unreasonable GGUF header counts");

  std::map<std::string, GgufVal> meta;
  for (uint64_t i = 0; i < key_count; ++i) {
    std::string key;
    uint32_t kind = 0;
    GgufVal val;
    if (!cur.take_string(&key) || !cur.take(&kind) || !cur.take_value(kind, &val)) return fail(cur.err);
    if (!meta.emplace(key, std::move(val)).second) return fail(path + ": duplicate GGUF key " + key);
  }

  struct TensorDesc {
    std::string name;
    uint64_t count = 0;
    uint64_t offset = 0;
  };
  std::vector<TensorDesc> infos;
  infos.reserve((size_t)tensor_count);
  for (uint64_t i = 0; i < tensor_count; ++i) {
    std::string name;
    uint32_t ndims = 0;
    if (!cur.take_string(&name) || !cur.take(&ndims)) return fail(cur.err);
    if (ndims > 8) return fail(path + ": tensor " + name + " has too many dims");
    uint64_t dims[8]{};
    for (uint32_t d = 0; d < ndims; ++d)
      if (!cur.take(&dims[d])) return fail(cur.err);
    uint32_t kind = 0;
    uint64_t offset = 0;
    if (!cur.take(&kind) || !cur.take(&offset)) return fail(cur.err);
    if (kind != 0) return fail(path + ": tensor " + name + " is GGML type " + std::to_string(kind) + ", not F32");
    if (ndims != 1) return fail(path + ": tensor " + name + " is not 1-D");
    infos.push_back(TensorDesc{std::move(name), dims[0], offset});
  }

  uint64_t alignment = 32;
  if (auto it = meta.find("general.alignment"); it != meta.end()) {
    if (!is_int_kind(it->second.kind) || it->second.i64 <= 0) return fail(path + ": bad general.alignment");
    alignment = (uint64_t)it->second.i64;
  }
  const size_t base = ((cur.off + (size_t)alignment - 1) / (size_t)alignment) * (size_t)alignment;

  // Validate GLP metadata fail-closed.
  auto get_str = [&](const char* k) -> const std::string* {
    auto it = meta.find(k);
    return (it != meta.end() && it->second.kind == kGgufString) ? &it->second.str : nullptr;
  };
  const std::string* mode = get_str("glp.mode");
  if (!mode || *mode != "project")
    return fail(path + ": glp.mode must be 'project' (this runtime never adds a control vector)");

  auto sv_it = meta.find("glp.spec_version");
  if (sv_it == meta.end() || !is_int_kind(sv_it->second.kind) ||
      (sv_it->second.i64 != kSpecV1 && sv_it->second.i64 != kSpecV3))
    return fail(path + ": unsupported glp.spec_version");
  const int spec_version = (int)sv_it->second.i64;

  if (auto it = meta.find("glp.rank"); it != meta.end()) {
    if (!is_int_kind(it->second.kind) || it->second.i64 != 1) return fail(path + ": glp.rank must be 1");
  }
  if (meta.count("glp.dir_scales") || meta.count("glp.layer_scales"))
    return fail(path + ": glp.dir_scales/glp.layer_scales are not supported");

  const std::string* hook = get_str("glp.hook_point");
  if (!hook || (*hook != kHookPostLayer && *hook != kHookFoldPreEngram))
    return fail(path + ": unsupported glp.hook_point");
  const int expected_ver = (*hook == kHookFoldPreEngram) ? kSpecV3 : kSpecV1;
  if (spec_version != expected_ver)
    return fail(path + ": glp.hook_point '" + *hook + "' requires glp.spec_version " + std::to_string(expected_ver));

  float alpha_default = 0.f;
  auto alpha_it = meta.find("glp.alpha_default");
  if (alpha_it == meta.end() || (alpha_it->second.kind != kGgufF32 && alpha_it->second.kind != kGgufF64) ||
      !std::isfinite(alpha_it->second.f64))
    return fail(path + ": missing or invalid glp.alpha_default");
  alpha_default = (float)alpha_it->second.f64;

  float effective_alpha = alpha_default;
  if (!std::isnan(alpha_override)) {
    if (!std::isfinite(alpha_override) || alpha_override <= 0.f)
      return fail(path + ": invalid alpha override");
    effective_alpha = alpha_override;
  }
  if (!std::isfinite(effective_alpha) || effective_alpha <= 0.f)
    return fail(path + ": effective alpha must be positive finite");

  FileInfo info;
  info.path = path;
  info.hook_point = *hook;
  info.spec_version = spec_version;
  info.mean_streams = (*hook == kHookFoldPreEngram);
  info.alpha_default = alpha_default;
  info.alpha = effective_alpha;
  info.directions.assign((size_t)kLayers * kDim, 0.f);
  if (const std::string* bn = get_str("general.base_model.0.name")) {
    info.base_model = *bn;
    if (const std::string* bv = get_str("general.base_model.0.version")) info.base_model += "@" + *bv;
  }

  std::map<int, const uint8_t*> raw_ptrs;
  size_t end = base;
  for (const TensorDesc& td : infos) {
    int layer = -1;
    if (!parse_direction_layer(td.name, &layer))
      return fail(path + ": tensor '" + td.name + "' is not a direction.<layer>");
    if (layer < 1 || layer >= kLayers)
      return fail(path + ": tensor '" + td.name + "' outside layers 1.." + std::to_string(kLayers - 1));
    if (td.count != (uint64_t)kDim)
      return fail(path + ": tensor '" + td.name + "' width " + std::to_string(td.count) + " != " + std::to_string(kDim));
    if (raw_ptrs.count(layer)) return fail(path + ": duplicate tensor '" + td.name + "'");
    if (td.offset > data.size() || base > data.size() - td.offset)
      return fail(path + ": tensor '" + td.name + "' lies outside file");
    const size_t start = base + (size_t)td.offset;
    const size_t nbytes = (size_t)td.count * 4;
    if ((start % alignment) != 0 || nbytes > data.size() - start)
      return fail(path + ": tensor '" + td.name + "' misaligned or truncated");
    raw_ptrs[layer] = data.data() + start;
    end = std::max(end, start + nbytes);

    double sq = 0.0;
    const uint8_t* rp = data.data() + start;
    for (int j = 0; j < kDim; ++j) {
      float v = 0.f;
      std::memcpy(&v, rp + (size_t)j * 4, 4);
      if (!std::isfinite(v)) return fail(path + ": tensor '" + td.name + "' contains non-finite value");
      sq += (double)v * (double)v;
    }
    const double norm = std::sqrt(sq);
    if (std::fabs(norm - 1.0) > kUnitNormTol)
      return fail(path + ": tensor '" + td.name + "' has norm " + std::to_string(norm) + ", not 1");
    float* dst = info.directions.data() + (size_t)layer * kDim;
    for (int j = 0; j < kDim; ++j) {
      float v = 0.f;
      std::memcpy(&v, rp + (size_t)j * 4, 4);
      dst[j] = (float)((double)v / norm);
    }
    info.layer_mask |= (1ull << layer);
  }
  if (raw_ptrs.empty()) return fail(path + ": no direction tensors");
  if (data.size() - end >= alignment)
    return fail(path + ": unexpected trailing bytes after last tensor");

  std::vector<int> actual_layers;
  for (const auto& [layer, _] : raw_ptrs) actual_layers.push_back(layer);
  if (const std::string* decl = get_str("glp.layer_ids_zero_based")) {
    std::vector<int> want;
    if (!parse_layer_list(*decl, &want) || want != actual_layers)
      return fail(path + ": glp.layer_ids_zero_based disagrees with direction tensors");
  }

  Sha256 csha;
  for (const auto& [layer, rp] : raw_ptrs) csha.update(rp, (size_t)kDim * 4);
  info.content_sha256 = csha.finish();
  if (const std::string* cdecl = get_str("glp.content_sha256")) {
    if (cdecl->empty()) return fail(path + ": empty glp.content_sha256");
    info.has_content_sha256 = true;
    const std::string actual = hex32(info.content_sha256);
    if (actual != to_lower_ascii(*cdecl))
      return fail(path + ": glp.content_sha256 mismatch (got " + actual + ", expected " + *cdecl + ")");
  }

  Sha256 fsha;
  fsha.update(data.data(), data.size());
  info.file_sha256 = fsha.finish();

  // Rank-independent profile fingerprint: SHA-256 of file digest, content digest, hook, version, alpha bits, layer mask.
  Sha256 psha;
  psha.update(info.file_sha256.data(), 32);
  psha.update(info.content_sha256.data(), 32);
  psha.update(info.hook_point.data(), info.hook_point.size());
  const uint32_t sv32 = (uint32_t)info.spec_version;
  uint32_t abits = 0;
  std::memcpy(&abits, &info.alpha, 4);
  psha.update(&sv32, 4);
  psha.update(&abits, 4);
  psha.update(&info.layer_mask, 8);
  const auto pdig = psha.finish();
  uint64_t fp = 0;
  std::memcpy(&fp, pdig.data(), 8);
  if (fp == 0) fp = 1;
  info.profile_fp = fp;

  *out = std::move(info);
  return true;
}

void State::free() {
  if (directions_d) cudaFree(directions_d), directions_d = nullptr;
  if (alpha_d) cudaFree(alpha_d), alpha_d = nullptr;
  loaded = false;
  mean_streams = false;
  spec_version = 0;
  alpha_host = 0.f;
  layer_mask = 0;
  profile_fp = 0;
}

void bind(State& st, const std::string& path, const std::string& model_name, float alpha_override, comm::Ring& ring,
          int rank) {
  FileInfo info;
  std::string err;
  if (!read_file(path, alpha_override, &info, &err)) die("glp: rank %d: %s", rank, err.c_str());

  struct Agree {
    uint8_t sha[32];
    uint64_t layer_mask;
    uint64_t profile_fp;
    uint32_t alpha_bits;
    uint32_t spec_version;
  };
  static_assert(sizeof(Agree) == 56);
  Agree mine{};
  std::memcpy(mine.sha, info.file_sha256.data(), 32);
  mine.layer_mask = info.layer_mask;
  mine.profile_fp = info.profile_fp;
  std::memcpy(&mine.alpha_bits, &info.alpha, 4);
  mine.spec_version = (uint32_t)info.spec_version;
  Agree all[kRanks]{};
  ring.allgather_host(&mine, all, sizeof(Agree));
  for (int r = 1; r < kRanks; ++r) {
    if (std::memcmp(&all[0], &all[r], sizeof(Agree)) != 0)
      die("glp: rank %d disagrees with rank 0 (sha/alpha/layers/version mismatch across ring)", r);
  }

  st.free();
  CUDA_CHECK(cudaMalloc(&st.directions_d, info.directions.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(st.directions_d, info.directions.data(), info.directions.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMalloc(&st.alpha_d, sizeof(float)));
  CUDA_CHECK(cudaMemcpy(st.alpha_d, &info.alpha, sizeof(float), cudaMemcpyHostToDevice));
  st.loaded = true;
  st.mean_streams = info.mean_streams;
  st.spec_version = info.spec_version;
  st.alpha_host = info.alpha;
  st.layer_mask = info.layer_mask;
  st.profile_fp = info.profile_fp;
  st.file_sha256 = info.file_sha256;
  st.hook_point = info.hook_point;
  st.model_name = model_name;

  if (rank == 0) {
    int nl = 0, lo = -1, hi = -1;
    for (int L = 0; L < kLayers; ++L) {
      if ((info.layer_mask >> L) & 1ull) {
        ++nl;
        if (lo < 0) lo = L;
        hi = L;
      }
    }
    std::printf("glp: loaded %s (%s, spec v%d, %d layers [%d..%d], alpha=%.4g, sha256=%s, fp=%016llx, model=%s)\n",
                path.c_str(), info.hook_point.c_str(), info.spec_version, nl, lo, hi, info.alpha,
                hex32(info.file_sha256).substr(0, 16).c_str(), (unsigned long long)info.profile_fp,
                model_name.c_str());
  }
}

void steer_sub(bf16* sub, int R, const float* dir, const float* alpha, const int32_t* mask, cudaStream_t s, bool pdl) {
  if (R < 1) return;
  if (pdl)
    attn::launch(k_glp_steer_sub<true>, dim3(R), dim3(kThreads), 0, s, true, reinterpret_cast<uint16_t*>(sub), dir,
                 alpha, mask);
  else
    k_glp_steer_sub<false><<<R, kThreads, 0, s>>>(reinterpret_cast<uint16_t*>(sub), dir, alpha, mask);
  CUDA_CHECK(cudaGetLastError());
}

void attn_fold(bf16* sub, const bf16* x, const float* post, const float* comb, const float* pre, bf16* mid, bf16* yraw,
               int R, const float* dir, const float* alpha, const int32_t* mask, cudaStream_t s, bool pdl) {
  if (R < 1) return;
  if (pdl)
    attn::launch(k_glp_attn_fold<true>, dim3(R), dim3(kThreads), 0, s, true, reinterpret_cast<uint16_t*>(sub),
                 reinterpret_cast<const uint16_t*>(x), post, comb, pre, reinterpret_cast<uint16_t*>(mid),
                 reinterpret_cast<uint16_t*>(yraw), dir, alpha, mask);
  else
    k_glp_attn_fold<false><<<R, kThreads, 0, s>>>(reinterpret_cast<uint16_t*>(sub),
                                                  reinterpret_cast<const uint16_t*>(x), post, comb, pre,
                                                  reinterpret_cast<uint16_t*>(mid), reinterpret_cast<uint16_t*>(yraw),
                                                  dir, alpha, mask);
  CUDA_CHECK(cudaGetLastError());
}

void ffn_post(bf16* x, const float* pre, bf16* yraw, int R, const float* dir, const float* alpha, bool mean_streams,
              const int32_t* mask, cudaStream_t s, bool pdl) {
  if (R < 1) return;
  if (mean_streams) {
    if (pdl)
      attn::launch(k_glp_ffn_post<true, true>, dim3(R), dim3(kThreads), 0, s, true, reinterpret_cast<uint16_t*>(x), pre,
                   reinterpret_cast<uint16_t*>(yraw), dir, alpha, mask);
    else
      k_glp_ffn_post<true, false><<<R, kThreads, 0, s>>>(reinterpret_cast<uint16_t*>(x), pre,
                                                         reinterpret_cast<uint16_t*>(yraw), dir, alpha, mask);
  } else {
    if (pdl)
      attn::launch(k_glp_ffn_post<false, true>, dim3(R), dim3(kThreads), 0, s, true, reinterpret_cast<uint16_t*>(x),
                   pre, reinterpret_cast<uint16_t*>(yraw), dir, alpha, mask);
    else
      k_glp_ffn_post<false, false><<<R, kThreads, 0, s>>>(reinterpret_cast<uint16_t*>(x), pre,
                                                          reinterpret_cast<uint16_t*>(yraw), dir, alpha, mask);
  }
  CUDA_CHECK(cudaGetLastError());
}

void hc_post_steer(const bf16* sub, const bf16* res, const float* post, const float* comb, bf16* out, int R,
                   const float* dir, const float* alpha, bool mean_streams, cudaStream_t s) {
  if (R < 1) return;
  if (mean_streams)
    k_glp_hc_post_steer<true><<<R, kThreads, 0, s>>>(reinterpret_cast<const uint16_t*>(sub),
                                                     reinterpret_cast<const uint16_t*>(res), post, comb,
                                                     reinterpret_cast<uint16_t*>(out), dir, alpha);
  else
    k_glp_hc_post_steer<false><<<R, kThreads, 0, s>>>(reinterpret_cast<const uint16_t*>(sub),
                                                      reinterpret_cast<const uint16_t*>(res), post, comb,
                                                      reinterpret_cast<uint16_t*>(out), dir, alpha);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace model::glp
