// Single-device W2 correctness probe. A CPU proxy supplies two synthetic peers.
// Capture all 20 FP32 posts before slot reuse and the final BF16 local output.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "comm/ring.h"
#include "common/check.h"
#include "kernels/dsk.h"

namespace {
constexpr int D = 5120, I = dsk::kInter, E = 384, bands = D / 256;
static_assert(comm::kSlots == 3 && comm::kRanks == 3 && I == 768);

struct Buffers {
  std::vector<void*> dev, host;
  template <typename T> T* allocate(size_t n, int value = 0) {
    T* p;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    CUDA_CHECK(cudaMemset(p, value, n * sizeof(T)));
    dev.push_back(p);
    return p;
  }
  template <typename T> T* upload(const std::vector<T>& v) {
    auto p = allocate<T>(v.size());
    CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
  }
  template <typename T> T* mapped(size_t n, T*& device_ptr) {
    T* p;
    CUDA_CHECK(cudaHostAlloc(&p, n * sizeof(T), cudaHostAllocMapped));
    CUDA_CHECK(cudaHostGetDevicePointer(&device_ptr, p, 0));
    std::memset(p, 0, n * sizeof(T));
    host.push_back(p);
    return p;
  }
  ~Buffers() {
    for (auto p : host) CUDA_CHECK(cudaFreeHost(p));
    for (auto p : dev) CUDA_CHECK(cudaFree(p));
  }
};

struct Proxy {
  comm::Flag *post[comm::kSlots], *wait[comm::kSlots][comm::kNumWait];
  uint8_t* slots[comm::kSlots][comm::kRanks];
  comm::DevChannel ch{};

  Proxy(Buffers& b, int rank, int q) {
    ch.rank = rank;
    ch.cap = comm::kRanks * q * 256 * sizeof(float);
    ch.seq = b.allocate<unsigned long long>(1);
    ch.ready = b.allocate<unsigned long long>(1);
    ch.arrive = b.allocate<unsigned>(1);
    ch.depart = b.allocate<unsigned>(1);
    for (int s = 0; s < comm::kSlots; ++s) {
      post[s] = b.mapped(1, ch.post[s]);
      for (int k = 0; k < comm::kNumWait; ++k) wait[s][k] = b.mapped(1, ch.wait[s][k]);
      for (int r = 0; r < comm::kRanks; ++r) slots[s][r] = b.mapped(ch.cap, ch.src[s][r]);
    }
  }

  void run(int stall_us, uint8_t* record) {
    using namespace std::chrono;
    const auto deadline = steady_clock::now() + seconds(60);
    for (uint64_t seq = 1; seq <= bands; ++seq) {
      const int s = seq % comm::kSlots;
      auto f = post[s];
      while (__atomic_load_n(&f->seq, __ATOMIC_ACQUIRE) != seq)
        if (steady_clock::now() > deadline) die("timeout waiting for band %d", int(seq));
      if (f->nbytes != ch.cap || f->op != comm::kOpReduceScatter) die("bad post %d", int(seq));
      std::memcpy(record + (seq - 1) * ch.cap, slots[s][ch.rank], ch.cap);
      // Change the peer contribution on every reuse, including the same slot three bands later.
      const size_t n = ch.cap / (comm::kRanks * sizeof(float));
      for (int r = 0; r < comm::kRanks; ++r)
        if (r != ch.rank)
          std::fill_n(reinterpret_cast<float*>(slots[s][r]) + ch.rank * n, n, (r + 1 + 3 * seq) / 1024.f);
      for (int k = 0; k < comm::kNumWait; ++k) {
        if (k == comm::kNumWait - 1 && stall_us && seq % 4 == 2) {
          std::this_thread::sleep_for(microseconds(stall_us));
          if (__atomic_load_n(&post[(s + 1) % comm::kSlots]->seq, __ATOMIC_ACQUIRE) >= seq + 1)
            die("next band posted before all four arrivals at %d", int(seq));
        }
        auto w = wait[s][k];
        __atomic_store_n(&w->nbytes, ch.cap, __ATOMIC_RELAXED);
        __atomic_store_n(&w->op, comm::kOpReduceScatter, __ATOMIC_RELAXED);
        __atomic_store_n(&w->seq, seq, __ATOMIC_RELEASE);
      }
    }
  }
};
}  // namespace

int main(int argc, char** argv) {
  if (argc != 5 && (argc != 6 || std::strcmp(argv[5], "--compact"))) die("usage: k3_dmr_test M rank stall_us output.bin [--compact]");
  const int m = std::atoi(argv[1]), rank = std::atoi(argv[2]), stall = std::atoi(argv[3]);
  if (m <= 2048 || m > 16384 || rank < 0 || rank >= comm::kRanks || stall < 0) die("invalid arguments");
  const int q = ((m + 2) / 3 + 7) & ~7;
  const bool ab = m == 3 * q && q >= 2048;
  CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));
  Buffers b;
  Proxy proxy(b, rank, q);
  const auto& ch = proxy.ch;
  if (!dsk::moe_down_p24a_dmr_can(ch, m, q)) die("DMR unavailable");

  std::mt19937 rng(419 + rank);
  dsk::MoeWeights w{};
  {
    // Each MXFP4 matrix has the same byte count. The random bytes are already tiled.
    std::vector<uint8_t> v(size_t(E) * I * D / 2);
    for (auto& x : v) x = rng();
    w.w1 = w.w2 = b.upload(v);
    std::reverse(v.begin(), v.end());
    w.w3 = b.upload(v);
  }
  {
    std::vector<uint8_t> v(size_t(E) * I * D / 32);
    for (auto& x : v) x = 119 + (rng() & 1);
    for (size_t i = 0; i < v.size(); i += 47 * 32) v[i] = 122;
    w.s1 = w.s3 = w.s2 = b.upload(v);
    for (bool down : {false, true}) {
      const int rows = down ? D : I, blocks = (down ? I : D) / 32;
      auto codes = b.allocate<uint32_t>(dsk::scale_code_words(E, rows, blocks));
      int base;
      size_t raw;
      dsk::scale_code(w.s2, E, rows, blocks, codes, &base, 0, &raw);
      if (argc == 6) {
        auto* packed = dsk::compact_scale(w.s2, E, codes, base, raw, 0,
                                          down ? dsk::ScaleMatrix::down : dsk::ScaleMatrix::up);
        b.dev.push_back(packed);
        if (down) w.s2 = packed;
        else w.s1 = w.s3 = packed;
      }
      const dsk::ScaleCode scales{codes, base * 0x01010101u, argc == 6};
      if (down) w.c2 = scales;
      else w.c1 = w.c3 = scales;
    }
  }
  w.sh_w1 = w.sh_w3 = w.sh_w2 = b.allocate<uint8_t>(I * D, 0x38);
  w.sh_s1 = w.sh_s3 = w.sh_s2 = b.allocate<uint8_t>(I * D / 1024, 119);
  std::vector<uint8_t> x(size_t(m) * D);
  for (auto& a : x) a = 0x30 + (rng() & 15);
  std::vector<int> ids(m * 6);
  std::mt19937 routes(9);
  for (int i = 0; i < m; ++i) {
    int start = routes() % (i % 5 ? E : 16);
    for (int k = 0; k < 6; ++k) ids[6 * i + k] = (start + 53 * k) % E;
  }
  auto xq = b.upload(x), xs = b.allocate<uint8_t>(x.size() / 32, 124);
  auto idx = b.upload(ids);
  auto wts = b.upload(std::vector<float>(ids.size(), 0.25f));
  auto ws = b.allocate<uint8_t>(dsk::moe_prefill_workspace_bytes(m, E), 0xff);
  auto y = b.allocate<__nv_bfloat16>(size_t(q) * D, 0xff);
  cudaStream_t st, cs;
  CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));
  CUDA_CHECK(cudaDeviceSynchronize());
  dsk::MoePCfg cfg;
  cfg.phases = 1 | 2 | 4;
  cfg.hq_perm = true;
  dsk::moe_prefill(xq, xs, m, idx, wts, E, w, ws, nullptr, st, cfg);
  CUDA_CHECK(cudaStreamSynchronize(st));
  const size_t wire = size_t(bands) * ch.cap, local = size_t(q) * D * 2;
  std::vector<uint8_t> record(wire + local);
  std::thread responder([&] { proxy.run(stall, record.data()); });
  if (!dsk::moe_down_p24a_dmr(ch, ws, m, E, q, w, y, D, st, cs, 2, ab, cfg.hq_perm))
    die("DMR declined");
  CUDA_CHECK(cudaStreamSynchronize(st));
  responder.join();
  unsigned long long last;
  CUDA_CHECK(cudaMemcpy(&last, ch.seq, sizeof(last), cudaMemcpyDeviceToHost));
  if (last != bands) die("wrong final sequence");
  CUDA_CHECK(cudaMemcpy(record.data() + wire, y, local, cudaMemcpyDeviceToHost));
  for (size_t j = wire; j < record.size(); j += 2) {
    uint16_t word;
    std::memcpy(&word, record.data() + j, 2);
    if ((word & 0x7f80) == 0x7f80) die("non-finite BF16 output at byte %zu", j - wire);
  }
  for (int i = 0; i < bands; ++i) {
    auto p = record.data() + size_t(i) * ch.cap;
    for (size_t j = size_t(m) * 1024; j < ch.cap; ++j)
      if (p[j]) die("nonzero padding at band %d", i);
  }
  FILE* out = std::fopen(argv[4], "wb");
  if (!out || std::fwrite(record.data(), 1, record.size(), out) != record.size() || std::fclose(out))
    die("failed to write capture");
  CUDA_CHECK(cudaStreamDestroy(st));
  CUDA_CHECK(cudaStreamDestroy(cs));
  std::printf("M=%d rank=%d AB=%d stall_us=%d captured %zu FP32 bytes and %zu BF16 bytes\n",
              m, rank, int(ab), stall, wire, local);
}
