// K3 exact scale test. Run once with defaults and again with
// DSGB10_PF_TMA=0 DSGB10_MOE_UP_PRED=0. An optional rank file checks the
// split loader and device CRCs without loading an entire checkpoint.
#include <algorithm>
#include <cmath>
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "comm/ring.h"
#include "kernels/dsk.h"
#include "weights/loader.h"

namespace {
constexpr int E = 64, I = dsk::kInter, D = 5120, M = 2048;
constexpr size_t raw_bytes = (size_t)E * I * D / 32;
static_assert(I == 768);

struct Device {
  std::vector<void*> alloc;
  ~Device() {
    for (void* ptr : alloc) CUDA_CHECK(cudaFree(ptr));
  }
  template <typename T>
  T* make(size_t n, unsigned char fill = 0) {
    T* p;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    alloc.push_back(p);
    CUDA_CHECK(cudaMemset(p, fill, n * sizeof(T)));
    return p;
  }
  template <typename T>
  T* copy(const std::vector<T>& x) {
    auto p = make<T>(x.size());
    CUDA_CHECK(cudaMemcpy(p, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
  }
};

// 0: only pair groups. 1: exercise all 80 positions across different tiles,
// including the speculative first batches at p0=0,20,40,60 and flag boundaries.
// 2: every group flagged, distinct data in the exception words.
void encode(Device& dev, int mode, const uint8_t*& raw, const uint8_t*& packed,
            dsk::ScaleCode& standard, dsk::ScaleCode& compact,
            dsk::ScaleMatrix matrix = dsk::ScaleMatrix::up) {
  const bool down = matrix == dsk::ScaleMatrix::down;
  const int rows = down ? D : I, blocks = (down ? I : D) / 32;
  std::vector<uint8_t> scales(raw_bytes);
  std::mt19937 r(731 + mode);
  size_t expected = 0;
  for (size_t i = 0; i < scales.size(); ++i) scales[i] = 119 + (r() & 1);
  for (size_t i = 0; i < scales.size() / 32; ++i)
    if (mode == 2 || (mode == 1 && (i % 47 == 0 || i + 1 == scales.size() / 32))) {
      scales[i * 32 + (i % 32)] = 121 + (i % 3);
      ++expected;
    }
  raw = dev.copy(scales);
  const size_t words = dsk::scale_code_words(E, rows, blocks);
  auto code = dev.make<uint32_t>(words);
  auto original = dev.make<uint32_t>(words);
  int base;
  size_t n;
  dsk::scale_code(raw, E, rows, blocks, code, &base, 0, &n);
  if (n != expected || base != 119) die("unexpected pair or raw group count: %d, %zu", base, n);
  CUDA_CHECK(cudaMemcpy(original, code, words * 4, cudaMemcpyDeviceToDevice));
  auto exceptions = dsk::compact_scale(raw, E, code, base, n, 0, matrix);
  dev.alloc.push_back(exceptions);
  if (mode == 1) {
    // Group zero is flagged. Corrupt its index and check the fail-closed path
    // without allowing a bad address to reach a GEMM.
    uint32_t saved;
    CUDA_CHECK(cudaMemcpy(&saved, code, 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemset(code, 0xff, 4));
    if (dsk::check_compact_scale(raw, E, code, base, exceptions, n, 0, matrix) != 8)
      die("out-of-range exception index went undetected");
    CUDA_CHECK(cudaMemcpy(code, &saved, 4, cudaMemcpyHostToDevice));
  }
  packed = exceptions;
  standard = {original, base * 0x01010101u};
  compact = {code, base * 0x01010101u, true};
}

void synthetic() {
  Device dev;
  std::mt19937 r(419);
  dsk::MoeWeights a{};
  std::vector<uint8_t> values(raw_bytes * 16);
  for (auto& x : values) x = r();
  a.w1 = dev.copy(values);
  std::reverse(values.begin(), values.end());
  a.w3 = dev.copy(values);
  a.w2 = a.w1;
  a.sh_w1 = a.sh_w3 = a.sh_w2 = dev.make<uint8_t>(I * D, 0x38);
  a.sh_s1 = a.sh_s3 = a.sh_s2 = dev.make<uint8_t>(I * D / 1024, 115);
  dsk::MoeWeights b = a;
  encode(dev, 1, a.s2, b.s2, a.c2, b.c2, dsk::ScaleMatrix::down);
  encode(dev, 1, a.s1, b.s1, a.c1, b.c1);
  encode(dev, 2, a.s3, b.s3, a.c3, b.c3);
  std::vector<uint8_t> host_x(M * D);
  for (auto& x : host_x) x = 0x30 + (r() & 15);
  auto xq = dev.copy(host_x);
  auto xs = dev.make<uint8_t>(M * D / 32, 124);
  std::vector<int> ids(M * 6);
  for (size_t i = 0; i < ids.size(); ++i) ids[i] = (i * 11 + 9) % E;
  auto idx = dev.copy(ids);
  auto wts = dev.copy(std::vector<float>(ids.size(), 0.25f));
  auto ws = dev.make<uint8_t>(std::max({dsk::moe_workspace_bytes(), dsk::moe_rows_workspace_bytes(),
                                        dsk::moe_prefill_workspace_bytes(M, E)}));
  auto y0 = dev.make<float>(M * D), y1 = dev.make<float>(M * D);
  auto check = [&](const char* name, int m, auto run) {
    CUDA_CHECK(cudaMemset(y0, 0xff, m * D * 4));
    CUDA_CHECK(cudaMemset(y1, 0, m * D * 4));
    run(a, y0);
    run(b, y1);
    std::vector<float> f0(m * D), f1(m * D);
    CUDA_CHECK(cudaMemcpy(f0.data(), y0, m * D * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(f1.data(), y1, m * D * 4, cudaMemcpyDeviceToHost));
    size_t nonzero = 0;
    for (int i = 0; i < m * D; ++i) {
      if (!std::isfinite(f0[i]) || std::memcmp(&f0[i], &f1[i], 4)) die("%s M=%d word=%d mismatch", name, m, i);
      nonzero += f0[i] != 0.f;
    }
    if (!nonzero) die("%s M=%d all outputs zero", name, m);
  };
  for (int m : {1, 3, 7, 8, 9, 15, 16}) {
    dsk::MoeCfg cfg{};
    cfg.down = 2;
    cfg.compact = true;
    check("decode", m, [&](auto& w, float* y) { dsk::moe(xq, xs, m, idx, wts, w, ws, y, cfg, 0); });
  }
  // DSpark sends the same three expert IDs twice. Check the optimized
  // single-fold path, including scale exceptions, against uncoded down=4.
  std::vector<int> picks(16 * 6);
  std::vector<uint8_t> down_scales(raw_bytes);
  for (auto& x : down_scales) x = 119 + (r() % 10 == 0 ? 2 : r() % 2);
  auto draft = a;
  draft.s2 = dev.copy(down_scales);
  draft.c2 = {};
  auto coded = draft;
  auto codes = dev.make<uint32_t>(dsk::scale_code_words(E, D, I / 32));
  int base;
  dsk::scale_code(draft.s2, E, D, I / 32, codes, &base, 0);
  coded.c2 = {codes, base * 0x01010101u};
  for (int stride : {0, 3}) {
    for (int i = 0; i < 16 * 6; ++i) picks[i] = stride * (i / 6) + i % 3;
    auto picks_d = dev.copy(picks);
    for (int m : {3, 4, 5, 6, 7, 10, 12, 14, 15, 16}) {
      dsk::MoeCfg cfg{};
      dsk::moe(xq, xs, m, picks_d, wts, draft, ws, y0, cfg, 0);
      cfg.down = 2;
      cfg.compact3 = true;
      dsk::moe(xq, xs, m, picks_d, wts, coded, ws, y1, cfg, 0);
      std::vector<float> u(m * D), v(m * D);
      CUDA_CHECK(cudaMemcpy(u.data(), y0, m * D * 4, cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(v.data(), y1, m * D * 4, cudaMemcpyDeviceToHost));
      if (std::memcmp(u.data(), v.data(), u.size() * 4) ||
          !std::all_of(u.begin(), u.end(), [](float x) { return std::isfinite(x); }))
        die("DSpark top-3 mismatch, M=%d stride=%d", m, stride);
    }
  }
  auto gl = dev.make<float>(16 * E);
  auto bias = dev.make<float>(E);
  auto routes = dev.make<dsk::RouteUnion>(1);
  for (int m : {3, 9, 16}) {
    dsk::MoeCfg cfg{};
    cfg.down = 2;
    check("fused router", m, [&](auto& w, float* y) {
      dsk::moe_routed(xq, xs, m, gl, bias, E, 1.5f, w, ws, y, cfg, 0);
    });
    cfg.compact = true;
    cfg.route_u = routes;
    dsk::router_topk_union(gl, bias, m, E, idx, wts, routes, 1.5f, 0);
    check("router union", m, [&](auto& w, float* y) { dsk::moe(xq, xs, m, idx, wts, w, ws, y, cfg, 0); });
  }
  for (int m : {17, 31, 32, 33, 64})
    for (int gq : {2, 4})
      check("wide", m, [&](auto& w, float* y) { dsk::moe_rows(xq, xs, m, idx, wts, w, ws, y, 0, gq); });
  dsk::PrefillTuning t{};
  t.upf = 1;
  dsk::prefill_tuning(t);
  for (int m : {1, 16, 17, 65, 128, 256, M})
    check("prefill", m, [&](auto& w, float* y) { dsk::moe_prefill(xq, xs, m, idx, wts, E, w, ws, y, 0); });
  // Bit-exact parity of m16 down (dgrp=10) vs m64 down_p (dgrp=0) on compact scales with exact cap==M workspace.
  for (int m : {1, 16, 17, 65, 128}) {
    auto ws_exact = dev.make<uint8_t>(dsk::moe_prefill_workspace_bytes(m, E));
    auto run_grp = [&](int dgrp, float* y) {
      dsk::PrefillTuning tg{};
      tg.dgrp = dgrp;
      dsk::prefill_tuning(tg);
      dsk::moe_prefill(xq, xs, m, idx, wts, E, b, ws_exact, y, 0);
    };
    CUDA_CHECK(cudaMemset(y0, 0xff, m * D * 4));
    CUDA_CHECK(cudaMemset(y1, 0, m * D * 4));
    run_grp(0, y0);
    run_grp(10, y1);
    std::vector<float> f0(m * D), f1(m * D);
    CUDA_CHECK(cudaMemcpy(f0.data(), y0, m * D * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(f1.data(), y1, m * D * 4, cudaMemcpyDeviceToHost));
    if (std::memcmp(f0.data(), f1.data(), f0.size() * 4) != 0) die("m16 vs m64 prefill mismatch at M=%d", m);
  }
  dsk::prefill_tuning(t);
  // Force more than four raw groups per W2 tile, including all late loads.
  encode(dev, 2, a.s2, b.s2, a.c2, b.c2, dsk::ScaleMatrix::down);
  for (int m : {1, 7, 9, 16})
    check("all raw W2", m, [&](auto& w, float* y) { dsk::moe(xq, xs, m, idx, wts, w, ws, y, {}, 0); });
  check("all raw W2 wide", 33, [&](auto& w, float* y) { dsk::moe_rows(xq, xs, 33, idx, wts, w, ws, y, 0); });
  check("all raw W2 prefill", M, [&](auto& w, float* y) { dsk::moe_prefill(xq, xs, M, idx, wts, E, w, ws, y, 0); });
  encode(dev, 0, a.s2, b.s2, a.c2, b.c2, dsk::ScaleMatrix::down);
  // Exercise zero exceptions through consumers too, after the sparse/all-raw pair.
  encode(dev, 0, a.s1, b.s1, a.c1, b.c1);
  encode(dev, 0, a.s3, b.s3, a.c3, b.c3);
  check("no exceptions", 7, [&](auto& w, float* y) { dsk::moe(xq, xs, 7, idx, wts, w, ws, y, {}, 0); });
  check("no exceptions wide", 32, [&](auto& w, float* y) { dsk::moe_rows(xq, xs, 32, idx, wts, w, ws, y, 0); });
  check("no exceptions prefill", M, [&](auto& w, float* y) { dsk::moe_prefill(xq, xs, M, idx, wts, E, w, ws, y, 0); });
  std::puts("compact scales: all words equal (decode / wide / prefill)");
}

// Negative host tests must abort before any CUDA operation or device read.
template <typename Fn>
void expect_rejection(Fn run) {
  const pid_t child = fork();
  if (child < 0) die("fork failed");
  if (!child) {
    std::signal(SIGABRT, [](int) { _exit(42); });
    run();
    _exit(0);
  }
  int status = 0;
  if (waitpid(child, &status, 0) != child || !WIFEXITED(status) || WEXITSTATUS(status) != 42)
    die("expected a fail-closed rejection");
}

void host_guards() {
  unsetenv("DSGB10_COMPACT_SCALES");
  if (dsw::compact_scales() != dsw::ScaleMode::off || dsk::compact_up({})) die("default changed");
  setenv("DSGB10_COMPACT_SCALES", "0", 1);
  if (dsw::compact_scales() != dsw::ScaleMode::off) die("explicit off");
  setenv("DSGB10_COMPACT_SCALES", "up", 1);
  if (dsw::compact_scales() != dsw::ScaleMode::up) die("up only");
  setenv("DSGB10_COMPACT_SCALES", "1", 1);
  if (dsw::compact_scales() != dsw::ScaleMode::all) die("explicit on");
  expect_rejection([] {
    setenv("DSGB10_COMPACT_SCALES", "auto", 1);
    dsw::compact_scales();
  });
  dsk::MoeWeights w{};
  w.c1.indexed_exceptions = true;
  expect_rejection([&] { dsk::compact_up(w); });
  w.c3.indexed_exceptions = true;
  expect_rejection([&] { dsk::compact_up(w); });
  uint32_t code = 0;
  std::vector<uint8_t> scratch(std::max(dsk::moe_rows_workspace_bytes(), dsk::moe_workspace_bytes()));
  auto* group = scratch.data();
  w.c1.code = w.c3.code = &code;
  w.s1 = w.s3 = group;
  if (!dsk::compact_up(w)) die("missing compact dispatch");
  auto broken = w;
  broken.c2.indexed_exceptions = true;
  expect_rejection([&] {
    dsk::MoePCfg cfg;
    cfg.phases = 8;
    dsk::moe_prefill(nullptr, nullptr, 64, nullptr, nullptr, E, broken, group, nullptr, 0, cfg);
  });
  broken.s2 = group;
  expect_rejection([&] {
    dsk::moe_down_p24a_dmr({}, group, 7680, E, 2560, broken, nullptr, D, 0, 0, 2);
  });
  expect_rejection([&] {
    dsk::moe_rows(nullptr, nullptr, 17, nullptr, nullptr, w, group, nullptr, 0, 16);
  });
  for (int m : {1, 9}) {
    expect_rejection([&] {
      dsk::MoeCfg cfg;
      cfg.up = 1;
      cfg.up16 = 0;
      dsk::moe(nullptr, nullptr, m, nullptr, nullptr, w, group, nullptr, cfg, 0);
    });
  }
  std::puts("compact scales: opt-in and dispatch guards passed");
}

// Optional CPU preflight before reserving GPU memory. Reproduce the encoder's
// pair selection and count exact exceptions across all 120 K3 scale tensors.
size_t census(const uint8_t* s, size_t n) {
  size_t h[256] = {};
  for (size_t i = 0; i < n; ++i) ++h[s[i]];
  int base = int(std::max_element(h, h + 256) - h);
  if (base && h[base - 1] > (base < 255 ? h[base + 1] : 0)) --base;
  size_t groups = 0;
  for (size_t i = 0; i < n; i += 32) {
    bool raw = false;
    for (int j = 0; j < 32; ++j) raw |= unsigned(s[i + j] - base) > 1;
    groups += raw;
  }
  return std::max<size_t>(groups, 1) * 32;
}

void census_file(const char* path) {
  dsw::WeightFile wf(path);
  if (wf.header().version != 3 || wf.header().world != 3) die("expected a K3 v3 rank file");
  constexpr size_t bytes = 384ull * I * D / 32;
  auto* buf = static_cast<uint8_t*>(std::aligned_alloc(dsw::kAlign, bytes));
  size_t packed = 0;
  for (int layer = 0; layer < 40; ++layer) {
    for (auto* suffix : {"w1.scale", "w2.scale", "w3.scale"}) {
      auto t = wf.find("layers." + std::to_string(layer) + ".ffn.experts." + suffix);
      if (!t || t->bytes != bytes || t->layout != dsw::Layout::L3 || t->dtype != dsw::DType::F8_E8M0)
        die("invalid scale in layer %d", layer);
      wf.read_checked(t->name, buf, bytes);
      packed += census(buf, bytes);
    }
  }
  std::free(buf);
  std::printf("rank %u: 120 scale CRCs passed, %.2f MiB exceptions, %.2f MiB net before allocator overhead\n",
              wf.header().rank, packed / 1048576., (120 * bytes - packed) / 1048576.);
}

void loader(const char* path) {
  dsw::WeightFile wf(path);
  dsw::LoadOptions o;
  o.split_main_scales = dsw::ScaleMode::all;
  o.verify_crc = true;
  o.select = [](const auto& t) { return t.name == "layers.0.ffn.gate.weight" ||
      (t.name.starts_with("layers.0.ffn.experts.") && t.name.ends_with(".scale")); };
  o.chunk = 7 << 20;
  const auto s = wf.load(o);
  auto gate = wf["layers.0.ffn.gate.weight"];
  if (s.bytes != (135ull << 20) + gate.bytes || wf.arena_bytes() != gate.bytes || wf.scale_bytes() != 135ull << 20)
    die("unexpected K3 layer slab sizes");
  wf.release_scales(135ull << 20);
  if (wf.scale_bytes() || wf[gate.name].data != gate.data ||
      wf.find("layers.0.ffn.experts.w1.scale")->data || wf.find("layers.0.ffn.experts.w2.scale")->data ||
      wf.find("layers.0.ffn.experts.w3.scale")->data)
    die("scale slab lifetime");
  std::puts("compact scales: split loader, CRCs and release passed");
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && !std::strcmp(argv[1], "--host")) {
    host_guards();
    uint8_t s[96];
    for (int i = 0; i < 96; ++i) s[i] = 120 + i % 2;
    if (census(s, sizeof s) != 32) die("empty exception census");
    s[0] = 0, s[95] = 255;
    if (census(s, sizeof s) != 64) die("boundary group census");
    return 0;
  }
  if (argc == 3 && !std::strcmp(argv[1], "--census")) {
    census_file(argv[2]);
    return 0;
  }
  if (argc == 2) loader(argv[1]);
  else if (argc != 1) die("usage: compact_up_test [--host | --census K3.dsw | K3.dsw]");
  synthetic();
}
