#include "weights/loader.h"

#include <cuda_runtime.h>

#include <atomic>
#include <thread>

#include "weights/io.h"

namespace dsw {

ScaleMode compact_scales() {
  const char* v = std::getenv("DSGB10_COMPACT_SCALES");
  if (!v || !std::strcmp(v, "0")) return ScaleMode::off;
  if (!std::strcmp(v, "up")) return ScaleMode::up;
  if (!std::strcmp(v, "1")) return ScaleMode::all;
  die("DSGB10_COMPACT_SCALES must be 0, up or 1");
}

void WeightFile::release_scales(uint64_t expected_bytes) {
  if (!scales_ || expected_bytes != scale_bytes_) die("%s: incomplete scale conversion", path_.c_str());
  CUDA_CHECK(cudaFree(scales_));
  scales_ = nullptr;
  scale_bytes_ = 0;
  for (auto& t : tensors_)
    if (t.temporary_scale) t.data = nullptr;
}

WeightFile::WeightFile(const std::string& path, int rank, int world) : path_(path) {
  fd_ = open_or_die(path, O_RDONLY | O_DIRECT);
  uint64_t fsize = file_size_of(fd_);
  AlignedBuf hb(sizeof(Header));
  pread_all(fd_, hb.p, sizeof(Header), 0);
  std::memcpy(&header_, hb.p, sizeof(Header));
  const Header& h = header_;
  if (std::memcmp(h.magic, kMagic, 8) != 0) die("%s: not a dsw file", path.c_str());
  if (h.version < kMinVersion || h.version > kVersion || h.header_bytes != sizeof(Header) ||
      h.toc_entry_bytes != sizeof(TocEntry) || h.alignment != kAlign || h.file_bytes != fsize ||
      h.data_offset + h.data_bytes != fsize || h.data_offset % kAlign ||
      h.n_tensors * sizeof(TocEntry) > h.data_offset - h.toc_offset)
    die("%s: bad header (version %u, %llu bytes)", path.c_str(), h.version, (unsigned long long)fsize);
  if (rank >= 0) {
    const std::string why = rank_mismatch(h, uint32_t(rank), uint32_t(world));
    if (!why.empty()) die("%s: %s (a weight file serves only the rank it was cut for)", path.c_str(), why.c_str());
  }
  uint64_t toc_padded = h.data_offset - h.toc_offset;
  AlignedBuf tb(toc_padded);
  pread_all(fd_, tb.p, toc_padded, h.toc_offset);
  if (crc32c(tb.p, h.n_tensors * sizeof(TocEntry)) != h.toc_crc32c) die("%s: TOC CRC mismatch", path.c_str());
  auto* toc = reinterpret_cast<const TocEntry*>(tb.p);
  tensors_.resize(h.n_tensors);
  for (uint32_t i = 0; i < h.n_tensors; i++) {
    const TocEntry& e = toc[i];
    DeviceTensor& t = tensors_[i];
    t.name.assign(e.name, strnlen(e.name, sizeof e.name));
    t.dtype = DType(e.dtype);
    if (e.layout > uint32_t(Layout::L3) || (h.version < 2 && e.layout != 0)) die("%s: bad layout %u", e.name, e.layout);
    t.layout = Layout(e.layout);
    t.ndim = int(e.ndim);
    for (uint32_t d = 0; d < e.ndim && d < 4; d++) t.shape[d] = int64_t(e.shape[d]);
    t.bytes = e.bytes;
    t.file_offset = e.offset;
    t.offset = e.offset - h.data_offset;
    t.crc32c = e.crc32c;
    if (h.version >= 3) {
      t.slice_start = e.slice_start;
      t.slice_len = e.slice_len;
    }
    if (e.offset < h.data_offset || e.offset % kAlign || e.offset + e.bytes > fsize) die("%s: bad extent", e.name);
    if (!index_.emplace(t.name, i).second) die("%s: tensor %s twice", path.c_str(), e.name);
  }
}

WeightFile::~WeightFile() {
  if (arena_) cudaFree(arena_);
  if (scales_) cudaFree(scales_);
  if (fd_ >= 0) ::close(fd_);
}

const DeviceTensor* WeightFile::find(const std::string& name) const {
  auto it = index_.find(name);
  return it == index_.end() ? nullptr : &tensors_[it->second];
}

const DeviceTensor& WeightFile::operator[](const std::string& name) const {
  const DeviceTensor* t = find(name);
  if (!t) die("%s: no tensor %s", path_.c_str(), name.c_str());
  if (!t->data) die("%s: tensor %s is not loaded", path_.c_str(), name.c_str());
  return *t;
}

void WeightFile::read_checked(const std::string& name, void* dst, size_t capacity) const {
  const auto* t = find(name);
  if (!t || !dst || reinterpret_cast<uintptr_t>(dst) % kAlign || align_up(t->bytes) > capacity)
    die("%s: invalid aligned tensor read: %s", path_.c_str(), name.c_str());
  pread_all(fd_, dst, align_up(t->bytes), t->file_offset);
  if (crc32c(dst, t->bytes) != t->crc32c) die("%s: %s CRC mismatch", path_.c_str(), name.c_str());
}

LoadStats WeightFile::load(const LoadOptions& opt) {
  if (arena_) die("%s: already loaded", path_.c_str());
  const uint64_t chunk = align_up(opt.chunk);

  // The chosen tensors are packed in file order within each allocation.
  // Coalesce only extents adjacent both on disk and in the same allocation.
  struct Job {
    uint64_t file, arena, len;
    bool temporary;
  };
  std::vector<Job> ext, jobs;
  std::vector<size_t> chosen;
  uint64_t total = 0;
  if (opt.split_main_scales != ScaleMode::off && (header_.version != 3 || header_.world != 3))
    die("%s: split scales require a K3 v3 rank file", path_.c_str());
  for (size_t i = 0; i < tensors_.size(); i++) {
    DeviceTensor& t = tensors_[i];
    if (opt.select && !opt.select(t)) continue;
    const uint64_t padded = align_up(t.bytes);
    if (opt.limit && total + padded > opt.limit) break;
    const bool tmp = opt.split_main_scales != ScaleMode::off && t.name.starts_with("layers.") &&
                     (t.name.ends_with(".ffn.experts.w1.scale") || t.name.ends_with(".ffn.experts.w3.scale") ||
                      (opt.split_main_scales == ScaleMode::all && t.name.ends_with(".ffn.experts.w2.scale")));
    if (tmp && (t.layout != Layout::L3 || t.dtype != DType::F8_E8M0 || t.ndim != 3 || t.bytes != padded))
      die("%s: unexpected K3 scale layout for %s", path_.c_str(), t.name.c_str());
    t.temporary_scale = tmp;
    uint64_t& used = tmp ? scale_bytes_ : arena_bytes_;
    t.offset = used;
    chosen.push_back(i);
    if (!ext.empty() && ext.back().temporary == tmp && ext.back().file + ext.back().len == t.file_offset)
      ext.back().len += padded;
    else ext.push_back({t.file_offset, used, padded, tmp});
    used += padded;
    total += padded;
  }
  if (!arena_bytes_) die("%s: no permanent tensor selected", path_.c_str());
  if (opt.split_main_scales != ScaleMode::off && !scale_bytes_) die("%s: no main scales selected", path_.c_str());
  for (auto& x : ext)
    for (uint64_t o = 0; o < x.len; o += chunk) jobs.push_back({x.file + o, x.arena + o, std::min(chunk, x.len - o), x.temporary});
  CUDA_CHECK(cudaMalloc(&arena_, arena_bytes_));
  if (scale_bytes_) CUDA_CHECK(cudaMalloc(&scales_, scale_bytes_));
  auto base = [&](bool tmp) { return static_cast<uint8_t*>(tmp ? scales_ : arena_); };

  double t0 = now_s();
  std::atomic<size_t> next{0};
  auto worker = [&]() {
    void* buf[2];
    cudaEvent_t ev[2];
    cudaStream_t st;
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    for (int b = 0; b < 2; b++) {
      CUDA_CHECK(cudaHostAlloc(&buf[b], chunk, cudaHostAllocDefault));
      CUDA_CHECK(cudaEventCreateWithFlags(&ev[b], cudaEventDisableTiming));
    }
    bool pending[2] = {false, false};
    int cur = 0;
    for (size_t k; (k = next.fetch_add(1)) < jobs.size();) {
      const Job& j = jobs[k];
      if (pending[cur]) CUDA_CHECK(cudaEventSynchronize(ev[cur]));
      pread_all(fd_, buf[cur], j.len, j.file);
      CUDA_CHECK(cudaMemcpyAsync(base(j.temporary) + j.arena, buf[cur], j.len, cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaEventRecord(ev[cur], st));
      pending[cur] = true;
      cur ^= 1;
    }
    CUDA_CHECK(cudaStreamSynchronize(st));
    for (int b = 0; b < 2; b++) {
      CUDA_CHECK(cudaFreeHost(buf[b]));
      CUDA_CHECK(cudaEventDestroy(ev[b]));
    }
    CUDA_CHECK(cudaStreamDestroy(st));
  };
  std::vector<std::thread> pool;
  for (int t = 0; t < std::max(1, opt.threads); t++) pool.emplace_back(worker);
  for (auto& t : pool) t.join();

  LoadStats s;
  s.bytes = total;
  s.seconds = now_s() - t0;
  s.gbps = total / s.seconds / 1e9;
  for (size_t i : chosen) tensors_[i].data = base(tensors_[i].temporary_scale) + tensors_[i].offset;

  if (opt.verify_crc) {
    double t1 = now_s();
    void* host;
    CUDA_CHECK(cudaHostAlloc(&host, chunk, cudaHostAllocDefault));
    for (auto& t : tensors_) {
      if (!t.data) continue;
      uint32_t crc = 0;
      for (uint64_t o = 0; o < t.bytes; o += chunk) {
        uint64_t n = std::min(chunk, t.bytes - o);
        CUDA_CHECK(cudaMemcpy(host, static_cast<uint8_t*>(t.data) + o, n, cudaMemcpyDeviceToHost));
        crc = crc32c(host, n, crc);
      }
      if (crc != t.crc32c) die("%s: %s CRC mismatch after load", path_.c_str(), t.name.c_str());
    }
    CUDA_CHECK(cudaFreeHost(host));
    s.verify_seconds = now_s() - t1;
  }
  return s;
}

}  // namespace dsw
