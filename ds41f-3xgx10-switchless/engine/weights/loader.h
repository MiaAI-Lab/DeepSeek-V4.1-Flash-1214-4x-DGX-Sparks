// Loading a rank's weight file into a device arena and an optional temporary scale slab: O_DIRECT reads by several threads into pinned
// staging buffers (two per thread), each copied to the device while the next is read. Reads format
// versions 1 through 3; DeviceTensor::layout says how each tensor's bytes are arranged (dsw.h).
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "weights/dsw.h"

namespace dsw {

// Strictly opt-in. Only the model binder can consume this temporary split allocation.
enum class ScaleMode { off, up, all };
ScaleMode compact_scales();

struct DeviceTensor {
  std::string name;
  DType dtype = DType::F32;
  Layout layout = Layout::Natural;
  int ndim = 0;
  int64_t shape[4] = {0, 0, 0, 0};  // natural (logical) shape, whatever the layout
  uint64_t bytes = 0;
  uint64_t file_offset = 0;  // absolute, in the file
  uint64_t offset = 0;       // in the arena, once loaded
  uint32_t crc32c = 0;
  uint32_t slice_start = 0;  // v3+: start index along sliced dim (or segment)
  uint32_t slice_len = 0;    // v3+: slice length along sliced dim (0 = full/replicated)
  void* data = nullptr;  // device pointer, nullptr until loaded (or not selected / released)
  bool temporary_scale = false;  // offset refers to the separate raw-scale slab
};

struct LoadOptions {
  int threads = 4;               // concurrent O_DIRECT reads
  uint64_t chunk = 64ull << 20;  // bytes per read
  uint64_t limit = 0;            // stop once the arena would exceed this many bytes (tests); 0 = no limit
  bool verify_crc = false;       // afterwards copy every loaded tensor back and check its CRC
  // load only the tensors this accepts (in file order, packed into a smaller arena); empty = all
  std::function<bool(const DeviceTensor&)> select;
  ScaleMode split_main_scales = ScaleMode::off;  // K3 L3 main routed experts
};

struct LoadStats {
  uint64_t bytes = 0;
  double seconds = 0, gbps = 0;      // streaming file -> device
  double verify_seconds = 0;         // when verify_crc
};

class WeightFile {
 public:
  // Reads and validates the header and TOC; with rank >= 0, also that the file is rank `rank` of `world`'s
  // (dsw::rank_mismatch), dying with the path and both ranks if not.
  explicit WeightFile(const std::string& path, int rank = -1, int world = 0);
  ~WeightFile();
  WeightFile(const WeightFile&) = delete;
  WeightFile& operator=(const WeightFile&) = delete;

  LoadStats load(const LoadOptions& opt = {});  // allocates the arena and streams the data in

  const DeviceTensor& operator[](const std::string& name) const;  // dies if missing or not loaded
  const DeviceTensor* find(const std::string& name) const;        // nullptr if missing
  const std::vector<DeviceTensor>& tensors() const { return tensors_; }
  const Header& header() const { return header_; }
  void* arena() const { return arena_; }
  uint64_t arena_bytes() const { return arena_bytes_; }
  uint64_t scale_bytes() const { return scale_bytes_; }
  // Call only after every scale has been losslessly encoded, checked and rebound.
  void release_scales(uint64_t expected_bytes);
  // CPU census before device allocation. The destination must be kAlign-aligned.
  void read_checked(const std::string& name, void* dst, size_t capacity) const;

 private:
  std::string path_;
  int fd_ = -1;
  Header header_{};
  std::vector<DeviceTensor> tensors_;
  std::unordered_map<std::string, size_t> index_;
  void* arena_ = nullptr;
  uint64_t arena_bytes_ = 0;
  void* scales_ = nullptr;
  uint64_t scale_bytes_ = 0;
};

}  // namespace dsw
