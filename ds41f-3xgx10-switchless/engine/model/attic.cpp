#include "model/attic.h"

#include <dlfcn.h>
#include <errno.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace model::attic {
namespace {

constexpr const char* kDefaultSock = "/run/spark-attic/attic.sock";
constexpr const char* kDefaultKeyFile = "/etc/spark-attic/key";
constexpr size_t kKeyMax = 127;
constexpr size_t kReplyMax = 4096;

// Minimal CUDA driver ABI declarations (loaded dynamically from libcuda.so.1).
constexpr int kCuMemAllocPinned = 1;
constexpr int kCuMemLocDevice = 1;
constexpr int kCuMemHandleNone = 0;
constexpr int kCuMemHandlePosixFd = 1;
constexpr int kCuMemAccessRW = 3;
constexpr int kCuMemGranMin = 0;

struct CuMemLocation {
  int type;
  int id;
};
struct CuMemAllocProp {
  int type;
  int requestedHandleTypes;
  CuMemLocation location;
  void* win32HandleMetaData;
  unsigned char allocFlags[8];
};
struct CuMemAccessDesc {
  CuMemLocation location;
  int flags;
};

struct CudaVmm {
  using FnGran = int (*)(size_t*, const CuMemAllocProp*, int);
  using FnImport = int (*)(uint64_t*, void*, int);
  using FnCreate = int (*)(uint64_t*, size_t, const CuMemAllocProp*, uint64_t);
  using FnReserve = int (*)(uint64_t*, size_t, size_t, uint64_t, uint64_t);
  using FnMap = int (*)(uint64_t, size_t, size_t, uint64_t, uint64_t);
  using FnSetAccess = int (*)(uint64_t, size_t, const CuMemAccessDesc*, size_t);
  using FnUnmap = int (*)(uint64_t, size_t);
  using FnFree = int (*)(uint64_t, size_t);
  using FnRelease = int (*)(uint64_t);
  using FnErrName = int (*)(int, const char**);

  void* lib = nullptr;
  FnGran gran = nullptr;
  FnImport import_fd = nullptr;
  FnCreate create = nullptr;
  FnReserve reserve = nullptr;
  FnMap map = nullptr;
  FnSetAccess set_access = nullptr;
  FnUnmap unmap = nullptr;
  FnFree addr_free = nullptr;
  FnRelease release = nullptr;
  FnErrName err_name = nullptr;

  bool ok() const { return lib && gran && import_fd && create && reserve && map && set_access && unmap && addr_free && release; }

  std::string err(const char* what, int rc) const {
    const char* name = nullptr;
    if (err_name) err_name(rc, &name);
    char buf[128];
    std::snprintf(buf, sizeof buf, "%s: %s (%d)", what, name ? name : "CUDA_ERROR", rc);
    return buf;
  }
};

const CudaVmm& vmm() {
  static CudaVmm api = [] {
    CudaVmm c;
    const char* path = std::getenv("SPARK_ATTIC_LIBCUDA");
    c.lib = dlopen(path && *path ? path : "libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!c.lib) return c;
    c.gran = reinterpret_cast<CudaVmm::FnGran>(dlsym(c.lib, "cuMemGetAllocationGranularity"));
    c.import_fd = reinterpret_cast<CudaVmm::FnImport>(dlsym(c.lib, "cuMemImportFromShareableHandle"));
    c.create = reinterpret_cast<CudaVmm::FnCreate>(dlsym(c.lib, "cuMemCreate"));
    c.reserve = reinterpret_cast<CudaVmm::FnReserve>(dlsym(c.lib, "cuMemAddressReserve"));
    c.map = reinterpret_cast<CudaVmm::FnMap>(dlsym(c.lib, "cuMemMap"));
    c.set_access = reinterpret_cast<CudaVmm::FnSetAccess>(dlsym(c.lib, "cuMemSetAccess"));
    c.unmap = reinterpret_cast<CudaVmm::FnUnmap>(dlsym(c.lib, "cuMemUnmap"));
    c.addr_free = reinterpret_cast<CudaVmm::FnFree>(dlsym(c.lib, "cuMemAddressFree"));
    c.release = reinterpret_cast<CudaVmm::FnRelease>(dlsym(c.lib, "cuMemRelease"));
    c.err_name = reinterpret_cast<CudaVmm::FnErrName>(dlsym(c.lib, "cuGetErrorName"));
    return c;
  }();
  return api;
}

bool key_ok(const std::string& k) {
  if (k.empty() || k.size() > kKeyMax) return false;
  for (unsigned char c : k)
    if (c < 0x21 || c > 0x7E || c == '"' || c == '\\') return false;
  return true;
}

struct Settings {
  std::string sock;
  std::string key;
  int timeout_ms = 5000;
};

bool load_settings(Settings& out, std::string* why) {
  const char* en = std::getenv("SPARK_ATTIC");
  if (en && (std::strcmp(en, "0") == 0 || std::strcmp(en, "off") == 0 || std::strcmp(en, "false") == 0)) {
    if (why) *why = "disabled (SPARK_ATTIC=0)";
    return false;
  }
  const char* sock = std::getenv("SPARK_ATTIC_SOCK");
  out.sock = (sock && *sock) ? sock : kDefaultSock;
  if (const char* k = std::getenv("SPARK_ATTIC_KEY"); k && *k) {
    out.key = k;
  } else {
    const char* kf = std::getenv("SPARK_ATTIC_KEY_FILE");
    std::string path = (kf && *kf) ? kf : kDefaultKeyFile;
    std::ifstream f(path);
    if (!f) {
      if (why) *why = "key file unreadable (" + path + ")";
      return false;
    }
    std::string line;
    std::getline(f, line);
    while (!line.empty() && std::isspace((unsigned char)line.back())) line.pop_back();
    size_t i = 0;
    while (i < line.size() && std::isspace((unsigned char)line[i])) ++i;
    out.key = line.substr(i);
  }
  if (!key_ok(out.key)) {
    if (why) *why = "invalid attic key";
    return false;
  }
  if (const char* t = std::getenv("SPARK_ATTIC_TIMEOUT_MS"); t && *t) {
    int v = std::atoi(t);
    if (v > 0) out.timeout_ms = v;
  }
  return true;
}

int connect_attic(const Settings& s, std::string* why) {
  int fd = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
  if (fd < 0) {
    if (why) *why = std::string("socket: ") + std::strerror(errno);
    return -1;
  }
  struct timeval tv{};
  tv.tv_sec = s.timeout_ms / 1000;
  tv.tv_usec = (s.timeout_ms % 1000) * 1000;
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);

  struct sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  if (s.sock.size() >= sizeof(addr.sun_path)) {
    ::close(fd);
    if (why) *why = "socket path too long";
    return -1;
  }
  std::memcpy(addr.sun_path, s.sock.c_str(), s.sock.size() + 1);
  if (::connect(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof addr) < 0) {
    int e = errno;
    ::close(fd);
    if (why) *why = "connect " + s.sock + ": " + std::strerror(e);
    return -1;
  }
  return fd;
}

bool ask(int sock, const std::string& req, std::string& reply, int* out_fd, std::string* why) {
  if (out_fd) *out_fd = -1;
  ssize_t wn = ::send(sock, req.data(), req.size(), MSG_NOSIGNAL);
  if (wn != (ssize_t)req.size()) {
    if (why) *why = std::string("send: ") + std::strerror(errno);
    return false;
  }
  char buf[kReplyMax];
  struct iovec iov{buf, sizeof buf};
  union {
    struct cmsghdr hdr;
    char bytes[CMSG_SPACE(sizeof(int))];
  } ctrl{};
  struct msghdr msg{};
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;
  msg.msg_control = ctrl.bytes;
  msg.msg_controllen = sizeof ctrl.bytes;
  ssize_t rn = ::recvmsg(sock, &msg, MSG_CMSG_CLOEXEC);
  if (rn <= 0) {
    if (why) *why = rn == 0 ? "atticd closed connection" : (std::string("recvmsg: ") + std::strerror(errno));
    return false;
  }
  int recvd_fd = -1;
  for (struct cmsghdr* c = CMSG_FIRSTHDR(&msg); c; c = CMSG_NXTHDR(&msg, c)) {
    if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS && c->cmsg_len >= CMSG_LEN(sizeof(int))) {
      std::memcpy(&recvd_fd, CMSG_DATA(c), sizeof(int));
    }
  }
  if (msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) {
    if (recvd_fd >= 0) ::close(recvd_fd);
    if (why) *why = "atticd reply truncated";
    return false;
  }
  reply.assign(buf, (size_t)rn);
  if (reply.find("\"ok\":true") == std::string::npos && reply.find("\"ok\": true") == std::string::npos) {
    if (recvd_fd >= 0) ::close(recvd_fd);
    if (why) *why = "atticd refused: " + reply;
    return false;
  }
  if (out_fd) {
    if (recvd_fd < 0) {
      if (why) *why = "atticd sent no fd with alloc reply";
      return false;
    }
    *out_fd = recvd_fd;
  } else if (recvd_fd >= 0) {
    ::close(recvd_fd);
  }
  return true;
}

bool json_u64(const std::string& json, const char* field, uint64_t& out) {
  std::string pat = std::string("\"") + field + "\"";
  size_t p = json.find(pat);
  if (p == std::string::npos) return false;
  p = json.find(':', p + pat.size());
  if (p == std::string::npos) return false;
  ++p;
  while (p < json.size() && std::isspace((unsigned char)json[p])) ++p;
  if (p >= json.size() || !std::isdigit((unsigned char)json[p])) return false;
  char* end = nullptr;
  out = std::strtoull(json.c_str() + p, &end, 10);
  return end != json.c_str() + p;
}

}  // namespace

size_t probe_largest(std::string* why) {
  Settings s;
  if (!load_settings(s, why)) return 0;
  if (!vmm().ok()) {
    if (why) *why = "libcuda.so.1 VMM symbols unavailable";
    return 0;
  }
  int sock = connect_attic(s, why);
  if (sock < 0) return 0;
  std::string reply;
  bool ok = ask(sock, "{\"key\":\"" + s.key + "\",\"op\":\"info\"}", reply, nullptr, why);
  ::close(sock);
  if (!ok) return 0;
  uint64_t largest = 0;
  if (!json_u64(reply, "largest", largest)) {
    if (why) *why = "atticd info missing largest";
    return 0;
  }
  return (size_t)(largest / kSlice * kSlice);
}

Pool::~Pool() { release(); }

void Pool::release() {
  const CudaVmm& c = vmm();
  if (va_ && c.ok()) {
    if (attic_ > 0) c.unmap(va_, attic_);
    if (total_ > attic_) c.unmap(va_ + attic_, total_ - attic_);
    c.addr_free(va_, total_);
  }
  va_ = 0;
  if (h_attic_ && c.ok()) c.release(h_attic_);
  if (h_sys_ && c.ok()) c.release(h_sys_);
  h_attic_ = h_sys_ = 0;
  total_ = attic_ = 0;
  if (sock_ >= 0) {
    ::close(sock_);
    sock_ = -1;
  }
}

bool Pool::reserve(size_t total_bytes, size_t attic_bytes, std::string* why) {
  release();
  total_bytes = total_bytes / kSlice * kSlice;
  attic_bytes = std::min(total_bytes, attic_bytes / kSlice * kSlice);
  if (total_bytes == 0 || attic_bytes == 0) {
    if (why) *why = "zero size";
    return false;
  }
  const CudaVmm& c = vmm();
  if (!c.ok()) {
    if (why) *why = "libcuda.so.1 VMM unavailable";
    return false;
  }
  Settings s;
  if (!load_settings(s, why)) return false;

  int sock = connect_attic(s, why);
  if (sock < 0) return false;

  char req[256];
  std::snprintf(req, sizeof req, "{\"key\":\"%s\",\"op\":\"alloc\",\"size\":%llu}", s.key.c_str(),
                (unsigned long long)attic_bytes);
  std::string reply;
  int dmabuf_fd = -1;
  if (!ask(sock, req, reply, &dmabuf_fd, why)) {
    ::close(sock);
    return false;
  }
  uint64_t got_size = 0;
  if (!json_u64(reply, "size", got_size) || got_size != attic_bytes) {
    ::close(dmabuf_fd);
    ::close(sock);
    if (why) *why = "atticd returned unexpected slice size";
    return false;
  }

  uint64_t h_attic = 0;
  int rc = c.import_fd(&h_attic, reinterpret_cast<void*>(static_cast<uintptr_t>(dmabuf_fd)), kCuMemHandlePosixFd);
  ::close(dmabuf_fd);
  if (rc != 0) {
    ::close(sock);
    if (why) *why = c.err("cuMemImportFromShareableHandle", rc);
    return false;
  }

  const size_t sys_bytes = total_bytes - attic_bytes;
  uint64_t h_sys = 0;
  if (sys_bytes > 0) {
    CuMemAllocProp prop{};
    prop.type = kCuMemAllocPinned;
    prop.requestedHandleTypes = kCuMemHandleNone;
    prop.location = {kCuMemLocDevice, 0};
    rc = c.create(&h_sys, sys_bytes, &prop, 0);
    if (rc != 0) {
      c.release(h_attic);
      ::close(sock);
      if (why) *why = c.err("cuMemCreate", rc);
      return false;
    }
  }

  uint64_t va = 0;
  rc = c.reserve(&va, total_bytes, kSlice, 0, 0);
  if (rc != 0) {
    if (h_sys) c.release(h_sys);
    c.release(h_attic);
    ::close(sock);
    if (why) *why = c.err("cuMemAddressReserve", rc);
    return false;
  }

  rc = c.map(va, attic_bytes, 0, h_attic, 0);
  if (rc != 0) {
    c.addr_free(va, total_bytes);
    if (h_sys) c.release(h_sys);
    c.release(h_attic);
    ::close(sock);
    if (why) *why = c.err("cuMemMap(attic)", rc);
    return false;
  }
  if (sys_bytes > 0) {
    rc = c.map(va + attic_bytes, sys_bytes, 0, h_sys, 0);
    if (rc != 0) {
      c.unmap(va, attic_bytes);
      c.addr_free(va, total_bytes);
      c.release(h_sys);
      c.release(h_attic);
      ::close(sock);
      if (why) *why = c.err("cuMemMap(sys)", rc);
      return false;
    }
  }

  CuMemAccessDesc acc{};
  acc.location = {kCuMemLocDevice, 0};
  acc.flags = kCuMemAccessRW;
  rc = c.set_access(va, total_bytes, &acc, 1);
  if (rc != 0) {
    if (sys_bytes > 0) c.unmap(va + attic_bytes, sys_bytes);
    c.unmap(va, attic_bytes);
    c.addr_free(va, total_bytes);
    if (h_sys) c.release(h_sys);
    c.release(h_attic);
    ::close(sock);
    if (why) *why = c.err("cuMemSetAccess", rc);
    return false;
  }

  sock_ = sock;
  va_ = va;
  h_attic_ = h_attic;
  h_sys_ = h_sys;
  total_ = total_bytes;
  attic_ = attic_bytes;
  return true;
}

}  // namespace model::attic
