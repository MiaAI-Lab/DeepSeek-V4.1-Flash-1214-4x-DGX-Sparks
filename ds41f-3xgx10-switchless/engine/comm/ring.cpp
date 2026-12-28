// Collectives for the K3 mesh: bootstrap, RDMA setup and the proxy thread (see ring.h).
#include "comm/ring.h"

#include <arpa/inet.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sched.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "comm/peers.h"
#include "comm/segments.h"
#include "common/check.h"

#define CU_CHECK(x)                                                         \
  do {                                                                      \
    CUresult r_ = (x);                                                      \
    if (r_ != CUDA_SUCCESS) {                                               \
      const char* s_ = "?";                                                 \
      cuGetErrorString(r_, &s_);                                            \
      die("%s:%d: %s: %s", __FILE__, __LINE__, #x, s_);                     \
    }                                                                       \
  } while (0)

namespace comm {
namespace {

// Flags per buffer set, one cache line each. A/B: domain 0 and domain 1 direct writes from each neighbour.
enum FlagIdx { kFromPrevA, kFromPrevB, kFromNextA, kFromNextB, kPost, kFlagsPerParity = 8 };

// Byte offsets inside the region; identical on every rank, so remote address = peer base + offset.
struct Layout {
  size_t cap = 0, send[kSlots], from_prev[kSlots], from_next[kSlots], flags = 0, total = 0;
  size_t flag(int p, int k) const { return flags + (size_t)(p * kFlagsPerParity + k) * sizeof(Flag); }
};

Layout make_layout(size_t cap) {
  Layout L;
  L.cap = (cap + 4095) & ~size_t(4095);
  for (int p = 0; p < kSlots; p++) {
    L.send[p] = (0 * kSlots + p) * L.cap;
    L.from_prev[p] = (1 * kSlots + p) * L.cap;
    L.from_next[p] = (2 * kSlots + p) * L.cap;
  }
  L.flags = kRanks * kSlots * L.cap;
  L.total = L.flags + kSlots * kFlagsPerParity * sizeof(Flag);
  return L;
}

struct PeerInfo {
  uint32_t qpn, psn, rkey, pad;
  uint64_t base;
  uint8_t gid[16];
};

// One RC queue pair to one neighbour on one PCI domain, with the region registered on its device.
struct Link {
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  ibv_cq* cq = nullptr;
  ibv_qp* qp = nullptr;
  ibv_mr* mr = nullptr;
  ibv_mtu mtu = IBV_MTU_4096;
  PeerInfo me{}, peer{};
  int gid_index = -1;  // this device's index of the link's RoCE v2 GID (find_gid)
  uint32_t max_inline = 0;
  int unsignaled = 0;
};

constexpr uint64_t kWrStat = 3;  // high byte of the work request ID for timed chains

// ---------------------------------------------------------------- TCP bootstrap

int tcp_listen(const char* ip, int port) {
  int s = socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (inet_pton(AF_INET, ip, &a.sin_addr) != 1) die("bad address %s", ip);
  if (bind(s, (sockaddr*)&a, sizeof a)) die("bind %s:%d: %s", ip, port, strerror(errno));
  if (listen(s, 4)) die("listen: %s", strerror(errno));
  return s;
}

int tcp_connect(const char* ip, int port, int timeout_s) {
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (inet_pton(AF_INET, ip, &a.sin_addr) != 1) die("bad address %s", ip);
  auto t0 = std::chrono::steady_clock::now();
  for (;;) {
    int s = socket(AF_INET, SOCK_STREAM, 0);
    if (!connect(s, (sockaddr*)&a, sizeof a)) {
      int one = 1;
      setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
      return s;
    }
    close(s);
    if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(timeout_s))
      die("connect %s:%d: %s", ip, port, strerror(errno));
    usleep(100 * 1000);
  }
}

int tcp_accept(int ls, int timeout_s) {
  pollfd pf{ls, POLLIN, 0};
  int r = poll(&pf, 1, timeout_s * 1000);
  if (r == 0) die("comm: the previous rank did not connect within %d s", timeout_s);
  if (r < 0) die("poll: %s", strerror(errno));
  int c = accept(ls, nullptr, nullptr);
  if (c < 0) die("accept: %s", strerror(errno));
  int one = 1;
  setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  return c;
}

void send_all(int fd, const void* p, size_t n) {
  const char* c = (const char*)p;
  while (n) {
    ssize_t w = write(fd, c, n);
    if (w <= 0) die("socket write: %s", strerror(errno));
    c += w;
    n -= w;
  }
}

void recv_all(int fd, void* p, size_t n) {
  char* c = (char*)p;
  while (n) {
    ssize_t r = read(fd, c, n);
    if (r <= 0) die("socket read: %s", r ? strerror(errno) : "peer closed");
    c += r;
    n -= r;
  }
}

// ---------------------------------------------------------------- RDMA setup

// The GID as text: a RoCE v2 GID of an IPv4 address (::ffff:a.b.c.d) as that address.
std::string gid_text(const uint8_t* g) {
  static const uint8_t v4[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
  char s[INET6_ADDRSTRLEN] = "?";
  if (!memcmp(g, v4, 12)) inet_ntop(AF_INET, g + 12, s, sizeof s);
  else inet_ntop(AF_INET6, g, s, sizeof s);
  return s;
}

// The index of `want`, an IPv4-mapped address, among the device's RoCE v2 GIDs (port 1): `pref`, the
// fleet's GID_INDEX, when that entry is it, else the first entry that is, or -1. The address is what the
// fleet file pins; the index is the kernel's and can move (docs/ring.md), and it is only used on this
// side (sgid_index): the peer gets the GID itself.
int find_gid(ibv_context* ctx, int pref, const uint8_t* want, int tbl_len, ibv_gid* out) {
  auto is = [&](int i) {
    ibv_gid_entry e{};
    const int rc = ibv_query_gid_ex(ctx, 1, i, &e, 0);
    if (rc == ENODATA) return false;  // an empty entry
    if (rc) die("comm: %s port 1: query_gid_ex(%d): %s", ibv_get_device_name(ctx->device), i, strerror(rc));
    if (e.gid_type != IBV_GID_TYPE_ROCE_V2 || memcmp(e.gid.raw, want, 16)) return false;
    memcpy(out->raw, e.gid.raw, 16);
    return true;
  };
  if (pref < tbl_len && is(pref)) return pref;
  for (int i = 0; i < tbl_len; i++)
    if (i != pref && is(i)) return i;
  return -1;
}

// The link's device must carry the fleet's address for it (`key`=`ip`) as a RoCE v2 GID, at the fleet's
// GID index or, if that entry is something else, at another (find_gid, with a note): a check that the
// fleet file describes this box, before anything waits on a neighbour.
void open_link(Link& L, const char* devname, int gid_index, const std::string& ip, const std::string& key,
               const std::string& fleet_file, void* region, size_t bytes, uint32_t psn) {
  int n = 0;
  ibv_device** list = ibv_get_device_list(&n);
  for (int i = 0; i < n && !L.ctx; i++)
    if (!strcmp(ibv_get_device_name(list[i]), devname)) L.ctx = ibv_open_device(list[i]);
  ibv_free_device_list(list);
  if (!L.ctx) die("RDMA device %s not found", devname);
  L.pd = ibv_alloc_pd(L.ctx);
  L.cq = ibv_create_cq(L.ctx, 4096, nullptr, nullptr, 0);
  if (!L.pd || !L.cq) die("%s: pd/cq", devname);
  ibv_qp_init_attr qia{};
  qia.send_cq = L.cq;
  qia.recv_cq = L.cq;
  qia.qp_type = IBV_QPT_RC;
  qia.sq_sig_all = 0;
  qia.cap.max_send_wr = 2048;
  qia.cap.max_recv_wr = 1;
  qia.cap.max_send_sge = 1;
  qia.cap.max_recv_sge = 1;
  qia.cap.max_inline_data = 256;
  L.qp = ibv_create_qp(L.pd, &qia);
  if (!L.qp) die("%s: create_qp: %s", devname, strerror(errno));
  L.max_inline = qia.cap.max_inline_data;
  ibv_qp_attr at{};
  at.qp_state = IBV_QPS_INIT;
  at.pkey_index = 0;
  at.port_num = 1;
  at.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
  if (ibv_modify_qp(L.qp, &at, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS))
    die("%s: qp init", devname);
  // No relaxed ordering: a flag written after its data must not become visible first.
  L.mr = ibv_reg_mr(L.pd, region, bytes, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
  if (!L.mr) die("%s: ibv_reg_mr(%zu bytes): %s", devname, bytes, strerror(errno));
  ibv_port_attr pa{};
  if (ibv_query_port(L.ctx, 1, &pa)) die("%s: query_port", devname);
  L.mtu = pa.active_mtu;
  uint8_t want[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
  if (inet_pton(AF_INET, ip.c_str(), want + 12) != 1)
    die("comm: %s: %s=%s is not an IPv4 address", fleet_file.c_str(), key.c_str(), ip.c_str());
  ibv_gid gid;
  L.gid_index = find_gid(L.ctx, gid_index, want, pa.gid_tbl_len, &gid);
  char host[256] = {0};
  gethostname(host, sizeof host - 1);
  if (L.gid_index < 0) {
    std::string at = "no entry";  // what GID_INDEX holds, if anything, for the message
    ibv_gid_entry e{};
    if (gid_index < pa.gid_tbl_len && !ibv_query_gid_ex(L.ctx, 1, gid_index, &e, 0))
      at = gid_text(e.gid.raw) + (e.gid_type == IBV_GID_TYPE_ROCE_V2 ? " (RoCE v2)" : " (not RoCE v2)");
    die("comm: on %s, %s port 1 has no RoCE v2 GID for %s, the fleet file %s's %s (GID_INDEX=%d holds %s; "
        "table size %d): this box's link is not addressed as the fleet file says, or this is not that rank's box",
        host, devname, ip.c_str(), fleet_file.c_str(), key.c_str(), gid_index, at.c_str(), pa.gid_tbl_len);
  }
  if (L.gid_index != gid_index)
    std::fprintf(stderr, "comm: on %s, %s's RoCE v2 GID %s (%s) is at index %d, not GID_INDEX=%d: using %d\n",
                 host, devname, ip.c_str(), key.c_str(), L.gid_index, gid_index, L.gid_index);
  L.me.qpn = L.qp->qp_num;
  L.me.psn = psn & 0xffffff;
  L.me.rkey = L.mr->rkey;
  L.me.base = (uint64_t)region;
  memcpy(L.me.gid, gid.raw, 16);
}

void connect_link(Link& L, const char* devname) {
  ibv_qp_attr at{};
  at.qp_state = IBV_QPS_RTR;
  at.path_mtu = L.mtu;
  at.dest_qp_num = L.peer.qpn;
  at.rq_psn = L.peer.psn;
  at.max_dest_rd_atomic = 1;
  at.min_rnr_timer = 12;
  at.ah_attr.is_global = 1;
  memcpy(at.ah_attr.grh.dgid.raw, L.peer.gid, 16);
  at.ah_attr.grh.sgid_index = L.gid_index;
  at.ah_attr.grh.hop_limit = 1;
  at.ah_attr.port_num = 1;
  if (ibv_modify_qp(L.qp, &at,
                    IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                        IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER))
    die("%s: qp rtr: %s", devname, strerror(errno));
  memset(&at, 0, sizeof at);
  at.qp_state = IBV_QPS_RTS;
  at.timeout = 14;
  at.retry_cnt = 7;
  at.rnr_retry = 7;
  at.sq_psn = L.me.psn;
  at.max_rd_atomic = 1;
  if (ibv_modify_qp(L.qp, &at,
                    IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                        IBV_QP_MAX_QP_RD_ATOMIC))
    die("%s: qp rts: %s", devname, strerror(errno));
}

void close_link(Link& L) {
  if (L.qp) ibv_destroy_qp(L.qp);
  if (L.mr) ibv_dereg_mr(L.mr);
  if (L.cq) ibv_destroy_cq(L.cq);
  if (L.pd) ibv_dealloc_pd(L.pd);
  if (L.ctx) ibv_close_device(L.ctx);
  L = Link{};
}

// ---------------------------------------------------------------- host region

// cuMemCreate on the host NUMA node, mapped for the GPU and the CPU at one address: GPU reads run
// at full DRAM speed (cudaHostAlloc memory reads ~25 % slower, micro/hostmem.cu) and the NIC can
// register it.
struct HostRegion {
  void* ptr = nullptr;
  size_t size = 0;
  CUmemGenericAllocationHandle handle = 0;
};

HostRegion alloc_region(size_t bytes) {
  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  prop.location.id = 0;
  size_t gran = 0;
  CU_CHECK(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  HostRegion R;
  R.size = (bytes + gran - 1) / gran * gran;
  CU_CHECK(cuMemCreate(&R.handle, R.size, &prop, 0));
  CUdeviceptr va = 0;
  CU_CHECK(cuMemAddressReserve(&va, R.size, gran, 0, 0));
  CU_CHECK(cuMemMap(va, R.size, 0, R.handle, 0));
  CUmemAccessDesc acc[2]{};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  acc[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  acc[0].location.id = dev;
  acc[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  acc[1].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
  acc[1].location.id = 0;
  acc[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  CU_CHECK(cuMemSetAccess(va, R.size, acc, 2));
  R.ptr = (void*)va;
  memset(R.ptr, 0, R.size);
  return R;
}

void free_region(HostRegion& R) {
  if (!R.ptr) return;
  cuMemUnmap((CUdeviceptr)R.ptr, R.size);
  cuMemAddressFree((CUdeviceptr)R.ptr, R.size);
  cuMemRelease(R.handle);
  R = HostRegion{};
}

inline uint64_t now_ns() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC_RAW, &t);
  return t.tv_sec * 1000000000ull + t.tv_nsec;
}

inline uint64_t load_acquire(const uint64_t* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
inline uint32_t load_relaxed(const uint32_t* p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }
// Before handing data that another agent (GPU or NIC) wrote to the NIC: the flag load above is an
// acquire (LDAR); this also orders it against the doorbell for observers in the outer domain.
inline void io_fence() { asm volatile("dmb osh" ::: "memory"); }

}  // namespace

// ---------------------------------------------------------------- Ring

struct Ring::Impl {
  Options opt;
  const Fleet* F = nullptr;  // the fleet file (ring mode, or to find the rank)
  int rank = 0, next = 0, prev = 0;
  Layout L;
  HostRegion region;
  uint8_t* base = nullptr;
  Link to_next[kDomains], to_prev[kDomains];
  // statistics (Options::stats_s): proxy thread only
  int stats_s = 0;
  struct StatPend {
    uint64_t post_ns, sent_ns, first_arr, last_arr;
    uint32_t nbytes, op;
    int chains, cqes, got;
  } sp[16]{};
  struct StatBucket {
    uint64_t n, bytes, all_ns, sent_ns, lag_ns, gap_ns, early_ns, piped, laggard;
    uint64_t gh[4], gs_ns;  // gaps under 25 us / 100 us / 1 ms / longer, and the sum of those under 1 ms
  } sb[2][33]{};
  uint64_t stat_arrival = 1, stat_fin = 1, stat_prev_last = 0, stat_last_print = 0, stat_printed_n = 0, stat_n = 0;
  void stat_sig(ibv_send_wr& w, uint64_t seq) {
    if (!stats_s) return;
    w.send_flags |= IBV_SEND_SIGNALED;
    w.wr_id = (kWrStat << 56) | seq;
    sp[seq % 16].chains++;
  }
  void stat_step();
  void stat_print();
  int sock_next = -1, sock_prev = -1, sock_listen = -1;
  DevChannel dev{};
  unsigned long long* d_seq = nullptr;
  unsigned int* d_counters = nullptr;
  std::thread proxy;
  std::atomic<bool> stop{false};
  // Sampled at peer checks so even a failing main-thread read can report proxy progress.
  std::atomic<uint64_t> sampled_posted{0}, sampled_retries{0};
  // proxy state (proxy thread only, read racily by describe())
  uint64_t next_post = 1;
  ProxyStats st{};
  std::vector<TraceRec> tr;
  uint64_t next_arrival = 1;

  Flag* flag(int p, int k) { return (Flag*)(base + L.flag(p, k)); }

  void bootstrap();
  void proxy_loop();
  void check_peers();
  [[noreturn]] void leave(peers::Verdict v,
                          const char* how = "closed its socket (it or a rank beyond it left the ring)");
  peers::Side peer_side_of(const Link& l) const;
  void put(const void* p, size_t n);
  void get(void* p, size_t n);
  std::string describe();
  void post_chain(Link& l, ibv_send_wr* wrs, int n);
  int poll(Link& l);
  void post_direct(uint64_t seq, uint32_t n, uint32_t op);
  void loopback_loop();
};

int rank_from_hostname(const std::string& fleet_file) {
  char h[256] = {0};
  gethostname(h, sizeof h - 1);
  const Fleet& F = fleet(fleet_file);
  for (int r = 0; r < kRanks; r++)
    if (!F.rank[r].hostname.empty() && F.rank[r].hostname == h) return r;
  return -1;
}

Ring::Ring(const Options& o) : impl_(new Impl) {
  Impl& I = *impl_;
  I.opt = o;
  const bool net = o.mode == Options::kRing;
  if (net) {
    const char* cs = std::getenv("DSGB10_COMM_STATS");
    I.stats_s = o.stats_s >= 0 ? o.stats_s : (cs ? atoi(cs) : 0);
  }
  if (net || o.rank < 0) I.F = &fleet(o.fleet);
  if (o.rank >= kRanks) die("comm: rank %d, but the ring has %d", o.rank, kRanks);
  I.rank = o.rank >= 0 ? o.rank : rank_from_hostname(o.fleet);
  if (I.rank < 0) {
    char h[256] = {0};
    gethostname(h, sizeof h - 1);
    die("comm: this host, %s, is no RANK<r>_HOSTNAME in the fleet file %s (or pass --rank)", h, I.F->file.c_str());
  }
  I.next = peer_rank(I.rank, peers::kNext);
  I.prev = peer_rank(I.rank, peers::kPrev);
  CUDA_CHECK(cudaFree(nullptr));  // create the primary context the driver calls below use
  CU_CHECK(cuInit(0));
  I.L = make_layout(o.cap);
  I.region = alloc_region(I.L.total);
  I.base = (uint8_t*)I.region.ptr;
  if (net) {
    const Fleet& F = *I.F;
    const RankAddr& me = F.rank[I.rank];
    const std::string key = "RANK" + std::to_string(I.rank) + "_";
    std::random_device rd;
    for (int d = 0; d < kDomains; d++) {
      const std::string dd = std::to_string(d);
      open_link(I.to_next[d], me.next_dev[d].c_str(), F.gid_index, me.next_ip[d], key + "NEXT_IP" + dd, F.file,
                I.region.ptr, I.region.size, rd());
      open_link(I.to_prev[d], me.prev_dev[d].c_str(), F.gid_index, me.prev_ip[d], key + "PREV_IP" + dd, F.file,
                I.region.ptr, I.region.size, rd());
    }
    I.bootstrap();
    for (int d = 0; d < kDomains; d++) {
      connect_link(I.to_next[d], me.next_dev[d].c_str());
      connect_link(I.to_prev[d], me.prev_dev[d].c_str());
    }
  }
  CUDA_CHECK(cudaMalloc(&I.d_seq, 2 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMalloc(&I.d_counters, 2 * sizeof(unsigned int)));
  CUDA_CHECK(cudaMemset(I.d_seq, 0, 2 * sizeof(unsigned long long)));
  CUDA_CHECK(cudaMemset(I.d_counters, 0, 2 * sizeof(unsigned int)));

  DevChannel& D = I.dev;
  D.rank = I.rank;
  D.cap = (uint32_t)I.L.cap;
  for (int p = 0; p < kSlots; p++) {
    D.src[p][I.rank] = I.base + I.L.send[p];
    D.src[p][I.prev] = I.base + I.L.from_prev[p];
    D.src[p][I.next] = I.base + I.L.from_next[p];
    D.wait[p][kWaitPrevA] = I.flag(p, kFromPrevA);
    D.wait[p][kWaitPrevB] = I.flag(p, kFromPrevB);
    D.wait[p][kWaitNextA] = I.flag(p, kFromNextA);
    D.wait[p][kWaitNextB] = I.flag(p, kFromNextB);
    D.post[p] = I.flag(p, kPost);
  }
  D.seq = I.d_seq;
  D.ready = I.d_seq + 1;
  D.arrive = I.d_counters;
  D.depart = I.d_counters + 1;

  I.tr.assign(o.trace > 0 ? o.trace + 2 : 0, TraceRec{});
  // a barrier (every QP is ready to receive before anyone sends), the proxy, a barrier: peers::kUp
  for (const peers::Step s : peers::kUp) switch (s) {
    case peers::Step::kBarrier: barrier(); break;
    case peers::Step::kStartProxy:
      if (o.mode != Options::kLoopNone) I.proxy = std::thread([&I] {
        if (I.opt.proxy_cpu >= 0) {
          cpu_set_t cs;
          CPU_ZERO(&cs);
          CPU_SET(I.opt.proxy_cpu, &cs);
          pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
        }
        if (I.opt.mode == Options::kRing) I.proxy_loop();
        else I.loopback_loop();
      });
      break;
    default: die("comm: step %d is none of a ring's start", (int)s);
  }
  if (o.verbose)
    std::fprintf(stderr, "comm: K3 rank %d (%s) up, region %zu bytes, cap %zu, mtu %d (direct 1-hop full mesh)\n",
                 I.rank, I.F ? I.F->rank[I.rank].name.c_str() : "loop", I.region.size, I.L.cap,
                 net ? (128 << I.to_next[0].mtu) : 0);
  if (I.stats_s)
    std::fprintf(stderr, "comm: rank %d stats every %d s\n", I.rank, I.stats_s);
}

Ring::~Ring() {
  Impl& I = *impl_;
  // a barrier, the proxy stopped and joined, a barrier, and only then the sockets: peers::kDown
  for (const peers::Step s : peers::kDown) switch (s) {
    case peers::Step::kBarrier: barrier(); break;
    case peers::Step::kStopProxy: I.stop = true; break;
    case peers::Step::kJoinProxy:
      if (I.proxy.joinable()) I.proxy.join();
      break;
    case peers::Step::kClose:
      for (int d = 0; d < kDomains; d++) {
        close_link(I.to_next[d]);
        close_link(I.to_prev[d]);
      }
      free_region(I.region);
      cudaFree(I.d_seq);
      cudaFree(I.d_counters);
      if (I.sock_next >= 0) close(I.sock_next);
      if (I.sock_prev >= 0) close(I.sock_prev);
      if (I.sock_listen >= 0) close(I.sock_listen);
      break;
    default: die("comm: step %d is none of a ring's stop", (int)s);
  }
}

int Ring::rank() const { return impl_->rank; }
const DevChannel& Ring::dev() const { return impl_->dev; }
ProxyStats Ring::stats() const { return impl_->st; }
const TraceRec* Ring::trace() const { return impl_->tr.empty() ? nullptr : impl_->tr.data(); }

// Rank r listens on its address towards r-1 and connects to r+1's address towards r: both on the
// cable between them. The two sockets then carry the QP details for both domains.
void Ring::Impl::bootstrap() {
  sock_listen = tcp_listen(F->rank[rank].prev_ip[0].c_str(), opt.port);
  sock_next = tcp_connect(F->rank[next].prev_ip[0].c_str(), opt.port, opt.bootstrap_timeout_s);
  sock_prev = tcp_accept(sock_listen, opt.bootstrap_timeout_s);
  PeerInfo mine_next[kDomains], mine_prev[kDomains], theirs_next[kDomains], theirs_prev[kDomains];
  for (int d = 0; d < kDomains; d++) {
    mine_next[d] = to_next[d].me;
    mine_prev[d] = to_prev[d].me;
  }
  // Keep the original three-word opening frame. A pre-contract binary
  // rejects the tagged world before attempting a differently sized gather.
  constexpr int32_t protocol_world = 0x4b330100 | kRanks;
  int32_t hello[3] = {rank, (int32_t)L.cap, protocol_world}, got_n[3], got_p[3];
  send_all(sock_next, hello, sizeof hello);
  send_all(sock_prev, hello, sizeof hello);
  recv_all(sock_next, got_n, sizeof got_n);
  recv_all(sock_prev, got_p, sizeof got_p);
  if (got_n[0] != next || got_p[0] != prev) die("comm: ring order mismatch (%d, %d)", got_n[0], got_p[0]);
  if (got_n[1] != (int32_t)L.cap || got_p[1] != (int32_t)L.cap) die("comm: ranks disagree on cap");
  if (got_n[2] != protocol_world || got_p[2] != protocol_world) die("comm: protocol or world size mismatch");
  send_all(sock_next, mine_next, sizeof mine_next);
  send_all(sock_prev, mine_prev, sizeof mine_prev);
  recv_all(sock_next, theirs_next, sizeof theirs_next);
  recv_all(sock_prev, theirs_prev, sizeof theirs_prev);
  for (int d = 0; d < kDomains; d++) {
    to_next[d].peer = theirs_next[d];
    to_prev[d].peer = theirs_prev[d];
  }
}

// The main thread's writes (to the next rank) and reads (from the previous one) once the ring is up:
// barrier and allgather_host. A neighbour that has gone ends them as it ends the proxy's look (peers::lost:
// exit 3 and no core), and a read that waits sees it before that look does; they used to abort ("socket
// read: peer closed"), with a core where cores are written, and a write to die of SIGPIPE.
void Ring::Impl::put(const void* p, size_t n) {
  const char* c = (const char*)p;
  while (n) {
    ssize_t w = send(sock_next, c, n, MSG_NOSIGNAL);
    if (w < 0 && (errno == EPIPE || errno == ECONNRESET)) leave(peers::lost(peers::kNext));
    if (w <= 0) die("socket write: %s", strerror(errno));
    c += w;
    n -= w;
  }
}

void Ring::Impl::get(void* p, size_t n) {
  char* c = (char*)p;
  while (n) {
    ssize_t r = read(sock_prev, c, n);
    if (r == 0 || (r < 0 && errno == ECONNRESET)) leave(peers::lost(peers::kPrev));
    if (r < 0) die("socket read: %s", strerror(errno));
    c += r;
    n -= r;
  }
}

// Token twice round the ring: the first lap proves everyone arrived, the second releases them.
void Ring::barrier() {
  Impl& I = *impl_;
  if (I.opt.mode != Options::kRing) return;
  char t = 0;
  for (int lap = 0; lap < 2; lap++) {
    if (I.rank == 0) {
      I.put(&t, 1);
      I.get(&t, 1);
    } else {
      I.get(&t, 1);
      I.put(&t, 1);
    }
  }
}

void Ring::allgather_host(const void* mine, void* all, size_t n) {
  Impl& I = *impl_;
  if (I.opt.mode != Options::kRing) {
    for (int k = 0; k < kRanks; k++) memcpy((char*)all + k * n, mine, n);
    return;
  }
  if (n > 65536) die("allgather_host: %zu bytes is too large for the bootstrap sockets", n);
  char* a = (char*)all;
  memcpy(a + I.rank * n, mine, n);
  for (int step = 0; step < kRanks - 1; step++) {
    int out = (I.rank - step + kRanks) % kRanks, in = (I.rank - step - 1 + kRanks) % kRanks;
    I.put(a + out * n, n);
    I.get(a + in * n, n);
  }
}

std::string Ring::describe() const { return impl_->describe(); }

std::string Ring::Impl::describe() {
  Impl& I = *this;
  char b[1024];
  int o = snprintf(b, sizeof b, "rank %d proxy (K3 direct): next_post %lu posted %lu retries %lu\n",
                   I.rank, I.next_post, I.st.posted, I.st.post_retries);
  static const char* names[] = {"fromPrevA", "fromPrevB", "fromNextA", "fromNextB", "post"};
  for (int p = 0; p < kSlots && o < (int)sizeof b; p++) {
    o += snprintf(b + o, sizeof b - o, "  slot %d:", p);
    for (int k = 0; k <= kPost && o < (int)sizeof b; k++)
      o += snprintf(b + o, sizeof b - o, " %s=%lu", names[k], (unsigned long)I.flag(p, k)->seq);
    o += snprintf(b + o, sizeof b - o, "\n");
  }
  return b;
}

// ---------------------------------------------------------------- proxy

// The ring side (next or prev) of a direct K3 link.
peers::Side Ring::Impl::peer_side_of(const Link& l) const {
  for (int d = 0; d < kDomains; ++d)
    if (&to_prev[d] == &l) return peers::kPrev;
  return peers::kNext;
}

int Ring::Impl::poll(Link& l) {
  ibv_wc wc[16];
  int n = ibv_poll_cq(l.cq, 16, wc);
  if (n < 0) die("comm: poll_cq failed");
  for (int i = 0; i < n; i++) {
    // The NIC's retries ran out: the peer's box or the cable is gone, or its NIC stopped answering. No socket
    // closes then, so this is the first a rank hears of it. Leave as for a closed socket (status 3, no core),
    // since an abort writes a core that holds the remaining bootstrap sockets open meanwhile.
    if (wc[i].status == IBV_WC_RETRY_EXC_ERR || wc[i].status == IBV_WC_RNR_RETRY_EXC_ERR)
      leave(peers::lost(peer_side_of(l)),
            wc[i].status == IBV_WC_RETRY_EXC_ERR
                ? "does not answer on the fabric (transport retry counter exceeded)"
                : "does not answer on the fabric (receiver-not-ready retry counter exceeded)");
    if (wc[i].status != IBV_WC_SUCCESS)
      die("comm: rank %d work completion error %s (wr_id %lx)", rank, ibv_wc_status_str(wc[i].status),
          (unsigned long)wc[i].wr_id);
    uint64_t kind = wc[i].wr_id >> 56, seq = wc[i].wr_id & ((1ull << 56) - 1);
    if (kind == kWrStat) {
      StatPend& P = sp[seq % 16];
      if (++P.cqes == P.chains) P.sent_ns = now_ns();
    }
  }
  return n;
}

// A rank that exits, however it does (SIGKILL too), has its bootstrap sockets closed by its kernel, and
// its two neighbours see that here; nothing else tells them: a collective waits on the dead rank's flags
// for ever, and only a rank that writes to it gets a completion error. Both surviving ranks can leave
// as soon as they observe the closure, even outside a step when the step watchdog is idle. Only
// the closing of a socket counts, never time, so a long step, a long load and an idle ring are all the
// same to it; a clean stop closes no socket before every proxy has ended (~Ring's barriers). What to do
// with what the sockets show is peers.h's (tests/peers_model.cpp). It does not help where no socket
// closes: a rank that aborts where cores are written keeps its sockets open until the core is (then the
// step watchdog is what is left), and a box that loses power or a cable sends nothing, which an idle ring
// never notices (no watchdog is armed outside a step).
void Ring::Impl::check_peers() {
  sampled_posted.store(st.posted, std::memory_order_relaxed);
  sampled_retries.store(st.post_retries, std::memory_order_relaxed);
  const short ask = (short)((peers::kWatch & peers::kClosed ? POLLRDHUP : 0) | (peers::kWatch & peers::kData ? POLLIN : 0));
  pollfd pf[2] = {{sock_next, ask, 0}, {sock_prev, ask, 0}};
  if (::poll(pf, 2, 0) <= 0) return;
  const auto seen = [](short re) {
    return (re & (POLLRDHUP | POLLHUP | POLLERR) ? peers::kClosed : 0u) | (re & POLLIN ? peers::kData : 0u);
  };
  const peers::Verdict v = peers::check(seen(pf[0].revents), seen(pf[1].revents));
  if (v.gone != peers::kNone) leave(v);
}

// The exit for a neighbour's death: status 3 and no core (the fault is in another rank, and writing one
// would hold this rank's sockets open meanwhile). The neighbour named may itself have left for a rank
// beyond it. Propagate first, even if stderr is locked or full.
void Ring::Impl::leave(peers::Verdict v, const char* how) {
  constexpr int grace_us = 200000;
  static std::atomic<bool> leaving{false};
  if (leaving.exchange(true)) {  // shutdown may have woken this thread's read
    usleep(grace_us);
    _exit(3);
  }
  if (v.shut) {  // the neighbours hear of it now, not after this process is torn down
    shutdown(sock_next, SHUT_RDWR);
    shutdown(sock_prev, SHUT_RDWR);
  }

  // Even a lone caller must exit if the diagnostic write blocks. Only arm this on fatal exit.
  struct sigaction sa{};
  sa.sa_handler = [](int) { _exit(3); };
  sigemptyset(&sa.sa_mask);
  sigset_t alarm_mask;
  sigemptyset(&alarm_mask);
  sigaddset(&alarm_mask, SIGALRM);
  itimerval timer{};
  timer.it_value.tv_usec = grace_us;
  if (sigaction(SIGALRM, &sa, nullptr) || sigaction(SIGPIPE, &sa, nullptr) ||
      pthread_sigmask(SIG_UNBLOCK, &alarm_mask, nullptr) || setitimer(ITIMER_REAL, &timer, nullptr))
    _exit(3);

  // describe() reads live proxy-only state. Use only immutable ranks and atomic samples here.
  char buf[512];
  const int n = std::snprintf(buf, sizeof buf,
                              "rank %d proxy sample: posted %lu retries %lu\n"
                              "comm: rank %d: rank %d %s; leaving the ring\n",
                              rank, sampled_posted.load(std::memory_order_relaxed),
                              sampled_retries.load(std::memory_order_relaxed), rank, v.gone == peers::kPrev ? prev : next,
                              how);
  if (n > 0 && n < (int)sizeof buf) {
    const ssize_t written = write(STDERR_FILENO, buf, n);
    (void)written;
  }
  _exit(3);
}

// Posts a chain of work requests; signals its last one if the queue has gone 256 without a
// completion (or the caller already asked for one).
void Ring::Impl::post_chain(Link& l, ibv_send_wr* wrs, int n) {
  for (int i = 0; i + 1 < n; i++) wrs[i].next = &wrs[i + 1];
  wrs[n - 1].next = nullptr;
  l.unsignaled += n;
  if (wrs[n - 1].send_flags & IBV_SEND_SIGNALED) {
    l.unsignaled = 0;
  } else if (l.unsignaled >= 256) {
    wrs[n - 1].send_flags |= IBV_SEND_SIGNALED;
    l.unsignaled = 0;
  }
  ibv_send_wr* bad = nullptr;
  for (;;) {
    int e;
    if (stats_s) {
      timespec t0, t1;
      clock_gettime(CLOCK_MONOTONIC_RAW, &t0);
      e = ibv_post_send(l.qp, wrs, &bad);
      clock_gettime(CLOCK_MONOTONIC_RAW, &t1);
      st.post_calls++;
      st.post_ns += (t1.tv_sec - t0.tv_sec) * 1000000000ull + (t1.tv_nsec - t0.tv_nsec);
    } else {
      e = ibv_post_send(l.qp, wrs, &bad);
      st.post_calls++;
    }
    if (!e) return;
    if (e != ENOMEM) die("comm: post_send: %s", strerror(e));
    st.post_retries++;
    poll(l);
    wrs = bad;  // resume from the first request that was not taken
  }
}

namespace {
struct Chain {
  // A direct chain carries at most one data write and one inline flag write.
  ibv_send_wr wr[2];
  ibv_sge sg[2];
  Flag flag[2];  // inline sources: copied into the request at post time
  int n = 0;
  void write(const Link& l, const uint8_t* local, uint32_t len, uint64_t remote_off) {
    if (!len) return;
    ibv_send_wr& w = wr[n];
    ibv_sge& s = sg[n];
    w = ibv_send_wr{};
    s.addr = (uint64_t)local;
    s.length = len;
    s.lkey = l.mr->lkey;
    w.opcode = IBV_WR_RDMA_WRITE;
    w.sg_list = &s;
    w.num_sge = 1;
    w.send_flags = len <= l.max_inline ? IBV_SEND_INLINE : 0;
    w.wr.rdma.remote_addr = l.peer.base + remote_off;
    w.wr.rdma.rkey = l.peer.rkey;
    n++;
  }
  // A single rail writes both flags in one request. Include the first flag's entire
  // cache line (clearing the padding) and just the second flag's {seq, nbytes, op}.
  void set_flags(const Link& l, uint64_t seq, uint32_t nbytes, uint32_t op, uint64_t remote_off, bool pair) {
    flag[0].seq = seq;
    flag[0].nbytes = nbytes;
    flag[0].op = op;
    if (pair) {
      memset(flag[0].pad, 0, sizeof flag[0].pad);
      flag[1].seq = seq;
      flag[1].nbytes = nbytes;
      flag[1].op = op;
    }
    ibv_send_wr& w = wr[n];
    ibv_sge& s = sg[n];
    w = ibv_send_wr{};
    s.addr = (uint64_t)&flag[0];
    s.length = pair ? sizeof(Flag) + 16 : 16;
    s.lkey = 0;
    w.opcode = IBV_WR_RDMA_WRITE;
    w.sg_list = &s;
    w.num_sge = 1;
    w.send_flags = IBV_SEND_INLINE;
    w.wr.rdma.remote_addr = l.peer.base + remote_off;
    w.wr.rdma.rkey = l.peer.rkey;
    n++;
  }
};
}  // namespace

// K3 1-hop full mesh: every peer is a direct neighbour (next = (rank+1)%3, prev = (rank+2)%3).
// - kOpAllExchange: sends full [0, n) to both neighbours.
// - kOpReduceScatter: sends only neighbour's third [peer*q, (peer+1)*q) (q = n/3) to each neighbour.
// Small payloads (< split_domains_from) fire as one data write + one fused flag-pair write on
// domain 0 for next and domain 1 for prev so both PCIe root ports run concurrently; large payloads
// stripe across both domains per link with a 64-byte split boundary relative to the payload.
void Ring::Impl::post_direct(uint64_t seq, uint32_t n, uint32_t op) {
  if (n == 0 || n > L.cap)
    die("comm: rank %d seq %llu invalid collective size %u (cap %zu)", rank, (unsigned long long)seq, n, L.cap);
  if (op != kOpAllExchange && op != kOpReduceScatter)
    die("comm: rank %d seq %llu unknown collective op %u", rank, (unsigned long long)seq, op);
  if (op == kOpReduceScatter && (n % (16u * kRanks) != 0))
    die("comm: rank %d seq %llu reduce-scatter size %u not a multiple of %u", rank, (unsigned long long)seq, n,
        16u * kRanks);
  const int p = seq % kSlots;
  const uint8_t* mine = base + L.send[p];
  struct Side {
    Link* links;
    size_t buf, fa, fb;
    int peer;
    peers::Side direction;
  };
  const Side sides[2] = {
      {to_next, L.from_prev[p], L.flag(p, kFromPrevA), L.flag(p, kFromPrevB), next, peers::kNext},
      {to_prev, L.from_next[p], L.flag(p, kFromNextA), L.flag(p, kFromNextB), prev, peers::kPrev},
  };
  static_assert(kFromPrevB == kFromPrevA + 1 && kFromNextB == kFromNextA + 1, "the A and B flags must be neighbours");
  for (const Side& sd : sides) {
    const auto seg = direct_segments(static_cast<Op>(op), n, sd.peer, sd.direction, opt.split_domains_from);
    Link& first = sd.links[seg.first_domain];
    Chain ca;
    ca.write(first, mine + seg.a.offset, seg.a.bytes, sd.buf + seg.a.offset);
    ca.set_flags(first, seq, n, op, sd.fa, !seg.split());
    stat_sig(ca.wr[ca.n - 1], seq);
    if (!seg.split()) {
      post_chain(first, ca.wr, ca.n);
    } else {
      Link& second = sd.links[1];
      Chain cb;
      cb.write(second, mine + seg.b.offset, seg.b.bytes, sd.buf + seg.b.offset);
      cb.set_flags(second, seq, n, op, sd.fb, false);
      stat_sig(cb.wr[cb.n - 1], seq);
      post_chain(first, ca.wr, ca.n);
      post_chain(second, cb.wr, cb.n);
    }
  }
  st.posted++;
}

// Statistics (Options::stats_s). Per collective, on this box's clock.
void Ring::Impl::stat_step() {
  static const int ks[kNumWait] = {kFromPrevA, kFromPrevB, kFromNextA, kFromNextB};
  {
    StatPend& A = sp[stat_arrival % 16];
    const int p = stat_arrival % kSlots;
    for (int k = 0; k < kNumWait; k++)
      if (!(A.got >> k & 1) && load_acquire(&flag(p, ks[k])->seq) == stat_arrival) {
        A.got |= 1 << k;
        A.last_arr = now_ns();
        if (!A.first_arr) A.first_arr = A.last_arr;
      }
    if (A.got == (1 << kNumWait) - 1) {
      A.got |= 1 << kNumWait;  // complete
      stat_arrival++;
    }
  }
  while (stat_fin < next_post && stat_fin < stat_arrival && sp[stat_fin % 16].sent_ns) {
    StatPend& P = sp[stat_fin % 16];
    int b = 0;
    while (b < 32 && (1u << b) < P.nbytes) b++;
    StatBucket& B = sb[P.op == kOpReduceScatter][b];
    B.n++, B.bytes += P.nbytes;
    B.sent_ns += P.sent_ns - P.post_ns;
    if (P.last_arr > P.post_ns) {
      B.all_ns += P.last_arr - P.post_ns;
      if (P.last_arr > P.sent_ns) B.lag_ns += P.last_arr - P.sent_ns;
    } else {
      B.laggard++, B.early_ns += P.post_ns - P.last_arr;
    }
    if (stat_prev_last) {
      if (P.post_ns >= stat_prev_last) {
        const uint64_t g = P.post_ns - stat_prev_last;
        if (g < 50000000ull) B.gap_ns += g;  // not the idle time
        B.gh[g < 25000 ? 0 : g < 100000 ? 1 : g < 1000000 ? 2 : 3]++;
        if (g < 1000000) B.gs_ns += g;
      } else {
        B.piped++;
      }
    }
    stat_prev_last = P.last_arr;
    P.got = 0, P.first_arr = P.last_arr = 0;
    stat_fin++, stat_n++;
  }
  if (!(++stat_last_print & 0xfff)) {
    static uint64_t next_ns = 0;
    const uint64_t t = now_ns();
    if (!next_ns) next_ns = t + (uint64_t)stats_s * 1000000000ull;
    if (t >= next_ns) {
      next_ns = t + (uint64_t)stats_s * 1000000000ull;
      if (stat_n != stat_printed_n) stat_print();
      stat_printed_n = stat_n;
    }
  }
}

void Ring::Impl::stat_print() {
  timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  for (int o = 0; o < 2; o++)
    for (int b = 0; b <= 32; b++) {
      const StatBucket& B = sb[o][b];
      if (!B.n) continue;
      std::fprintf(stderr,
                   "comm-stats t=%ld rank=%d op=%s le=%u n=%lu bytes=%lu all_us=%.0f sent_us=%.0f lag_us=%.0f gap_us=%.0f "
                   "early_us=%.0f piped=%lu laggard=%lu g25=%lu g100=%lu g1000=%lu gmore=%lu gshort_us=%.0f\n",
                   (long)ts.tv_sec, rank, o ? "rs" : "ax", b >= 32 ? 0xffffffffu : 1u << b, (unsigned long)B.n,
                   (unsigned long)B.bytes, B.all_ns / 1e3, B.sent_ns / 1e3, B.lag_ns / 1e3, B.gap_ns / 1e3, B.early_ns / 1e3,
                   (unsigned long)B.piped, (unsigned long)B.laggard, (unsigned long)B.gh[0], (unsigned long)B.gh[1],
                   (unsigned long)B.gh[2], (unsigned long)B.gh[3], B.gs_ns / 1e3);
    }
}

// Diagnostics: answer each GPU post by setting the four wait flags locally.
void Ring::Impl::loopback_loop() {
  while (!stop.load(std::memory_order_relaxed)) {
    Flag* f = flag(next_post % kSlots, kPost);
    if (load_acquire(&f->seq) == next_post) {
      const int p = next_post % kSlots;
      const uint32_t nb = load_relaxed(&f->nbytes), op = load_relaxed(&f->op);
      for (int k : {kFromPrevA, kFromPrevB, kFromNextA, kFromNextB}) {
        Flag* wf = flag(p, k);
        __atomic_store_n(&wf->nbytes, nb, __ATOMIC_RELAXED);
        __atomic_store_n(&wf->op, op, __ATOMIC_RELAXED);
        __atomic_store_n(&wf->seq, next_post, __ATOMIC_RELEASE);
      }
      st.posted++;
      next_post++;
    }
  }
}

// One thread, busy-polling: the GPU's doorbell and completion queues.
void Ring::Impl::proxy_loop() {
  const uint64_t backoff_ns = (uint64_t)opt.idle_backoff_ms * 1000000ull;
  uint64_t last_work = now_ns(), last_peers = last_work;
  unsigned rounds = 0;
  bool worked = false;
  while (peers::proxy_runs(stop.load(std::memory_order_relaxed))) {
    {
      Flag* f = flag(next_post % kSlots, kPost);
      if (load_acquire(&f->seq) == next_post) {
        io_fence();
        if (next_post < tr.size()) tr[next_post].post = now_ns();
        if (stats_s) {
          StatPend& P = sp[next_post % 16];
          P.post_ns = now_ns(), P.sent_ns = 0, P.chains = P.cqes = 0;
          P.nbytes = load_relaxed(&f->nbytes), P.op = load_relaxed(&f->op);
        }
        post_direct(next_post, load_relaxed(&f->nbytes), load_relaxed(&f->op));
        next_post++;
        worked = true;
      }
    }
    for (int d = 0; d < kDomains; d++) {
      if (poll(to_next[d])) worked = true;
      if (poll(to_prev[d])) worked = true;
    }
    if (++rounds >= 1024) {
      rounds = 0;
      const uint64_t t = now_ns();
      if (t - last_peers > 10 * 1000000ull) {  // one system call every 10 ms, off the hot path
        last_peers = t;
        check_peers();
      }
      if (backoff_ns && worked) {
        last_work = t;
        worked = false;
      } else if (backoff_ns && t - last_work > backoff_ns) {
        static const bool deep_idle = !getenv("DSGB10_PROXY_DEEP_IDLE") || atoi(getenv("DSGB10_PROXY_DEEP_IDLE")) != 0;
        const uint64_t idle_ns = t - last_work;
        const unsigned sleep_us = (deep_idle && idle_ns > 5 * backoff_ns)
                                      ? std::min<unsigned>(opt.idle_poll_us * 10u, 5000u)
                                      : opt.idle_poll_us;
        usleep(sleep_us);
        rounds = 1023;  // backed off: check after every round
      }
    }
    if (stats_s) stat_step();
    if (next_arrival < tr.size()) {
      const int p = next_arrival % kSlots;
      static const int ks[kNumWait] = {kFromPrevA, kFromPrevB, kFromNextA, kFromNextB};
      int got = 0;
      for (int k = 0; k < kNumWait; k++) {
        uint64_t& t = tr[next_arrival].arrive[k];
        if (!t && load_acquire(&flag(p, ks[k])->seq) == next_arrival) t = now_ns();
        got += t != 0;
      }
      if (got == kNumWait) next_arrival++;
    }
  }
  if (stats_s && stat_n != stat_printed_n) stat_print();
}

}  // namespace comm
