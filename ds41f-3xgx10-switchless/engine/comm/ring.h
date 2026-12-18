// Host-side K3 collectives. Each rank sends its contribution directly to both peers. Consumers
// reduce in fixed rank order (0, 1, 2) or gather the contributions in place. A reduce-scatter
// sends only the destination's third. Bulk all-reduces gather those thirds after reduction.
//
// Buffers live in one host region (cuMemCreate on the host NUMA node: CPU- and GPU-mapped at the
// same address, registered with every RDMA device). Collective s uses buffer set s % kSlots. A rank
// may post s once it has consumed s - (kSlots - 1) and seen every rank's s - 1 arrive; plain
// collectives (consume s - 1, then post s) always do, and the bulk all-reduce pipelines one deep
// within that rule (docs/ring.md has the argument). A CPU proxy thread
// turns GPU doorbells into RDMA writes; GPUs only touch memory, so a
// whole step, collectives included, can be one CUDA graph.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

#include "comm/ring_config.h"

namespace comm {

// One cache line per flag. Writers set nbytes and op, then seq; waiters compare seq for equality.
struct alignas(64) Flag {
  uint64_t seq;
  uint32_t nbytes;
  uint32_t op;  // Op
  uint32_t pad[12];
};

// What a post sends. kOpAllExchange: the whole contribution to every rank. kOpReduceScatter: the
// contribution is three parts, part k for rank k; rank k receives part k of every other
// rank's contribution, at the same offset as in the sender's buffer.
enum Op : uint32_t { kOpAllExchange = 0, kOpReduceScatter = 1 };

// The flags a rank waits on before reading a collective's contributions: two flags per peer.
// A single rail writes the pair together. Split transfers publish one flag per rail.
enum WaitFlag { kWaitPrevA, kWaitPrevB, kWaitNextA, kWaitNextB, kNumWait };

// Buffer sets: collective s uses set s % kSlots.
constexpr int kSlots = 3;

// What a kernel needs to take part in collectives. Plain data, passed by value.
struct DevChannel {
  int rank;
  uint32_t cap;                        // max bytes of one rank's contribution
  uint8_t* src[kSlots][kRanks];        // [slot][rank]: that rank's contribution (own: send buffer)
  Flag* wait[kSlots][kNumWait];        // [slot][WaitFlag]: all equal seq ⇒ src[slot][*] complete
  Flag* post[kSlots];                  // [slot]: GPU → proxy doorbell
  unsigned long long* seq;             // device memory: sequence number of the last finished collective
  unsigned long long* ready;           // device memory: last collective whose arrival block 0 has seen
  unsigned int* arrive;                // device memory: grid arrival counter for post_grid
  unsigned int* depart;                // device memory: grid departure counter for finish_grid
};

struct Options {
  std::string fleet;                   // the fleet file (ring_config.h); "": fleet.conf beside the executable
  int rank = -1;                       // -1: from the hostname (the fleet's RANK<r>_HOSTNAME)
  size_t cap = 1 << 20;                // max bytes of one rank's contribution (data: kRanks * kSlots * cap)
  int port = 18620;                    // TCP bootstrap port on the ring-link addresses
  int bootstrap_timeout_s = 600;       // give up if a neighbour has not connected by then
  // Pin the proxy thread. X925 cores 5-8 are for comm proxies (9: Engram worker, 15: the engine's
  // main thread); a sleeping core takes up to 433 us to wake, so the proxy spins. -1: no pin.
  int proxy_cpu = 5;
  // After this long without traffic the proxy polls every idle_poll_us instead of spinning, so an
  // idle engine does not burn a core; the first collective after that pays ~0.5 ms. 0: always spin.
  int idle_backoff_ms = 1000;
  int idle_poll_us = 50;
  bool verbose = false;
  // Single-box diagnostics, no network: kLoopProxy - the proxy answers each post by setting the
  // local wait flags itself (GPU → proxy → GPU); kLoopNone - no proxy at all (kernels fake arrival).
  enum Mode { kRing, kLoopProxy, kLoopNone } mode = kRing;
  int trace = 0;  // record proxy-side timestamps for the first `trace` collectives (diagnostics)
  // Per-peer payloads at or above this threshold stripe across both PCI domains. Smaller
  // payloads travel on domain 0 towards the next rank and domain 1 towards the previous rank.
  uint32_t split_domains_from = 4096;
  // Proxy-side statistics per (op, size class), printed to stderr every stats_s seconds while there is traffic
  // (diagnostics: every data chain is then signalled). -1: from the environment (DSGB10_COMM_STATS), 0 = off.
  int stats_s = -1;
};

// Proxy-side timeline of one collective, CLOCK_MONOTONIC_RAW ns on this box (0: not seen).
struct TraceRec {
  uint64_t post;          // GPU doorbell seen
  uint64_t arrive[kNumWait];  // wait flags seen by the CPU, WaitFlag order
};

struct ProxyStats {
  uint64_t posted;        // collectives sent for the local GPU
  uint64_t post_retries;  // send-queue full
  uint64_t post_calls;    // ibv_post_send calls
  uint64_t post_ns;       // time spent in them
};

class Ring {
 public:
  explicit Ring(const Options& o);
  ~Ring();
  Ring(const Ring&) = delete;
  Ring& operator=(const Ring&) = delete;

  int rank() const;
  const DevChannel& dev() const;
  ProxyStats stats() const;
  const TraceRec* trace() const;       // Options::trace records, indexed by seq (valid once idle)
  std::string describe() const;        // proxy and flag state, for diagnosing a hang

  // Host-side helpers over the bootstrap sockets (setup and tests only, ~100 µs).
  void barrier();
  void allgather_host(const void* mine, void* all, size_t n);  // all = kRanks × n bytes, rank order

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

int rank_from_hostname(const std::string& fleet_file = "");  // -1 if this box is not in the fleet

}  // namespace comm
