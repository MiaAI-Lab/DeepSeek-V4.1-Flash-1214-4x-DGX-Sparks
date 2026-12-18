// Fixed-size agreement before optional channels, weight loading and graph capture.
// Hash sorted engine options, including future DSGB10_* flags by default. Never
// include launcher paths or credentials exported by service.sh on the head.
#pragma once
#include <algorithm>
#include <cstdint>
#include <string_view>
#include <vector>
#include <unistd.h>
#include "common/keepfile.h"

namespace srv {
struct ExecutionContract {
  uint64_t version = 1, executable, geometry, settings;
  const char* difference(const ExecutionContract& peer) const {
    if (version != peer.version) return "execution protocol";
    if (executable != peer.executable) return "rank executable";
    if (geometry != peer.geometry) return "engine geometry";
    if (settings != peer.settings) return "DSGB10 settings";
    return nullptr;
  }
};
static_assert(sizeof(ExecutionContract) == 32);

inline bool local_option(std::string_view key) {
  for (auto name : {"DSGB10_ADDR", "DSGB10_BIN", "DSGB10_ENGINE_ARGS", "DSGB10_FRONT_ARGS",
                    "DSGB10_FRONT_BIN", "DSGB10_HOLD_S", "DSGB10_HOME", "DSGB10_KEEP_GIB",
                    "DSGB10_KEY_FILE", "DSGB10_MOCK", "DSGB10_NOTE", "DSGB10_PORT", "DSGB10_PROD",
                    "DSGB10_YIELD_IDLE_S", "DSGB10_COMM_STATS", "DSGB10_PF_PROFILE",
                    "DSGB10_PF_ROUTE_DUMP", "DSGB10_ROUTE_DUMP", "DSGB10_MH_DUMP",
                    "DSGB10_FEAT_DUMP", "DSGB10_BITS_LOG", "DSGB10_STEP_LOG", "DSGB10_CERT_LOG"})
    if (key == name) return true;
  return false;
}

inline ExecutionContract execution_contract(uint64_t exe, uint64_t geometry, char* const* env = environ) {
  std::vector<std::string_view> options;
  for (; *env; ++env) {
    std::string_view option(*env);
    if (!option.starts_with("DSGB10_")) continue;
    auto key = option.substr(0, option.find('='));
    if (!local_option(key)) options.push_back(option);
  }
  std::sort(options.begin(), options.end());
  uint64_t hash = keepfile::fnv("K3", 2);
  for (auto option : options) hash = keepfile::fnv(option.data(), option.size() + 1, hash);
  return {1, exe, geometry, hash};
}
}  // namespace srv
