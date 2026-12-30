// memwatch.h's decisions: host only, no GPU.
//   g++ -std=c++20 -I engine engine/server/tests/memwatch_test.cpp -o /tmp/memwatch_test && /tmp/memwatch_test
#include <cstdio>
#include <initializer_list>

#include "server/memwatch.h"

using memwatch::kMiB;
using memwatch::Say;

static int bad = 0;
static void check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  bad += !ok;
}
static Say last(memwatch::State& s, std::initializer_list<int> mib) {
  Say r = Say::kNothing;
  for (int m : mib) r = s.step((uint64_t)m * kMiB);
  return r;
}

int main() {
  const uint64_t floor = 1024 * kMiB;
  {
    memwatch::State s{floor};
    check(last(s, {8000, 6000, 4000, 3100}) == Say::kNothing, "above 3 GiB: silent");
    check(last(s, {3000}) == Say::kLow, "below 3 GiB: reported");
    check(last(s, {2900, 2047, 3100, 3500}) == Say::kNothing, "once, until it is well clear");
    check(last(s, {3600}) == Say::kClear, "clear at 3.5 GiB: reported");
    check(s.least == 2047 * kMiB, "keeps the least");
  }
  {
    memwatch::State s{floor};
    check(last(s, {900}) != Say::kLeave, "one sample under the floor: stays");
    check(last(s, {1100, 900}) != Say::kLeave, "not two in a row: stays");
    check(last(s, {900}) == Say::kLeave, "two in a row: leaves");
  }
  {
    memwatch::State s{floor};
    check(last(s, {900, 0, 0}) != Say::kLeave, "a failed read is not an empty box");
  }
  {
    memwatch::State s{0};
    check(last(s, {100, 100, 100}) != Say::kLeave, "no floor: never leaves");
  }
  std::printf("memwatch_test: %s (%d failed)\n", bad ? "FAILED" : "passed", bad);
  return bad != 0;
}
