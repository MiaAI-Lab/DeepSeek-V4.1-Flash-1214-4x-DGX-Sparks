// Host unit tests of the grammar subsystem (docs/structured-output.md, "Testing"). No GPU.
//   grammar_tests [tokenizer.json]      (or DSGB10_TOKENIZER=...; without one the matcher tests are skipped: exit 77)
// Covers: the mask's bit layout and the ranks' slices; the spec's wire form and hash; the compile cache (hash keying,
// eviction while in use); the matcher wrapper (commit, the </think> phase switch, termination, faults, dead rows);
// the draft-chain walk, with the free rows behind the first draft the grammar rejects, and that it leaves the
// committed state alone; forced (singleton) chains; determinism (two matchers fed the same tokens fill identical
// masks); the special-token policy; compile times.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "grammar/grammar.h"
#include "grammar/ref_sampler.h"
#include <random>

using namespace grammar;

static int g_fail = 0, g_checks = 0;
#define CHECK(c)                                                              \
  do {                                                                        \
    ++g_checks;                                                               \
    if (!(c)) ++g_fail, std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
  } while (0)

// Any tokenization of a text is as good as another to a grammar: the longest token at each point.
struct Greedy {
  std::unordered_map<std::string, int> ids;
  size_t longest = 0;
  explicit Greedy(const Engine& e, bool tool = false) {
    for (int t = 0; t < e.vocab(); ++t) {
      const std::string& s = e.token_text(t, tool);
      if (s.empty()) continue;
      ids.emplace(s, t);
      longest = std::max(longest, s.size());
    }
  }
  std::vector<int32_t> operator()(const std::string& text) const {
    std::vector<int32_t> out;
    for (size_t i = 0; i < text.size();) {
      size_t n = std::min(longest, text.size() - i);
      for (; n > 0; --n) {
        const auto it = ids.find(text.substr(i, n));
        if (it != ids.end()) {
          out.push_back(it->second);
          break;
        }
      }
      if (!n) std::printf("untokenizable byte at %zu\n", i), std::exit(2);
      i += n;
    }
    return out;
  }
};

static Spec spec(uint8_t kind, const std::string& body, uint8_t flags = 0) {
  Spec s;
  s.kind = kind, s.flags = flags, s.body = body, s.hash = spec_hash(kind, flags, body);
  return s;
}

static void test_layout() {
  CHECK(kMaskWords == 4040 && model::kVocab == 129280);
  CHECK(kMaskPartWords * model::kRanks == kMaskWords);
#if DSGB10_RANKS == 4
  CHECK(kMaskPartWords == 1010 && model::kVocabPart == 32320);
#endif
  std::vector<uint32_t> w(kMaskWords, 0);
  for (int r = 0; r < model::kRanks; ++r) {
    const int first = r * model::kVocabPart, last = first + model::kVocabPart - 1;
    w[first >> 5] |= 1u << (first & 31), w[last >> 5] |= 1u << (last & 31);
    // a rank's slice is whole words: its first id is bit 0 of its first word, its last id bit 31 of its last
    CHECK((first >> 5) == mask_word0(r) && (first & 31) == 0);
    CHECK((last >> 5) == mask_word0(r) + kMaskPartWords - 1 && (last & 31) == 31);
    CHECK(mask_allows(w.data(), first) && mask_allows(w.data(), last) && !mask_allows(w.data(), first + 1));
    // the device's view (ops.h mask_nib / mask_ok on the slice's words): local id i is bit i & 31 of word i >> 5
    const uint32_t* mw = w.data() + first / 32;
    CHECK(((mw[0] >> 0) & 1u) && ((mw[(model::kVocabPart - 1) >> 5] >> ((model::kVocabPart - 1) & 31)) & 1u));
    const int i4 = (model::kVocabPart - 1) / 4;  // the float4 holding the slice's last id: its nibble's top bit
    CHECK(((mw[i4 >> 3] >> ((i4 & 7) * 4)) & 0xFu) == 0x8u);
  }
  int only = -1;
  std::vector<uint32_t> z(kMaskWords, 0);
  CHECK(mask_count2(z.data(), &only) == 0);
  z[77] = 1u << 9;
  CHECK(mask_count2(z.data(), &only) == 1 && only == 77 * 32 + 9);
  z[4039] = 1u << 31;
  CHECK(mask_count2(z.data(), &only) == 2);
  MaskHdr h{};
  for (int r = 0; r < model::kMaxRows; ++r) h.row[r] = -1;
  std::vector<uint32_t> bits((size_t)model::kMaxRows * kMaskWords, 0);
  const uint64_t h0 = mask_hash(h, 4, bits.data());
  h.row[2] = 2;
  const uint64_t h1 = mask_hash(h, 4, bits.data());
  bits[(size_t)2 * kMaskWords + 5] = 1;
  const uint64_t h2 = mask_hash(h, 4, bits.data());
  bits[(size_t)3 * kMaskWords + 5] = 1;  // a row not in use does not count
  CHECK(h0 != h1 && h1 != h2 && h2 == mask_hash(h, 4, bits.data()) && h0 != 0);
}

static void test_spec() {
  uint8_t d[32];
  sha256("", 0, d);
  CHECK(d[0] == 0xe3 && d[1] == 0xb0 && d[31] == 0x55);
  sha256("abc", 3, d);
  CHECK(d[0] == 0xba && d[1] == 0x78 && d[31] == 0xad);
  const std::string m448 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  sha256(m448.data(), m448.size(), d);
  CHECK(d[0] == 0x24 && d[1] == 0x8d && d[31] == 0xc1);
  const std::string a119(119, 'a'), a120(120, 'a');  // around the two-block padding edge
  uint8_t e[32];
  sha256(a119.data(), 119, d), sha256(a120.data(), 120, e);
  CHECK(std::memcmp(d, e, 32) != 0);
  const Spec s = spec(kJsonSchema, "{\"type\":\"object\"}", kAfterThink | kStrict);
  std::vector<uint8_t> w = encode_spec(s);
  CHECK(w.size() == kSpecHeader + s.body.size());
  Spec t;
  std::string err;
  CHECK(parse_spec(w.data(), w.size(), &t, &err) && t.kind == s.kind && t.flags == s.flags && t.body == s.body && t.hash == s.hash);
  w[kSpecHeader] ^= 1;  // the body is not the hash's
  CHECK(!parse_spec(w.data(), w.size(), &t, &err));
  w[kSpecHeader] ^= 1, w[0] = 9;
  CHECK(!parse_spec(w.data(), w.size(), &t, &err));
  w[0] = s.kind;
  CHECK(!parse_spec(w.data(), w.size() - 1, &t, &err) && !parse_spec(w.data(), 10, &t, &err));
  CHECK(spec_hash(1, 0, "x") != spec_hash(2, 0, "x") && spec_hash(1, 0, "x") != spec_hash(1, 1, "x"));
}

static const char* kSchema =
    "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"}},"
    "\"required\":[\"name\",\"n\"],\"additionalProperties\":false}";

static void test_cache(Engine& e) {
  e.set_cache(2);
  std::string err;
  double ms = -1;
  const Spec a = spec(kJsonSchema, kSchema), b = spec(kJsonObject, ""), c = spec(kRegex, "[a-z]+[0-9]{2}");
  const uint64_t h0 = e.cache_hits(), m0 = e.cache_misses();
  auto ga = e.compile(a, &err, &ms);
  CHECK(ga && ms > 0);
  auto ga2 = e.compile(a, &err, &ms);
  CHECK(ga2.get() == ga.get() && ms == 0);  // the same hash: the same compiled grammar, no compile
  CHECK(e.cache_hits() == h0 + 1 && e.cache_misses() == m0 + 1);
  // a matcher of `a` in flight while `a` is evicted: it lives on with the request
  const int32_t stop[1] = {1};
  State st(ga, e, false, stop, 1);
  auto gb = e.compile(b, &err), gc = e.compile(c, &err);
  CHECK(gb && gc && e.cache_size() == 2);
  auto ga3 = e.compile(a, &err, &ms);  // evicted: compiled again (a new object), `st` still holds the old one
  CHECK(ga3 && ga3.get() != ga.get() && ms > 0);
  std::vector<uint32_t> w(kMaskWords);
  int8_t kind[1];
  CHECK(st.walk(nullptr, 0, w.data(), kind) == 1 && kind[0] == kRowMasked);
  // a spec the compiler rejects: an error that names it, and nothing cached
  const size_t n0 = e.cache_size();
  err.clear();
  CHECK(!e.compile(spec(kJsonSchema, "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"wibble\"}}}"), &err) && !err.empty());
  std::printf("  rejected schema says: %s\n", err.c_str());
  CHECK(!e.compile(spec(kEbnf, "root ::= undefined_rule"), &err) && !e.compile(spec(kStructuralTag, "{not json"), &err));
  // keywords xgrammar would accept and not enforce are refused by name; a property merely NAMED like one is fine
  for (const char* bad : {"{\"not\":{\"type\":\"string\"}}", "{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"uniqueItems\":true}",
                          "{\"allOf\":[{\"type\":\"object\"},{\"type\":\"object\"}]}", "{\"type\":\"string\",\"format\":\"wibble\"}",
                          "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"string\",\"pattern\":\"^a\",\"minLength\":2}}}",
                          "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"if\":{\"required\":[\"a\"]},\"then\":{\"required\":[\"b\"]}}"}) {
    err.clear();
    CHECK(!e.compile(spec(kJsonSchema, bad), &err) && err.find("unsupported") != std::string::npos);
  }
  CHECK(e.compile(spec(kJsonSchema, "{\"type\":\"object\",\"properties\":{\"not\":{\"type\":\"string\"},\"format\":{\"type\":\"integer\"}},\"required\":[\"not\"]}"), &err) != nullptr);
  CHECK(!e.compile(spec(kStructuralTag, "{\"type\":\"structural_tag\",\"format\":{\"type\":\"json_schema\",\"json_schema\":{\"not\":{}}}}"), &err));
  e.set_cache(2);
  (void)e.compile(spec(kJsonObject, ""), &err), (void)e.compile(spec(kRegex, "[a-z]+[0-9]{2}"), &err);
  CHECK(e.cache_size() == n0);
  if (e.cache_size() != n0) std::printf("  cache holds %zu, expected %zu\n", e.cache_size(), n0);
  e.set_cache(256);
}

static void test_matcher(Engine& e, const Greedy& tok) {
  std::string err;
  const int32_t stop[1] = {1};
  auto g = e.compile(spec(kJsonSchema, kSchema), &err);
  CHECK(g != nullptr);
  const std::vector<int32_t> doc = tok("{\"name\": \"Ada\", \"n\": 42}");
  // 1. commit, completion, the stop token, termination
  {
    State st(g, e, false, stop, 1);
    std::vector<uint32_t> w(kMaskWords);
    int8_t kind[1];
    CHECK(st.phase() == kActive);
    st.walk(nullptr, 0, w.data(), kind);
    CHECK(kind[0] == kRowMasked && mask_allows(w.data(), doc[0]) && !mask_allows(w.data(), 1));  // no stop before the end
    for (int32_t t : doc) CHECK(st.commit(t));
    CHECK(st.committed() == doc.size() && st.phase() == kActive);
    st.walk(nullptr, 0, w.data(), kind);
    int only = -1;
    CHECK(kind[0] == kRowMasked && mask_allows(w.data(), 1));  // complete: the stop id is allowed
    CHECK(mask_count2(w.data(), &only) >= 1);
    CHECK(st.commit(1) && st.phase() == kTerminated);
    CHECK(st.walk(nullptr, 0, w.data(), kind) == 0 && kind[0] == kRowFree);  // behind the stop: nothing is sampled for the request
    CHECK(!st.commit(doc[0]) && st.phase() == kFaulted);
  }
  // 2. a token that is not the grammar's: a fault, fail closed; a faulted state's rows are dead
  {
    State st(g, e, false, stop, 1);
    CHECK(st.commit(doc[0]));
    const int32_t bad = tok("]")[0];
    CHECK(!st.commit(bad) && st.phase() == kFaulted && !st.fault().empty());
    std::vector<uint32_t> w(kMaskWords);
    int8_t kind[1];
    CHECK(st.walk(nullptr, 0, w.data(), kind) == 0 && kind[0] == kRowDead);
    CHECK(!st.commit(doc[1]));
  }
  // 3. thinking: nothing is constrained and nothing advances the matcher until </think>; then the grammar from its start
  {
    CHECK(e.think_end() >= 0);
    State st(g, e, true, stop, 1);
    CHECK(st.phase() == kThinking);
    std::vector<uint32_t> w(2 * kMaskWords);
    int8_t kind[2];
    CHECK(st.walk(nullptr, 0, w.data(), kind) == 0 && kind[0] == kRowFree);
    for (int32_t t : tok("anything ] goes } here")) CHECK(st.commit(t));
    CHECK(st.phase() == kThinking);
    // a draft that is </think>: the row behind it is the grammar's first
    const int32_t d[1] = {e.think_end()};
    CHECK(st.walk(d, 1, w.data(), kind) == 1 && kind[0] == kRowFree && kind[1] == kRowMasked);
    CHECK(mask_allows(w.data() + kMaskWords, doc[0]) && st.phase() == kThinking);
    CHECK(st.commit(e.think_end()) && st.phase() == kActive);
    for (int32_t t : doc) CHECK(st.commit(t));
    CHECK(st.commit(1) && st.phase() == kTerminated);
  }
  // 3b. a length-bounded string holds no raw control character (the fix to the pinned xgrammar: grammar/CMakeLists.txt)
  {
    auto gl = e.compile(spec(kJsonSchema, "{\"type\":\"object\",\"properties\":{\"s\":{\"type\":\"string\",\"minLength\":2,\"maxLength\":40}},\"required\":[\"s\"]}"), &err);
    CHECK(gl != nullptr);
    State st(gl, e, false, stop, 1);
    for (int32_t t : tok("{\"s\": \"ab")) CHECK(st.commit(t));
    std::vector<uint32_t> w(kMaskWords);
    int8_t kind[1];
    st.walk(nullptr, 0, w.data(), kind);
    int ctl = 0;
    for (int t = 0; t < e.vocab(); ++t)
      if (mask_allows(w.data(), t) && e.token_text(t).find('"') == std::string::npos)  // (a token that closes the string may go on with whitespace)
        for (unsigned char ch : e.token_text(t)) ctl += ch < 0x20;
    CHECK(ctl == 0 && mask_allows(w.data(), tok("c")[0]));
  }
  // 4. special tokens are never sampled under a grammar, not even inside a string; ｜DSML｜ only in tool grammars
  {
    State st(g, e, false, stop, 1);
    for (int32_t t : tok("{\"name\": \"ab")) CHECK(st.commit(t));
    std::vector<uint32_t> w(kMaskWords);
    int8_t kind[1];
    st.walk(nullptr, 0, w.data(), kind);
    CHECK(kind[0] == kRowMasked && !mask_allows(w.data(), e.think_end()) && !mask_allows(w.data(), 0) && !mask_allows(w.data(), 1));
    int special = 0;
    for (int t = 128000; t < e.vocab(); ++t) special += mask_allows(w.data(), t);
    CHECK(special == 0);
    CHECK(mask_allows(w.data(), tok("c")[0]));
  }
}

static void test_walk(Engine& e, const Greedy& tok) {
  std::string err;
  const int32_t stop[1] = {1};
  auto g = e.compile(spec(kJsonSchema, kSchema), &err);
  const std::vector<int32_t> doc = tok("{\"name\": \"Ada\", \"n\": 42}");
  State st(g, e, false, stop, 1), ref(g, e, false, stop, 1);
  for (int i = 0; i < 3; ++i) CHECK(st.commit(doc[i]) && ref.commit(doc[i]));
  // drafts: two the grammar takes, then one it rejects, then two more
  const int nd = 5;
  const int32_t bad = e.think_end();  // a special token: no grammar state takes it
  int32_t d[nd] = {doc[3], doc[4], bad, doc[5], doc[6]};
  std::vector<uint32_t> w((nd + 1) * (size_t)kMaskWords, 0xdeadbeefu), w2 = w, one(kMaskWords);
  int8_t kind[nd + 1], kind2[nd + 1], k1[1];
  const int masked = st.walk(d, nd, w.data(), kind);
  // rows 0..2 are masked (row 2 samples under the state after two accepted drafts: its mask rejects the bad draft, so
  // the chain is cut there); rows 3.. are behind the cut: free (never committed), their words untouched
  CHECK(masked == 3 && kind[0] == kRowMasked && kind[1] == kRowMasked && kind[2] == kRowMasked);
  CHECK(kind[3] == kRowFree && kind[4] == kRowFree && kind[5] == kRowFree);
  CHECK(!mask_allows(w.data() + 2 * (size_t)kMaskWords, bad));
  CHECK(w[3 * (size_t)kMaskWords] == 0xdeadbeefu);
  // each masked row is the mask of the state after the drafts before it, exactly
  for (int j = 0; j < 3; ++j) {
    ref.walk(nullptr, 0, one.data(), k1);
    CHECK(std::memcmp(one.data(), w.data() + j * (size_t)kMaskWords, (size_t)kMaskWords * 4) == 0);
    CHECK(mask_allows(one.data(), j < 2 ? d[j] : doc[5]));
    if (j < 2) CHECK(ref.commit(d[j]));
  }
  // the walk left the committed state alone: the same walk again gives the same bytes, and the document still completes
  CHECK(st.committed() == 3 && st.walk(d, nd, w2.data(), kind2) == 3);
  CHECK(std::memcmp(w.data(), w2.data(), 3 * (size_t)kMaskWords * 4) == 0 && std::memcmp(kind, kind2, nd + 1) == 0);
  for (size_t i = 3; i < doc.size(); ++i) CHECK(st.commit(doc[i]));
  // a chain that runs into the document's end: the stop id as a draft ends the request, the rows behind it are free
  const int32_t tail[2] = {1, doc[0]};
  int8_t k3[3];
  std::vector<uint32_t> w3(3 * (size_t)kMaskWords);
  CHECK(st.walk(tail, 2, w3.data(), k3) == 1 && k3[0] == kRowMasked && k3[1] == kRowFree && k3[2] == kRowFree);
  CHECK(st.phase() == kActive && st.commit(1) && st.phase() == kTerminated);
  // a draft outside the vocabulary cuts the chain as a rejected one does
  State s2(g, e, false, stop, 1);
  const int32_t odd[2] = {-5, doc[0]};
  CHECK(s2.walk(odd, 2, w3.data(), k3) == 1 && k3[1] == kRowFree);
}

static void test_forced(Engine& e, const Greedy& tok) {
  std::string err;
  const int32_t stop[1] = {1};
  auto g = e.compile(spec(kEbnf, "root ::= \"<<fixed-prefix>>\" [a-z] \"-tail\""), &err);
  CHECK(g != nullptr);
  State st(g, e, false, stop, 1);
  int32_t f[64];
  // Singleton masks. Forced TEXT is rarely a forced TOKEN: several tokens spell the start of "<<fixed-prefix>>"
  // ("<", "<<", ...), so its masks are not singletons and the strict chain is short or empty. Whatever it returns,
  // each token was the only one its mask allowed, and the chain stops at the first choice.
  const int n = st.forced(f, 64);
  std::string text;
  for (int i = 0; i < n; ++i) text += e.token_text(f[i]);
  std::printf("  singleton chain from the start: %d tokens \"%s\"\n", n, text.c_str());
  CHECK(st.committed() == 0 && std::string("<<fixed-prefix>>").compare(0, text.size(), text) == 0);
  State walk(g, e, false, stop, 1);
  std::vector<uint32_t> w(kMaskWords);
  int8_t kind[1];
  for (int i = 0; i < n; ++i) {
    int only = -1;
    walk.walk(nullptr, 0, w.data(), kind);
    CHECK(mask_count2(w.data(), &only) == 1 && only == f[i]);
    CHECK(walk.commit(f[i]));
  }
  int only = -1;
  walk.walk(nullptr, 0, w.data(), kind);
  CHECK(n == 64 || mask_count2(w.data(), &only) != 1);
  // a grammar whose every step IS one token: a chain of singletons to the end, never the stop id
  const std::vector<int32_t> word = tok("zebra");
  if (word.size() == 1) {
    auto g1 = e.compile(spec(kEbnf, "root ::= \"zebra\" [0-9]"), &err);
    State s1(g1, e, false, stop, 1);
    // "zebra" itself is not forced (z, ze, ... spell its start); after it one of ten digits: no singleton either
    CHECK(s1.forced(f, 8) <= 1);
  }
  // With guesses (DSGB10_GRAMMAR_FORCE=2): the longest token that spells the start of the forced text, never its last
  // character. Every guess is a token the mask allows, so the walk accepts the whole chain as drafts; whether the
  // MODEL writes that tokenization is for verification to say.
  const int ng = st.forced(f, 64, true);
  text.clear();
  for (int i = 0; i < ng; ++i) text += e.token_text(f[i]);
  std::printf("  with guesses: %d tokens \"%s\"\n", ng, text.c_str());
  CHECK(ng >= 1 && ng >= n && std::string("<<fixed-prefix>>").compare(0, text.size(), text) == 0 && st.committed() == 0);
  std::vector<uint32_t> ws((ng + 1) * (size_t)kMaskWords);
  std::vector<int8_t> ks(ng + 1);
  CHECK(st.walk(f, ng, ws.data(), ks.data()) == ng + 1);
  CHECK(st.forced(f, 2, true) == std::min(ng, 2));
  State th(g, e, true, stop, 1);
  CHECK(th.forced(f, 8, true) == 0);  // a thinking state forces nothing
}

static void test_determinism(Engine& e, const Greedy& tok) {
  std::string err;
  const int32_t stop[1] = {1};
  const Spec s = spec(kJsonSchema,
                      "{\"type\":\"object\",\"properties\":{\"tags\":{\"type\":\"array\",\"items\":{\"enum\":[\"a\",\"b\"]},\"minItems\":1},"
                      "\"v\":{\"anyOf\":[{\"type\":\"number\"},{\"type\":\"null\"}]}},\"required\":[\"tags\",\"v\"]}");
  auto g = e.compile(s, &err);
  CHECK(g != nullptr);
  // a second engine from the same tokenizer text is another rank: the same vocabulary hash, and masks equal byte for byte
  const std::vector<int32_t> doc = tok("{\"tags\": [\"a\", \"b\"], \"v\": -1.5e3}");
  State a(g, e, false, stop, 1), b(g, e, false, stop, 1);
  std::vector<uint32_t> wa(kMaskWords), wb(kMaskWords);
  int8_t ka[1], kb[1];
  for (size_t i = 0; i <= doc.size(); ++i) {
    a.walk(nullptr, 0, wa.data(), ka), b.walk(nullptr, 0, wb.data(), kb);
    CHECK(ka[0] == kb[0] && std::memcmp(wa.data(), wb.data(), (size_t)kMaskWords * 4) == 0);
    if (i < doc.size()) {
      CHECK(mask_allows(wa.data(), doc[i]));
      CHECK(a.commit(doc[i]) && b.commit(doc[i]));
    }
  }
}

static void test_ranks(const std::string& path, Engine& e, const Greedy& tok) {
  std::string err;
  std::unique_ptr<Engine> e2 = Engine::open(path, model::kVocab, &err);
  CHECK(e2 && e2->vocab_hash() == e.vocab_hash() && e2->think_end() == e.think_end());
  const int32_t stop[1] = {1};
  const Spec s = spec(kJsonSchema, kSchema);
  auto g1 = e.compile(s, &err), g2 = e2->compile(s, &err);
  State a(g1, e, false, stop, 1), b(g2, *e2, false, stop, 1);
  std::vector<uint32_t> wa(kMaskWords), wb(kMaskWords);
  int8_t ka[1], kb[1];
  uint64_t ha = 0, hb = 0;
  for (int32_t t : tok("{\"name\": \"x\\n\\u00e9\", \"n\": -7}")) {
    a.walk(nullptr, 0, wa.data(), ka), b.walk(nullptr, 0, wb.data(), kb);
    CHECK(std::memcmp(wa.data(), wb.data(), (size_t)kMaskWords * 4) == 0);
    MaskHdr h{};
    h.row[0] = 0;
    ha ^= mask_hash(h, 1, wa.data()), hb ^= mask_hash(h, 1, wb.data());
    CHECK(a.commit(t) && b.commit(t));
  }
  CHECK(ha == hb);
}

static void test_tools(Engine& e, const Greedy& /*plain*/) {
  const Greedy tok(e, true);  // the tool view: ｜DSML｜ is its token
  // the DSML call block as the front-end's structural tag describes it (frontend/src/grammar.rs)
  const std::string D = "\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C";
  auto tag = [&](const std::string& name, const std::string& schema) {
    return "{\"type\":\"tag\",\"begin\":\"<" + D + " invoke name=\\\"" + name + "\\\">\\n\",\"content\":{\"type\":\"json_schema\",\"json_schema\":" +
           schema + ",\"style\":\"deepseek_v4_1_xml\"},\"end\":\"</" + D + " invoke>\\n\"}";
  };
  const std::string P = "{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},\"days\":{\"type\":\"integer\"}},\"required\":[\"city\",\"days\"]}";
  auto calls = [&](bool one) {
    return "{\"type\":\"structural_tag\",\"format\":{\"type\":\"sequence\",\"elements\":[{\"type\":\"const_string\",\"value\":\"\\n\\n<" + D +
           " calls>\\n\"},{\"type\":\"tags_with_separator\",\"tags\":[" + tag("get_weather", P) + "," + tag("noop", "{\"type\":\"object\"}") +
           "],\"separator\":\"\",\"at_least_one\":true,\"stop_after_first\":" + (one ? "true" : "false") +
           "},{\"type\":\"const_string\",\"value\":\"</" + D + " calls>\"}]}}";
  };
  std::string err;
  const int32_t stop[1] = {1};
  auto g1 = e.compile(spec(kStructuralTag, calls(true)), &err);
  auto gn = e.compile(spec(kStructuralTag, calls(false), kParallel), &err);
  CHECK(g1 && gn);
  if (!g1 || !gn) {
    std::printf("  tool grammar: %s\n", err.c_str());
    return;
  }
  const std::string call = "<" + D + " invoke name=\"get_weather\">\n<" + D + " parameter name=\"city\" string=\"true\">Paris</" + D +
                           " parameter>\n<" + D + " parameter name=\"days\" string=\"false\">3</" + D + " parameter>\n</" + D + " invoke>\n";
  const std::string open = "\n\n<" + D + " calls>\n", close = "</" + D + " calls>";
  auto run = [&](std::shared_ptr<const Compiled> g, const std::string& text, bool want_end) {
    State st(g, e, false, stop, 1);
    for (int32_t t : tok(text))
      if (!st.commit(t)) return false;
    std::vector<uint32_t> w(kMaskWords);
    int8_t kind[1];
    st.walk(nullptr, 0, w.data(), kind);
    return kind[0] == kRowMasked && mask_allows(w.data(), 1) == want_end;
  };
  CHECK(run(g1, open + call + close, true));
  CHECK(!run(g1, open + call + call + close, true));  // exactly one call
  CHECK(run(gn, open + call + call + close, true));
  CHECK(!run(g1, open + close, true));                // at least one
  CHECK(!run(g1, open + "<" + D + " invoke name=\"rm_rf\">\n", false));  // only the listed tools
  // a required parameter may not be left out
  const std::string short_call = "<" + D + " invoke name=\"get_weather\">\n<" + D + " parameter name=\"city\" string=\"true\">Paris</" + D +
                                 " parameter>\n</" + D + " invoke>\n";
  CHECK(!run(g1, open + short_call + close, true));
  // the forced opening is a chain of singletons (jump-forward's best case)
  // a spelled-out marker is not the grammar's: every bar is the ｜DSML｜ token
  {
    State st(g1, e, false, stop, 1);
    for (int32_t t : tok("\n\n<")) CHECK(st.commit(t));
    std::vector<uint32_t> w(kMaskWords);
    int8_t kind[1];
    st.walk(nullptr, 0, w.data(), kind);
    int only = -1;
    CHECK(mask_count2(w.data(), &only) == 1 && e.token_text(only, true) == D);
  }
  State st(g1, e, false, stop, 1);
  int32_t f[32];
  const int n = st.forced(f, 32), ng = st.forced(f, 32, true);
  std::string text;
  for (int i = 0; i < ng; ++i) text += e.token_text(f[i], true);
  std::printf("  a forced call opens with %d forced tokens, %d with guesses\n", n, ng);
  CHECK(ng >= 3 && open.compare(0, std::min(open.size(), text.size()), text, 0, std::min(open.size(), text.size())) == 0);
}

// tool_choice "none" (frontend/src/grammar.rs NO_CALLS_REGEX): any text, and no special token, so never ｜DSML｜
static void test_no_calls(Engine& e, const Greedy& tok) {
  const std::string D = "\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C";
  const int32_t dsml = Greedy(e, true)(D)[0];
  CHECK(e.token_text(dsml, true) == D && e.token_text(dsml).empty());
  std::string err;
  double ms = 0;
  auto g = e.compile(spec(kRegex, "[\\s\\S]*"), &err, &ms);
  CHECK(g != nullptr);
  if (!g) {
    std::printf("  no-calls grammar: %s\n", err.c_str());
    return;
  }
  const int32_t stop[1] = {1};
  State st(g, e, false, stop, 1);
  std::vector<uint32_t> w(kMaskWords);
  int8_t kind[1];
  // what the model writes instead of a call: prose, code, markup, a literal "DSML" and bars, other scripts
  const std::string text = "I can't call get_weather here, but: <b>Paris</b> {\"days\": 3}\n\tfn f() {}\n"
                           "a literal DSML and \xEF\xBD\x9C bars \xEF\xBD\x9C; caf\xC3\xA9, \xE5\x8C\x97\xE4\xBA\xAC \xF0\x9F\x99\x82";
  int steps = 0;
  const double t0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
  for (int32_t t : tok(text)) {
    st.walk(nullptr, 0, w.data(), kind);
    ++steps;
    int n = 0;
    for (int i = 0; i < e.vocab(); ++i) n += mask_allows(w.data(), i);
    CHECK(mask_allows(w.data(), t) && !mask_allows(w.data(), dsml) && !mask_allows(w.data(), e.think_end()));
    // the stop is allowed wherever the text is whole characters: inside one (the next token goes on with a
    // continuation byte) only the bytes that can complete it are
    const unsigned char b0 = (unsigned char)e.token_text(t)[0];
    CHECK(mask_allows(w.data(), 1) || (b0 >= 0x80 && b0 < 0xC0 && n < 1000));
    CHECK(st.commit(t));
  }
  const double t1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
  int special = 0;
  for (int t = 128000; t < e.vocab(); ++t) special += mask_allows(w.data(), t) && t != 1;
  CHECK(special == 0);
  std::printf("  no-calls grammar: compiled in %.1f ms, %d steps, %.3f ms a step (mask and count)\n", ms, steps,
              steps ? (t1 - t0) / steps : 0.0);
  // the stop token ends it anywhere
  CHECK(st.commit(1) && st.phase() == kTerminated);
}

static void test_speed(Engine& e) {
  // a typical schema: 30 properties, nesting depth 5. Under 50 ms on the Grace cores is the requirement; this
  // prints what this machine does and fails only past 500 ms (a regression of an order of magnitude).
  std::string props, req;
  for (int i = 0; i < 26; ++i) {
    props += "\"p" + std::to_string(i) + "\":{\"type\":\"" + (i % 3 == 0 ? "integer" : i % 3 == 1 ? "string" : "boolean") + "\"},";
    req += "\"p" + std::to_string(i) + "\",";
  }
  const std::string nest =
      "\"o\":{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"array\",\"items\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"number\"},"
      "\"y\":{\"enum\":[\"a\",\"b\"]},\"z\":{\"type\":\"object\",\"properties\":{\"w\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}}}},"
      "\"required\":[\"x\"]}}},\"required\":[\"a\"]}";
  const std::string body = "{\"type\":\"object\",\"properties\":{" + props + nest + "},\"required\":[" + req + "\"o\"]}";
  std::string err;
  double ms = 0;
  CHECK(e.compile(spec(kJsonSchema, body), &err, &ms) != nullptr);
  std::printf("  30-property depth-5 schema compiled in %.1f ms\n", ms);
  CHECK(ms < 500.0);
  double hit = -1;
  CHECK(e.compile(spec(kJsonSchema, body), &err, &hit) && hit == 0);
}

static void test_hub(const std::string& path, const Greedy& tok) {
  std::string err;
  Hub hub(Engine::open(path, model::kVocab, &err), 3);
  hub.add(7, spec(kJsonSchema, kSchema, kAfterThink), true, {1});
  hub.add(8, spec(kJsonSchema, "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"wibble\"}}}"), false, {1});
  hub.add(9, spec(kJsonSchema, kSchema, kAfterThink), false, {1});  // thinking off: active at once
  CHECK(hub.has(7) && !hub.has(6));
  State* s7 = hub.get(7, &err);
  CHECK(s7 && s7->phase() == kThinking && hub.get(7) == s7);
  CHECK(!hub.get(8, &err) && !err.empty() && !hub.get(6));
  State* s9 = hub.get(9);
  CHECK(s9 && s9->phase() == kActive);
  // the pool: every index once
  std::vector<int> hit(37, 0);
  for (int rep = 0; rep < 50; ++rep) hub.parallel(37, [&](int i) { __atomic_add_fetch(&hit[i], 1, __ATOMIC_RELAXED); });
  bool all = true;
  for (int v : hit) all &= v == 50;
  CHECK(all);
  hub.drop(7), hub.drop(8);
  CHECK(!hub.has(7) && hub.stats().requests == 3 && hub.stats().compile_fail == 1);
}

// Drafts are lossless under a grammar, at the host's level: a constrained stream decoded with drafts (rows masked by the walk, a draft accepted
// when it is the sample of the row before it, the rows behind the first rejected draft dropped) is, token for token,
// the stream decoded one row a step. The "model" is a hash of (seed, position, token before); the sampler is the
// reference sampler; drafts are the right tokens most of the time and wrong ones the rest, including drafts the grammar
// rejects.
static void fake_logits(const Engine& e, uint64_t seed, int pos, int32_t prev, int emitted, float* l) {
  const uint64_t base = ref::mix64(seed ^ 0xABCDEFull) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)(uint32_t)prev << 32);
  for (int t = 0; t < e.vocab(); ++t) {
    const uint64_t h = ref::mix64(base + (uint64_t)t * 0xD1B54A32D192ED03ull);
    const std::string& s = e.token_text(t);
    const float b = s.empty() ? -4.f : (s.size() == 1 && std::strchr("\"}]:,", s[0])) ? 6.f : -0.2f * (float)s.size();
    l[t] = (float)(h >> 40) * (3.0f / 16777216.0f) + b;
  }
  l[1] = -6.f + 0.4f * (float)emitted;
  if (e.think_end() >= 0) l[e.think_end()] = -3.f + 0.5f * (float)emitted;
}
static void test_spec_sim(Engine& e) {
  std::string err;
  const int32_t stop[1] = {1};
  const int V = e.vocab();
  std::vector<float> l(V);
  int streams = 0, steps = 0, drafted = 0, accepted = 0, cuts = 0;
  for (int variant = 0; variant < 6; ++variant) {
    const bool thinking = variant & 1;
    const Spec s = variant < 4 ? spec(kJsonSchema, kSchema, thinking ? kAfterThink : 0) : spec(kJsonObject, "", thinking ? kAfterThink : 0);
    auto g = e.compile(s, &err);
    ref::Samp sp;
    sp.seed = 99 + variant;
    if (variant >= 2) sp.temperature = 0.9f;
    if (variant == 3) sp.top_p = 0.9f, sp.gum = true;
    if (variant == 5) sp.top_k = 20;
    // the reference stream: one row a step
    std::vector<int32_t> A;
    {
      State st(g, e, thinking, stop, 1);
      std::vector<uint32_t> w(kMaskWords);
      int8_t k[1];
      int32_t prev = 0;
      while (A.size() < 200 && st.phase() != kTerminated) {
        st.walk(nullptr, 0, w.data(), k);
        fake_logits(e, sp.seed, (int)A.size(), prev, (int)A.size(), l.data());
        sp.pos = (int)A.size();
        const int t = ref::sample(l.data(), V, k[0] == kRowMasked ? w.data() : nullptr, sp).token;
        CHECK(t >= 0 && st.commit(t));
        if (t < 0) break;
        A.push_back(t), prev = t;
      }
      CHECK(st.phase() == kTerminated || A.size() == 200);
    }
    // the drafted stream
    for (int nd : {1, 3, 7}) {
      State st(g, e, thinking, stop, 1);
      std::vector<uint32_t> w((size_t)(nd + 1) * kMaskWords);
      std::vector<int32_t> B;
      int32_t prev = 0;
      std::mt19937_64 rng(variant * 100 + nd);
      while (B.size() < A.size() && st.phase() != kTerminated) {
        int32_t d[8];
        for (int j = 0; j < nd; ++j) {
          const size_t at = B.size() + j;
          d[j] = (rng() % 10 < 7 && at < A.size()) ? A[at] : (int32_t)(rng() % (uint64_t)V);  // right, or anything
        }
        int8_t kind[8];
        st.walk(d, nd, w.data(), kind);
        ++steps, drafted += nd;
        int32_t in = prev;
        for (int j = 0; j <= nd && B.size() < A.size(); ++j) {
          fake_logits(e, sp.seed, (int)B.size(), in, (int)B.size(), l.data());
          sp.pos = (int)B.size();
          CHECK(kind[j] != kRowDead);
          const int t = ref::sample(l.data(), V, kind[j] == kRowMasked ? w.data() + (size_t)j * kMaskWords : nullptr, sp).token;
          // every row the chain reaches was masked by the state it is committed into (or is free because the
          // request is thinking): the commit never faults
          CHECK(t >= 0 && st.commit(t));
          B.push_back(t), in = t;
          if (st.phase() == kTerminated) break;
          if (j < nd && d[j] != t) {
            ++cuts;
            break;
          }
          if (j < nd) ++accepted;
        }
        prev = in;
      }
      CHECK(B == A);
      ++streams;
    }
  }
  std::printf("  drafted = undrafted on %d streams (%d steps, %d of %d drafts accepted, %d chains cut)\n", streams, steps, accepted, drafted, cuts);
  CHECK(accepted > 50 && cuts > 20);
}

int main(int argc, char** argv) {
  test_layout();
  test_spec();
  std::printf("layout and spec: %d checks, %d failed\n", g_checks, g_fail);
  const char* env = std::getenv("DSGB10_TOKENIZER");
  const std::string path = argc > 1 ? argv[1] : env ? env : "";
  if (path.empty()) {
    std::printf("SKIP: the matcher tests need the checkpoint's tokenizer.json (argument or DSGB10_TOKENIZER)\n");
    return g_fail ? 1 : 77;
  }
  std::string err;
  std::unique_ptr<Engine> e = Engine::open(path, model::kVocab, &err);
  if (!e) {
    std::printf("FAIL: %s\n", err.c_str());
    return 1;
  }
  std::printf("tokenizer %s: vocabulary hash %016llx, </think> %d\n", path.c_str(), (unsigned long long)e->vocab_hash(), e->think_end());
  const Greedy tok(*e);
  test_cache(*e);
  test_matcher(*e, tok);
  test_walk(*e, tok);
  test_forced(*e, tok);
  test_determinism(*e, tok);
  test_ranks(path, *e, tok);
  test_tools(*e, tok);
  test_no_calls(*e, tok);
  test_speed(*e);
  test_hub(path, tok);
  test_spec_sim(*e);
  std::printf("%s: %d checks, %d failed\n", g_fail ? "FAILED" : "PASSED", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
