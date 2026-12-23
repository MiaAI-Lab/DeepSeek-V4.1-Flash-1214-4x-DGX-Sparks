// grammar.h over xgrammar v0.2.8 (Apache-2.0; NOTICE). The tokenizer set-up follows TensorFold's tf_grammar.cc
// (MiaAI-Lab/DeepSeek-V4.1-Flash-1017-4x-DGX-Sparks-TensorFold, patch 0036, Apache-2.0) for the same tokenizer:
// the encoded vocabulary from tokenizer.json's model.vocab and added_tokens, the vocabulary type xgrammar detects
// (byte level), JSON schemas compiled strict with any whitespace bounded to 32.
#include "grammar/grammar.h"

#include <dlpack/dlpack.h>
#include <picojson.h>
#include <xgrammar/xgrammar.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <list>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>

namespace grammar {

// ---- sha256 (FIPS 180-4) ---------------------------------------------------------------------------------------
namespace {
constexpr uint32_t kK[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
inline uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
void sha_block(uint32_t h[8], const uint8_t* p) {
  uint32_t w[64];
  for (int i = 0; i < 16; ++i)
    w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
  for (int i = 16; i < 64; ++i) {
    const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
  for (int i = 0; i < 64; ++i) {
    const uint32_t t1 = hh + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + kK[i] + w[i];
    const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
    hh = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
  }
  h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e, h[5] += f, h[6] += g, h[7] += hh;
}
}  // namespace

void sha256(const void* data, size_t n, uint8_t out[32]) {
  uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  const uint8_t* p = static_cast<const uint8_t*>(data);
  size_t i = 0;
  for (; i + 64 <= n; i += 64) sha_block(h, p + i);
  uint8_t tail[128] = {};
  const size_t r = n - i;
  if (r) std::memcpy(tail, p + i, r);
  tail[r] = 0x80;
  const size_t tn = r + 9 <= 64 ? 64 : 128;
  const uint64_t bits = (uint64_t)n * 8;
  for (int k = 0; k < 8; ++k) tail[tn - 1 - k] = (uint8_t)(bits >> (8 * k));
  sha_block(h, tail);
  if (tn == 128) sha_block(h, tail + 64);
  for (int k = 0; k < 8; ++k)
    out[4 * k] = (uint8_t)(h[k] >> 24), out[4 * k + 1] = (uint8_t)(h[k] >> 16), out[4 * k + 2] = (uint8_t)(h[k] >> 8),
    out[4 * k + 3] = (uint8_t)h[k];
}

std::array<uint8_t, 32> spec_hash(uint8_t kind, uint8_t flags, const std::string& body) {
  std::string m;
  m.reserve(body.size() + 2);
  m.push_back((char)kind), m.push_back((char)flags);
  m += body;
  std::array<uint8_t, 32> h{};
  sha256(m.data(), m.size(), h.data());
  return h;
}

bool parse_spec(const void* p, size_t n, Spec* out, std::string* err) {
  auto fail = [&](const char* m) {
    if (err) *err = m;
    return false;
  };
  const uint8_t* b = static_cast<const uint8_t*>(p);
  if (n < kSpecHeader) return fail("grammar section truncated");
  uint32_t len;
  std::memcpy(&len, b + 4, 4);
  if (b[0] < kJsonSchema || b[0] > kEbnf) return fail("grammar section: unknown kind");
  if (b[2] || b[3]) return fail("grammar section: reserved bytes set");
  if (len > kMaxBody) return fail("grammar section: body over 1 MiB");
  if (n != kSpecHeader + len) return fail("grammar section: size is not the header's");
  out->kind = b[0], out->flags = b[1];
  std::memcpy(out->hash.data(), b + 8, 32);
  out->body.assign(reinterpret_cast<const char*>(b) + kSpecHeader, len);
  if (spec_hash(out->kind, out->flags, out->body) != out->hash) return fail("grammar section: hash is not the content's");
  return true;
}

std::vector<uint8_t> encode_spec(const Spec& s) {
  std::vector<uint8_t> v(kSpecHeader + s.body.size());
  v[0] = s.kind, v[1] = s.flags;
  const uint32_t len = (uint32_t)s.body.size();
  std::memcpy(v.data() + 4, &len, 4);
  std::memcpy(v.data() + 8, s.hash.data(), 32);
  if (len) std::memcpy(v.data() + kSpecHeader, s.body.data(), len);
  return v;
}

std::string hex(const std::array<uint8_t, 32>& h, int bytes) {
  static const char* d = "0123456789abcdef";
  std::string s;
  for (int i = 0; i < bytes && i < 32; ++i) s.push_back(d[h[i] >> 4]), s.push_back(d[h[i] & 15]);
  return s;
}

int mask_count2(const uint32_t* w, int* only) {
  int n = 0, at = -1;
  for (int i = 0; i < kMaskWords; ++i) {
    if (!w[i]) continue;
    n += __builtin_popcount(w[i]);
    if (n > 1) return 2;
    at = i * 32 + __builtin_ctz(w[i]);
  }
  if (only) *only = at;
  return n;
}

// ---- compilation -----------------------------------------------------------------------------------------------
class Compiled {
 public:
  xgrammar::CompiledGrammar g;
  bool tool = false;  // compiled against the tool view of the vocabulary
  explicit Compiled(xgrammar::CompiledGrammar x, bool t = false) : g(std::move(x)), tool(t) {}
};

namespace {

// xgrammar's error without its timestamp and source location, first line only (tf_grammar.cc message()).
std::string clean(const char* text) {
  std::string t(text);
  t = t.substr(0, t.find('\n'));
  if (!t.empty() && t[0] == '[') {
    const size_t close = t.find("] ");
    const size_t colon = close == std::string::npos ? close : t.find(": ", close + 2);
    if (colon != std::string::npos) {
      const std::string where = t.substr(close + 2, colon - close - 2);
      const size_t last = where.rfind(':');
      bool line = last != std::string::npos && last + 1 < where.size() && where.find(' ') == std::string::npos;
      for (size_t i = last + 1; line && i < where.size(); ++i) line = where[i] >= '0' && where[i] <= '9';
      if (line) t = t.substr(colon + 2);
    }
  }
  return t;
}

struct HashKey {
  size_t operator()(const std::array<uint8_t, 32>& h) const {
    size_t x;
    std::memcpy(&x, h.data(), sizeof x);
    return x;
  }
};

// JSON-schema keywords xgrammar v0.2.8 accepts and does not enforce (probed: a violating instance is accepted, at
// most with a log line). A reply held to such a schema could end `stop` and not validate, so the schema is refused
// instead, by name. Walks schemas only where schemas are (a property NAMED "not" is not the keyword).
std::string unenforced(const picojson::value& v, int depth = 0) {
  if (!v.is<picojson::object>() || depth > 64) return "";
  const auto& o = v.get<picojson::object>();
  auto has = [&](const char* k) { return o.find(k) != o.end(); };
  for (const char* k : {"not", "if", "then", "else", "dependentRequired", "dependentSchemas"})
    if (has(k)) return std::string("unsupported JSON schema keyword \"") + k + "\" (it would not be enforced)";
  if (has("uniqueItems") && o.at("uniqueItems").is<bool>() && o.at("uniqueItems").get<bool>())
    return "unsupported JSON schema keyword \"uniqueItems\" (it would not be enforced)";
  if (has("allOf") && o.at("allOf").is<picojson::array>() && o.at("allOf").get<picojson::array>().size() != 1)
    return "unsupported JSON schema keyword \"allOf\" with more than one schema (it would not be enforced)";
  const bool bounded = has("minLength") || has("maxLength");
  if (has("format") && o.at("format").is<std::string>()) {
    static const char* const known[] = {"date", "time", "date-time", "email", "uuid", "ipv4", "ipv6", "hostname", "uri",
                                        "uri-reference", "uri-template", "duration", "json-pointer", "relative-json-pointer"};
    const std::string& f = o.at("format").get<std::string>();
    bool ok = false;
    for (const char* k : known) ok |= f == k;
    if (!ok) return "unsupported string format \"" + f + "\" (it would not be enforced)";
    if (bounded) return "unsupported: \"format\" together with minLength / maxLength (the length would not be enforced)";
  }
  if (has("pattern") && bounded)
    return "unsupported: \"pattern\" together with minLength / maxLength (the length would not be enforced)";
  for (const char* k : {"properties", "patternProperties", "$defs", "definitions"})
    if (has(k) && o.at(k).is<picojson::object>())
      for (const auto& kv : o.at(k).get<picojson::object>()) {
        const std::string e = unenforced(kv.second, depth + 1);
        if (!e.empty()) return e;
      }
  for (const char* k : {"items", "additionalProperties", "contains", "propertyNames", "unevaluatedItems", "unevaluatedProperties"})
    if (has(k)) {
      const std::string e = unenforced(o.at(k), depth + 1);
      if (!e.empty()) return e;
    }
  for (const char* k : {"prefixItems", "anyOf", "oneOf", "allOf"})
    if (has(k) && o.at(k).is<picojson::array>())
      for (const auto& x : o.at(k).get<picojson::array>()) {
        const std::string e = unenforced(x, depth + 1);
        if (!e.empty()) return e;
      }
  return "";
}
// a structural tag: every "json_schema" inside it
std::string unenforced_in_tag(const picojson::value& v, int depth = 0) {
  if (depth > 64) return "";
  if (v.is<picojson::array>()) {
    for (const auto& x : v.get<picojson::array>()) {
      const std::string e = unenforced_in_tag(x, depth + 1);
      if (!e.empty()) return e;
    }
  } else if (v.is<picojson::object>()) {
    for (const auto& kv : v.get<picojson::object>()) {
      const std::string e = kv.first == "json_schema" ? unenforced(kv.second) : unenforced_in_tag(kv.second, depth + 1);
      if (!e.empty()) return e;
    }
  }
  return "";
}
std::string precheck(const Spec& s) {
  if (s.kind != kJsonSchema && s.kind != kStructuralTag) return "";
  picojson::value v;
  const std::string perr = picojson::parse(v, s.body);
  if (!perr.empty()) return "the grammar's body is not JSON";
  return s.kind == kJsonSchema ? unenforced(v) : unenforced_in_tag(v);
}

constexpr int kBlanks = 32;  // whitespace a JSON grammar takes in a row, at most (a model may not stall in blanks)
const char* const kAnyObject = "{\"type\": \"object\"}";

}  // namespace

struct Engine::Impl {
  int vocab = 0, think_end = -1, dsml = -1;
  uint64_t vhash = 0;
  std::vector<std::string> text, text_tool;  // decoded, "" for special tokens: the plain view, the tool grammars'
  std::unordered_map<std::string, int32_t> spell, spell_tool;  // a text's lowest token id, per view
  size_t longest = 0;
  // two views of the vocabulary: every added token special; and the tool-call grammars', with ｜DSML｜ as text
  std::unique_ptr<xgrammar::TokenizerInfo> info, info_tool;
  std::unique_ptr<xgrammar::GrammarCompiler> comp, comp_tool;
  std::mutex mu;
  struct Slot {
    std::shared_future<std::pair<std::shared_ptr<const Compiled>, std::string>> f;
    std::list<std::array<uint8_t, 32>>::iterator it;
  };
  std::unordered_map<std::array<uint8_t, 32>, Slot, HashKey> cache;
  std::list<std::array<uint8_t, 32>> lru;  // front: the most recent
  size_t cap = 256;
  uint64_t hits = 0, misses = 0;

  std::pair<std::shared_ptr<const Compiled>, std::string> build(const Spec& s) {
    try {
      const std::string pre = precheck(s);
      if (!pre.empty()) return {nullptr, pre};
      switch (s.kind) {
        case kJsonSchema:
          return {std::make_shared<Compiled>(comp->CompileJSONSchema(s.body, true, std::nullopt, std::nullopt, true, kBlanks)), ""};
        case kJsonObject:
          return {std::make_shared<Compiled>(comp->CompileJSONSchema(kAnyObject, true, std::nullopt, std::nullopt, true, kBlanks)), ""};
        case kStructuralTag:
          return {std::make_shared<Compiled>(comp_tool->CompileStructuralTag(s.body), true), ""};
        case kRegex:
          return {std::make_shared<Compiled>(comp->CompileRegex(s.body)), ""};
        case kEbnf:
          return {std::make_shared<Compiled>(comp->CompileGrammar(s.body)), ""};
        default:
          return {nullptr, "unknown grammar kind"};
      }
    } catch (const std::exception& e) {
      return {nullptr, clean(e.what())};
    } catch (...) {
      return {nullptr, "the grammar compiler failed"};
    }
  }
};

Engine::Engine() : d_(std::make_unique<Impl>()) {}
Engine::~Engine() = default;

std::unique_ptr<Engine> Engine::open(const std::string& path, int vocab, std::string* err) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    if (err) *err = "cannot read " + path;
    return nullptr;
  }
  std::stringstream ss;
  ss << f.rdbuf();
  return from_json(ss.str(), vocab, err);
}

std::unique_ptr<Engine> Engine::from_json(const std::string& text, int vocab, std::string* err) {
  auto fail = [&](const std::string& m) {
    if (err) *err = m;
    return std::unique_ptr<Engine>();
  };
  try {
    picojson::value v;
    const std::string perr = picojson::parse(v, text);
    if (!perr.empty() || !v.is<picojson::object>()) return fail("tokenizer.json is not a JSON object");
    const auto& o = v.get<picojson::object>();
    const auto model = o.find("model");
    if (model == o.end() || !model->second.is<picojson::object>()) return fail("tokenizer.json has no model");
    const auto& mo = model->second.get<picojson::object>();
    const auto vit = mo.find("vocab");
    if (vit == mo.end() || !vit->second.is<picojson::object>()) return fail("tokenizer.json's model has no vocab");
    std::vector<std::string> enc(vocab), tool;
    std::vector<char> have(vocab, 0);
    for (const auto& kv : vit->second.get<picojson::object>()) {
      const int64_t id = (int64_t)kv.second.get<double>();
      if (id < 0 || id >= vocab) return fail("tokenizer.json: a token id outside the model's vocabulary");
      enc[id] = kv.first, have[id] = 1;
    }
    std::unique_ptr<Engine> e(new Engine());
    Impl& d = *e->d_;
    d.vocab = vocab;
    // The added tokens (the checkpoint's special tokens, whatever their "special" flag says: <｜User｜>, <think>
    // and ｜DSML｜ are not flagged) are never text to a grammar: an empty string makes xgrammar treat an id as
    // special, which no mask allows and no matcher accepts.
    const auto added = o.find("added_tokens");
    if (added != o.end() && added->second.is<picojson::array>())
      for (const auto& t : added->second.get<picojson::array>()) {
        if (!t.is<picojson::object>()) continue;
        const auto& to = t.get<picojson::object>();
        const auto id = to.find("id"), content = to.find("content");
        if (id == to.end() || content == to.end() || !content->second.is<std::string>()) continue;
        const int64_t i = (int64_t)id->second.get<double>();
        if (i < 0 || i >= vocab) return fail("tokenizer.json: an added token outside the model's vocabulary");
        const std::string& c = content->second.get<std::string>();
        if (c == "</think>") d.think_end = (int)i;
        if (c == "\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C") d.dsml = (int)i;  // ｜DSML｜
        enc[i].clear(), have[i] = 1;
      }
    // ids the file does not name stay empty: special too
    tool = enc;
    if (d.dsml >= 0) tool[d.dsml] = "\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C";
    const std::string meta = xgrammar::TokenizerInfo::DetectMetadataFromHF(text);
    picojson::value mv;
    picojson::parse(mv, meta);
    const auto& mm = mv.get<picojson::object>();
    const auto type = (xgrammar::VocabType)(int)mm.at("vocab_type").get<double>();
    const bool prefix = mm.at("add_prefix_space").get<bool>();
    // no stop ids here: each matcher gets its request's (override_stop_tokens)
    const std::vector<int32_t> none;
    d.info = std::make_unique<xgrammar::TokenizerInfo>(enc, type, vocab, none, prefix);
    // The tool-call grammars hold the markers as text, so a reply could spell a marker's bar in plain characters
    // instead of drawing the ｜DSML｜ token; the model then closes its tags with a second space and the call never
    // parses (TensorFold's tool_grammar.zig `spelled`). With every ordinary token that holds a whole "｜" out of
    // the tool view, a marker is always its token, as the template renders it.
    if (d.dsml >= 0) {
      const auto& dec = d.info->GetDecodedVocab();
      for (int i = 0; i < vocab && i < (int)dec.size(); ++i)
        if (i != d.dsml && !dec[i].empty()) {
          // ... and every token that could start one across a token boundary (it ends inside the bar's bytes)
          const std::string& t = dec[i];
          const bool whole = t.find("\xEF\xBD\x9C") != std::string::npos;
          const bool part = (unsigned char)t.back() == 0xEF || (t.size() >= 2 && t.compare(t.size() - 2, 2, "\xEF\xBD") == 0);
          if (whole || part) tool[i].clear();
        }
    }
    d.info_tool = std::make_unique<xgrammar::TokenizerInfo>(tool, type, vocab, none, prefix);
    // the compilers' own caches are off: ours is keyed by the spec's hash and bounded by entries
    d.comp = std::make_unique<xgrammar::GrammarCompiler>(*d.info, 8, false);
    d.comp_tool = std::make_unique<xgrammar::GrammarCompiler>(*d.info_tool, 8, false);
    d.text = d.info->GetDecodedVocab();
    d.text.resize(vocab);
    d.text_tool = d.info_tool->GetDecodedVocab();
    d.text_tool.resize(vocab);
    for (int i = 0; i < vocab; ++i) {
      if (!d.text[i].empty()) d.spell.emplace(d.text[i], i), d.longest = std::max(d.longest, d.text[i].size());
      if (!d.text_tool[i].empty()) d.spell_tool.emplace(d.text_tool[i], i), d.longest = std::max(d.longest, d.text_tool[i].size());
    }
    uint64_t x = 0xcbf29ce484222325ull;
    auto mix = [&x](const void* p, size_t n) {
      const uint8_t* b = static_cast<const uint8_t*>(p);
      for (size_t i = 0; i < n; ++i) x = (x ^ b[i]) * 0x100000001b3ull;
    };
    const auto& tv = d.info_tool->GetDecodedVocab();
    for (int i = 0; i < vocab; ++i) {
      const std::string& s = i < (int)tv.size() ? tv[i] : std::string();
      const uint32_t n = (uint32_t)s.size();
      mix(&n, 4), mix(s.data(), s.size());
    }
    mix(&d.think_end, 4), mix(&d.dsml, 4), mix(&vocab, 4);
    const int tp = (int)type;
    mix(&tp, 4);
    d.vhash = x;
    return e;
  } catch (const std::exception& ex) {
    return fail(clean(ex.what()));
  } catch (...) {
    return fail("xgrammar failed on the tokenizer");
  }
}

uint64_t Engine::vocab_hash() const { return d_->vhash; }
int Engine::think_end() const { return d_->think_end; }
int Engine::vocab() const { return d_->vocab; }
const std::string& Engine::token_text(int id, bool tool) const {
  static const std::string none;
  const auto& v = tool ? d_->text_tool : d_->text;
  return id >= 0 && id < (int)v.size() ? v[id] : none;
}
void Engine::set_cache(size_t entries) {
  std::lock_guard<std::mutex> l(d_->mu);
  d_->cap = std::max<size_t>(1, entries);
  while (d_->lru.size() > d_->cap) d_->cache.erase(d_->lru.back()), d_->lru.pop_back();
}
size_t Engine::cache_size() const {
  std::lock_guard<std::mutex> l(d_->mu);
  return d_->lru.size();
}
uint64_t Engine::cache_hits() const { return d_->hits; }
uint64_t Engine::cache_misses() const { return d_->misses; }

std::shared_ptr<const Compiled> Engine::compile(const Spec& s, std::string* err, double* ms) {
  Impl& d = *d_;
  std::shared_future<std::pair<std::shared_ptr<const Compiled>, std::string>> f;
  std::promise<std::pair<std::shared_ptr<const Compiled>, std::string>> mine;
  bool build = false;
  {
    std::lock_guard<std::mutex> l(d.mu);
    const auto it = d.cache.find(s.hash);
    if (it != d.cache.end()) {
      ++d.hits;
      d.lru.splice(d.lru.begin(), d.lru, it->second.it);
      f = it->second.f;
    } else {
      ++d.misses;
      build = true;
      f = mine.get_future().share();
      d.lru.push_front(s.hash);
      d.cache.emplace(s.hash, Impl::Slot{f, d.lru.begin()});
    }
  }
  if (ms) *ms = 0;
  if (build) {  // outside the lock: other specs compile meanwhile, the same spec waits on this future
    const auto t0 = std::chrono::steady_clock::now();
    auto r = d.build(s);
    if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    {
      std::lock_guard<std::mutex> l(d.mu);
      if (!r.first) {  // a failure is not cached (the next request reports it afresh) and evicts nothing
        const auto it = d.cache.find(s.hash);
        if (it != d.cache.end()) d.lru.erase(it->second.it), d.cache.erase(it);
      } else {
        // an entry evicted while a request uses it lives on in that request's shared_ptr
        while (d.lru.size() > d.cap) d.cache.erase(d.lru.back()), d.lru.pop_back();
      }
    }
    mine.set_value(std::move(r));
  }
  const auto& r = f.get();
  if (!r.first && err) *err = r.second;
  return r.first;
}

// ---- State -----------------------------------------------------------------------------------------------------
struct State::Impl {
  std::shared_ptr<const Compiled> g;
  xgrammar::GrammarMatcher m;
  std::vector<int32_t> stops;
  std::vector<uint32_t> scratch;  // forced(): a row's mask
  const std::unordered_map<std::string, int32_t>* spell = nullptr;
  size_t longest = 0;
  Impl(std::shared_ptr<const Compiled> c, std::vector<int32_t> st)
      : g(std::move(c)), m(g->g, st, false), stops(std::move(st)), scratch(kMaskWords) {}
  bool is_stop(int32_t t) const { return std::find(stops.begin(), stops.end(), t) != stops.end(); }
  void fill(uint32_t* words) {
    int64_t shape[1] = {kMaskWords};
    DLTensor t{};
    t.data = words;
    t.device = {kDLCPU, 0};
    t.ndim = 1;
    t.dtype = {kDLInt, 32, 1};
    t.shape = shape;
    // xgrammar leaves the words untouched when every token is allowed: start from all ones
    std::memset(words, 0xff, (size_t)kMaskWords * 4);
    m.FillNextTokenBitmask(&t, 0);
  }
};

State::State(std::shared_ptr<const Compiled> g, const Engine& e, bool thinking, const int32_t* stops, int nstops)
    : d_(std::make_unique<Impl>(std::move(g), std::vector<int32_t>(stops, stops + nstops))),
      phase_(thinking && e.think_end() >= 0 ? kThinking : kActive),
      think_end_(e.think_end()) {
  d_->spell = d_->g->tool ? &e.impl()->spell_tool : &e.impl()->spell;
  d_->longest = e.impl()->longest;
}
State::~State() = default;

bool State::commit(int32_t token) {
  ++n_;
  switch (phase_) {
    case kThinking:
      if (token == think_end_) phase_ = kActive;
      return true;
    case kActive: {
      bool ok = false;
      try {
        ok = d_->m.AcceptToken(token);
      } catch (const std::exception& ex) {
        fault_ = clean(ex.what());
      }
      if (!ok) {
        if (fault_.empty()) fault_ = "token " + std::to_string(token) + " is not the grammar's";
        phase_ = kFaulted;
        return false;
      }
      if (d_->m.IsTerminated()) phase_ = kTerminated;
      return true;
    }
    case kTerminated:
      fault_ = "token " + std::to_string(token) + " after the grammar's end";
      phase_ = kFaulted;
      return false;
    default:
      return false;
  }
}

int State::walk(const int32_t* d, int nd, uint32_t* words, int8_t* kind) {
  Phase ph = phase_;
  int acc = 0, masked = 0;
  for (int j = 0; j <= nd; ++j) kind[j] = kRowFree;
  try {
    for (int j = 0; j <= nd; ++j) {
      uint32_t* w = words + (size_t)j * kMaskWords;
      if (ph == kActive) {
        d_->fill(w);
        int only;
        kind[j] = mask_count2(w, &only) == 0 ? kRowDead : kRowMasked;
        masked += kind[j] == kRowMasked;
      } else if (ph == kFaulted) {
        kind[j] = kRowDead;
      }  // thinking, and behind a stop token (the request ends there: what follows is dropped): free
      if (j == nd) break;
      const int32_t t = d[j];
      if (ph == kThinking) {
        if (t == think_end_) ph = kActive;
        continue;
      }
      // a draft the grammar rejects is never accepted (its row's sample is masked, so it cannot equal the draft):
      // verification cuts the chain there, and the rows behind it are never committed
      if (ph != kActive || kind[j] != kRowMasked || t < 0 || t >= model::kVocab || !mask_allows(w, t)) break;
      if (!d_->m.AcceptToken(t)) break;  // never: the mask allowed it
      ++acc;
      if (d_->m.IsTerminated()) ph = kTerminated;
    }
  } catch (const std::exception&) {
    // a matcher fault mid-walk: the rows not reached stay free; a committed token that reaches it faults in commit()
  }
  try {
    if (acc) d_->m.Rollback(acc);  // (xgrammar keeps the whole history: no rollback limit)
  } catch (const std::exception& ex) {
    fail(std::string("rollback failed: ") + ex.what());
  }
  return masked;
}

int State::forced(int32_t* out, int n, bool guess) {
  if (phase_ != kActive) return 0;
  int got = 0;
  try {
    while (got < n) {
      d_->fill(d_->scratch.data());
      int only = -1;
      const int cnt = mask_count2(d_->scratch.data(), &only);
      if (cnt == 0) break;
      if (cnt != 1) {  // no forced token; with guess, the forced text's longest first token (tf_grammar.cc tfg_drafts)
        if (!guess) break;
        const std::string f = d_->m.FindJumpForwardString();
        only = -1;
        for (size_t len = std::min(f.empty() ? 0 : f.size() - 1, d_->longest); len > 0 && only < 0; --len) {
          const auto it = d_->spell->find(f.substr(0, len));
          if (it != d_->spell->end() && mask_allows(d_->scratch.data(), it->second)) only = it->second;
        }
        if (only < 0) break;
      }
      if (d_->is_stop(only)) break;
      if (!d_->m.AcceptToken(only)) break;
      out[got++] = only;
      if (d_->m.IsTerminated()) break;
    }
  } catch (const std::exception&) {
  }
  if (got) d_->m.Rollback(got);
  return got;
}

// ---- Hub -------------------------------------------------------------------------------------------------------
struct Hub::Impl {
  struct Entry {
    Spec spec;
    bool thinking = false;
    std::vector<int32_t> stops;
    std::shared_future<std::pair<std::shared_ptr<const Compiled>, std::string>> f;
    std::unique_ptr<State> st;
    std::string err;
  };
  mutable std::mutex mu;
  std::unordered_map<int, Entry> map;
  Stats stats;
  // the pool
  std::vector<std::thread> th;
  std::mutex pmu;
  std::condition_variable pcv, dcv;
  const std::function<void(int)>* job = nullptr;
  int next = 0, total = 0, left = 0;
  uint64_t gen = 0;
  bool stop = false;
  void worker() {
    uint64_t seen = 0;
    std::unique_lock<std::mutex> l(pmu);
    for (;;) {
      pcv.wait(l, [&] { return stop || (job && gen != seen && next < total); });
      if (stop) return;
      const uint64_t g = gen;
      while (job && gen == g && next < total) {
        const int i = next++;
        const auto* fn = job;
        l.unlock();
        (*fn)(i);
        l.lock();
        if (--left == 0) dcv.notify_all();
      }
      seen = g;
    }
  }
};

Hub::Hub(std::unique_ptr<Engine> e, int threads) : eng_(std::move(e)), d_(std::make_unique<Impl>()) {
  for (int i = 0; i < std::max(0, threads); ++i) d_->th.emplace_back([this] { d_->worker(); });
}
Hub::~Hub() {
  {
    std::lock_guard<std::mutex> l(d_->pmu);
    d_->stop = true;
  }
  d_->pcv.notify_all();
  for (auto& t : d_->th) t.join();
}

void Hub::add(int id, Spec s, bool thinking, std::vector<int32_t> stops) {
  Impl::Entry e;
  e.thinking = thinking && (s.flags & kAfterThink);
  e.stops = std::move(stops);
  e.spec = std::move(s);
  Engine* eng = eng_.get();
  Impl* d = d_.get();
  const Spec* sp = nullptr;
  {
    std::lock_guard<std::mutex> l(d->mu);
    ++d->stats.requests;
    auto& slot = d->map[id];
    slot = std::move(e);
    sp = &slot.spec;
    // compiled off the command thread: the request's prefill runs meanwhile, and get() waits if it must
    const Spec copy = *sp;
    slot.f = std::async(std::launch::async, [eng, d, copy] {
               std::string err;
               double ms = 0;
               auto g = eng->compile(copy, &err, &ms);
               std::lock_guard<std::mutex> l2(d->mu);
               if (ms > 0) ++d->stats.compiles, d->stats.compile_ms_sum += ms, d->stats.compile_ms_max = std::max(d->stats.compile_ms_max, ms);
               if (!g) ++d->stats.compile_fail;
               return std::make_pair(g, err);
             }).share();
  }
}

void Hub::drop(int id) {
  std::shared_future<std::pair<std::shared_ptr<const Compiled>, std::string>> f;
  {
    std::lock_guard<std::mutex> l(d_->mu);
    const auto it = d_->map.find(id);
    if (it == d_->map.end()) return;
    f = it->second.f;
    d_->map.erase(it);
  }
  if (f.valid()) f.wait();  // the compile's thread ends before its entry's future does
}

bool Hub::has(int id) const {
  std::lock_guard<std::mutex> l(d_->mu);
  return d_->map.count(id) > 0;
}

State* Hub::get(int id, std::string* err) {
  std::shared_future<std::pair<std::shared_ptr<const Compiled>, std::string>> f;
  {
    std::lock_guard<std::mutex> l(d_->mu);
    const auto it = d_->map.find(id);
    if (it == d_->map.end()) {
      if (err) *err = "no grammar under this id";
      return nullptr;
    }
    if (it->second.st) return it->second.st.get();
    if (!it->second.err.empty()) {
      if (err) *err = it->second.err;
      return nullptr;
    }
    f = it->second.f;
  }
  const auto& r = f.get();
  std::lock_guard<std::mutex> l(d_->mu);
  const auto it = d_->map.find(id);
  if (it == d_->map.end()) return nullptr;
  if (!r.first) {
    it->second.err = r.second.empty() ? "the grammar did not compile" : r.second;
    if (err) *err = it->second.err;
    return nullptr;
  }
  if (!it->second.st)
    it->second.st = std::make_unique<State>(r.first, *eng_, it->second.thinking, it->second.stops.data(),
                                            (int)it->second.stops.size());
  return it->second.st.get();
}

void Hub::parallel(int n, const std::function<void(int)>& fn) {
  if (n <= 0) return;
  if (n == 1 || d_->th.empty()) {
    for (int i = 0; i < n; ++i) fn(i);
    return;
  }
  std::unique_lock<std::mutex> l(d_->pmu);
  d_->job = &fn, d_->next = 0, d_->total = n, d_->left = n, ++d_->gen;
  d_->pcv.notify_all();
  while (d_->next < d_->total) {  // the caller takes part
    const int i = d_->next++;
    l.unlock();
    fn(i);
    l.lock();
    --d_->left;
  }
  d_->dcv.wait(l, [&] { return d_->left == 0; });
  d_->job = nullptr;
}

Stats Hub::stats() const {
  std::lock_guard<std::mutex> l(d_->mu);
  return d_->stats;
}
void Hub::count_fill(double ms, int rows) {
  static const double edge[11] = {0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100};
  std::lock_guard<std::mutex> l(d_->mu);
  Stats& s = d_->stats;
  ++s.fills, s.fill_rows += rows, s.fill_ms_sum += ms, s.fill_ms_max = std::max(s.fill_ms_max, ms);
  int b = 0;
  while (b < 11 && ms >= edge[b]) ++b;
  ++s.fill_hist[b];
}
void Hub::count(uint64_t Stats::*field, uint64_t by) {
  std::lock_guard<std::mutex> l(d_->mu);
  d_->stats.*field += by;
}

}  // namespace grammar
