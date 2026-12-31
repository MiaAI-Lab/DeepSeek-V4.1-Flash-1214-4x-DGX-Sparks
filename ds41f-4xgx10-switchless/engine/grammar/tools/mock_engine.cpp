// dsgb10_grammar_mock: rank 0's side of the front-end protocol (docs/protocol.md) with NO model and NO GPU, for
// end-to-end tests of constrained decoding through dsfront (tools/grammar/e2e_mock.py):
//   dsgb10_grammar_mock --tokenizer <checkpoint>/tokenizer.json [--socket PATH] [--no-grammar] [--drafts N]
// What is real: the protocol (HELLO with the capability word, SUBMIT with its grammar section, TOKENS, DONE and their
// reasons), the grammar subsystem (the spec's parse and hash check, xgrammar's compile and its errors, the matcher,
// the masks, the </think> phase, the draft walk) and the sampling contract (the CPU reference sampler under the mask:
// temperature, top-k, top-p, seeds). What is not: the logits. They are a hash of (seed, position, previous token),
// leaning towards short punctuation and, more with every token, towards whatever ends the reply, so replies are
// noise that the grammar shapes. A constrained reply is therefore a valid document of its schema whose values mean
// nothing; an unconstrained one is noise.
// --drafts N: every step also verifies up to N drafts (a guess of the tokens to come, right or wrong) as the engine's
// speculative steps do, with the masks of the walk; the tokens must be those of N = 0 (the losslessness the walk
// promises; tests/grammar_tests.cpp checks it too).
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "common/frontend_protocol.h"
#include "grammar/grammar.h"
#include "grammar/ref_sampler.h"

namespace {

using namespace grammar;

bool read_all(int fd, void* p, size_t n) {
  char* c = static_cast<char*>(p);
  while (n) {
    const ssize_t r = read(fd, c, n);
    if (r <= 0) return false;
    c += r, n -= (size_t)r;
  }
  return true;
}
bool write_all(int fd, const void* p, size_t n) {
  const char* c = static_cast<const char*>(p);
  while (n) {
    const ssize_t r = write(fd, c, n);
    if (r <= 0) return false;
    c += r, n -= (size_t)r;
  }
  return true;
}
struct Frame {
  std::vector<char> buf;
  explicit Frame(uint16_t type) : buf(sizeof(fe::FrameHeader)) {
    const fe::FrameHeader h{0, type, 0};
    std::memcpy(buf.data(), &h, sizeof h);
  }
  template <class T>
  Frame& add(const T* p, size_t n = 1) {
    const char* c = reinterpret_cast<const char*>(p);
    buf.insert(buf.end(), c, c + n * sizeof(T));
    return *this;
  }
  bool send(int fd) {
    const uint32_t size = uint32_t(buf.size() - sizeof(fe::FrameHeader));
    std::memcpy(buf.data(), &size, sizeof size);
    return write_all(fd, buf.data(), buf.size());
  }
};

struct Opt {
  std::string socket = fe::kDefaultSocket, tokenizer;
  bool grammar = true;
  int drafts = 0;
};

// The stand-in for the model: row logits from (seed, position, the token before).
struct Fake {
  const Engine& e;
  std::vector<float> bias;  // per token: short punctuation is likely, long tokens are not
  std::unordered_map<std::string, int> spell;  // the tool view's texts
  // A tool call's raw-text values end only at their closing tags, which noise never writes: the fake model leans
  // towards the next piece of a DSML closer, more with every token, and strongly once one is begun.
  void closers(const std::string& tail, int emitted, float* l) const {
    static const std::string D = "\xEF\xBD\x9C" "DSML" "\xEF\xBD\x9C";
    for (const std::string& target : {"</" + D + " parameter>\n", "</" + D + " invoke>\n", "</" + D + " calls>"}) {
      size_t k = std::min(tail.size(), target.size() - 1);
      while (k > 0 && tail.compare(tail.size() - k, k, target, 0, k) != 0) --k;
      const float b = k > 0 ? 30.f : std::min(6.f, -3.f + 0.2f * (float)emitted);
      for (size_t n = 1; n <= target.size() - k; ++n) {
        const auto it = spell.find(target.substr(k, n));
        if (it != spell.end()) l[it->second] += b + (float)n;
      }
    }
  }
  explicit Fake(const Engine& eng) : e(eng), bias(eng.vocab(), 0.f) {
    for (int t = 0; t < e.vocab(); ++t)
      if (!e.token_text(t, true).empty()) spell.emplace(e.token_text(t, true), t);
    for (int t = 0; t < e.vocab(); ++t) {
      const std::string& s = e.token_text(t);
      if (s.empty()) bias[t] = -4.f;
      else if (s.size() == 1 && std::strchr("\"}]:,{[ 0123456789", s[0])) bias[t] = s[0] == '"' || s[0] == '}' || s[0] == ']' ? 7.f : 4.f;
      else bias[t] = -0.15f * (float)s.size();
    }
  }
  void logits(uint64_t seed, int pos, int32_t prev, int emitted, const std::vector<int32_t>& stops, bool thinking, float* l) const {
    const uint64_t base = ref::mix64(seed ^ 0xABCDEF0123456789ull) ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)(uint32_t)prev << 32);
    for (int t = 0; t < e.vocab(); ++t) {
      const uint64_t h = ref::mix64(base + (uint64_t)t * 0xD1B54A32D192ED03ull);
      const float u = (float)(h >> 40) * (1.0f / 16777216.0f) + (float)((h >> 16) & 0xffffff) * (1.0f / 16777216.0f);
      l[t] = (u - 1.f) * 3.f + bias[t];
    }
    const float end = -6.f + 0.5f * (float)emitted;  // the pull towards the end grows
    for (int32_t s : stops)
      if (s >= 0 && s < e.vocab()) l[s] = thinking ? -30.f : end;
    if (thinking)  // the reasoning is unconstrained noise: keep the checkpoint's special tokens out of it
      for (int t = 0; t < e.vocab(); ++t)
        if (e.token_text(t).empty()) l[t] = -30.f;
    if (e.think_end() >= 0) l[e.think_end()] = thinking ? -4.f + 0.6f * (float)emitted : -30.f;
  }
};

struct Conn {
  int fd;
  const Opt& o;
  Hub* hub;
  const Fake* fake;

  void done(const fe::SubmitHeader& h, uint32_t reason, uint32_t sent, const std::string& err = "") {
    fe::DoneHeader d{};
    d.req_id = h.req_id, d.reason = reason, d.prompt_tokens = h.n_prompt, d.completion_tokens = sent;
    d.error_len = (uint32_t)err.size();
    Frame(fe::kDone).add(&d).add(err.data(), err.size()).send(fd);
    if (!err.empty()) std::printf("mock: request %llu: %s\n", (unsigned long long)h.req_id, err.c_str());
  }

  void submit(const std::vector<char>& p) {
    fe::SubmitHeader h;
    if (p.size() < sizeof h) return;
    std::memcpy(&h, p.data(), sizeof h);
    const size_t npred = (h.flags & fe::kFlagPrediction) ? h.reserved : 0;
    const size_t base = sizeof h + 4 * (size_t(h.n_stop_ids) + h.n_prompt + npred);
    if (p.size() < base || (h.flags & fe::kFlagImages)) return done(h, fe::kError, 0, "mock: malformed or image SUBMIT");
    std::vector<int32_t> stops(h.n_stop_ids), prompt(h.n_prompt);
    if (!stops.empty()) std::memcpy(stops.data(), p.data() + sizeof h, stops.size() * 4);
    if (!prompt.empty()) std::memcpy(prompt.data(), p.data() + sizeof h + stops.size() * 4, prompt.size() * 4);
    std::unique_ptr<State> st;
    bool thinking = false, tool = false;
    std::string tail;
    if (h.flags & fe::kFlagGrammar) {
      if (!hub) return done(h, fe::kGrammarInvalid, 0, "structured output not supported by this engine build");
      Spec s;
      std::string err;
      if (!parse_spec(p.data() + base, p.size() - base, &s, &err)) return done(h, fe::kGrammarInvalid, 0, err);
      double ms = 0;
      std::shared_ptr<const Compiled> g = hub->engine().compile(s, &err, &ms);
      if (!g) return done(h, fe::kGrammarInvalid, 0, "grammar rejected: " + err);
      thinking = (s.flags & kAfterThink) != 0;
      tool = s.kind == kStructuralTag;
      st = std::make_unique<State>(g, hub->engine(), thinking, stops.data(), (int)stops.size());
      std::printf("mock: request %llu: grammar kind %d flags %d hash %s, compiled in %.1f ms\n", (unsigned long long)h.req_id, (int)s.kind,
                  (int)s.flags, hex(s.hash).c_str(), ms);
    } else if (p.size() != base) {
      return done(h, fe::kError, 0, "mock: trailing bytes without the grammar flag");
    }
    const int V = hub ? hub->engine().vocab() : model::kVocab;
    ref::Samp sp;
    sp.temperature = h.temperature, sp.top_p = h.top_p, sp.top_k = (int)h.top_k;
    sp.seed = (h.flags & fe::kFlagSeed) ? h.seed : 0x1234;
    std::vector<float> l(V);
    const int nd = std::max(0, std::min(o.drafts, 7));
    std::vector<uint32_t> words((size_t)(nd + 1) * kMaskWords);
    int32_t prev = prompt.empty() ? 0 : prompt.back();
    uint32_t sent = 0;
    uint32_t reason = fe::kLength;
    while (sent < h.max_new_tokens) {
      // a step: row 0 samples after prev, row j after drafts d[0 .. j - 1]; a draft is accepted when it is the sample
      // of the row before it (the engine's verify rule), the rows behind the first rejected one are dropped
      int32_t d[8];
      for (int j = 0; j < nd; ++j) d[j] = (int32_t)(ref::mix64(sp.seed + sent * 31 + j) % (uint64_t)V);
      int8_t kind[8] = {};
      if (st) st->walk(d, nd, words.data(), kind);
      bool stop = false;
      int32_t in = prev;
      for (int j = 0; j <= nd && !stop && sent < h.max_new_tokens; ++j) {
        const bool th = st ? st->phase() == kThinking : false;
        fake->logits(sp.seed, (int)(h.n_prompt + sent), in, (int)sent, stops, th && thinking, l.data());
        if (tool) fake->closers(tail, (int)sent, l.data());
        sp.pos = (int)(h.n_prompt + sent);
        if (st && kind[j] == kRowDead) {
          reason = fe::kGrammarError, stop = true;
          break;
        }
        const ref::Result r = ref::sample(l.data(), V, st && kind[j] == kRowMasked ? words.data() + (size_t)j * kMaskWords : nullptr, sp);
        if (r.token < 0 || (st && !st->commit(r.token))) {
          reason = fe::kGrammarError, stop = true;
          break;
        }
        const uint32_t id = (uint32_t)r.token;
        fe::TokensHeader th2{h.req_id, 1, 0};
        if (!Frame(fe::kTokens).add(&th2).add(&id).send(fd)) return;
        ++sent, in = r.token;
        if (tool) {
          tail += hub->engine().token_text(r.token, true);
          if (tail.size() > 64) tail.erase(0, tail.size() - 64);
        }
        for (int32_t s : stops)
          if (s == r.token) reason = fe::kStop, stop = true;
        if (j < nd && d[j] != r.token) break;  // the draft was wrong: the rows behind it are not this reply's
      }
      prev = in;
      if (stop) break;
    }
    done(h, reason, sent, reason == fe::kGrammarError ? "grammar_error: the grammar allowed no token or rejected the sampled one" : "");
  }

  void run() {
    for (;;) {
      fe::FrameHeader h;
      if (!read_all(fd, &h, sizeof h) || h.size > (1u << 28)) break;
      std::vector<char> p(h.size);
      if (!p.empty() && !read_all(fd, p.data(), p.size())) break;
      if (h.type == fe::kHello) {
        fe::HelloEngine hi{};
        hi.version = fe::kVersion, hi.max_context = 65536, hi.vocab_size = model::kVocab, hi.eos_id = 1, hi.max_sessions = 64;
        const std::string name = "dsgb10-grammar-mock";
        hi.name_len = (uint32_t)name.size();
        const uint32_t features = hub ? (uint32_t)fe::kFeatureGrammar : 0u;
        Frame f(fe::kHelloEngine);
        f.add(&hi).add(name.data(), name.size());
        if (features) f.add(&features);
        if (!f.send(fd)) break;
      } else if (h.type == fe::kSubmit) {
        submit(p);
      }  // CANCEL and RELEASE: a request is answered whole before the next frame is read
    }
    close(fd);
  }
};

}  // namespace

int main(int argc, char** argv) {
  Opt o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--socket") o.socket = val();
    else if (a == "--tokenizer") o.tokenizer = val();
    else if (a == "--no-grammar") o.grammar = false;
    else if (a == "--drafts") o.drafts = std::atoi(val().c_str());
    else return std::fprintf(stderr, "usage: %s --tokenizer tokenizer.json [--socket PATH] [--no-grammar] [--drafts N]\n", argv[0]), 2;
  }
  std::string err;
  std::unique_ptr<Engine> e = Engine::open(o.tokenizer, model::kVocab, &err);
  if (!e) return std::fprintf(stderr, "mock: --tokenizer %s: %s\n", o.tokenizer.c_str(), err.c_str()), 1;
  Hub hub(std::move(e), 0);
  const Fake fake(hub.engine());
  signal(SIGPIPE, SIG_IGN);
  unlink(o.socket.c_str());
  const int ls = socket(AF_UNIX, SOCK_STREAM, 0);
  sockaddr_un sa{};
  sa.sun_family = AF_UNIX;
  std::strncpy(sa.sun_path, o.socket.c_str(), sizeof sa.sun_path - 1);
  if (bind(ls, reinterpret_cast<sockaddr*>(&sa), sizeof sa) || listen(ls, 4)) return std::perror("mock: bind"), 1;
  chmod(o.socket.c_str(), 0600);
  std::printf("mock: listening on %s (grammar %s, drafts %d)\n", o.socket.c_str(), o.grammar ? "on" : "off", o.drafts);
  std::fflush(stdout);
  for (;;) {
    const int fd = accept(ls, nullptr, nullptr);
    if (fd < 0) continue;
    std::thread([fd, &o, &hub, &fake] {
      Conn c{fd, o, o.grammar ? &hub : nullptr, &fake};
      c.run();
      std::fflush(stdout);
    }).detach();
  }
}
