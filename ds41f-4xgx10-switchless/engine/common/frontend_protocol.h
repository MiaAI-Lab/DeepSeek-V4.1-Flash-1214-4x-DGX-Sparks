// Front-end <-> rank-0 protocol over a Unix stream socket: frame layouts (see docs/protocol.md).
// Every frame is a FrameHeader followed by `size` payload bytes: a fixed struct, then arrays.
// Little-endian, no padding between arrays. Plain C++, no CUDA.
#pragma once
#include <cstddef>
#include <cstdint>

namespace fe {

constexpr uint32_t kVersion = 1;
constexpr const char* kDefaultSocket = "/tmp/dsgb10-engine.sock";

enum MsgType : uint16_t {
  // front-end -> rank 0
  kHello = 0x01,    // HelloFe
  kSubmit = 0x02,   // SubmitHeader, uint32 stop_ids[n_stop_ids], uint32 prompt[n_prompt]
  kCancel = 0x03,   // Cancel
  kRelease = 0x04,  // Release
  // rank 0 -> front-end
  kHelloEngine = 0x81,  // HelloEngine, char name[name_len]
  kTokens = 0x82,       // TokensHeader, uint32 ids[n], [float logprob[n]], [TopLogprob top[n * n_top]]
  kDone = 0x83,         // DoneHeader, char error[error_len]
};

struct FrameHeader {
  uint32_t size;  // payload bytes after this header
  uint16_t type;  // MsgType
  uint16_t reserved;
};

struct HelloFe {
  uint32_t version;
  uint32_t reserved;
};

enum SubmitFlags : uint32_t {
  kFlagSeed = 1,      // use SubmitHeader::seed
  kFlagKeep = 2,      // keep the session's state after DONE
  kFlagLogprobs = 4,  // send logprobs in TOKENS
  // vision (docs/vision.md): after prompt[], uint32 n_images, ImageSpan spans[n_images], then the spans' rows,
  // bf16 [sum rows][5120] in span order. Only image requests set it; a text SUBMIT is unchanged.
  kFlagImages = 8,
  // copy drafts (docs/copy.md): the client's `prediction` as token ids: SubmitHeader::reserved of them follow
  // prompt[] (before the image part). Drafts only: the engine verifies every token. Only requests with a prediction
  // set it, and only a front-end started with --prediction; other SUBMITs are unchanged.
  kFlagPrediction = 16,
  // vision (sparse prefix skip): with kFlagImages, the image part inserts a 128-bit presence mask
  // (uint64_t present_lo, uint64_t present_hi) after ImageSpan[n_images] and carries BF16 rows only
  // for spans whose bit is 1. Spans with bit 0 are expected to fall inside the engine's reused KV prefix.
  kFlagImagesSparse = 32,
  // Cold-burst coalescing hint (2 bits: bits 6..7): encoded by dsfront as min(in_flight + waiting - 1, 3),
  // i.e. 0 for C=1 (0.00 ms tax), 1 for >=2, 2 for >=3, 3 for >=4 concurrent requests.
  kFlagBurstShift = 6,
  kFlagBurstMask = 3u << 6,
  // constrained decoding (docs/structured-output.md): a grammar section is the LAST part of the payload (after
  // prompt[], the prediction and the image part): GrammarHeader, then body[body_len]. Only constrained requests
  // set it; every other SUBMIT is unchanged. Sent only to an engine whose HELLO has kFeatureGrammar.
  kFlagGrammar = 1u << 12,  // clear of the burst hint (bits 6..7) and bits 8..11
};

// Capability bits carried in FrameHeader::reserved on kHelloEngine (0 on older engines, ignored by older front-ends).
enum EngineCaps : uint16_t {
  kCapSparseImages = 1,
};

// The grammar section's header (engine/grammar/grammar.h parses it). kind: 1 json_schema (body: the schema),
// 2 json_object (empty body), 3 structural_tag (xgrammar's structural-tag JSON: tool calls), 4 regex, 5 EBNF.
// flags: bit 0 the grammar starts after the reply's </think> (thinking on), bit 1 parallel tool calls allowed,
// bit 2 strict. hash: SHA-256 of kind, flags, body (1 + 1 + body_len bytes): the compile cache's key.
struct GrammarHeader {
  uint8_t kind;
  uint8_t flags;
  uint16_t reserved;  // 0
  uint32_t body_len;  // <= 1 MiB
  uint8_t hash[32];
};
// HELLO_ENGINE: after name[name_len] an engine may send uint32_t features (absent: 0).
enum Features : uint32_t {
  kFeatureGrammar = 1,  // SUBMITs may carry kFlagGrammar
};

// An image's span of the prompt: positions [start, start + rows), every id 129264 (<｜deepseek_image｜>);
// its rows (the encoder's: IMAGE_START, the aligner rows with IMAGE_NEW_LINE after each grid row,
// IMAGE_END) replace the token embeddings there, the span routes with ffn.gate.bias_vl and is dead to Engram.
struct ImageSpan {
  uint32_t start;
  uint32_t rows;
  uint64_t hash;  // of the image's bytes (logs)
};
constexpr int kImageDim = 5120;
constexpr uint32_t kMaxImages = 100;
constexpr uint32_t kMaxImageRows = 1100;
constexpr uint32_t kImageTokenId = 129264;

struct SubmitHeader {
  uint64_t req_id;           // unique per connection
  uint64_t session_id;       // state to continue or create; never 0
  uint64_t base_session_id;  // 0, or a resident session a new session may fork from (up to the LCP)
  uint64_t seed;
  float temperature;         // 0 = greedy
  float top_p;               // 1 = off
  uint32_t top_k;            // 0 = off
  uint32_t max_new_tokens;   // >= 1, already clamped to the context by the front-end
  uint32_t flags;            // SubmitFlags
  uint32_t n_top_logprobs;   // 0..20, with kFlagLogprobs
  uint32_t prefix_hint;      // prompt tokens the front-end expects to match the session (advisory)
  uint32_t n_stop_ids;       // ids that end generation (EOS is in here)
  uint32_t n_prompt;         // >= 1
  uint32_t reserved;         // kFlagPrediction: the prediction's token ids after prompt[]; else 0
};

struct Cancel {
  uint64_t req_id;
};

struct Release {
  uint64_t session_id;
};

struct HelloEngine {
  uint32_t version;
  uint32_t max_context;   // prompt + output tokens per request
  uint32_t vocab_size;
  uint32_t eos_id;
  uint32_t max_sessions;  // resident sessions rank 0 can hold (advisory)
  uint32_t name_len;      // bytes of model/engine name that follow
};

enum TokensFlags : uint32_t {
  kTokLogprobs = 1,  // float logprob[n] follows the ids
  kTokTop = 2,       // TopLogprob top[n * n_top_logprobs] follows
};

struct TokensHeader {
  uint64_t req_id;
  uint32_t n;
  uint32_t flags;  // TokensFlags
};

struct TopLogprob {
  uint32_t id;
  float logprob;
};

enum DoneReason : uint32_t {
  kStop = 0,        // sampled a stop id (sent as the last token)
  kLength = 1,      // max_new_tokens reached
  kCancelled = 2,   // CANCEL
  kContext = 3,     // context window full
  kError = 4,       // rejected or failed; error text follows
  kNeedImages = 5,  // sparse image SUBMIT needed omitted rows (cached_tokens holds engine restart point q)
  // constrained decoding: the grammar took no token (a dead end) or not the token sampled (a matcher fault) during
  // generation: the tokens sent so far are valid, the reply is incomplete; error text follows
  kGrammarError = 6,
  // constrained decoding: the grammar was rejected before any token (the compiler's message follows: it names
  // what is unsupported), or the engine has no grammar support
  kGrammarInvalid = 7,
};

struct DoneHeader {
  uint64_t req_id;
  uint32_t reason;             // DoneReason
  uint32_t prompt_tokens;
  uint32_t cached_tokens;      // prompt tokens whose state was reused
  uint32_t completion_tokens;  // ids sent in TOKENS for this request
  uint64_t queue_us;           // SUBMIT received -> prefill start
  uint64_t prefill_us;         // prefill start -> first token
  uint64_t decode_us;          // first token -> DONE
  uint32_t error_len;
  uint32_t reserved;
};

static_assert(sizeof(FrameHeader) == 8);
static_assert(sizeof(HelloFe) == 8);
static_assert(sizeof(SubmitHeader) == 72);
static_assert(offsetof(SubmitHeader, temperature) == 32);
static_assert(offsetof(SubmitHeader, n_prompt) == 64);
static_assert(sizeof(HelloEngine) == 24);
static_assert(sizeof(TokensHeader) == 16);
static_assert(sizeof(TopLogprob) == 8);
static_assert(sizeof(ImageSpan) == 16);
static_assert(sizeof(DoneHeader) == 56);
static_assert(sizeof(GrammarHeader) == 40);
static_assert(offsetof(DoneHeader, queue_us) == 24);

}  // namespace fe
