//! A rank-0 stand-in for testing the front-end end to end: speaks the protocol, keeps sessions
//! (reporting cached_tokens from the longest common prefix), and streams scripted text.
//!
//! Script, from the decoded prompt: reasoning if the prompt ends in `<think>`; then, for the last
//! user turn, `MOCK_TOOL <name> <json args>` → that tool call (if tools are in the prompt),
//! `MOCK_LOOP` → a repeating sentence, `MOCK_LONG <n>` → n numbered filler words, a tool result → a reply
//! quoting it, anything else → a reply quoting the user.
//!
//! Constrained decoding (a SUBMIT with a grammar section; docs/protocol.md): the mock advertises
//! FEATURE_GRAMMAR (unless started without it) and answers with a scripted reply of the right shape:
//! for a JSON schema an instance of it made by `instance` below, for `json_object` a small object, for
//! a forced tool call a DSML block calling the first allowed tool (every tool with `MOCK_PARALLEL`, if
//! the grammar allows more than one call) with generated arguments, after the reasoning when the
//! prompt ends in `<think>`. `MOCK_GRAMMAR_DEADEND` in the last user turn ends the reply after three
//! tokens with GRAMMAR_ERROR; `MOCK_GRAMMAR_INVALID`, or a schema `instance` cannot read, ends it
//! before any token with GRAMMAR_INVALID and a text.
//!
//! This is NOT a grammar matcher: nothing here masks tokens or checks text against the grammar, and a
//! reply being accepted by this mock says nothing about xgrammar accepting the spec. It exercises the
//! front-end's plumbing (the SUBMIT section, the status codes, the finish reasons, the parsers). The
//! CPU matcher that enforces real grammars without a GPU is the engine's own mock (engine/grammar).

use crate::encoding::{render_tool_calls, ASSISTANT_SP, THINK_END, THINK_START, USER_SP};
use crate::protocol::{
    read_frame, Done, DoneReason, Frame, GrammarSpec, HelloEngine, Submit, Tokens, FEATURE_GRAMMAR, FLAG_IMAGES_SPARSE,
    FLAG_KEEP, FLAG_LOGPROBS, GRAMMAR_AFTER_THINK, GRAMMAR_JSON_OBJECT, GRAMMAR_REGEX, GRAMMAR_JSON_SCHEMA, GRAMMAR_STRUCTURAL_TAG,
    HELLO_CAP_SPARSE_IMAGES, VERSION,
};
use crate::tokenizer::Tokenizer;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::mpsc;

#[derive(Clone)]
pub struct MockConfig {
    pub socket: PathBuf,
    pub tok: Arc<Tokenizer>,
    /// per generated token
    pub delay: Duration,
    /// simulated prefill speed for uncached prompt tokens
    pub prefill_tok_per_s: f64,
    pub max_context: u32,
    /// advertise FEATURE_GRAMMAR in HELLO; false stands in for an engine built without it
    pub grammar: bool,
}

type Sessions = Arc<Mutex<HashMap<u64, Vec<u32>>>>;

pub async fn run(cfg: MockConfig) -> std::io::Result<()> {
    let _ = std::fs::remove_file(&cfg.socket);
    let listener = UnixListener::bind(&cfg.socket)?;
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&cfg.socket, std::fs::Permissions::from_mode(0o600))?;
    }
    eprintln!("mock engine: listening on {}", cfg.socket.display());
    let sessions: Sessions = Arc::new(Mutex::new(HashMap::new()));
    loop {
        let (stream, _) = listener.accept().await?;
        eprintln!("mock engine: front-end connected");
        tokio::spawn(connection(stream, cfg.clone(), sessions.clone()));
    }
}

async fn connection(stream: UnixStream, cfg: MockConfig, sessions: Sessions) {
    let (mut rd, mut wr) = stream.into_split();
    let (tx, mut rx) = mpsc::unbounded_channel::<Vec<u8>>();
    tokio::spawn(async move {
        while let Some(b) = rx.recv().await {
            if wr.write_all(&b).await.is_err() {
                break;
            }
        }
    });
    let hello = HelloEngine {
        version: VERSION,
        max_context: cfg.max_context,
        vocab_size: cfg.tok.vocab_size() as u32,
        eos_id: 1,
        max_sessions: 64,
        name: "mock".into(),
        caps: HELLO_CAP_SPARSE_IMAGES,
        features: if cfg.grammar { FEATURE_GRAMMAR } else { 0 },
    };
    let _ = tx.send(Frame::HelloEngine(hello).encode());
    let cancels: Arc<Mutex<HashMap<u64, Arc<AtomicBool>>>> = Arc::new(Mutex::new(HashMap::new()));
    let mut greeted = false;
    loop {
        let (ty, reserved, p) = match read_frame(&mut rd).await {
            Ok(Some(f)) => f,
            _ => break,
        };
        let frame = match Frame::decode_with_reserved(ty, reserved, &p, |_| 0) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("mock engine: bad frame: {e}");
                break;
            }
        };
        match frame {
            Frame::Hello { version } => {
                if version != VERSION {
                    eprintln!("mock engine: front-end speaks version {version}");
                    break;
                }
                greeted = true;
            }
            _ if !greeted => {
                eprintln!("mock engine: frame before HELLO");
                break;
            }
            Frame::Submit(s) => {
                let flag = Arc::new(AtomicBool::new(false));
                cancels.lock().unwrap().insert(s.req_id, flag.clone());
                let (tx, cfg, sessions, cancels) = (tx.clone(), cfg.clone(), sessions.clone(), cancels.clone());
                tokio::spawn(async move {
                    let req_id = s.req_id;
                    generate(s, flag, &tx, &cfg, &sessions).await;
                    cancels.lock().unwrap().remove(&req_id);
                });
            }
            Frame::Cancel { req_id } => {
                if let Some(f) = cancels.lock().unwrap().get(&req_id) {
                    f.store(true, Ordering::Relaxed);
                }
            }
            Frame::Release { session_id } => {
                sessions.lock().unwrap().remove(&session_id);
            }
            f => {
                eprintln!("mock engine: unexpected frame {f:?}");
                break;
            }
        }
    }
    for f in cancels.lock().unwrap().values() {
        f.store(true, Ordering::Relaxed);
    }
    eprintln!("mock engine: front-end disconnected");
}

fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

async fn generate(s: Submit, cancel: Arc<AtomicBool>, tx: &mpsc::UnboundedSender<Vec<u8>>, cfg: &MockConfig, sessions: &Sessions) {
    let t0 = Instant::now();
    let mut done = Done {
        req_id: s.req_id,
        reason: DoneReason::Error,
        prompt_tokens: s.prompt.len() as u32,
        cached_tokens: 0,
        completion_tokens: 0,
        queue_us: 0,
        prefill_us: 0,
        decode_us: 0,
        error: String::new(),
    };
    if s.prompt.is_empty() || s.prompt.len() >= cfg.max_context as usize || s.max_new_tokens == 0 || s.session_id == 0 {
        done.error = format!("bad request: {} prompt tokens, max_new_tokens {}, session {}", s.prompt.len(), s.max_new_tokens, s.session_id);
        let _ = tx.send(Frame::Done(done).encode());
        return;
    }
    // vision: a request with images is taken when its image part is what rank 0 takes (the frame was
    // checked when it was decoded; here, that the spans sit on the prompt's image placeholders). The
    // rows themselves are not used: the mock's answer does not depend on them.
    let spans = match s.image_spans() {
        Ok(sp) => sp,
        Err(e) => {
            done.error = format!("bad request: {e}");
            let _ = tx.send(Frame::Done(done).encode());
            return;
        }
    };
    // constrained decoding: the script is made before anything is generated, as rank 0 compiles the
    // grammar first; a spec the mock cannot script is refused the way the compiler refuses one
    let prompt_text = cfg.tok.decode(&s.prompt);
    if s.grammar.is_some() && !cfg.grammar {
        done.error = "bad request: a grammar section, and this engine advertises no grammar support".into();
        let _ = tx.send(Frame::Done(done).encode());
        return;
    }
    if let Some(g) = &s.grammar {
        if (g.flags & GRAMMAR_AFTER_THINK != 0) != prompt_text.ends_with(THINK_START) {
            done.error = "bad request: activate_after_think_end does not match how the prompt ends".into();
            let _ = tx.send(Frame::Done(done).encode());
            return;
        }
    }
    let script = match script(&prompt_text, s.grammar.as_ref()) {
        Ok(script) => script,
        Err(e) => {
            done.reason = DoneReason::GrammarInvalid;
            done.error = e;
            let _ = tx.send(Frame::Done(done).encode());
            return;
        }
    };
    let cached = {
        let ss = sessions.lock().unwrap();
        let hist = ss.get(&s.session_id).or_else(|| if s.base_session_id != 0 { ss.get(&s.base_session_id) } else { None });
        hist.map_or(0, |h| lcp(h, &s.prompt)).min(s.prompt.len() - 1)
    };
    if s.flags & FLAG_IMAGES_SPARSE != 0 {
        if let Some(part) = &s.images {
            let n = spans.len();
            let mask_off = 4 + 16 * n;
            let lo = u64::from_le_bytes(part[mask_off..mask_off + 8].try_into().unwrap());
            let hi = u64::from_le_bytes(part[mask_off + 8..mask_off + 16].try_into().unwrap());
            let missing = spans.iter().enumerate().any(|(i, &(start, rows, _))| {
                let present = if i < 64 { (lo >> i) & 1 != 0 } else { (hi >> (i - 64)) & 1 != 0 };
                start as usize + rows as usize > cached && !present
            });
            if missing {
                done.reason = DoneReason::NeedImages;
                done.cached_tokens = cached as u32;
                let _ = tx.send(Frame::Done(done).encode());
                return;
            }
        }
    }
    done.cached_tokens = cached as u32;
    let todo = s.prompt.len() - cached;
    if cfg.prefill_tok_per_s > 0.0 {
        tokio::time::sleep(Duration::from_secs_f64(todo as f64 / cfg.prefill_tok_per_s)).await;
    }
    let t_first = Instant::now();
    done.prefill_us = (t_first - t0).as_micros() as u64;

    let pre = cfg.tok.encode(&script.prefix);
    let mut body = cfg.tok.encode(&script.body);
    if !script.endless {
        body.push(1);
    }
    let mut generated: Vec<u32> = Vec::new();
    let mut i = 0;
    done.reason = loop {
        if cancel.load(Ordering::Relaxed) {
            break DoneReason::Cancelled;
        }
        if generated.len() >= s.max_new_tokens as usize {
            break DoneReason::Length;
        }
        if s.prompt.len() + generated.len() >= cfg.max_context as usize {
            break DoneReason::Context;
        }
        if script.dead_end && i >= pre.len() + 3 {
            done.error = "mock: the grammar allows no token after this one (MOCK_GRAMMAR_DEADEND)".into();
            break DoneReason::GrammarError;
        }
        let id = if i < pre.len() { pre[i] } else { body[(i - pre.len()) % body.len()] };
        i += 1;
        generated.push(id);
        let logprobs = (s.flags & FLAG_LOGPROBS != 0).then(|| vec![0.0f32]);
        let _ = tx.send(Frame::Tokens(Tokens { req_id: s.req_id, ids: vec![id], logprobs, top: None }).encode());
        if s.stop_ids.contains(&id) {
            break DoneReason::Stop;
        }
        if !script.endless && i >= pre.len() + body.len() {
            break DoneReason::Length; // the script ran out without a stop id (ignore_eos)
        }
        if !cfg.delay.is_zero() {
            tokio::time::sleep(cfg.delay).await;
        }
    };
    done.completion_tokens = generated.len() as u32;
    done.decode_us = t_first.elapsed().as_micros() as u64;
    if s.flags & FLAG_KEEP != 0 {
        // the last sampled id has no KV yet
        let mut hist = s.prompt.clone();
        hist.extend_from_slice(&generated[..generated.len().saturating_sub(1)]);
        sessions.lock().unwrap().insert(s.session_id, hist);
    } else {
        sessions.lock().unwrap().remove(&s.session_id);
    }
    let _ = tx.send(Frame::Done(done).encode());
}

struct Script {
    /// reasoning (and `</think>`), sent once
    prefix: String,
    /// the answer, then EOS; repeated without EOS if endless
    body: String,
    endless: bool,
    /// constrained decoding: end with GRAMMAR_ERROR three tokens into the body
    dead_end: bool,
}

fn snippet(s: &str, n: usize) -> String {
    let t: String = s.trim().chars().take(n).collect();
    t.replace('\n', " ")
}

/// A value that is an instance of `schema`, for the part of JSON Schema the tests use: `type`
/// (object with its `required` properties, array with `minItems`, string, integer, number, boolean,
/// null), `enum`, `const`, the first branch of `anyOf` / `oneOf`, and `$ref` into the document
/// (`#/$defs/...`). Anything else is an error that names it, the way a grammar compiler refuses a
/// schema. Scripted, not matched: see the head of this file.
fn instance(schema: &Value, root: &Value, depth: usize) -> Result<Value, String> {
    if depth > 32 {
        return Err("the schema nests more than 32 deep (a $ref cycle?)".into());
    }
    let o = match schema {
        Value::Bool(true) => return Ok(json!({})),
        Value::Object(o) => o,
        other => return Err(format!("unsupported schema {other}")),
    };
    if let Some(r) = o.get("$ref") {
        let target = r.as_str().and_then(|r| r.strip_prefix('#')).and_then(|p| root.pointer(p));
        return instance(target.ok_or(format!("unsupported $ref {r}"))?, root, depth + 1);
    }
    if let Some(c) = o.get("const") {
        return Ok(c.clone());
    }
    if let Some(e) = o.get("enum") {
        return e.as_array().and_then(|a| a.first()).cloned().ok_or(format!("unsupported enum {e}"));
    }
    for k in ["anyOf", "oneOf"] {
        if let Some(branches) = o.get(k) {
            let first = branches.as_array().and_then(|a| a.first()).ok_or(format!("unsupported {k} {branches}"))?;
            return instance(first, root, depth + 1);
        }
    }
    let ty = match o.get("type") {
        Some(Value::String(t)) => t.as_str(),
        Some(Value::Array(ts)) => ts.first().and_then(Value::as_str).ok_or("unsupported empty type list")?,
        Some(t) => return Err(format!("unsupported type {t}")),
        None if o.contains_key("items") => "array",
        None => "object",
    };
    let bound = |k: &str| o.get(k).and_then(Value::as_f64);
    Ok(match ty {
        "object" => {
            let props = o.get("properties").and_then(Value::as_object);
            let mut out = Map::new();
            for name in o.get("required").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str) {
                let v = match props.and_then(|p| p.get(name)) {
                    Some(s) => instance(s, root, depth + 1)?,
                    None => json!("mock"),
                };
                out.insert(name.to_string(), v);
            }
            Value::Object(out)
        }
        "array" => {
            let n = o.get("minItems").and_then(Value::as_u64).unwrap_or(0).min(16) as usize;
            let item = match o.get("items") {
                Some(s) if n > 0 => instance(s, root, depth + 1)?,
                _ => json!("mock"),
            };
            Value::Array(vec![item; n])
        }
        "string" => {
            let n = o.get("minLength").and_then(Value::as_u64).unwrap_or(0).min(4096) as usize;
            json!(format!("{:x<n$}", "mock"))
        }
        "integer" => {
            let mut v = 1i64;
            v = v.max(bound("minimum").map_or(v, |m| m.ceil() as i64)).max(bound("exclusiveMinimum").map_or(v, |m| m.floor() as i64 + 1));
            v = v.min(bound("maximum").map_or(v, |m| m.floor() as i64)).min(bound("exclusiveMaximum").map_or(v, |m| m.ceil() as i64 - 1));
            json!(v)
        }
        "number" => {
            let mut v = 1.5f64;
            v = v.max(bound("minimum").unwrap_or(v)).max(bound("exclusiveMinimum").map_or(v, |m| m + 1.0));
            v = v.min(bound("maximum").unwrap_or(v)).min(bound("exclusiveMaximum").map_or(v, |m| m - 1.0));
            json!(v)
        }
        "boolean" => json!(true),
        "null" => Value::Null,
        t => return Err(format!("unsupported schema type {t:?}")),
    })
}

/// The tool-call block of a structural tag's `tags_with_separator`: a call to its first tag (to each
/// one with `all`, unless the grammar stops after the first), the arguments made from the tag's schema.
fn scripted_calls(invokes: &Value, all: bool) -> Result<String, String> {
    let tags = invokes.get("tags").and_then(Value::as_array).filter(|t| !t.is_empty()).ok_or("structural tag without tags")?;
    let n = if all && invokes.get("stop_after_first") != Some(&Value::Bool(true)) { tags.len() } else { 1 };
    let mut calls = Vec::new();
    for t in &tags[..n] {
        let begin = t.get("begin").and_then(Value::as_str).unwrap_or("");
        let name = begin.split_once("name=\"").and_then(|(_, r)| r.split_once("\">")).map(|(name, _)| name).ok_or(format!("tag begin {begin:?} names no tool"))?;
        let schema = t.pointer("/content/json_schema").ok_or("tag without a json_schema content")?;
        calls.push((json!(name), instance(schema, schema, 0)?));
    }
    Ok(render_tool_calls(&calls))
}

/// The scripted body for a grammar; None where the grammar leaves the reply free until the model
/// opens a tool call (triggered tags), which the plain script answers.
fn constrained(g: &GrammarSpec, last_user: &str) -> Result<Option<String>, String> {
    if last_user.contains("MOCK_GRAMMAR_INVALID") {
        return Err("mock: unsupported schema feature (MOCK_GRAMMAR_INVALID)".into());
    }
    let parse = || serde_json::from_slice::<Value>(&g.body).map_err(|e| format!("the grammar body is not JSON: {e}"));
    match g.kind {
        GRAMMAR_JSON_SCHEMA => {
            let schema = parse()?;
            Ok(Some(instance(&schema, &schema, 0)?.to_string()))
        }
        GRAMMAR_JSON_OBJECT => Ok(Some(json!({"mock": true}).to_string())),
        GRAMMAR_STRUCTURAL_TAG => {
            let st = parse()?;
            let format = st.get("format").ok_or("structural tag without a format")?;
            let all = last_user.contains("MOCK_PARALLEL");
            match format.get("type").and_then(Value::as_str) {
                Some("sequence") => Ok(Some(scripted_calls(format.pointer("/elements/1").unwrap_or(&Value::Null), all)?)),
                // the JSON document, or with MOCK_TOOL the call block
                Some("or") if last_user.contains("MOCK_TOOL") => Ok(Some(scripted_calls(format.pointer("/elements/1/elements/1").unwrap_or(&Value::Null), all)?)),
                Some("or") => {
                    let schema = format.pointer("/elements/0/json_schema").ok_or("or without a json_schema branch")?;
                    Ok(Some(instance(schema, schema, 0)?.to_string()))
                }
                Some("triggered_tags") => Ok(None),
                t => Err(format!("mock: unsupported structural tag format {t:?}")),
            }
        }
        // tool_choice "none" (grammar.rs NO_CALLS_REGEX): the plain script, without its call
        GRAMMAR_REGEX if g.body == crate::grammar::NO_CALLS_REGEX.as_bytes() => Ok(None),
        _ => Err(format!("mock: {} grammars are not scripted", g.kind_name())),
    }
}

fn script(prompt: &str, grammar: Option<&GrammarSpec>) -> Result<Script, String> {
    let thinking = prompt.ends_with(THINK_START);
    let has_tools = prompt.contains("## Tools\n\nYou have access to a set of tools");
    let last_user = prompt.rfind(USER_SP).map_or("", |p| {
        let seg = &prompt[p + USER_SP.len()..];
        seg.find(ASSISTANT_SP).map_or(seg, |e| &seg[..e])
    });
    let tool_result = last_user.find("<tool_result>").map(|a| {
        let r = &last_user[a + "<tool_result>".len()..];
        r.find("</tool_result>").map_or(r, |e| &r[..e])
    });
    let mut prefix = String::new();
    if thinking {
        prefix.push_str(&format!("Mock reasoning: the last turn has {} characters.", last_user.chars().count()));
        prefix.push_str(THINK_END);
    }
    let mut text = String::new();
    let mut endless = false;
    let scripted = match grammar {
        Some(g) => constrained(g, last_user)?,
        None => None,
    };
    if let Some(body) = scripted {
        text.push_str(&body);
    } else if let Some(r) = tool_result {
        text.push_str(&format!("The tool returned: {}", snippet(r, 200)));
    } else if let (Some(p), true) = (last_user.find("MOCK_TOOL "), has_tools) {
        let rest = &last_user[p + "MOCK_TOOL ".len()..];
        let (name, args) = rest.split_once(' ').unwrap_or((rest.trim(), "{}"));
        let args: Value = crate::pyjson::loads(args.trim()).unwrap_or(Value::Object(Default::default()));
        text.push_str("Calling the tool.");
        // the no-calls grammar leaves ｜DSML｜ unsampleable: a real model writes text instead
        let no_calls = grammar.map_or(false, |g| g.kind == GRAMMAR_REGEX && g.body == crate::grammar::NO_CALLS_REGEX.as_bytes());
        if !no_calls {
            text.push_str(&render_tool_calls(&[(Value::String(name.trim().to_string()), args)]));
        }
    } else if last_user.contains("MOCK_LOOP") {
        text.push_str("Let me think about this again. ");
        endless = true;
    } else if let Some(p) = last_user.find("MOCK_LONG") {
        let n: usize = last_user[p + 9..].split_whitespace().next().and_then(|x| x.parse().ok()).unwrap_or(1000);
        for k in 0..n {
            text.push_str(&format!("word{k} ")); // not periodic, so the loop guard leaves it alone
        }
    } else {
        text.push_str(&format!("Mock reply to: {}", snippet(last_user, 200)));
    }
    Ok(Script { prefix, body: text, endless, dead_end: grammar.is_some() && last_user.contains("MOCK_GRAMMAR_DEADEND") })
}
