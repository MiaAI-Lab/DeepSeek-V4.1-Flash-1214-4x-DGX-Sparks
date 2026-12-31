//! Constrained decoding, the front-end's part: what a request's `response_format` and `tool_choice`
//! ask for, as the grammar section of its SUBMIT (docs/protocol.md, docs/structured-output.md). Rank 0
//! compiles the spec with xgrammar and masks the sampler with it; nothing here matches text.
//!
//! - `response_format` `json_schema` → the schema (kind 1); `json_object` → any JSON object (kind 2);
//!   `text` or none → no grammar. Two extensions: `{"type": "regex", "regex": "..."}` (kind 4) and
//!   `{"type": "grammar", "grammar": "<EBNF>"}` (kind 5).
//! - `tool_choice` `required` or a named function → the reply is a DSML tool-call block (a structural
//!   tag, kind 3) whose arguments follow the tools' schemas; it wins over a `response_format`.
//!   `parallel_tool_calls: false` → exactly one call.
//! - JSON `response_format` with tools on offer (`auto`) → the JSON document or a tool-call block.
//! - `auto` with a `strict` function → free text; a call block, once the model opens one, is held to
//!   the tools' schemas (those of the strict tools; any arguments for the others).
//! - `none` with no other constraint → free text that cannot open a call (`Plan::no_calls`): the tools
//!   stay in the prompt (the prefix is the one `auto` would reuse), and `｜DSML｜`, like every special
//!   token, is not text to a plain grammar, so the model never starts the call it would have to drop.
//!   Unlike a constraint, it is sent only to an engine that takes grammars; on another, the reply is free
//!   and the stream parser drops a call, as before.
//!
//! The grammar never holds `<think>` or `</think>`: for a reply that starts inside reasoning the spec
//! carries GRAMMAR_AFTER_THINK and rank 0 applies it from the first token after `</think>`.

use crate::encoding::{tools_from_openai_format, Encoding, DSML, TOOL_CALLS_BLOCK, TOOL_CALL_TAG};
use crate::protocol::{
    GrammarSpec, GRAMMAR_EBNF, GRAMMAR_JSON_OBJECT, GRAMMAR_JSON_SCHEMA, GRAMMAR_PARALLEL, GRAMMAR_REGEX, GRAMMAR_STRICT,
    GRAMMAR_STRUCTURAL_TAG, MAX_GRAMMAR_BODY,
};
use serde_json::{json, Map, Value};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

/// The request's `tool_choice`. A value this server does not know is refused rather than read as
/// `auto`: a constraint is never dropped silently.
pub fn tool_choice(v: Option<&Value>) -> Result<ToolChoice, String> {
    let by_name = |s: &str| match s {
        "auto" => Some(ToolChoice::Auto),
        "none" => Some(ToolChoice::None),
        "required" => Some(ToolChoice::Required),
        _ => None,
    };
    let bad = |v: &Value| format!("invalid tool_choice {v}; allowed: \"auto\", \"none\", \"required\", {{\"type\": \"function\", \"function\": {{\"name\": ...}}}}");
    match v {
        None | Some(Value::Null) => Ok(ToolChoice::Auto),
        Some(v @ Value::String(s)) => by_name(s).ok_or_else(|| bad(v)),
        Some(v @ Value::Object(o)) => match o.get("type").and_then(Value::as_str) {
            // the chat form names the function in `function`, the Responses form beside the type
            Some("function") => match o.get("function").and_then(|f| f.get("name")).or(o.get("name")) {
                Some(Value::String(name)) => Ok(ToolChoice::Named(name.clone())),
                _ => Err("tool_choice of type function needs function.name".into()),
            },
            Some(t) => by_name(t).ok_or_else(|| bad(v)),
            None => Err(bad(v)),
        },
        Some(v) => Err(bad(v)),
    }
}

#[derive(Debug, PartialEq)]
enum Format {
    Text,
    Schema { schema: Value, strict: bool },
    Object,
    Regex(String),
    Ebnf(String),
}

fn response_format(v: Option<&Value>) -> Result<Format, String> {
    let Some(v) = v.filter(|v| !v.is_null()) else { return Ok(Format::Text) };
    let o = v.as_object().ok_or("response_format must be an object")?;
    let text = |k: &str| match o.get(k) {
        Some(Value::String(s)) if !s.is_empty() => Ok(s.clone()),
        _ => Err(format!("response_format of type {k} needs a non-empty string in {k:?}")),
    };
    match o.get("type").and_then(Value::as_str) {
        Some("text") => Ok(Format::Text),
        Some("json_object") => Ok(Format::Object),
        Some("json_schema") => {
            let js = o.get("json_schema").and_then(Value::as_object).ok_or("response_format of type json_schema needs a json_schema object")?;
            let schema = js.get("schema").filter(|s| s.is_object()).ok_or("response_format.json_schema.schema must be a JSON schema object")?;
            let strict = match js.get("strict") {
                None | Some(Value::Null) => false,
                Some(Value::Bool(b)) => *b,
                Some(_) => return Err("response_format.json_schema.strict must be a boolean".into()),
            };
            Ok(Format::Schema { schema: schema.clone(), strict })
        }
        Some("regex") => Ok(Format::Regex(text("regex")?)),
        Some("grammar") => Ok(Format::Ebnf(text("grammar")?)),
        Some(t) => Err(format!("unsupported response_format type {t:?}; allowed: text, json_object, json_schema, regex, grammar")),
        None => Err("response_format needs a type".into()),
    }
}

/// What a request's constraints come to.
#[derive(Debug, PartialEq)]
pub struct Plan {
    pub choice: ToolChoice,
    /// The grammar for rank 0; None for a free reply. Without GRAMMAR_AFTER_THINK: whoever renders the
    /// prompt knows whether the reply starts inside reasoning.
    pub spec: Option<GrammarSpec>,
    /// The `response_format` to write into the system message (encoding.py's "## Response Format"), so
    /// that the model is told what the grammar will hold it to.
    pub prompt_format: Option<Value>,
    /// `tool_choice: "none"` without another constraint: a grammar of free text, which holds no special
    /// token and so no `｜DSML｜` (NO_CALLS). Not a constraint: sent only to an engine that takes
    /// grammars, never refused.
    pub no_calls: Option<GrammarSpec>,
}

/// Any text at all: under a grammar every special token is unsampleable, `｜DSML｜` included (the engine's
/// grammar/grammar.h; only tool-call grammars see it as text), so this is "anything but a call".
pub const NO_CALLS_REGEX: &str = r"[\s\S]*";

/// One tool of a structural tag: `<｜DSML｜ invoke name="NAME">\n`, its arguments in the model's own
/// parameter syntax (xgrammar's `deepseek_v4_1_xml` style over the tool's schema), `</｜DSML｜ invoke>\n`.
fn tag(name: &str, parameters: Option<&Value>) -> Result<Value, String> {
    if name.is_empty() || name.contains(['"', '\n', '\r']) {
        return Err(format!("tool name {name:?} cannot be constrained: it is empty or holds a quote or a line break"));
    }
    let schema = match parameters {
        None | Some(Value::Null) => json!({"type": "object"}),
        Some(Value::Object(o)) if o.is_empty() => json!({"type": "object"}),
        Some(s @ Value::Object(_)) => s.clone(),
        Some(_) => return Err(format!("tool {name}: parameters must be a JSON schema object")),
    };
    Ok(json!({
        "type": "tag",
        "begin": format!("<{DSML}{TOOL_CALL_TAG} name=\"{name}\">\n"),
        "content": {"type": "json_schema", "json_schema": schema, "style": "deepseek_v4_1_xml"},
        "end": format!("</{DSML}{TOOL_CALL_TAG}>\n"),
    }))
}

fn calls_open() -> String {
    format!("<{DSML}{TOOL_CALLS_BLOCK}>")
}

fn calls_close() -> String {
    format!("</{DSML}{TOOL_CALLS_BLOCK}>")
}

fn invokes(tags: Vec<Value>, parallel: bool) -> Value {
    json!({"type": "tags_with_separator", "tags": tags, "separator": "", "at_least_one": true, "stop_after_first": !parallel})
}

/// A whole tool-call block, as the model writes it after its text: a blank line, the opener, one or
/// more invokes (one, without `parallel`), the closer.
fn calls(tags: Vec<Value>, parallel: bool) -> Value {
    json!({"type": "sequence", "elements": [
        {"type": "const_string", "value": format!("\n\n{}\n", calls_open())},
        invokes(tags, parallel),
        {"type": "const_string", "value": calls_close()},
    ]})
}

fn structural(format: Value, flags: u8) -> GrammarSpec {
    let body = json!({"type": "structural_tag", "format": format}).to_string().into_bytes();
    GrammarSpec { kind: GRAMMAR_STRUCTURAL_TAG, flags, body }
}

/// The constraints of a chat request. `tools` are its function tools as the prompt takes them
/// (server.rs `tool_payload`); `enc` decides how the model spells their names.
pub fn plan(r: &Map<String, Value>, tools: &[Value], enc: Encoding) -> Result<Plan, String> {
    let choice = tool_choice(r.get("tool_choice"))?;
    let format = response_format(r.get("response_format"))?;
    let parallel = match r.get("parallel_tool_calls") {
        None | Some(Value::Null) => true,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("parallel_tool_calls must be a boolean".into()),
    };
    let prompt_format = if format == Format::Text { None } else { r.get("response_format").cloned() };
    let pflag = if parallel { GRAMMAR_PARALLEL } else { 0 };
    // the tools under the names the model writes (1017: `namespace::name`), beside the client's names
    let functions = if tools.is_empty() { Vec::new() } else { tools_from_openai_format(&Value::Array(tools.to_vec()), enc).map_err(|e| e.to_string())? };
    let client_name = |i: usize| tools[i]["function"]["name"].as_str().unwrap_or("");
    let tag_of = |i: usize, any_arguments: bool| {
        let f = &functions[i];
        tag(f["name"].as_str().unwrap_or(""), if any_arguments { None } else { f.get("parameters") })
    };
    let all = || (0..functions.len()).map(|i| tag_of(i, false)).collect::<Result<Vec<_>, _>>();
    let strict_tool = |i: usize| functions[i].get("strict") == Some(&Value::Bool(true));

    let spec = match (&choice, format) {
        // a forced call: the reply is the call block, whatever response_format says
        (ToolChoice::Required | ToolChoice::Named(_), _) if tools.is_empty() => {
            return Err("tool_choice forces a tool call, but the request has no tools".into());
        }
        (ToolChoice::Required, _) => Some(structural(calls(all()?, parallel), pflag)),
        (ToolChoice::Named(name), _) => {
            let i = (0..tools.len())
                .find(|&i| client_name(i) == name || functions[i]["name"].as_str() == Some(name))
                .ok_or_else(|| format!("tool_choice names {name:?}, which is not one of the request's tools"))?;
            Some(structural(calls(vec![tag_of(i, false)?], parallel), pflag))
        }
        // JSON with tools on offer: the document, or a call
        (ToolChoice::Auto, f @ (Format::Schema { .. } | Format::Object)) if !tools.is_empty() => {
            let (schema, strict) = match f {
                Format::Schema { schema, strict } => (schema, strict),
                _ => (json!({"type": "object"}), false),
            };
            let or = json!({"type": "or", "elements": [{"type": "json_schema", "json_schema": schema}, calls(all()?, parallel)]});
            Some(structural(or, pflag | if strict { GRAMMAR_STRICT } else { 0 }))
        }
        (_, Format::Schema { schema, strict }) => {
            Some(GrammarSpec { kind: GRAMMAR_JSON_SCHEMA, flags: if strict { GRAMMAR_STRICT } else { 0 }, body: schema.to_string().into_bytes() })
        }
        (_, Format::Object) => Some(GrammarSpec { kind: GRAMMAR_JSON_OBJECT, flags: 0, body: Vec::new() }),
        // a regex or an EBNF grammar is the whole reply: it leaves no room for a tool call
        (_, Format::Regex(s)) => Some(GrammarSpec { kind: GRAMMAR_REGEX, flags: 0, body: s.into_bytes() }),
        (_, Format::Ebnf(s)) => Some(GrammarSpec { kind: GRAMMAR_EBNF, flags: 0, body: s.into_bytes() }),
        // free text; a call block, once opened, follows the schemas of the strict tools
        (ToolChoice::Auto, Format::Text) if (0..functions.len()).any(strict_tool) => {
            let tags = (0..functions.len()).map(|i| tag_of(i, !strict_tool(i))).collect::<Result<Vec<_>, _>>()?;
            let block = json!({"type": "tag", "begin": format!("{}\n", calls_open()), "content": invokes(tags, parallel), "end": calls_close()});
            let triggered = json!({"type": "triggered_tags", "triggers": [calls_open()], "tags": [block],
                "excludes": [], "at_least_one": false, "stop_after_first": false});
            Some(structural(triggered, pflag | GRAMMAR_STRICT))
        }
        (_, Format::Text) => None,
    };
    if let Some(g) = &spec {
        if g.body.len() > MAX_GRAMMAR_BODY {
            return Err(format!(
                "the schemas of this request make a grammar of {} bytes; at most {MAX_GRAMMAR_BODY} are taken",
                g.body.len()
            ));
        }
    }
    let no_calls = (choice == ToolChoice::None && spec.is_none())
        .then(|| GrammarSpec { kind: GRAMMAR_REGEX, flags: 0, body: NO_CALLS_REGEX.as_bytes().to_vec() });
    Ok(Plan { choice, spec, prompt_format, no_calls })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::{render_tool_calls, Delta, StreamParser, ThinkingMode};
    use crate::protocol::{GRAMMAR_AFTER_THINK, GRAMMAR_KIND_NAMES};
    use crate::server::{prepare, tests::cfg, ServerConfig};
    use crate::tokenizer::Tokenizer;
    use std::net::SocketAddr;
    use std::sync::Arc;
    use std::time::Duration;

    fn weather() -> Value {
        json!({"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1}}, "required": ["city", "days"]})
    }

    fn tools() -> Value {
        json!([
            {"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": weather()}},
            {"type": "function", "function": {"name": "get_time"}},
        ])
    }

    fn person() -> Value {
        json!({"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer", "minimum": 18}}, "required": ["name", "age"], "additionalProperties": false})
    }

    fn chat(extra: Value) -> Value {
        let mut r = json!({"messages": [{"role": "user", "content": "hi"}]});
        r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        r
    }

    fn spec(req: &Value) -> Option<GrammarSpec> {
        prepare(&cfg(), req).unwrap_or_else(|e| panic!("{req}: {e}")).grammar
    }

    fn no_calls(req: &Value) -> Option<GrammarSpec> {
        prepare(&cfg(), req).unwrap_or_else(|e| panic!("{req}: {e}")).no_calls
    }

    /// The structural tag of a request, parsed back.
    fn structural_of(req: &Value) -> (Value, u8) {
        let g = spec(req).expect("a grammar");
        assert_eq!(g.kind, GRAMMAR_STRUCTURAL_TAG);
        (serde_json::from_slice(&g.body).unwrap(), g.flags)
    }

    fn refusal(req: &Value) -> String {
        prepare(&cfg(), req).err().unwrap_or_else(|| panic!("{req} is taken"))
    }

    fn weather_tag() -> Value {
        json!({"type": "tag", "begin": "<｜DSML｜ invoke name=\"get_weather\">\n",
            "content": {"type": "json_schema", "json_schema": weather(), "style": "deepseek_v4_1_xml"}, "end": "</｜DSML｜ invoke>\n"})
    }

    fn time_tag() -> Value {
        json!({"type": "tag", "begin": "<｜DSML｜ invoke name=\"get_time\">\n",
            "content": {"type": "json_schema", "json_schema": {"type": "object"}, "style": "deepseek_v4_1_xml"}, "end": "</｜DSML｜ invoke>\n"})
    }

    fn calls_of(tags: Value, parallel: bool) -> Value {
        json!({"type": "sequence", "elements": [
            {"type": "const_string", "value": "\n\n<｜DSML｜ calls>\n"},
            {"type": "tags_with_separator", "tags": tags, "separator": "", "at_least_one": true, "stop_after_first": !parallel},
            {"type": "const_string", "value": "</｜DSML｜ calls>"}]})
    }

    #[test]
    fn response_formats() {
        // none, null and text: no grammar
        for extra in [json!({}), json!({"response_format": null}), json!({"response_format": {"type": "text"}})] {
            assert_eq!(spec(&chat(extra)), None);
        }
        // json_schema: the schema's own text, key order kept; strict is a flag, not a mode
        let schema = json!({"type": "object", "properties": {"zeta": {"type": "string"}, "alpha": {"type": "number", "minimum": 0.25}}, "required": ["zeta"]});
        let g = spec(&chat(json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": schema, "strict": true}}}))).unwrap();
        assert_eq!((g.kind, g.flags), (GRAMMAR_JSON_SCHEMA, GRAMMAR_STRICT));
        assert_eq!(
            String::from_utf8(g.body.clone()).unwrap(),
            r#"{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"number","minimum":0.25}},"required":["zeta"]}"#
        );
        for strict in [json!(false), json!(null)] {
            let lax = spec(&chat(json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": schema, "strict": strict}}}))).unwrap();
            assert_eq!((lax.kind, lax.flags, &lax.body), (GRAMMAR_JSON_SCHEMA, 0, &g.body), "the same enforcement without strict");
        }
        // json_object: no body
        let g = spec(&chat(json!({"response_format": {"type": "json_object"}}))).unwrap();
        assert_eq!((g.kind, g.flags, g.body.len()), (GRAMMAR_JSON_OBJECT, 0, 0));
        // the extensions
        let g = spec(&chat(json!({"response_format": {"type": "regex", "regex": "[0-9]{4}-[0-9]{2}"}}))).unwrap();
        assert_eq!((g.kind, g.flags, &g.body[..]), (GRAMMAR_REGEX, 0, &b"[0-9]{4}-[0-9]{2}"[..]));
        let g = spec(&chat(json!({"response_format": {"type": "grammar", "grammar": "root ::= \"yes\" | \"no\""}}))).unwrap();
        assert_eq!((g.kind, g.flags, &g.body[..]), (GRAMMAR_EBNF, 0, &b"root ::= \"yes\" | \"no\""[..]));
        // tools that cannot be called leave the JSON grammar alone
        let g = spec(&chat(json!({"tools": tools(), "tool_choice": "none", "response_format": {"type": "json_object"}}))).unwrap();
        assert_eq!(g.kind, GRAMMAR_JSON_OBJECT);
        assert_eq!(GRAMMAR_KIND_NAMES[g.kind as usize], "json_object");
    }

    #[test]
    fn forced_tool_calls() {
        // required: a call block over every tool; a tool without parameters takes any arguments
        let (st, flags) = structural_of(&chat(json!({"tools": tools(), "tool_choice": "required"})));
        assert_eq!(st, json!({"type": "structural_tag", "format": calls_of(json!([weather_tag(), time_tag()]), true)}));
        assert_eq!(flags, GRAMMAR_PARALLEL);
        // parallel_tool_calls: false: exactly one call
        let (st, flags) = structural_of(&chat(json!({"tools": tools(), "tool_choice": "required", "parallel_tool_calls": false})));
        assert_eq!(st["format"], calls_of(json!([weather_tag(), time_tag()]), false));
        assert_eq!(flags, 0);
        // a named function: only that tool, in both spellings of the choice
        for choice in [json!({"type": "function", "function": {"name": "get_time"}}), json!({"type": "function", "name": "get_time"})] {
            let (st, flags) = structural_of(&chat(json!({"tools": tools(), "tool_choice": choice})));
            assert_eq!(st["format"], calls_of(json!([time_tag()]), true));
            assert_eq!(flags, GRAMMAR_PARALLEL);
        }
        let (st, _) = structural_of(&chat(json!({"tools": tools(), "parallel_tool_calls": false, "tool_choice": {"type": "function", "function": {"name": "get_weather"}}})));
        assert_eq!(st["format"], calls_of(json!([weather_tag()]), false));
        // a forced call wins over a response_format
        let (st, _) = structural_of(&chat(json!({"tools": tools(), "tool_choice": "required", "response_format": {"type": "json_object"}})));
        assert_eq!(st["format"]["type"], "sequence");
        // auto and none, without strict tools: no constraint, as before
        for choice in [json!("auto"), json!("none"), json!(null), json!({"type": "auto"})] {
            assert_eq!(spec(&chat(json!({"tools": tools(), "tool_choice": choice}))), None);
        }
        // none: free text that cannot open a call; auto: nothing
        let free = GrammarSpec { kind: GRAMMAR_REGEX, flags: 0, body: NO_CALLS_REGEX.as_bytes().to_vec() };
        for req in [json!({"tools": tools(), "tool_choice": "none"}), json!({"tool_choice": "none"}), json!({"tools": [], "tool_choice": "none"})] {
            assert_eq!(no_calls(&chat(req.clone())), Some(free.clone()), "{req}");
        }
        for req in [json!({"tools": tools()}), json!({"tools": tools(), "tool_choice": "auto"}), json!({}), json!({"tools": tools(), "tool_choice": "required"})] {
            assert_eq!(no_calls(&chat(req.clone())), None, "{req}");
        }
        // a real constraint under none is the grammar, and leaves no room for a call already
        let json_none = chat(json!({"tools": tools(), "tool_choice": "none", "response_format": {"type": "json_object"}}));
        assert!(spec(&json_none).is_some() && no_calls(&json_none).is_none());
        // 1017's encoding: the name is the one the prompt writes (`namespace::name`); the client's bare
        // name still chooses it
        let ns_tools = json!([{"type": "function", "function": {"name": "search", "namespace": "web"}}, {"type": "function", "function": {"name": "get_time"}}]);
        let req = chat(json!({"tools": ns_tools, "tool_choice": {"type": "function", "function": {"name": "search"}}}));
        let g = prepare(&ServerConfig { encoding: Encoding::V41_1017, ..cfg() }, &req).unwrap().grammar.unwrap();
        let st: Value = serde_json::from_slice(&g.body).unwrap();
        assert_eq!(st["format"]["elements"][1]["tags"].as_array().unwrap().len(), 1);
        assert_eq!(st["format"]["elements"][1]["tags"][0]["begin"], "<｜DSML｜ invoke name=\"web::search\">\n");
        let st: Value = serde_json::from_slice(&spec(&req).unwrap().body).unwrap();
        assert_eq!(st["format"]["elements"][1]["tags"][0]["begin"], "<｜DSML｜ invoke name=\"search\">\n", "V4.1 ignores the namespace");
        // the body is UTF-8 with the model's own ｜ (U+FF5C), not an escape
        let g = spec(&chat(json!({"tools": tools(), "tool_choice": "required"}))).unwrap();
        assert!(String::from_utf8(g.body).unwrap().contains("<｜DSML｜ invoke name=\\\"get_weather\\\">\\n"));
    }

    #[test]
    fn json_or_a_tool_call_and_strict_tools() {
        // JSON response_format with tools on offer: the document or a call block
        let rf = json!({"type": "json_schema", "json_schema": {"name": "p", "schema": person(), "strict": true}});
        let (st, flags) = structural_of(&chat(json!({"tools": tools(), "response_format": rf})));
        assert_eq!(st, json!({"type": "structural_tag", "format": {"type": "or", "elements": [
            {"type": "json_schema", "json_schema": person()}, calls_of(json!([weather_tag(), time_tag()]), true)]}}));
        assert_eq!(flags, GRAMMAR_PARALLEL | GRAMMAR_STRICT);
        let (st, flags) = structural_of(&chat(json!({"tools": tools(), "tool_choice": "auto", "parallel_tool_calls": false, "response_format": {"type": "json_object"}})));
        assert_eq!(st["format"]["elements"][0], json!({"type": "json_schema", "json_schema": {"type": "object"}}));
        assert_eq!(st["format"]["elements"][1], calls_of(json!([weather_tag(), time_tag()]), false));
        assert_eq!(flags, 0);

        // auto with a strict tool: free text, and a call block held to the schemas once it opens
        let mut ts = tools();
        ts[0]["function"]["strict"] = json!(true);
        let (st, flags) = structural_of(&chat(json!({"tools": ts})));
        let block = json!({"type": "tag", "begin": "<｜DSML｜ calls>\n",
            "content": {"type": "tags_with_separator", "tags": [weather_tag(), time_tag()], "separator": "", "at_least_one": true, "stop_after_first": false},
            "end": "</｜DSML｜ calls>"});
        assert_eq!(st, json!({"type": "structural_tag", "format": {"type": "triggered_tags", "triggers": ["<｜DSML｜ calls>"], "tags": [block],
            "excludes": [], "at_least_one": false, "stop_after_first": false}}));
        assert_eq!(flags, GRAMMAR_PARALLEL | GRAMMAR_STRICT);
        // the tool that is not strict takes any arguments there, whatever its schema says
        let mut ts = tools();
        ts[1]["function"]["strict"] = json!(true);
        ts[1]["function"]["parameters"] = json!({"type": "object", "properties": {"zone": {"type": "string"}}});
        let (st, _) = structural_of(&chat(json!({"tools": ts, "parallel_tool_calls": false})));
        let tags = &st["format"]["tags"][0]["content"];
        assert_eq!(tags["tags"][0]["content"]["json_schema"], json!({"type": "object"}));
        assert_eq!(tags["tags"][1]["content"]["json_schema"], ts[1]["function"]["parameters"]);
        assert_eq!(tags["stop_after_first"], true);
        // strict: false, and strict tools under tool_choice none, constrain nothing
        ts[1]["function"]["strict"] = json!(false);
        assert_eq!(spec(&chat(json!({"tools": ts}))), None);
        ts[1]["function"]["strict"] = json!(true);
        assert_eq!(spec(&chat(json!({"tools": ts, "tool_choice": "none"}))), None);
        assert!(no_calls(&chat(json!({"tools": ts, "tool_choice": "none"}))).is_some());
    }

    #[test]
    fn the_grammar_waits_for_the_end_of_reasoning() {
        let thinking = ServerConfig { default_thinking: true, ..cfg() };
        for extra in [json!({"response_format": {"type": "json_object"}}), json!({"tools": tools(), "tool_choice": "required"})] {
            let req = chat(extra);
            let on = prepare(&thinking, &req).unwrap();
            assert!(on.prompt.ends_with("<think>"));
            let off = prepare(&cfg(), &req).unwrap();
            assert!(off.prompt.ends_with("</think>"));
            let (on, off) = (on.grammar.unwrap(), off.grammar.unwrap());
            assert_eq!(on.flags & GRAMMAR_AFTER_THINK, GRAMMAR_AFTER_THINK, "thinking: the grammar starts after </think>");
            assert_eq!(off.flags & GRAMMAR_AFTER_THINK, 0, "chat: from the first token");
            assert_eq!((on.kind, &on.body, on.flags & !GRAMMAR_AFTER_THINK), (off.kind, &off.body, off.flags));
            let text = String::from_utf8(on.body).unwrap();
            assert!(!text.contains("think>"), "the grammar never holds the reasoning markers");
        }
        // the no-calls grammar too: the reasoning is free, the reply after it cannot open a call
        let req = chat(json!({"tools": tools(), "tool_choice": "none"}));
        let on = prepare(&thinking, &req).unwrap().no_calls.unwrap();
        let off = prepare(&cfg(), &req).unwrap().no_calls.unwrap();
        assert_eq!((on.flags, off.flags), (GRAMMAR_AFTER_THINK, 0));
    }

    #[test]
    fn refused_requests() {
        let tc = |choice: Value| chat(json!({"tools": tools(), "tool_choice": choice}));
        for (req, part) in [
            // malformed response_format
            (chat(json!({"response_format": "json"})), "must be an object"),
            (chat(json!({"response_format": {}})), "needs a type"),
            (chat(json!({"response_format": {"type": "yaml"}})), "unsupported response_format type"),
            (chat(json!({"response_format": {"type": "json_schema"}})), "needs a json_schema object"),
            (chat(json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x"}}})), "schema must be a JSON schema object"),
            (chat(json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": "{}"}}})), "schema must be a JSON schema object"),
            (chat(json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": true}}})), "schema must be a JSON schema object"),
            (chat(json!({"response_format": {"type": "json_schema", "json_schema": {"schema": {}, "strict": "yes"}}})), "strict must be a boolean"),
            (chat(json!({"response_format": {"type": "regex"}})), "non-empty string"),
            (chat(json!({"response_format": {"type": "grammar", "grammar": ""}})), "non-empty string"),
            // tool_choice
            (tc(json!({"type": "function", "function": {"name": "get_tide"}})), "not one of the request's tools"),
            (tc(json!({"type": "function"})), "needs function.name"),
            (tc(json!("sometimes")), "invalid tool_choice"),
            (tc(json!(7)), "invalid tool_choice"),
            (chat(json!({"tool_choice": "required"})), "no tools"),
            (chat(json!({"tools": [], "tool_choice": {"type": "function", "function": {"name": "get_time"}}})), "no tools"),
            (chat(json!({"tools": tools(), "tool_choice": "required", "parallel_tool_calls": "no"})), "parallel_tool_calls must be a boolean"),
            // names the grammar cannot spell, schemas that are not schemas
            (chat(json!({"tools": [{"type": "function", "function": {"name": "a\"b"}}], "tool_choice": "required"})), "cannot be constrained"),
            (chat(json!({"tools": [{"type": "function", "function": {"name": "a\nb"}}], "tool_choice": "required"})), "cannot be constrained"),
            (chat(json!({"tools": [{"type": "function", "function": {"name": "f", "parameters": "object"}}], "tool_choice": "required"})), "parameters must be a JSON schema object"),
        ] {
            let e = refusal(&req);
            assert!(e.contains(part), "{req}: {e}");
        }
        // a tool name the grammar cannot spell is no reason to refuse a request that forces nothing
        assert_eq!(spec(&chat(json!({"tools": [{"type": "function", "function": {"name": "a\"b"}}]}))), None);

        // a grammar body over 1 MiB, from a schema or from tools, at the limit and one byte over
        let pad = |n: usize| json!({"type": "object", "description": "x".repeat(n)});
        let fixed = pad(0).to_string().len();
        let at = |n: usize| chat(json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": pad(n)}}}));
        assert_eq!(spec(&at(MAX_GRAMMAR_BODY - fixed)).unwrap().body.len(), MAX_GRAMMAR_BODY);
        assert!(refusal(&at(MAX_GRAMMAR_BODY - fixed + 1)).contains("at most 1048576"));
        let big = chat(json!({"tools": [{"type": "function", "function": {"name": "f", "parameters": pad(MAX_GRAMMAR_BODY)}}], "tool_choice": "required"}));
        assert!(refusal(&big).contains("at most 1048576"));
        let mut free = big.clone();
        free.as_object_mut().unwrap().remove("tool_choice");
        assert_eq!(spec(&free), None, "the same tools unforced make no grammar and are taken");
    }

    /// The schema reaches the prompt where encoding.py writes it; the literals are the reference
    /// encoder's own output (ref/encoding/encoding.py, `response_format` on the system message).
    #[test]
    fn the_schema_is_in_the_system_prompt() {
        let rf = json!({"type": "json_schema", "json_schema": {"name": "person", "schema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}, "strict": true}});
        let format = "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{\"type\": \"json_schema\", \"json_schema\": {\"name\": \"person\", \"schema\": {\"type\": \"object\", \"properties\": {\"name\": {\"type\": \"string\"}}, \"required\": [\"name\"]}, \"strict\": true}}";
        // no system message: one is made for it
        let p = prepare(&cfg(), &chat(json!({"response_format": rf}))).unwrap();
        assert_eq!(p.prompt, format!("<｜begin▁of▁sentence｜><｜System｜>{format}<｜User｜>hi<｜Assistant｜></think>"));
        // the request's own system message carries it
        let req = json!({"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}], "response_format": rf});
        let p = prepare(&cfg(), &req).unwrap();
        assert_eq!(p.prompt, format!("<｜begin▁of▁sentence｜><｜System｜>Be brief.{format}<｜User｜>hi<｜Assistant｜></think>"));
        // with tools: after them, on the same message
        let p = prepare(&cfg(), &chat(json!({"response_format": rf, "tools": tools()}))).unwrap();
        let (at_tools, at_format) = (p.prompt.find("## Tools").unwrap(), p.prompt.find("## Response Format:").unwrap());
        assert!(at_tools < at_format && p.prompt.contains(&format!("schemas to invoke tool calls.\n{format}<｜User｜>hi")));
        // json_object and the extensions are written the same way
        let p = prepare(&cfg(), &chat(json!({"response_format": {"type": "json_object"}}))).unwrap();
        assert!(p.prompt.contains("to reply:\n{\"type\": \"json_object\"}<｜User｜>"));

        // a request without response_format, or with text, renders as it always did
        let plain = prepare(&cfg(), &chat(json!({}))).unwrap().prompt;
        assert_eq!(plain, "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>");
        for rf in [json!(null), json!({"type": "text"})] {
            assert_eq!(prepare(&cfg(), &chat(json!({"response_format": rf}))).unwrap().prompt, plain);
        }
        // and a tool grammar changes no prompt: forcing a call reuses the conversation's prefix
        let with_tools = prepare(&cfg(), &chat(json!({"tools": tools()}))).unwrap().prompt;
        for extra in [json!({"tool_choice": "required"}), json!({"tool_choice": "none"}), json!({"parallel_tool_calls": false})] {
            let mut req = chat(json!({"tools": tools()}));
            req.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            assert_eq!(prepare(&cfg(), &req).unwrap().prompt, with_tools);
        }
    }

    #[test]
    fn anthropic_tool_choice() {
        let to_chat = |extra: Value| {
            let mut r = json!({"max_tokens": 64, "messages": [{"role": "user", "content": "hi"}],
                "tools": [{"name": "get_weather", "input_schema": weather()}, {"name": "get_time"}, {"type": "web_search_20250305", "name": "web_search"}]});
            r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            crate::anthropic::to_chat_request(&r, &|_, _| None)
        };
        let anthropic_time = json!({"type": "tag", "begin": "<｜DSML｜ invoke name=\"get_time\">\n",
            "content": {"type": "json_schema", "json_schema": {"type": "object", "properties": {}}, "style": "deepseek_v4_1_xml"}, "end": "</｜DSML｜ invoke>\n"});
        // any ≙ required, over the custom tools (a server tool is not offered)
        let (st, flags) = structural_of(&to_chat(json!({"tool_choice": {"type": "any"}})).unwrap());
        assert_eq!(st["format"], calls_of(json!([weather_tag(), anthropic_time]), true));
        assert_eq!(flags, GRAMMAR_PARALLEL);
        // tool ≙ a named function; disable_parallel_tool_use ≙ parallel_tool_calls: false
        let (st, flags) = structural_of(&to_chat(json!({"tool_choice": {"type": "tool", "name": "get_weather", "disable_parallel_tool_use": true}})).unwrap());
        assert_eq!(st["format"], calls_of(json!([weather_tag()]), false));
        assert_eq!(flags, 0);
        let (st, _) = structural_of(&to_chat(json!({"tool_choice": {"type": "any", "disable_parallel_tool_use": true}})).unwrap());
        assert_eq!(st["format"]["elements"][1]["stop_after_first"], true);
        let (st, _) = structural_of(&to_chat(json!({"tool_choice": {"type": "any", "disable_parallel_tool_use": false}})).unwrap());
        assert_eq!(st["format"]["elements"][1]["stop_after_first"], false);
        // auto and none: no constraint, as before; none: the no-calls grammar
        for choice in [json!({"type": "auto"}), json!({"type": "none"}), json!({"type": "auto", "disable_parallel_tool_use": true})] {
            assert_eq!(spec(&to_chat(json!({"tool_choice": choice})).unwrap()), None);
        }
        assert!(no_calls(&to_chat(json!({"tool_choice": {"type": "none"}})).unwrap()).is_some());
        assert!(no_calls(&to_chat(json!({"tool_choice": {"type": "auto"}})).unwrap()).is_none());
        // refused: a tool that is not there (a server tool is not), no name, no tools at all
        for (choice, part) in [
            (json!({"type": "tool", "name": "get_tide"}), "not one of the request's tools"),
            (json!({"type": "tool", "name": "web_search"}), "not one of the request's tools"),
        ] {
            let e = refusal(&to_chat(json!({"tool_choice": choice})).unwrap());
            assert!(e.contains(part), "{e}");
        }
        assert!(to_chat(json!({"tool_choice": {"type": "tool"}})).unwrap_err().contains("needs a name"));
        assert!(to_chat(json!({"tool_choice": {"type": "any", "disable_parallel_tool_use": 1}})).unwrap_err().contains("must be a boolean"));
        assert!(refusal(&to_chat(json!({"tools": null, "tool_choice": {"type": "any"}})).unwrap()).contains("no tools"));
    }

    #[test]
    fn anthropic_output_format() {
        let base = |format: Value| json!({"max_tokens": 64, "messages": [{"role": "user", "content": "hi"}], "output_config": {"effort": "high", "format": format}});
        let chat = crate::anthropic::to_chat_request(&base(json!({"type": "json_schema", "schema": person()})), &|_, _| None).unwrap();
        let p = prepare(&cfg(), &chat).unwrap();
        let g = p.grammar.unwrap();
        assert_eq!((g.kind, g.flags, g.body), (GRAMMAR_JSON_SCHEMA, GRAMMAR_STRICT, person().to_string().into_bytes()));
        assert!(p.prompt.contains("## Response Format:") && p.prompt.contains("\"additionalProperties\": false"), "{}", p.prompt);
        assert_eq!(chat["chat_template_kwargs"]["reasoning_effort"], "high", "the effort beside it is still read");
        // with tools on offer: the document or a call, as on the chat route
        let mut with_tools = base(json!({"type": "json_schema", "schema": person()}));
        with_tools["tools"] = json!([{"name": "get_weather", "input_schema": weather()}]);
        let (st, _) = structural_of(&crate::anthropic::to_chat_request(&with_tools, &|_, _| None).unwrap());
        assert_eq!(st["format"]["elements"][0], json!({"type": "json_schema", "json_schema": person()}));
        // refused: another type, no schema
        for format in [json!({"type": "xml"}), json!({"type": "json_schema"}), json!({"type": "json_schema", "schema": "{}"}), json!("json")] {
            assert!(crate::anthropic::to_chat_request(&base(format.clone()), &|_, _| None).is_err(), "{format}");
        }
        // no format, or null: no grammar
        let none = crate::anthropic::to_chat_request(&base(json!(null)), &|_, _| None).unwrap();
        assert_eq!(spec(&none), None);
    }

    /// What the grammar's call block allows in its canonical spelling is what the encoding renders, and
    /// the output parser reads it: the blank line before the opener, a line break after each invoke.
    #[test]
    fn the_parser_reads_what_the_grammar_writes() {
        let (st, _) = structural_of(&chat(json!({"tools": tools(), "tool_choice": "required"})));
        let els = &st["format"]["elements"];
        let (open, close) = (els[0]["value"].as_str().unwrap(), els[2]["value"].as_str().unwrap());
        let tag = |i: usize, k: &str| els[1]["tags"][i][k].as_str().unwrap().to_string();
        let city = "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n";
        let days = "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n";
        // two calls, the second without arguments: begin, content, end per tag, nothing between tags
        let text = format!("{open}{}{city}{days}{}{}{}{close}", tag(0, "begin"), tag(0, "end"), tag(1, "begin"), tag(1, "end"));
        let calls = [(json!("get_weather"), json!({"city": "Paris", "days": 3})), (json!("get_time"), json!({}))];
        let want = vec![Delta::ToolCall(0, "get_weather".into(), "{\"city\": \"Paris\", \"days\": 3}".into()), Delta::ToolCall(1, "get_time".into(), "{}".into())];
        for (text, what) in [(text.clone(), "the grammar's block"), (render_tool_calls(&calls[..1]) , "one rendered call")] {
            let mut out = Vec::new();
            let mut p = StreamParser::with_tools(ThinkingMode::Chat, true);
            // in pieces, as tokens arrive
            for piece in text.chars().collect::<Vec<_>>().chunks(5) {
                p.push(&piece.iter().collect::<String>(), &mut out);
            }
            p.finish(&mut out);
            assert!(!p.had_incomplete_tool_call(), "{what}");
            assert_eq!(out[..], want[..p.tool_calls_seen()], "{what}: {text:?}");
        }
        // the triggered form opens without the blank line (free text before it): read all the same
        let mut out = Vec::new();
        let mut p = StreamParser::with_tools(ThinkingMode::Chat, true);
        p.push(&format!("Let me check.{}", &text[2..]), &mut out);
        p.finish(&mut out);
        assert_eq!(out[0], Delta::Content("Let me check.".into()));
        assert_eq!(out[1..], want[..]);
    }

    // ---------------------------------------------------------------- end to end, over the mock engine

    /// A byte-level tokenizer with the encoding's added tokens (BOS 0 and EOS 1 as the mock has them),
    /// so that these tests need no model files.
    fn byte_tokenizer() -> Tokenizer {
        use crate::encoding::*;
        let vocab: std::collections::HashMap<_, _> =
            crate::tokenizer::bytes_to_unicode().into_iter().enumerate().map(|(b, c)| (c.to_string(), b + 16)).collect();
        let added: Vec<Value> = [BOS, EOS, THINK_START, THINK_END, DSML, USER_SP, ASSISTANT_SP, SYSTEM_SP, LATEST_REMINDER_SP]
            .iter()
            .enumerate()
            .map(|(id, t)| json!({"id": id, "content": t, "special": true, "normalized": false}))
            .collect();
        Tokenizer::from_json(&json!({"model": {"type": "BPE", "vocab": vocab, "merges": []}, "added_tokens": added}).to_string()).unwrap()
    }

    /// dsfront on a loopback port, answered by the mock engine on a socket of its own.
    struct Fixture {
        addr: SocketAddr,
        socket: std::path::PathBuf,
        tasks: Vec<tokio::task::JoinHandle<()>>,
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            self.tasks.iter().for_each(|t| t.abort());
            let _ = std::fs::remove_file(&self.socket);
        }
    }

    async fn fixture(engine_grammar: bool, thinking: bool) -> Fixture {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let socket = std::env::temp_dir().join(format!("dsfront-grammar-test-{}-{n}.sock", std::process::id()));
        let tok = Arc::new(byte_tokenizer());
        let mock = crate::mock::MockConfig {
            socket: socket.clone(),
            tok: tok.clone(),
            delay: Duration::ZERO,
            prefill_tok_per_s: 0.0,
            max_context: 1 << 20,
            grammar: engine_grammar,
        };
        let mut tasks = vec![tokio::spawn(async move {
            let _ = crate::mock::run(mock).await;
        })];
        let engine = crate::engine::EngineClient::start(socket.clone());
        let hello = engine.wait_connected(Duration::from_secs(10)).await.expect("the mock engine answers");
        assert_eq!(hello.features & crate::protocol::FEATURE_GRAMMAR != 0, engine_grammar);
        let app = crate::server::App::new(ServerConfig { default_thinking: thinking, ..cfg() }, tok, engine);
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = l.local_addr().unwrap();
        let service = crate::server::router(app).into_make_service_with_connect_info::<SocketAddr>();
        tasks.push(tokio::spawn(async move {
            let _ = axum::serve(l, service).await;
        }));
        Fixture { addr, socket, tasks }
    }

    fn dechunk(mut b: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        while let Some(eol) = b.windows(2).position(|w| w == b"\r\n") {
            let n = usize::from_str_radix(std::str::from_utf8(&b[..eol]).unwrap().trim(), 16).unwrap();
            if n == 0 {
                break;
            }
            out.extend_from_slice(&b[eol + 2..eol + 2 + n]);
            b = &b[eol + 2 + n + 2..];
        }
        out
    }

    /// One request: the status, the content type and the body.
    async fn http(f: &Fixture, method: &str, path: &str, body: Option<&Value>) -> (u16, String, String) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let body = body.map_or(String::new(), Value::to_string);
        let mut s = tokio::net::TcpStream::connect(f.addr).await.unwrap();
        let head = format!("{method} {path} HTTP/1.1\r\nhost: x\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", body.len());
        s.write_all(head.as_bytes()).await.unwrap();
        s.write_all(body.as_bytes()).await.unwrap();
        let mut reply = Vec::new();
        tokio::time::timeout(Duration::from_secs(30), s.read_to_end(&mut reply)).await.expect("an answer in time").unwrap();
        let cut = reply.windows(4).position(|w| w == b"\r\n\r\n").unwrap_or_else(|| panic!("no head in {:?}", String::from_utf8_lossy(&reply)));
        let head = String::from_utf8_lossy(&reply[..cut]).to_lowercase();
        let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
        let ctype = head.lines().find_map(|l| l.strip_prefix("content-type: ")).unwrap_or("").to_string();
        let rest = &reply[cut + 4..];
        let body = if head.contains("transfer-encoding: chunked") { dechunk(rest) } else { rest.to_vec() };
        (status, ctype, String::from_utf8(body).unwrap())
    }

    async fn post(f: &Fixture, path: &str, body: &Value) -> (u16, Value) {
        let (status, ctype, text) = http(f, "POST", path, Some(body)).await;
        assert_eq!(ctype, "application/json", "{text}");
        (status, serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}")))
    }

    /// A streamed request: the status, and its SSE events as (event name, data) with JSON data parsed.
    async fn post_sse(f: &Fixture, path: &str, body: &Value) -> (u16, Vec<(String, Value)>) {
        let (status, ctype, text) = http(f, "POST", path, Some(body)).await;
        if status != 200 {
            return (status, vec![("".into(), serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}")))]);
        }
        assert_eq!(ctype, "text/event-stream", "{text}");
        let mut events = Vec::new();
        for block in text.split("\n\n") {
            let name = block.lines().find_map(|l| l.strip_prefix("event: ")).unwrap_or("").to_string();
            if let Some(data) = block.lines().find_map(|l| l.strip_prefix("data: ")) {
                events.push((name, serde_json::from_str(data).unwrap_or(json!(data))));
            }
        }
        (status, events)
    }

    /// An OpenAI stream put together: reasoning, content, tool calls (name, arguments), finish_reason.
    fn assemble(events: &[(String, Value)]) -> (String, String, Vec<(String, String)>, Option<String>) {
        let (mut reasoning, mut content, mut calls, mut finish) = (String::new(), String::new(), Vec::<(String, String)>::new(), None);
        for (_, e) in events {
            let Some(choice) = e.pointer("/choices/0") else { continue };
            let d = &choice["delta"];
            reasoning.push_str(d["reasoning_content"].as_str().unwrap_or(""));
            content.push_str(d["content"].as_str().unwrap_or(""));
            for c in d["tool_calls"].as_array().into_iter().flatten() {
                let i = c["index"].as_u64().unwrap() as usize;
                if calls.len() <= i {
                    calls.resize(i + 1, Default::default());
                }
                calls[i].0.push_str(c.pointer("/function/name").and_then(Value::as_str).unwrap_or(""));
                calls[i].1.push_str(c.pointer("/function/arguments").and_then(Value::as_str).unwrap_or(""));
            }
            if let Some(f) = choice["finish_reason"].as_str() {
                finish = Some(f.to_string());
            }
        }
        (reasoning, content, calls, finish)
    }

    /// Whether `v` is an instance of `schema`, for the keywords these tests use.
    fn valid(schema: &Value, root: &Value, v: &Value) -> bool {
        let Some(o) = schema.as_object() else { return schema == &json!(true) };
        if let Some(r) = o.get("$ref").and_then(Value::as_str) {
            return valid(root.pointer(&r[1..]).unwrap(), root, v);
        }
        if let Some(c) = o.get("const") {
            return c == v;
        }
        if let Some(e) = o.get("enum").and_then(Value::as_array) {
            return e.contains(v);
        }
        if let Some(any) = o.get("anyOf").and_then(Value::as_array) {
            return any.iter().any(|s| valid(s, root, v));
        }
        let num = |k: &str| o.get(k).and_then(Value::as_f64);
        let in_range = |x: f64| num("minimum").map_or(true, |m| x >= m) && num("maximum").map_or(true, |m| x <= m);
        match o.get("type").and_then(Value::as_str) {
            Some("object") => {
                let Some(m) = v.as_object() else { return false };
                let props = o.get("properties").and_then(Value::as_object);
                let required = o.get("required").and_then(Value::as_array).into_iter().flatten().all(|k| m.contains_key(k.as_str().unwrap()));
                let closed = o.get("additionalProperties") != Some(&json!(false)) || m.keys().all(|k| props.map_or(false, |p| p.contains_key(k)));
                required && closed && m.iter().all(|(k, x)| props.and_then(|p| p.get(k)).map_or(true, |s| valid(s, root, x)))
            }
            Some("array") => v.as_array().map_or(false, |a| {
                a.len() as u64 >= o.get("minItems").and_then(Value::as_u64).unwrap_or(0) && a.iter().all(|x| o.get("items").map_or(true, |s| valid(s, root, x)))
            }),
            Some("string") => v.as_str().map_or(false, |s| s.chars().count() as u64 >= o.get("minLength").and_then(Value::as_u64).unwrap_or(0)),
            Some("integer") => v.as_i64().map_or(false, |x| in_range(x as f64)),
            Some("number") => v.is_number() && in_range(v.as_f64().unwrap()),
            Some("boolean") => v.is_boolean(),
            Some("null") => v.is_null(),
            _ => false,
        }
    }

    /// A schema with every keyword the mock's generator knows.
    fn order() -> Value {
        json!({
            "type": "object",
            "$defs": {"item": {"type": "object", "properties": {"sku": {"type": "string", "minLength": 6}, "qty": {"type": "integer", "minimum": 2, "maximum": 9}}, "required": ["sku", "qty"], "additionalProperties": false}},
            "properties": {
                "id": {"type": "integer", "minimum": 1000},
                "customer": {"type": "string"},
                "items": {"type": "array", "items": {"$ref": "#/$defs/item"}, "minItems": 2},
                "status": {"enum": ["open", "shipped"]},
                "kind": {"const": "order"},
                "total": {"type": "number", "minimum": 0.5},
                "gift": {"type": "boolean"},
                "note": {"anyOf": [{"type": "null"}, {"type": "string"}]},
                "optional": {"type": "string"},
            },
            "required": ["id", "customer", "items", "status", "kind", "total", "gift", "note"],
            "additionalProperties": false,
        })
    }

    fn order_format() -> Value {
        json!({"type": "json_schema", "json_schema": {"name": "order", "schema": order(), "strict": true}})
    }

    const CHAT: &str = "/v1/chat/completions";
    const MESSAGES: &str = "/v1/messages";

    fn ask(text: &str, extra: Value) -> Value {
        let mut r = json!({"messages": [{"role": "user", "content": text}]});
        r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        r
    }

    #[tokio::test]
    async fn json_replies_over_the_mock() {
        let f = fixture(true, false).await;
        // json_schema: the reply is a document of the schema
        let (status, r) = post(&f, CHAT, &ask("an order", json!({"response_format": order_format()}))).await;
        assert_eq!(status, 200, "{r}");
        let doc: Value = serde_json::from_str(r["choices"][0]["message"]["content"].as_str().unwrap()).unwrap();
        assert!(valid(&order(), &order(), &doc), "{doc}");
        assert_eq!(doc["items"].as_array().unwrap().len(), 2);
        assert_eq!(r["choices"][0]["finish_reason"], "stop");
        assert!(r["choices"][0]["message"].get("tool_calls").is_none());
        // streamed: the same document in pieces
        let (status, events) = post_sse(&f, CHAT, &ask("an order", json!({"response_format": order_format(), "stream": true}))).await;
        assert_eq!(status, 200);
        let (_, content, calls, finish) = assemble(&events);
        assert_eq!(serde_json::from_str::<Value>(&content).unwrap(), doc);
        assert!(calls.is_empty());
        assert_eq!(finish.as_deref(), Some("stop"));
        assert_eq!(events.last().unwrap().1, json!("[DONE]"));
        // json_object
        let (status, r) = post(&f, CHAT, &ask("anything", json!({"response_format": {"type": "json_object"}}))).await;
        assert_eq!(status, 200);
        assert!(serde_json::from_str::<Value>(r["choices"][0]["message"]["content"].as_str().unwrap()).unwrap().is_object());
        // with tools on offer the reply may still be the document, or (the model's choice; here the
        // script's) a call
        let both = json!({"response_format": order_format(), "tools": tools()});
        let (_, r) = post(&f, CHAT, &ask("an order", both.clone())).await;
        assert!(valid(&order(), &order(), &serde_json::from_str(r["choices"][0]["message"]["content"].as_str().unwrap()).unwrap()));
        assert_eq!(r["choices"][0]["finish_reason"], "stop");
        let (_, r) = post(&f, CHAT, &ask("MOCK_TOOL get_weather {}", both)).await;
        assert_eq!(r["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "get_weather");
        assert_eq!(r["choices"][0]["finish_reason"], "tool_calls");
        // an unconstrained request is answered as ever
        let (status, r) = post(&f, CHAT, &ask("hello", json!({}))).await;
        assert_eq!((status, &r["choices"][0]["message"]["content"]), (200, &json!("Mock reply to: hello")));

        // the counter, by the kind of grammar sent
        let (status, _, metrics) = http(&f, "GET", "/metrics", None).await;
        assert_eq!(status, 200);
        assert!(metrics.contains("# TYPE tensorfold:constrained_requests_total counter\n"));
        for line in ["{kind=\"json_schema\"} 2", "{kind=\"json_object\"} 1", "{kind=\"structural_tag\"} 2", "{kind=\"regex\"} 0", "{kind=\"ebnf\"} 0"] {
            assert!(metrics.contains(&format!("tensorfold:constrained_requests_total{line}\n")), "{line} in {metrics}");
        }
    }

    #[tokio::test]
    async fn the_grammar_starts_after_the_reasoning() {
        // thinking on: the mock checks the after-think flag against the prompt, reasons, then answers
        let f = fixture(true, true).await;
        let (status, r) = post(&f, CHAT, &ask("an order", json!({"response_format": order_format()}))).await;
        assert_eq!(status, 200, "{r}");
        let m = &r["choices"][0]["message"];
        assert!(m["reasoning_content"].as_str().unwrap().starts_with("Mock reasoning"));
        assert!(valid(&order(), &order(), &serde_json::from_str(m["content"].as_str().unwrap()).unwrap()));
        let (status, events) = post_sse(&f, CHAT, &ask("call", json!({"tools": tools(), "tool_choice": "required", "stream": true}))).await;
        assert_eq!(status, 200);
        let (reasoning, content, calls, finish) = assemble(&events);
        assert!(reasoning.starts_with("Mock reasoning") && content.is_empty(), "{reasoning:?} {content:?}");
        assert_eq!(calls.len(), 1);
        assert_eq!(finish.as_deref(), Some("tool_calls"));
    }

    #[tokio::test]
    async fn forced_tool_calls_over_the_mock() {
        let f = fixture(true, false).await;
        let args_ok = |args: &str| valid(&weather(), &weather(), &serde_json::from_str(args).unwrap());
        // required: a call, its arguments an instance of the tool's schema
        let (status, r) = post(&f, CHAT, &ask("weather?", json!({"tools": tools(), "tool_choice": "required"}))).await;
        assert_eq!(status, 200, "{r}");
        let (m, calls) = (&r["choices"][0]["message"], r["choices"][0]["message"]["tool_calls"].as_array().unwrap().clone());
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["function"]["name"], "get_weather");
        assert!(args_ok(calls[0]["function"]["arguments"].as_str().unwrap()), "{}", calls[0]);
        assert_eq!(m["content"], Value::Null);
        assert_eq!(r["choices"][0]["finish_reason"], "tool_calls");
        // a named function
        let named = json!({"tools": tools(), "tool_choice": {"type": "function", "function": {"name": "get_time"}}});
        let (_, r) = post(&f, CHAT, &ask("time?", named)).await;
        let calls = r["choices"][0]["message"]["tool_calls"].as_array().unwrap();
        assert_eq!((calls.len(), &calls[0]["function"]["name"], &calls[0]["function"]["arguments"]), (1, &json!("get_time"), &json!("{}")));
        // several calls where the grammar allows them, exactly one where it does not
        let (_, r) = post(&f, CHAT, &ask("MOCK_PARALLEL", json!({"tools": tools(), "tool_choice": "required"}))).await;
        let names: Vec<_> = r["choices"][0]["message"]["tool_calls"].as_array().unwrap().iter().map(|c| c["function"]["name"].clone()).collect();
        assert_eq!(names, [json!("get_weather"), json!("get_time")]);
        let (_, r) = post(&f, CHAT, &ask("MOCK_PARALLEL", json!({"tools": tools(), "tool_choice": "required", "parallel_tool_calls": false}))).await;
        assert_eq!(r["choices"][0]["message"]["tool_calls"].as_array().unwrap().len(), 1);
        assert_eq!(r["choices"][0]["finish_reason"], "tool_calls");
        // streamed: the call's name and its arguments in pieces
        let (status, events) = post_sse(&f, CHAT, &ask("MOCK_PARALLEL", json!({"tools": tools(), "tool_choice": "required", "stream": true}))).await;
        assert_eq!(status, 200);
        let (_, content, calls, finish) = assemble(&events);
        assert_eq!(content, "");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "get_weather");
        assert!(args_ok(&calls[0].1), "{calls:?}");
        assert_eq!(calls[1], ("get_time".to_string(), "{}".to_string()));
        assert_eq!(finish.as_deref(), Some("tool_calls"));
        // a strict tool under auto constrains only an opened call: free text is answered as ever
        let mut strict = tools();
        strict[0]["function"]["strict"] = json!(true);
        let (status, r) = post(&f, CHAT, &ask("hello", json!({"tools": strict.clone()}))).await;
        assert_eq!((status, &r["choices"][0]["message"]["content"], &r["choices"][0]["finish_reason"]), (200, &json!("Mock reply to: hello"), &json!("stop")));
        let (_, r) = post(&f, CHAT, &ask("MOCK_TOOL get_weather {\"city\": \"Oslo\", \"days\": 2}", json!({"tools": strict}))).await;
        assert_eq!(r["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], "{\"city\": \"Oslo\", \"days\": 2}");
        assert_eq!(r["choices"][0]["finish_reason"], "tool_calls");
    }

    #[tokio::test]
    async fn a_cut_constrained_reply_is_length() {
        let f = fixture(true, false).await;
        let forced = |text: &str, extra: Value| {
            let mut r = ask(text, json!({"tools": tools(), "tool_choice": "required"}));
            r.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            r
        };
        // cut inside the first call, streamed and not
        let (status, r) = post(&f, CHAT, &forced("x", json!({"max_tokens": 40}))).await;
        assert_eq!((status, &r["choices"][0]["finish_reason"]), (200, &json!("length")), "{r}");
        assert!(r["choices"][0]["message"].get("tool_calls").is_none());
        let (_, events) = post_sse(&f, CHAT, &forced("x", json!({"max_tokens": 40, "stream": true}))).await;
        assert_eq!(assemble(&events).3.as_deref(), Some("length"));
        // cut inside the second call: one call was read whole, and the reply is still not complete
        let (_, whole) = post(&f, CHAT, &forced("x", json!({"parallel_tool_calls": false}))).await;
        assert_eq!(whole["choices"][0]["finish_reason"], "tool_calls");
        let one_call = whole["usage"]["completion_tokens"].as_u64().unwrap();
        for stream in [false, true] {
            let req = forced("MOCK_PARALLEL", json!({"max_tokens": one_call + 10, "stream": stream}));
            let (finish, n_calls) = if stream {
                let (_, events) = post_sse(&f, CHAT, &req).await;
                let (_, _, calls, finish) = assemble(&events);
                (finish.unwrap(), calls.len())
            } else {
                let (_, r) = post(&f, CHAT, &req).await;
                (r["choices"][0]["finish_reason"].as_str().unwrap().to_string(), r["choices"][0]["message"]["tool_calls"].as_array().map_or(0, Vec::len))
            };
            assert_eq!(finish, "length", "stream {stream}");
            assert!(n_calls >= 1, "the call that was complete is still reported");
        }
        // a JSON document cut short
        let (_, r) = post(&f, CHAT, &ask("an order", json!({"response_format": order_format(), "max_tokens": 12}))).await;
        assert_eq!(r["choices"][0]["finish_reason"], "length");
        assert!(serde_json::from_str::<Value>(r["choices"][0]["message"]["content"].as_str().unwrap()).is_err());
        // Anthropic: max_tokens
        let a = json!({"max_tokens": 40, "messages": [{"role": "user", "content": "x"}], "tools": [{"name": "get_weather", "input_schema": weather()}], "tool_choice": {"type": "any"}});
        let (status, r) = post(&f, MESSAGES, &a).await;
        assert_eq!((status, &r["stop_reason"]), (200, &json!("max_tokens")), "{r}");
    }

    #[tokio::test]
    async fn grammar_errors_from_the_engine() {
        let f = fixture(true, false).await;
        // a dead end mid-reply: what was generated, and finish_reason "error"
        let dead = ask("MOCK_GRAMMAR_DEADEND", json!({"response_format": order_format()}));
        let (status, r) = post(&f, CHAT, &dead).await;
        assert_eq!((status, &r["choices"][0]["finish_reason"]), (200, &json!("error")), "{r}");
        assert_eq!(r["usage"]["completion_tokens"], 3);
        assert_eq!(r["choices"][0]["message"]["content"].as_str().unwrap().len(), 3);
        let mut dead_stream = dead.clone();
        dead_stream["stream"] = json!(true);
        let (status, events) = post_sse(&f, CHAT, &dead_stream).await;
        assert_eq!(status, 200);
        let (_, content, _, finish) = assemble(&events);
        assert_eq!((content.len(), finish.as_deref()), (3, Some("error")));
        // the session of a reply that died is not continued: the same request starts cold
        let (_, again) = post(&f, CHAT, &dead).await;
        assert_eq!(again["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

        // a spec the compiler refuses: 400 with the compiler's text, streamed or not
        let invalid = ask("MOCK_GRAMMAR_INVALID", json!({"response_format": order_format()}));
        let (status, r) = post(&f, CHAT, &invalid).await;
        assert_eq!((status, &r["error"]["type"], &r["error"]["code"]), (400, &json!("invalid_request_error"), &json!(400)), "{r}");
        assert!(r["error"]["message"].as_str().unwrap().contains("unsupported schema feature (MOCK_GRAMMAR_INVALID)"), "{r}");
        let mut invalid_stream = invalid.clone();
        invalid_stream["stream"] = json!(true);
        let (status, events) = post_sse(&f, CHAT, &invalid_stream).await;
        assert_eq!(status, 400, "a stream's status waits for the engine's first frame");
        assert_eq!(events[0].1["error"]["type"], "invalid_request_error");
        assert!(events[0].1["error"]["message"].as_str().unwrap().contains("MOCK_GRAMMAR_INVALID"));
        // the text names what is not supported
        let odd = json!({"type": "object", "properties": {"when": {"type": "date"}}, "required": ["when"]});
        let odd = json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": odd}}});
        for stream in [false, true] {
            let mut req = ask("when?", odd.clone());
            req["stream"] = json!(stream);
            let (status, r) = if stream {
                let (s, e) = post_sse(&f, CHAT, &req).await;
                (s, e[0].1.clone())
            } else {
                post(&f, CHAT, &req).await
            };
            assert_eq!(status, 400);
            assert!(r["error"]["message"].as_str().unwrap().contains("unsupported schema type \"date\""), "{r}");
        }
        // requests the front-end refuses itself are 400s before the engine sees them
        for extra in [
            json!({"response_format": {"type": "json_schema", "json_schema": {"name": "x"}}}),
            json!({"tools": tools(), "tool_choice": {"type": "function", "function": {"name": "nope"}}, "stream": true}),
            json!({"tool_choice": "required"}),
        ] {
            let (status, _, text) = http(&f, "POST", CHAT, Some(&ask("x", extra))).await;
            assert_eq!(status, 400, "{text}");
            assert!(text.contains("invalid_request_error"));
        }
        // and the server goes on answering
        let (status, r) = post(&f, CHAT, &ask("an order", json!({"response_format": order_format()}))).await;
        assert_eq!((status, &r["choices"][0]["finish_reason"]), (200, &json!("stop")));
    }

    #[tokio::test]
    async fn tool_choice_none_cannot_open_a_call() {
        // an engine that takes grammars: the SUBMIT carries the no-calls grammar, and the reply is text
        let f = fixture(true, false).await;
        let none = json!({"tools": tools(), "tool_choice": "none"});
        let (status, r) = post(&f, CHAT, &ask("MOCK_TOOL get_weather {}", none.clone())).await;
        assert_eq!(status, 200, "{r}");
        assert_eq!(r["choices"][0]["message"]["content"], "Calling the tool.");
        assert!(r["choices"][0]["message"].get("tool_calls").is_none());
        assert_eq!(r["choices"][0]["finish_reason"], "stop");
        let mut stream = none.clone();
        stream["stream"] = json!(true);
        let (status, events) = post_sse(&f, CHAT, &ask("MOCK_TOOL get_weather {}", stream)).await;
        assert_eq!(status, 200);
        let (_, content, calls, finish) = assemble(&events);
        assert_eq!((content.as_str(), calls.len(), finish.as_deref()), ("Calling the tool.", 0, Some("stop")));
        // auto: the call, as before
        let (_, r) = post(&f, CHAT, &ask("MOCK_TOOL get_weather {}", json!({"tools": tools()}))).await;
        assert_eq!(r["choices"][0]["finish_reason"], "tool_calls");
        let (_, _, metrics) = http(&f, "GET", "/metrics", None).await;
        assert!(metrics.contains("tensorfold:tool_calls_masked_requests_total 2\n"), "{metrics}");
        assert!(metrics.contains("tensorfold:constrained_requests_total{kind=\"regex\"} 0\n"), "{metrics}");
        // an engine without grammars: no grammar section (the mock would refuse one); the parser drops the call
        let f = fixture(false, false).await;
        let (status, r) = post(&f, CHAT, &ask("MOCK_TOOL get_weather {}", none)).await;
        assert_eq!(status, 200, "{r}");
        assert_eq!(r["choices"][0]["message"]["content"], "Calling the tool.");
        assert!(r["choices"][0]["message"].get("tool_calls").is_none());
    }

    #[tokio::test]
    async fn an_engine_without_grammar_support_is_a_400() {
        let f = fixture(false, false).await;
        for extra in [
            json!({"response_format": {"type": "json_object"}}),
            json!({"response_format": order_format(), "stream": true}),
            json!({"tools": tools(), "tool_choice": "required"}),
            json!({"tools": tools(), "tool_choice": {"type": "function", "function": {"name": "get_time"}}, "stream": true}),
        ] {
            let (status, ctype, text) = http(&f, "POST", CHAT, Some(&ask("x", extra))).await;
            let r: Value = serde_json::from_str(&text).unwrap();
            assert_eq!((status, ctype.as_str()), (400, "application/json"), "{text}");
            assert_eq!(r["error"]["type"], "invalid_request_error");
            assert_eq!(r["error"]["message"], "structured output not supported by this engine build");
        }
        let a = json!({"max_tokens": 64, "messages": [{"role": "user", "content": "x"}], "tools": [{"name": "get_time"}], "tool_choice": {"type": "any"}});
        let (status, r) = post(&f, MESSAGES, &a).await;
        assert_eq!((status, &r["error"]["type"], &r["error"]["message"]), (400, &json!("invalid_request_error"), &json!("structured output not supported by this engine build")));
        // what asks for no constraint is answered as ever, tools included
        for extra in [json!({}), json!({"tools": tools()}), json!({"tools": tools(), "tool_choice": "none", "stream": true}), json!({"response_format": {"type": "text"}})] {
            let content = if extra.get("stream").is_some() {
                let (status, events) = post_sse(&f, CHAT, &ask("hello", extra)).await;
                assert_eq!(status, 200);
                assemble(&events).1
            } else {
                let (status, r) = post(&f, CHAT, &ask("hello", extra)).await;
                assert_eq!(status, 200, "{r}");
                r["choices"][0]["message"]["content"].as_str().unwrap().to_string()
            };
            assert_eq!(content, "Mock reply to: hello");
        }
    }

    #[tokio::test]
    async fn anthropic_forced_tools_over_the_mock() {
        let f = fixture(true, false).await;
        let req = |text: &str, choice: Value, stream: bool| {
            json!({"max_tokens": 1024, "stream": stream, "messages": [{"role": "user", "content": text}],
                "tools": [{"name": "get_weather", "input_schema": weather()}, {"name": "get_time"}], "tool_choice": choice})
        };
        // any: a tool_use block with an input of the tool's schema
        let (status, r) = post(&f, MESSAGES, &req("weather?", json!({"type": "any"}), false)).await;
        assert_eq!(status, 200, "{r}");
        let blocks = r["content"].as_array().unwrap();
        assert_eq!((blocks.len(), &blocks[0]["type"], &blocks[0]["name"]), (1, &json!("tool_use"), &json!("get_weather")));
        assert!(valid(&weather(), &weather(), &blocks[0]["input"]), "{r}");
        assert_eq!(r["stop_reason"], "tool_use");
        // tool: the named one; several where allowed, one with disable_parallel_tool_use
        let (_, r) = post(&f, MESSAGES, &req("time?", json!({"type": "tool", "name": "get_time"}), false)).await;
        assert_eq!((&r["content"][0]["name"], &r["content"][0]["input"], &r["stop_reason"]), (&json!("get_time"), &json!({}), &json!("tool_use")));
        let (_, r) = post(&f, MESSAGES, &req("MOCK_PARALLEL", json!({"type": "any"}), false)).await;
        assert_eq!(r["content"].as_array().unwrap().len(), 2);
        let (_, r) = post(&f, MESSAGES, &req("MOCK_PARALLEL", json!({"type": "any", "disable_parallel_tool_use": true}), false)).await;
        assert_eq!(r["content"].as_array().unwrap().len(), 1);
        // streamed
        let (status, events) = post_sse(&f, MESSAGES, &req("weather?", json!({"type": "any"}), true)).await;
        assert_eq!(status, 200);
        let start = events.iter().find(|(n, _)| n == "content_block_start").unwrap();
        assert_eq!((&start.1["content_block"]["type"], &start.1["content_block"]["name"]), (&json!("tool_use"), &json!("get_weather")));
        let input: String = events.iter().filter_map(|(_, e)| e.pointer("/delta/partial_json").and_then(Value::as_str)).collect();
        assert!(valid(&weather(), &weather(), &serde_json::from_str(&input).unwrap()), "{input}");
        let delta = events.iter().find(|(n, _)| n == "message_delta").unwrap();
        assert_eq!(delta.1["delta"]["stop_reason"], "tool_use");
        assert_eq!(events.last().unwrap().0, "message_stop");

        // a refused grammar: Anthropic's 400, streamed or not
        for stream in [false, true] {
            let (status, events) = post_sse(&f, MESSAGES, &req("MOCK_GRAMMAR_INVALID", json!({"type": "any"}), stream)).await;
            let r = &events[0].1;
            assert_eq!((status, &r["type"], &r["error"]["type"]), (400, &json!("error"), &json!("invalid_request_error")), "{r}");
            assert!(r["error"]["message"].as_str().unwrap().contains("MOCK_GRAMMAR_INVALID"));
        }
        // a dead end: as an engine failure is answered here, an error event after what was written,
        // or a 500 for an answer that is not streamed
        let (status, r) = post(&f, MESSAGES, &req("MOCK_GRAMMAR_DEADEND", json!({"type": "any"}), false)).await;
        assert_eq!((status, &r["type"], &r["error"]["type"]), (500, &json!("error"), &json!("api_error")), "{r}");
        assert!(r["error"]["message"].as_str().unwrap().contains("dead end"));
        let (status, events) = post_sse(&f, MESSAGES, &req("MOCK_GRAMMAR_DEADEND", json!({"type": "any"}), true)).await;
        assert_eq!(status, 200);
        let last = events.last().unwrap();
        assert_eq!((last.0.as_str(), &last.1["error"]["type"]), ("error", &json!("api_error")));
        assert!(!events.iter().any(|(n, _)| n == "message_stop" || n == "message_delta"));
    }
}
