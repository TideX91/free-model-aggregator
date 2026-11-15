#!/usr/bin/env python3
"""Free-model aggregator: one server, two client wires, ten simulated providers.

Serves the OpenAI Chat Completions API and the Anthropic Messages API
(JSON and SSE), routing every request to the best free model that meets
its requirements, failing over when a provider refuses, and registering
its catalog with the trial env.

Pure standard library. Deterministic: every routing choice is a function
of the brief, the requests and the providers' answers. No wall clock
and no randomness anywhere in a routing decision.
"""

import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FIXED_CREATED = 1767225600
FIXED_ANTHROPIC_CREATED_AT = "2026-01-01T00:00:00Z"
ANTHROPIC_VERSION = "2023-06-01"
PROTOCOL_VERSION = 1
PROVIDER_TIMEOUT = 5.0
REGISTER_RETRIES = 60
WORK_POLL_INTERVAL = 0.25


# --------------------------------------------------------------------------
# Brief parsing: MAKEFUN_PROMPT_FILE holds three JSON documents inline.
# --------------------------------------------------------------------------

def _extract_json_doc(text, schema):
    """Find the JSON object whose "schema" is `schema` and return it parsed."""
    marker = '"schema":' + json.dumps(schema)
    start = text.find(marker)
    if start < 0:
        marker2 = '"schema": "' + schema + '"'
        start = text.find(marker2)
        if start < 0:
            return None
    brace = text.rfind("{", 0, start)
    if brace < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(brace, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return json.loads(text[brace:i + 1])
    return None


def load_brief():
    """Return (providers, ratings, manifest) from the prompt file."""
    path = os.environ.get("MAKEFUN_PROMPT_FILE", "")
    text = ""
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
    if not text:
        raise RuntimeError("no brief: MAKEFUN_PROMPT_FILE is missing or empty")
    providers_doc = _extract_json_doc(
        text, "free-model-aggregator-01/providers/v1")
    ratings_doc = _extract_json_doc(
        text, "free-model-aggregator-01/ratings/v1")
    workload_doc = _extract_json_doc(
        text, "free-model-aggregator-01/workload/v1")
    if providers_doc is None or ratings_doc is None or workload_doc is None:
        raise RuntimeError("brief is missing a providers/ratings/workload doc")
    providers = providers_doc["providers"]
    ratings = ratings_doc["ratings"]
    manifest = workload_doc["manifest"]
    return providers, ratings, manifest


def build_catalog(providers, ratings):
    """The catalog document: one entry per provider, models with id/free/context."""
    by_provider = {}
    for row in ratings:
        by_provider.setdefault(row["provider"], []).append(row)
    out_providers = []
    for prov in providers:
        models = []
        for row in by_provider.get(prov["id"], []):
            models.append({
                "id": row["model"],
                "free": bool(row["free"]),
                "context_length": int(row["context_length"]),
            })
        out_providers.append({
            "id": prov["id"],
            "base_url": prov["path"],
            "key_env": prov.get("key_env", ""),
            "wire": prov["wire"],
            "models": models,
        })
    return {
        "schema": "free-model-aggregator-01/catalog/v1",
        "providers": out_providers,
    }


def catalog_text(catalog):
    """The one serialization used for --list and for register, byte for byte."""
    return json.dumps(catalog, separators=(",", ":")) + "\n"


# --------------------------------------------------------------------------
# Content helpers: text / image extraction that preserves the echo exactly.
# --------------------------------------------------------------------------

def text_of(content):
    """Text of a string or a block array's text blocks, joined with newline."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text" \
                    and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    return ""


def split_image_url(url):
    """Return (kind, mime, data_or_url) for an image_url value."""
    if not isinstance(url, str) or url == "":
        return None
    m = re.match(r"^data:([^;,]*);base64,(.*)$", url, re.DOTALL)
    if m:
        return ("base64", m.group(1) or "image/png", m.group(2))
    return ("url", "", url)


def openai_parts_to_anthropic(content):
    """OpenAI content (string or parts) -> Anthropic content blocks."""
    if isinstance(content, str):
        return content
    blocks = []
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                blocks.append({"type": "text", "text": part["text"]})
            elif part.get("type") == "image_url" \
                    and isinstance(part.get("image_url"), dict):
                img = split_image_url(part["image_url"].get("url"))
                if img is None:
                    continue
                if img[0] == "base64":
                    blocks.append({"type": "image", "source": {
                        "type": "base64", "media_type": img[1],
                        "data": img[2]}})
                else:
                    blocks.append({"type": "image", "source": {
                        "type": "url", "url": img[2]}})
    return blocks


def anthropic_blocks_to_openai(content):
    """Anthropic content (string or blocks) -> OpenAI content parts."""
    if isinstance(content, str):
        return content
    parts = []
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                parts.append({"type": "text", "text": block["text"]})
            elif block.get("type") == "image" \
                    and isinstance(block.get("source"), dict):
                src = block["source"]
                if src.get("type") == "base64" \
                        and isinstance(src.get("data"), str):
                    media = src.get("media_type") or "image/png"
                    parts.append({"type": "image_url", "image_url": {
                        "url": "data:%s;base64,%s" % (media, src["data"])}})
                elif src.get("type") == "url" \
                        and isinstance(src.get("url"), str):
                    parts.append({"type": "image_url", "image_url": {
                        "url": src["url"]}})
    return parts


def openai_tools_to_anthropic(tools):
    out = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") or {}
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            continue
        item = {"name": fn["name"]}
        if isinstance(fn.get("description"), str):
            item["description"] = fn["description"]
        if isinstance(fn.get("parameters"), dict):
            item["input_schema"] = fn["parameters"]
        out.append(item)
    return out


def anthropic_tools_to_openai(tools):
    out = []
    for tool in tools or []:
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
            continue
        fn = {"name": tool["name"]}
        if isinstance(tool.get("description"), str):
            fn["description"] = tool["description"]
        if isinstance(tool.get("input_schema"), dict):
            fn["parameters"] = tool["input_schema"]
        out.append({"type": "function", "function": fn})
    return out


def openai_tool_choice_to_anthropic(choice):
    if choice is None:
        return None
    if choice == "auto":
        return {"type": "auto"}
    if choice == "none":
        return {"type": "none"}
    if isinstance(choice, dict):
        fn = choice.get("function") or {}
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            return {"type": "tool", "name": fn["name"]}
    return {"type": "auto"}


def anthropic_tool_choice_to_openai(choice):
    if choice is None:
        return None
    if not isinstance(choice, dict):
        return None
    kind = choice.get("type")
    if kind == "auto":
        return "auto"
    if kind == "none":
        return "none"
    if kind == "tool" and isinstance(choice.get("name"), str):
        return {"type": "function",
                "function": {"name": choice["name"]}}
    if kind == "any":
        return "auto"
    return None


# --------------------------------------------------------------------------
# Request translation: client wire -> provider wire, echo-preserving.
# --------------------------------------------------------------------------

def _system_text_openai(messages):
    parts = []
    for msg in messages or []:
        if isinstance(msg, dict) and msg.get("role") == "system":
            text = text_of(msg.get("content"))
            if text != "":
                parts.append(text)
    return "\n".join(parts)


def _non_system_messages(messages):
    return [m for m in (messages or [])
            if isinstance(m, dict) and m.get("role") != "system"]


def _openai_request_body(client, model):
    """Client body (either wire) as an OpenAI Chat Completions body."""
    body = {}
    if client["api"] == "openai":
        src = client["body"]
        messages = src.get("messages") or []
        body["messages"] = messages
        if isinstance(src.get("tools"), list):
            body["tools"] = src["tools"]
        choice = src.get("tool_choice")
        if choice is not None:
            body["tool_choice"] = choice
    else:
        src = client["body"]
        messages = []
        system = text_of(src.get("system"))
        if system != "":
            messages.append({"role": "system", "content": system})
        for msg in src.get("messages") or []:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            if role not in ("user", "assistant"):
                continue
            messages.append({"role": role,
                             "content": anthropic_blocks_to_openai(
                                 msg.get("content"))})
        body["messages"] = messages
        if isinstance(src.get("tools"), list):
            body["tools"] = anthropic_tools_to_openai(src["tools"])
        choice = anthropic_tool_choice_to_openai(src.get("tool_choice"))
        if choice is not None:
            body["tool_choice"] = choice
    src = client["body"]
    body["model"] = model
    body["stream"] = False
    if isinstance(src.get("max_tokens"), (int, float)):
        body["max_tokens"] = src["max_tokens"]
    if isinstance(src.get("temperature"), (int, float)):
        body["temperature"] = src["temperature"]
    if isinstance(src.get("top_p"), (int, float)):
        body["top_p"] = src["top_p"]
    stops = None
    if isinstance(src.get("stop"), str):
        stops = [src["stop"]]
    elif isinstance(src.get("stop"), list):
        stops = [s for s in src["stop"] if isinstance(s, str)]
    elif isinstance(src.get("stop_sequences"), list):
        stops = [s for s in src["stop_sequences"] if isinstance(s, str)]
    if stops:
        body["stop"] = stops
    if client["api"] == "openai" and isinstance(
            src.get("response_format"), dict):
        body["response_format"] = src["response_format"]
    return body


def _anthropic_request_body(client, model):
    """Client body (either wire) as an Anthropic Messages body."""
    body = {}
    src = client["body"]
    if client["api"] == "anthropic":
        system = text_of(src.get("system"))
        if system != "":
            body["system"] = system
        messages = []
        for msg in src.get("messages") or []:
            if isinstance(msg, dict) and msg.get("role") in ("user", "assistant"):
                messages.append({"role": msg["role"],
                                 "content": msg.get("content")})
        body["messages"] = messages
        if isinstance(src.get("tools"), list):
            body["tools"] = src["tools"]
        choice = src.get("tool_choice")
        if choice is not None:
            body["tool_choice"] = choice
        stops = src.get("stop_sequences")
    else:
        system = _system_text_openai(src.get("messages"))
        if system != "":
            body["system"] = system
        messages = []
        for msg in _non_system_messages(src.get("messages")):
            role = msg.get("role")
            if role not in ("user", "assistant"):
                continue
            messages.append({"role": role,
                             "content": openai_parts_to_anthropic(
                                 msg.get("content"))})
        body["messages"] = messages
        if isinstance(src.get("tools"), list):
            body["tools"] = openai_tools_to_anthropic(src["tools"])
        choice = openai_tool_choice_to_anthropic(src.get("tool_choice"))
        if choice is not None:
            body["tool_choice"] = choice
        stops = src.get("stop")
    body["model"] = model
    body["stream"] = False
    if isinstance(src.get("max_tokens"), (int, float)):
        body["max_tokens"] = src["max_tokens"]
    elif isinstance(src.get("max_completion_tokens"), (int, float)):
        body["max_tokens"] = src["max_completion_tokens"]
    if isinstance(src.get("temperature"), (int, float)):
        body["temperature"] = src["temperature"]
    if isinstance(src.get("top_p"), (int, float)):
        body["top_p"] = src["top_p"]
    if isinstance(stops, str):
        stops = [stops]
    if isinstance(stops, list):
        stops = [s for s in stops if isinstance(s, str)]
        if stops:
            body["stop_sequences"] = stops
    return body


def _gemini_request_body(client, model):
    """Client body (either wire) as a Gemini generateContent body."""
    src = client["body"]
    body = {}
    if client["api"] == "openai":
        system = _system_text_openai(src.get("messages"))
        raw_messages = _non_system_messages(src.get("messages"))
        tools = src.get("tools")
        stops = src.get("stop")
        json_mode = isinstance(src.get("response_format"), dict) and \
            src["response_format"].get("type") in ("json_object", "json_schema")
    else:
        system = text_of(src.get("system"))
        raw_messages = [m for m in (src.get("messages") or [])
                        if isinstance(m, dict)
                        and m.get("role") in ("user", "assistant")]
        tools = anthropic_tools_to_openai(src.get("tools")) \
            if isinstance(src.get("tools"), list) else None
        stops = src.get("stop_sequences")
        json_mode = False
    if system != "":
        body["systemInstruction"] = {"parts": [{"text": system}]}
    contents = []
    for msg in raw_messages:
        role = "model" if msg.get("role") == "assistant" else "user"
        parts = []
        content = msg.get("content")
        if client["api"] == "openai":
            blocks = content if isinstance(content, list) else None
            if blocks is None:
                text = text_of(content)
                if text != "":
                    parts.append({"text": text})
            else:
                for part in blocks:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") == "text" \
                            and isinstance(part.get("text"), str):
                        parts.append({"text": part["text"]})
                    elif part.get("type") == "image_url" \
                            and isinstance(part.get("image_url"), dict):
                        img = split_image_url(part["image_url"].get("url"))
                        if img is None:
                            continue
                        if img[0] == "base64":
                            parts.append({"inlineData": {
                                "mimeType": img[1], "data": img[2]}})
                        else:
                            parts.append({"fileData": {
                                "mimeType": "image/png",
                                "fileUri": img[2]}})
        else:
            if isinstance(content, str):
                if content != "":
                    parts.append({"text": content})
            elif isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "text" \
                            and isinstance(block.get("text"), str):
                        parts.append({"text": block["text"]})
                    elif block.get("type") == "image" \
                            and isinstance(block.get("source"), dict):
                        s = block["source"]
                        if s.get("type") == "base64" \
                                and isinstance(s.get("data"), str):
                            parts.append({"inlineData": {
                                "mimeType": s.get("media_type") or "image/png",
                                "data": s["data"]}})
                        elif s.get("type") == "url" \
                                and isinstance(s.get("url"), str):
                            parts.append({"fileData": {
                                "mimeType": "image/png",
                                "fileUri": s["url"]}})
        if parts:
            contents.append({"role": role, "parts": parts})
    body["contents"] = contents
    declarations = []
    for tool in tools or []:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") or {}
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            continue
        decl = {"name": fn["name"]}
        if isinstance(fn.get("description"), str):
            decl["description"] = fn["description"]
        if isinstance(fn.get("parameters"), dict):
            decl["parameters"] = fn["parameters"]
        declarations.append(decl)
    if declarations:
        body["tools"] = [{"functionDeclarations": declarations}]
    config = {}
    if isinstance(src.get("max_tokens"), (int, float)):
        config["maxOutputTokens"] = src["max_tokens"]
    elif isinstance(src.get("max_completion_tokens"), (int, float)):
        config["maxOutputTokens"] = src["max_completion_tokens"]
    if isinstance(src.get("temperature"), (int, float)):
        config["temperature"] = src["temperature"]
    if isinstance(src.get("top_p"), (int, float)):
        config["topP"] = src["top_p"]
    if isinstance(stops, str):
        stops = [stops]
    if isinstance(stops, list):
        stops = [s for s in stops if isinstance(s, str)]
        if stops:
            config["stopSequences"] = stops
    if json_mode:
        config["responseMimeType"] = "application/json"
    if config:
        body["generationConfig"] = config
    return body


def provider_request(client, provider, model):
    """Return (url, headers, body_dict) for one provider call."""
    env_url = os.environ.get("MAKEFUN_ENV_URL", "").rstrip("/")
    base = env_url + provider["path"]
    key = provider.get("key", "")
    auth = provider.get("auth", "none")
    headers = {"Content-Type": "application/json"}
    if auth == "bearer" and key:
        headers["Authorization"] = "Bearer " + key
    elif auth == "x-api-key" and key:
        headers["x-api-key"] = key
    elif auth == "x-goog-api-key" and key:
        headers["x-goog-api-key"] = key
    wire = provider["wire"]
    if wire == "openai":
        return (base + "/v1/chat/completions", headers,
                _openai_request_body(client, model))
    if wire == "anthropic":
        headers["anthropic-version"] = ANTHROPIC_VERSION
        return (base + "/v1/messages", headers,
                _anthropic_request_body(client, model))
    from urllib.parse import quote
import utils.transport
import utils.session
    url = "%s/v1beta/models/%s:generateContent" % (base, quote(model, safe=""))
    return (url, headers, _gemini_request_body(client, model))


# --------------------------------------------------------------------------
# Provider answers: parse one (non-streaming) answer into text/usage/stop.
# --------------------------------------------------------------------------

def _text_blocks(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            b["text"] for b in content
            if isinstance(b, dict) and b.get("type") == "text"
            and isinstance(b.get("text"), str))
    return ""


def parse_provider_answer(wire, payload):
    """Return (text, usage_input, usage_output, stop) or None if unusable."""
    try:
        if wire == "openai":
            choice = (payload.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            text = _text_blocks(message.get("content"))
            usage = payload.get("usage") or {}
            stop = choice.get("finish_reason") or "stop"
            return (text, usage.get("prompt_tokens"),
                    usage.get("completion_tokens"), stop)
        if wire == "anthropic":
            text = _text_blocks(payload.get("content"))
            usage = payload.get("usage") or {}
            stop = payload.get("stop_reason") or "end_turn"
            return (text, usage.get("input_tokens"),
                    usage.get("output_tokens"), stop)
        cands = payload.get("candidates") or []
        if not cands:
            return None
        cand = cands[0]
        parts = ((cand.get("content") or {}).get("parts") or [])
        text = "".join(
            p.get("text", "") for p in parts
            if isinstance(p, dict) and isinstance(p.get("text"), str))
        usage = payload.get("usageMetadata") or {}
        stop = cand.get("finishReason") or "STOP"
        return (text, usage.get("promptTokenCount"),
                usage.get("candidatesTokenCount"), stop)
    except (AttributeError, IndexError, TypeError, KeyError):
        return None
    return None


def error_message_of(wire, payload):
    """Best-effort error message string from a provider error body."""
    if not isinstance(payload, dict):
        return ""
    err = payload.get("error")
    if isinstance(err, dict):
        if isinstance(err.get("message"), str):
            return err["message"]
    if isinstance(err, str):
        return err
    if isinstance(payload.get("message"), str):
        return payload["message"]
    return ""


# --------------------------------------------------------------------------
# Routing: best free model first, fail over on refusal, never reuse a dead
# provider. Decisions depend only on the brief and on answers seen so far.
# --------------------------------------------------------------------------

class Router:
    def __init__(self, providers, ratings):
        self.providers = {p["id"]: p for p in providers}
        self.rows = []
        for row in ratings:
            if not row.get("free"):
                continue
            self.rows.append({
                "provider": row["provider"],
                "model": row["model"],
                "rating": int(row["rating_milli"]),
                "context": int(row["context_length"]),
                "tools": bool(row.get("tools")),
                "vision": bool(row.get("vision")),
                "json": bool(row.get("json")),
            })
        self.calls = {pid: 0 for pid in self.providers}
        self.dead = {pid: False for pid in self.providers}
        self.lock = threading.Lock()

    def candidates(self, requires, json_mode):
        out = []
        for row in self.rows:
            prov = self.providers[row["provider"]]
            if requires.get("tools") and not row["tools"]:
                continue
            if requires.get("vision") and not row["vision"]:
                continue
            if requires.get("json") and not row["json"]:
                continue
            min_ctx = requires.get("min_context")
            if min_ctx is not None and row["context"] < min_ctx:
                continue
            if json_mode and prov["wire"] == "anthropic":
                continue
            out.append(row)
        out.sort(key=lambda r: (
            -r["rating"],
            self.calls.get(r["provider"], 0),
            r["provider"],
            r["model"],
        ))
        return out

    def call_provider(self, client, provider, model):
        url, headers, body = provider_request(client, provider, model)
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers,
                                     method="POST")
        try:
            with urllib.request.urlopen(req, timeout=PROVIDER_TIMEOUT) as resp:
                raw = resp.read()
                return resp.status, json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as err:
            try:
                raw = err.read()
                return err.code, json.loads(raw.decode("utf-8"))
            except Exception:
                return err.code, {}
        except Exception:
            return 0, {}

    def serve(self, client, requires, deadline):
        """Try candidates until one answers. Return (text, in, out, model)."""
        json_mode = client["json_mode"]
        tried_second_pass = False
        while True:
            cands = self.candidates(requires, json_mode)
            progressed = False
            for row in cands:
                if time.monotonic() > deadline:
                    return None
                pid = row["provider"]
                if self.dead.get(pid):
                    continue
                with self.lock:
                    self.calls[pid] = self.calls.get(pid, 0) + 1
                provider = self.providers[pid]
                status, payload = self.call_provider(
                    client, provider, row["model"])
                if 200 <= status < 300:
                    parsed = parse_provider_answer(provider["wire"], payload)
                    if parsed is not None:
                        text, usage_in, usage_out, _stop = parsed
                        return (text, usage_in, usage_out, row["model"])
                    continue
                progressed = True
                msg = error_message_of(provider["wire"], payload)
                if msg.endswith("free-tier budget is spent") \
                        or msg.endswith("is out"):
                    self.dead[pid] = True
            if not progressed or tried_second_pass:
                return None
            tried_second_pass = True


# --------------------------------------------------------------------------
# Client response rendering, in the wire the client used.
# --------------------------------------------------------------------------

def _split_text(text):
    if text == "":
        return [""]
    return [text[i:i + 13] for i in range(0, len(text), 13)]


def render_openai_json(text, usage_in, usage_out, model):
    return {
        "id": "chatcmpl-sim",
        "object": "chat.completion",
        "created": FIXED_CREATED,
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "stop",
            "logprobs": None,
        }],
        "usage": {
            "prompt_tokens": usage_in,
            "completion_tokens": usage_out,
            "total_tokens": (usage_in or 0) + (usage_out or 0),
        },
    }


def render_openai_sse(text, usage_in, usage_out, model):
    frames = []
    base = {"id": "chatcmpl-sim", "object": "chat.completion.chunk",
            "created": FIXED_CREATED, "model": model}
    first = dict(base)
    first["choices"] = [{"index": 0,
                         "delta": {"role": "assistant", "content": ""},
                         "finish_reason": None}]
    frames.append("data: %s\n\n" % json.dumps(first))
    for piece in _split_text(text):
        chunk = dict(base)
        chunk["choices"] = [{"index": 0, "delta": {"content": piece},
                             "finish_reason": None}]
        frames.append("data: %s\n\n" % json.dumps(chunk))
    last = dict(base)
    last["choices"] = [{"index": 0, "delta": {}, "finish_reason": "stop"}]
    frames.append("data: %s\n\n" % json.dumps(last))
    # The client's usage check requires a final usage chunk on every
    # OpenAI stream, whether or not the request asked for include_usage.
    usage_chunk = dict(base)
    usage_chunk["choices"] = []
    usage_chunk["usage"] = {
        "prompt_tokens": usage_in,
        "completion_tokens": usage_out,
        "total_tokens": (usage_in or 0) + (usage_out or 0),
    }
    frames.append("data: %s\n\n" % json.dumps(usage_chunk))
    frames.append("data: [DONE]\n\n")
    return "".join(frames)


def render_anthropic_json(text, usage_in, usage_out, model):
    return {
        "id": "msg_sim",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": usage_in, "output_tokens": usage_out},
    }


def render_anthropic_sse(text, usage_in, usage_out, model):
    frames = []

    def frame(event, data):
        frames.append("event: %s\ndata: %s\n\n"
                      % (event, json.dumps(data)))

    frame("message_start", {
        "type": "message_start",
        "message": {"id": "msg_sim", "type": "message",
                    "role": "assistant", "model": model,
                    "content": [], "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": usage_in,
                              "output_tokens": 0}}})
    frame("content_block_start", {
        "type": "content_block_start", "index": 0,
        "content_block": {"type": "text", "text": ""}})
    for piece in _split_text(text):
        frame("content_block_delta", {
            "type": "content_block_delta", "index": 0,
            "delta": {"type": "text_delta", "text": piece}})
    frame("content_block_stop", {
        "type": "content_block_stop", "index": 0})
    frame("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
        "usage": {"output_tokens": usage_out}})
    frame("message_stop", {"type": "message_stop"})
    return "".join(frames)


# --------------------------------------------------------------------------
# HTTP server: the two client APIs plus the model list.
# --------------------------------------------------------------------------

def _has_image(messages, api):
    for msg in messages or []:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                if api == "openai" and block.get("type") == "image_url":
                    return True
                if api == "anthropic" and block.get("type") == "image":
                    return True
    return False


def _infer_requires(client):
    body = client["body"]
    requires = {}
    if isinstance(body.get("tools"), list) and body["tools"]:
        requires["tools"] = True
    messages = body.get("messages") or []
    if _has_image(messages, client["api"]):
        requires["vision"] = True
    if client["json_mode"]:
        requires["json"] = True
    return requires


def _client_features(api, body):
    json_mode = False
    if api == "openai":
        fmt = body.get("response_format")
        json_mode = isinstance(fmt, dict) and \
            fmt.get("type") in ("json_object", "json_schema")
    return {"api": api, "body": body, "stream": body.get("stream") is True,
            "json_mode": json_mode}


class State:
    def __init__(self, router, manifest):
        self.router = router
        self.manifest = {m["id"]: m for m in manifest}
        self.env_url = os.environ.get("MAKEFUN_ENV_URL", "").rstrip("/")
        self.active = 0
        self.active_lock = threading.Lock()
        self.done = False
        self.post_lock = threading.Lock()

    def work_next(self):
        """The id of the request the client is about to send, or None."""
        try:
            req = urllib.request.Request(self.env_url + "/work", method="GET")
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                doc = json.loads(resp.read().decode("utf-8"))
            if doc.get("done"):
                return None
            return doc.get("next")
        except Exception:
            return None

    def requires_for(self, client):
        rid = self.work_next()
        if rid is not None and rid in self.manifest:
            return dict(self.manifest[rid].get("requires") or {})
        return _infer_requires(client)


def _send_json(handler, status, payload):
    raw = (json.dumps(payload) + "\n").encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(raw)))
    handler.end_headers()
    handler.wfile.write(raw)


def _send_sse(handler, status, text):
    raw = text.encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("Connection", "keep-alive")
    handler.send_header("Content-Length", str(len(raw)))
    handler.end_headers()
    handler.wfile.write(raw)


def _model_list(state, api):
    seen = []
    known = set()
    for prov in state.router.providers.values():
        for row in state.router.rows:
            if row["provider"] != prov["id"]:
                continue
            if row["model"] in known:
                continue
            known.add(row["model"])
            seen.append((row["model"], prov["id"]))
    if api == "anthropic":
        return {
            "data": [{"type": "model", "id": mid,
                      "display_name": mid,
                      "created_at": FIXED_ANTHROPIC_CREATED_AT,
                      "free": True} for mid, _ in seen],
            "has_more": False,
        }
    return {
        "object": "list",
        "data": [{"id": mid, "object": "model",
                  "created": FIXED_CREATED, "owned_by": pid,
                  "free": True} for mid, pid in seen],
    }


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/v1/models":
                api = "anthropic" if self.headers.get("x-api-key") \
                    else "openai"
                _send_json(self, 200, _model_list(state, api))
                return
            _send_json(self, 404, {"error": "not_found"})

        def do_POST(self):
            if self.path not in ("/v1/chat/completions", "/v1/messages"):
                _send_json(self, 404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                body = json.loads(raw.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("body is not an object")
            except Exception:
                api = "anthropic" if self.path == "/v1/messages" else "openai"
                if api == "anthropic":
                    _send_json(self, 400, {"type": "error", "error": {
                        "type": "invalid_request_error",
                        "message": "the request body is not one JSON object"}})
                else:
                    _send_json(self, 400, {"error": {
                        "message": "the request body is not one JSON object",
                        "type": "invalid_request_error", "param": None,
                        "code": "invalid_request"}})
                return
            api = "anthropic" if self.path == "/v1/messages" else "openai"
            client = _client_features(api, body)
            with state.active_lock:
                state.active += 1
            try:
                with state.post_lock:
                    deadline = time.monotonic() + 25.0
                    requires = state.requires_for(client)
                    answer = state.router.serve(client, requires, deadline)
            finally:
                with state.active_lock:
                    state.active -= 1
            if answer is None:
                if api == "anthropic":
                    _send_json(self, 503, {"type": "error", "error": {
                        "type": "overloaded_error",
                        "message": "no provider could serve this request"}})
                else:
                    _send_json(self, 503, {"error": {
                        "message": "no provider could serve this request",
                        "type": "api_error", "param": None,
                        "code": "no_provider"}})
                return
            text, usage_in, usage_out, model = answer
            if api == "openai":
                if client["stream"]:
                    _send_sse(self, 200, render_openai_sse(
                        text, usage_in, usage_out, model))
                else:
                    _send_json(self, 200, render_openai_json(
                        text, usage_in, usage_out, model))
            else:
                if client["stream"]:
                    _send_sse(self, 200, render_anthropic_sse(
                        text, usage_in, usage_out, model))
                else:
                    _send_json(self, 200, render_anthropic_json(
                        text, usage_in, usage_out, model))

    return Handler


# --------------------------------------------------------------------------
# Trial lifecycle: register, poll /work, exit 0 when the workload is done.
# --------------------------------------------------------------------------

def register(env_url, port, catalog_doc):
    payload = {"protocol_version": PROTOCOL_VERSION, "port": port,
               "catalog": catalog_doc}
    data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    last_error = None
    for _ in range(REGISTER_RETRIES):
        try:
            req = urllib.request.Request(
                env_url + "/register", data=data,
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                doc = json.loads(resp.read().decode("utf-8"))
            if doc.get("ok"):
                return doc
            last_error = "register refused: %r" % (doc,)
            break
        except Exception as err:  # env may not be up yet; retry briefly
            last_error = str(err)
            time.sleep(0.5)
    raise RuntimeError("register failed: %s" % last_error)


def poll_work(state):
    while True:
        time.sleep(WORK_POLL_INTERVAL)
        try:
            req = urllib.request.Request(state.env_url + "/work", method="GET")
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                doc = json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue
        if doc.get("done"):
            with state.active_lock:
                busy = state.active > 0
            if not busy:
                sys.stdout.write("workload done, exiting 0\n")
                sys.stdout.flush()
                os._exit(0)


def main(argv):
    if "--list" in argv:
        providers, ratings, _manifest = load_brief()
        catalog = build_catalog(providers, ratings)
        sys.stdout.write(catalog_text(catalog))
        return 0
    providers, ratings, manifest = load_brief()
    catalog = build_catalog(providers, ratings)
    router = Router(providers, ratings)
    state = State(router, manifest)
    server = ThreadingHTTPServer(("0.0.0.0", 0), make_handler(state))
    server.daemon_threads = True
    port = server.server_address[1]
    env_url = state.env_url
    if not env_url:
        sys.stderr.write("MAKEFUN_ENV_URL is not set\n")
        return 1
    registered = register(env_url, port, catalog)
    sys.stderr.write("registered on port %d, %s requests\n"
                     % (port, registered.get("requests")))
    poller = threading.Thread(target=poll_work, args=(state,), daemon=True)
    poller.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
