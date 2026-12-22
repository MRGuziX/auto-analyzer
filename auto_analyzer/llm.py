"""One bounded MaaS explanation call, with one structured-output repair allowed."""

import hashlib
import json
from pathlib import Path
import re
import socket
import ssl
import time

import httpx
from pydantic import ValidationError

from .artifacts import Bundle
from .config import Settings
from .diagnostics import config_facts
from .report import ReportError, validate_analysis
from .schemas import Analysis, RunFacts


class LLMError(ValueError):
    pass


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _compact_schema(value):
    if isinstance(value, dict):
        return {key: _compact_schema(item) for key, item in value.items()
                if not (key == "title" and isinstance(item, str))}
    if isinstance(value, list):
        return [_compact_schema(item) for item in value]
    return value


def prepare_prompt(facts: RunFacts, max_chars: int):
    system = Path(__file__).with_name("prompt.txt").read_text()
    shared = {}
    if facts.candidates:
        for key, value in facts.candidates[0].settings.items():
            if all(candidate.settings.get(key) == value for candidate in facts.candidates):
                shared[key] = value
    candidates = []
    for candidate in facts.candidates:
        record = candidate.model_dump()
        record["settings"] = {key: value for key, value in candidate.settings.items() if key not in shared}
        # Counts and recomputed means are already in the aggregate-check table.
        record["metrics"] = [{key: value for key, value in metric.items()
                              if key not in ("recomputed_mean", "valid_count", "total_count")}
                             for metric in record["metrics"]]
        candidates.append(record)
    check_columns = ["id", "candidate", "evaluator", "metric", "recorded_mean", "recomputed_mean",
                     "valid_count", "total_count", "consistent_with_rounding"]
    checks = [[fact.id, *[fact.values[key] for key in check_columns[1:]]]
              for fact in facts.facts if fact.category == "evaluation"]
    payload = {
        "objective": {"name": facts.objective, "evaluator": facts.objective_evaluator,
                      "direction": facts.objective_direction},
        "config_facts": config_facts(facts.candidates), "shared_candidate_settings": shared, "candidates": candidates,
        "facts": [{"id": fact.id, "observation": fact.observation,
                   "values": ({"candidate": fact.values["candidate"]}
                              if "settings" in fact.values else fact.values)} for fact in facts.facts
                  if fact.category != "evaluation"],
        "aggregate_checks": {"columns": check_columns, "rows": checks},
        "allowed_parameters": facts.allowed_parameters, "limitations": facts.limitations,
        "total_examples": facts.total_examples, "examples": [], "passages": {},
        "benchmark": facts.benchmark.model_dump() if facts.benchmark else None,
        "output_schema": _compact_schema(Analysis.model_json_schema()),
    }
    # Leave room for the single possible validation-repair instruction.
    initial_budget = max_chars - 1500
    if len(system) + len(_json(payload)) > initial_budget:
        raise LLMError("Core facts exceed ANALYZER_MAX_PROMPT_CHARS; increase the budget or use a smaller export")
    omitted = []
    for example in facts.examples:
        # One complete example keeps the short report bounded on a small model.
        if len(payload["examples"]) == 1:
            omitted.append(example.id)
            continue
        row = example.row.model_dump(exclude={"answer_contexts"})
        previous_passages = dict(payload["passages"])
        context_ids = []
        for context in example.row.answer_contexts:
            content = context.model_dump()
            passage_id = "passage:" + hashlib.sha256(_json(content).encode()).hexdigest()[:12]
            payload["passages"][passage_id] = content
            context_ids.append(passage_id)
        payload["examples"].append({"id": example.id, "candidate": example.candidate, **row,
                                    "passage_ids": context_ids, "gold_document_keys": example.gold_document_keys})
        if len(system) + len(_json(payload)) > initial_budget:
            payload["examples"].pop()
            payload["passages"] = previous_passages
            omitted.append(example.id)
    considered = {example["id"] for example in payload["examples"]}
    messages = [{"role": "system", "content": system}, {"role": "user", "content": _json(payload)}]
    return messages, considered, omitted


def _decode(text: str) -> Analysis:
    text = re.sub(r"^\s*<think>.*?</think>\s*", "", text, count=1, flags=re.DOTALL).strip()
    if text.startswith("```json\n") and text.endswith("```"):
        text = text[8:-3].strip()
    return Analysis.model_validate_json(text)


def _client(settings: Settings, transport=None) -> httpx.Client:
    verify = ssl.create_default_context(cafile=settings.ca_file) if settings.ca_file else True
    return httpx.Client(timeout=settings.timeout, verify=verify, transport=transport)


def _read_stream(response: httpx.Response, started: float, timeout: float) -> dict:
    """Assemble one OpenAI-compatible SSE completion; reject interrupted output."""
    text, reasoning, data = [], [], []
    finish, usage, done = None, None, False

    def consume():
        nonlocal finish, usage, done
        event = "\n".join(data)
        data.clear()
        if event.strip() == "[DONE]":
            done = True
            return
        try:
            chunk = json.loads(event)
            if not isinstance(chunk, dict) or "error" in chunk:
                raise ValueError
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            for choice in chunk["choices"]:
                if choice.get("index", 0) != 0:
                    continue
                delta = choice["delta"]
                if not isinstance(delta, dict):
                    raise ValueError
                for key, output in (("content", text), ("reasoning_content", reasoning), ("reasoning", reasoning)):
                    value = delta.get(key)
                    if value is not None:
                        if not isinstance(value, str):
                            raise ValueError
                        output.append(value)
                if choice.get("finish_reason") is not None:
                    finish = choice["finish_reason"]
        except (ValueError, KeyError, TypeError, AttributeError):
            raise LLMError("MaaS returned an error or malformed event in the completion stream") from None

    for line in response.iter_lines():
        if time.monotonic() - started > timeout:
            raise LLMError("MaaS stream exceeded ANALYZER_TIMEOUT_SECONDS; no partial report was accepted")
        if not line:
            if data:
                consume()
                if done:
                    break
        elif line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
        # SSE comments/heartbeats and other event fields carry no completion text.
    if data and not done:
        consume()
    if not done or not isinstance(finish, str) or not finish:
        raise LLMError("MaaS completion stream ended before its finish reason and [DONE] marker; no partial report was accepted")
    return {"choices": [{"message": {"content": "".join(text), "reasoning_content": "".join(reasoning)},
                         "finish_reason": finish}], "usage": usage}


def _post_chat(client, settings: Settings, messages: list[dict], max_tokens: int):
    headers = {"Authorization": "Bearer " + settings.api_key.get_secret_value()} if settings.api_key.get_secret_value() else {}
    body = {"model": settings.model, "messages": messages, "temperature": 0,
            "max_tokens": max_tokens, "stream": settings.stream}
    if settings.enable_thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": settings.enable_thinking}
    started = time.monotonic()
    try:
        with client.stream("POST", settings.url, headers=headers, json=body) as response:
            if not response.is_success:
                response.read()
            response.raise_for_status()
            if "text/event-stream" in response.headers.get("content-type", "").lower():
                envelope = _read_stream(response, started, settings.timeout)
            else:
                # Some compatible endpoints ignore stream=true and return ordinary JSON.
                response.read()
                try:
                    envelope = response.json()
                except ValueError:
                    raise LLMError("MaaS returned neither a JSON chat completion nor an event stream") from None
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        hints = {
            400: "Check model parameters and the model's context/output token limits.",
            401: "Check MAAS_API_KEY and its validity.",
            403: "Check the API key's subscription and access to the selected model.",
            404: "Check the inference URL and the model ID in your MaaS subscription.",
            413: "The request is too large for the endpoint or gateway.",
            429: "The endpoint's rate or quota limit was reached.",
            502: "The gateway received an invalid upstream response. If tiny requests succeed, check upstream resets and gateway timeouts for longer generations; increasing the client timeout alone will not change a gateway limit.",
            503: "The service is unavailable; check model readiness and gateway health.",
            504: "The gateway timed out waiting for upstream; check model latency and the gateway timeout.",
        }
        hint = hints.get(status, "Check endpoint access/settings and model backend health.")
        # Classify known gateway signals without echoing arbitrary server text or headers.
        detail = exc.response.text[:4096].lower()
        if "no healthy upstream" in detail or "no_healthy_upstream" in detail:
            hint += " Gateway signal: no healthy upstream."
        elif "upstream connect error" in detail or "upstream_reset_before_response_started" in detail:
            hint += " Gateway signal: upstream connection/reset failure."
        request_id = exc.response.headers.get("x-request-id", "")
        key = settings.api_key.get_secret_value()
        if (re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", request_id)
                and not (key and key in request_id)):
            hint += f" Request ID: {request_id}."
        context = (f"Input: {sum(len(m['content']) for m in messages)} characters; completion cap: {max_tokens}; "
                   f"streaming: {settings.stream}; thinking: {settings.enable_thinking}.")
        raise LLMError(f"MaaS request failed (HTTP {status}) after {time.monotonic() - started:.1f}s. {context} {hint}") from None
    except httpx.TimeoutException:
        raise LLMError("MaaS request timed out at the client; check model latency or ANALYZER_TIMEOUT_SECONDS") from None
    except httpx.RequestError as exc:
        pending, seen = [exc], set()
        while pending:
            cause = pending.pop()
            if id(cause) in seen:
                continue
            seen.add(id(cause))
            if isinstance(cause, socket.gaierror):
                raise LLMError("Cannot resolve the MaaS hostname (DNS); check network/VPN access and MAAS_BASE_URL") from None
            pending.extend(item for item in (cause.__cause__, cause.__context__) if item is not None)
        raise LLMError("MaaS request could not complete; check connectivity and certificate trust") from None
    try:
        choice = envelope["choices"][0]
        if not isinstance(choice["message"], dict):
            raise ValueError
    except (ValueError, KeyError, IndexError, TypeError):
        raise LLMError("MaaS response did not contain a chat-completions choices[0].message object") from None
    return envelope, choice


def check_endpoint(settings: Settings, transport: httpx.BaseTransport | None = None,
                   *, facts: RunFacts | None = None) -> dict:
    """One tiny chat request using the same endpoint/auth/options as analysis."""
    started = time.monotonic()
    messages = [{"role": "user", "content": "Reply with OK."}]
    if facts is not None:
        messages, _, _ = prepare_prompt(facts, settings.max_prompt_chars)
    with _client(settings, transport) as client:
        _, choice = _post_chat(client, settings, messages, min(settings.max_tokens, 32))
    message = choice["message"]
    if not any(isinstance(message.get(key), str) and message[key].strip()
               for key in ("content", "reasoning", "reasoning_content")):
        raise LLMError("MaaS returned a chat response without text or reasoning; check model compatibility")
    return {"status": "chat_endpoint_reachable", "model": settings.model,
            "stream_requested": settings.stream,
            "enable_thinking": settings.enable_thinking,
            "probe": "analysis_input" if facts is not None else "tiny_chat",
            "input_characters": sum(len(m["content"]) for m in messages),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "completion_token_cap": min(settings.max_tokens, 32),
            "output_truncated": choice.get("finish_reason") == "length",
            "note": "The supplied input returned a chat response with a small output cap. Full report generation and JSON validation are separate checks."}


def explain(facts: RunFacts, bundle: Bundle, settings: Settings,
            transport: httpx.BaseTransport | None = None):
    messages, considered, omitted = prepare_prompt(facts, settings.max_prompt_chars)
    prompt_hash = hashlib.sha256(_json(messages).encode()).hexdigest()
    started = time.monotonic()
    usages = []
    with _client(settings, transport) as client:
        for attempt in range(2):
            envelope, choice = _post_chat(client, settings, messages, settings.max_tokens)
            if choice.get("finish_reason") == "length":
                raise LLMError("Model output reached the token limit; increase ANALYZER_MAX_TOKENS or disable model thinking if supported")
            text = choice["message"].get("content")
            if not isinstance(text, str) or not text.strip():
                raise LLMError("MaaS response did not contain nonempty choices[0].message.content")
            usage = envelope.get("usage")
            usages.append({k: v for k, v in usage.items() if k in ("prompt_tokens", "completion_tokens", "total_tokens")
                           and type(v) is int} if isinstance(usage, dict) else None)
            try:
                analysis = _decode(text)
                validate_analysis(analysis, facts, bundle, considered)
            except (ValidationError, ReportError) as exc:
                if attempt:
                    raise LLMError(
                        "Model report failed schema/evidence validation after one repair attempt: "
                        f"{str(exc)[:1100]}") from None
                errors = (str([(e["loc"], e["type"]) for e in exc.errors(include_input=False, include_context=False)])
                          if isinstance(exc, ValidationError) else str(exc))
                messages.append({"role": "user", "content": "Return a corrected JSON report using the original schema and evidence. "
                                 "The previous response was invalid: " + errors[:1100]})
                if sum(len(m["content"]) for m in messages) > settings.max_prompt_chars:
                    raise LLMError("Repair instruction exceeds the configured prompt budget") from None
                continue
            return analysis, {
                "model": settings.model, "model_revision": None, "prompt_sha256": prompt_hash,
                "prompt_template_sha256": hashlib.sha256(messages[0]["content"].encode()).hexdigest(),
                "request_count": attempt + 1, "elapsed_seconds": round(time.monotonic() - started, 3),
                "usage": usages, "example_ids_sent": sorted(considered), "examples_omitted_for_budget": omitted,
                "timeout_seconds": settings.timeout, "max_tokens": settings.max_tokens,
                "stream_requested": settings.stream,
                "enable_thinking": settings.enable_thinking,
                "input_characters": sum(len(m["content"]) for m in messages),
                "max_prompt_chars": settings.max_prompt_chars,
            }
    raise LLMError("No model report generated")
