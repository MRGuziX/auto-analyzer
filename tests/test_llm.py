import json
from pathlib import Path

import httpx
import pytest

from auto_analyzer.config import Settings
from auto_analyzer.llm import LLMError, check_endpoint, explain, prepare_prompt


def settings(**overrides):
    return Settings(url="https://maas.example/v1/chat/completions", model="test-model",
                    api_key="private-test-key", **overrides)


def envelope(data, finish="stop"):
    return {"choices": [{"message": {"content": json.dumps(data)}, "finish_reason": finish}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 200, "total_tokens": 300}}


def test_real_client_request_shape_and_provenance(bundle_facts, analysis_data):
    bundle, facts = bundle_facts
    requests = []

    def handle(request):
        requests.append(request)
        body = json.loads(request.content)
        assert body["model"] == "test-model"
        assert body["stream"] is True
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert request.headers["Authorization"] == "Bearer private-test-key"
        return httpx.Response(200, json=envelope(analysis_data))

    analysis, metadata = explain(facts, bundle, settings(enable_thinking=False), httpx.MockTransport(handle))
    assert len(requests) == metadata["request_count"] == 1
    assert analysis.next_experiments[0].candidate == "alpha"
    assert metadata["usage"][0]["total_tokens"] == 300
    assert "private-test-key" not in json.dumps(metadata)


def test_invalid_json_is_repaired_once(bundle_facts, analysis_data):
    bundle, facts = bundle_facts
    calls = []

    def handle(request):
        calls.append(json.loads(request.content))
        data = {"bad": True} if len(calls) == 1 else analysis_data
        return httpx.Response(200, json=envelope(data))

    _, metadata = explain(facts, bundle, settings(), httpx.MockTransport(handle))
    assert metadata["request_count"] == 2
    assert "previous response was invalid" in calls[1]["messages"][-1]["content"]


def test_invalid_output_cannot_retry_forever(bundle_facts):
    bundle, facts = bundle_facts
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, json=envelope({"not": "a report"}))

    with pytest.raises(LLMError, match="after one repair.*validation errors") as exc:
        explain(facts, bundle, settings(), httpx.MockTransport(handle))
    assert len(calls) == 2
    assert "extra_forbidden" in str(exc.value)


def test_prompt_uses_real_payload_names_and_no_copyable_example_ids():
    prompt = Path("auto_analyzer/prompt.txt").read_text()
    assert "benchmark_summary" not in prompt
    assert "`benchmark` is a deterministic quality profile" in prompt
    assert "example:4b3963c8484cf132f9bb:8" not in prompt
    assert "example:2b1fc2dff7cfe1228ab9:8" not in prompt


def test_endpoint_failure_is_explicit_and_does_not_echo_response(bundle_facts):
    bundle, facts = bundle_facts
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(401, text="secret server diagnostic: private-test-key")

    with pytest.raises(LLMError, match="HTTP 401") as exc:
        explain(facts, bundle, settings(), httpx.MockTransport(handle))
    assert len(calls) == 1
    assert "private-test-key" not in str(exc.value)


def test_truncated_completion_is_not_a_success(bundle_facts, analysis_data):
    bundle, facts = bundle_facts
    with pytest.raises(LLMError, match="token limit"):
        explain(facts, bundle, settings(), httpx.MockTransport(
            lambda request: httpx.Response(200, json=envelope(analysis_data, "length"))))


def test_prompt_budget_is_enforced_and_omissions_are_recorded(bundle_facts):
    _, facts = bundle_facts
    for example in facts.examples:
        example.row.answer_contexts[0].text = "x" * 15000
    messages, considered, omitted = prepare_prompt(facts, 20000)
    assert omitted
    assert sum(len(m["content"]) for m in messages) <= 20000
    assert len(considered) + len(omitted) == len(facts.examples)
    with pytest.raises(LLMError, match="Core facts exceed"):
        prepare_prompt(facts, 100)


def test_tiny_endpoint_check_uses_same_auth_and_options_without_artifacts():
    calls = []

    def handle(request):
        body = json.loads(request.content)
        calls.append(body)
        assert request.headers["Authorization"] == "Bearer private-test-key"
        assert body["max_tokens"] == 32
        assert body["messages"] == [{"role": "user", "content": "Reply with OK."}]
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        return httpx.Response(200, json=envelope("OK"))

    result = check_endpoint(settings(enable_thinking=False), httpx.MockTransport(handle))
    assert len(calls) == 1
    assert result["status"] == "chat_endpoint_reachable"
    assert result["output_truncated"] is False
    assert "private-test-key" not in json.dumps(result)


def test_gateway_error_preserves_safe_signal_and_request_id_without_echoing_body():
    transport = httpx.MockTransport(lambda request: httpx.Response(
        502, text="no healthy upstream; secret private-test-key", headers={"x-request-id": "request-123"}))
    with pytest.raises(LLMError, match="HTTP 502") as exc:
        check_endpoint(settings(), transport)
    assert "no healthy upstream" in str(exc.value)
    assert "request-123" in str(exc.value)
    assert "private-test-key" not in str(exc.value)
    assert "secret" not in str(exc.value)


def test_tiny_check_handles_reasoning_token_limit_but_analysis_rejects_it(bundle_facts):
    response = {"choices": [{"message": {"content": None, "reasoning_content": "Let me think"},
                             "finish_reason": "length"}]}
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=response))
    assert check_endpoint(settings(), transport)["output_truncated"] is True
    bundle, facts = bundle_facts
    with pytest.raises(LLMError, match="token limit"):
        explain(facts, bundle, settings(), transport)


@pytest.mark.parametrize("preserve_cause", [True, False])
def test_dns_failure_is_distinguished_from_http_gateway_failure(preserve_cause):
    import socket

    def handle(request):
        try:
            raise socket.gaierror("sensitive network details")
        except socket.gaierror as cause:
            raise httpx.ConnectError("private-test-key", request=request) from (cause if preserve_cause else None)

    with pytest.raises(LLMError, match="hostname.*DNS") as exc:
        check_endpoint(settings(), httpx.MockTransport(handle))
    assert "private-test-key" not in str(exc.value)
    assert "sensitive" not in str(exc.value)


def sse_response(text, *, done=True, finish="stop", error=False):
    events = [": heartbeat\n\n"]
    chunks = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                            "finish_reason": None}]}]
    chunks += [{"choices": [{"index": 0, "delta": {"content": text[i:i + 19]},
                             "finish_reason": None}]} for i in range(0, len(text), 19)]
    if error:
        chunks.append({"error": {"message": "private-test-key"}})
    if finish is not None:
        chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    chunks.append({"choices": [], "usage": {"total_tokens": 345}})
    events += ["data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n" for chunk in chunks]
    if done:
        events.append("data: [DONE]\n\n")
    encoded = "".join(events).encode()

    class WireChunks(httpx.SyncByteStream):
        def __iter__(self):
            # Split inside event lines and UTF-8 characters, as a real socket may.
            for i in range(0, len(encoded), 7):
                yield encoded[i:i + 7]

    return httpx.Response(200, headers={"content-type": "text/event-stream; charset=utf-8"}, stream=WireChunks())


def test_streamed_report_is_assembled_and_validated(bundle_facts, analysis_data):
    bundle, facts = bundle_facts
    analysis_data["what_worked"][0]["title"] = "Źródła and evidence"
    analysis, metadata = explain(facts, bundle, settings(), httpx.MockTransport(
        lambda request: sse_response(json.dumps(analysis_data, ensure_ascii=False))))
    assert analysis.what_worked[0].title == "Źródła and evidence"
    assert metadata["usage"][0]["total_tokens"] == 345
    assert metadata["stream_requested"] is True


@pytest.mark.parametrize("done,finish", [(False, "stop"), (True, None)])
def test_incomplete_stream_rejected_even_with_valid_report_json(bundle_facts, analysis_data, done, finish):
    bundle, facts = bundle_facts
    with pytest.raises(LLMError, match="no partial report"):
        explain(facts, bundle, settings(), httpx.MockTransport(
            lambda request: sse_response(json.dumps(analysis_data), done=done, finish=finish)))


def test_stream_error_is_explicit_and_never_echoes_server_message(bundle_facts, analysis_data):
    bundle, facts = bundle_facts
    with pytest.raises(LLMError, match="malformed event") as exc:
        explain(facts, bundle, settings(), httpx.MockTransport(
            lambda request: sse_response(json.dumps(analysis_data), error=True)))
    assert "private-test-key" not in str(exc.value)


def test_streamed_invalid_report_has_one_repair_attempt(bundle_facts, analysis_data):
    bundle, facts = bundle_facts
    calls = []

    def handle(request):
        calls.append(request)
        return sse_response(json.dumps(analysis_data if len(calls) == 2 else {"bad": True}))

    _, metadata = explain(facts, bundle, settings(), httpx.MockTransport(handle))
    assert metadata["request_count"] == len(calls) == 2


def test_stream_truncation_is_still_a_token_limit_error(bundle_facts, analysis_data):
    bundle, facts = bundle_facts
    with pytest.raises(LLMError, match="token limit"):
        explain(facts, bundle, settings(), httpx.MockTransport(
            lambda request: sse_response(json.dumps(analysis_data), finish="length")))


def test_streaming_can_be_disabled(bundle_facts, analysis_data):
    bundle, facts = bundle_facts

    def handle(request):
        assert json.loads(request.content)["stream"] is False
        return httpx.Response(200, json=envelope(analysis_data))

    _, metadata = explain(facts, bundle, settings(stream=False), httpx.MockTransport(handle))
    assert metadata["stream_requested"] is False


def test_tiny_check_can_use_streaming():
    result = check_endpoint(settings(), httpx.MockTransport(lambda request: sse_response("OK")))
    assert result["status"] == "chat_endpoint_reachable"
    assert result["stream_requested"] is True


def test_compact_prompt_preserves_all_aggregate_checks_and_references(bundle_facts):
    _, facts = bundle_facts
    original = facts.model_dump()
    messages, _, _ = prepare_prompt(facts, 32000)
    payload = json.loads(messages[1]["content"])
    table = payload["aggregate_checks"]
    rows = [dict(zip(table["columns"], row, strict=True)) for row in table["rows"]]
    expected = [fact for fact in facts.facts if fact.category == "evaluation"]
    assert len(rows) == len(expected)
    for row, fact in zip(rows, expected, strict=True):
        assert row.pop("id") == fact.id
        assert row == fact.values
    assert len(payload["examples"]) == 1
    assert payload["output_schema"]["$defs"]["Finding"]["properties"]["title"]["type"] == "string"
    assert facts.model_dump() == original


def test_analysis_input_probe_sends_identical_evidence_with_small_completion_cap(bundle_facts):
    _, facts = bundle_facts
    expected, _, _ = prepare_prompt(facts, 32000)

    def handle(request):
        body = json.loads(request.content)
        assert body["messages"] == expected
        assert body["max_tokens"] == 32
        return httpx.Response(200, json=envelope("partial response", "length"))

    result = check_endpoint(settings(), httpx.MockTransport(handle), facts=facts)
    assert result["probe"] == "analysis_input"
    assert result["output_truncated"] is True
    assert result["input_characters"] == sum(len(message["content"]) for message in expected)
