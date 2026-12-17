"""Claude Code's API: Anthropic Messages in, OpenAI providers behind.

The end-to-end tests use the official Anthropic SDK as the client, so the format is checked
by the same code that Claude Code is built on.
"""

from __future__ import annotations

import json
import time

import anthropic
import httpx
import pytest
from test_agents import setup

from llm_relay_kit import app as app_module
from llm_relay_kit.anthropic import (
    InvalidRequest,
    StreamTranslator,
    count_tokens,
    from_openai,
    to_openai,
)

# ------------------------------------------------------------------- the request


def convert(**body):
    return to_openai({"model": "m", "max_tokens": 100, **body})


def test_system_text_and_blocks_become_one_system_message():
    assert convert(system="Be brief.", messages=[])["messages"] == [
        {"role": "system", "content": "Be brief."}
    ]
    blocks = [
        {"type": "text", "text": "A", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "B"},
    ]
    assert convert(system=blocks, messages=[])["messages"][0]["content"] == "A\n\nB"


def test_a_tool_call_and_its_result_make_the_round_trip():
    messages = [
        {"role": "user", "content": "fix it"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "hmm", "signature": "x"},
                {"type": "text", "text": "Reading."},
                {"type": "tool_use", "id": "toolu_1", "name": "read", "input": {"path": "a.py"}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "print(1)"},
                {"type": "text", "text": "now fix it"},
            ],
        },
    ]
    assert convert(messages=messages)["messages"] == [
        {"role": "user", "content": "fix it"},
        {
            "role": "assistant",
            "content": "Reading.",
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"path": "a.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_1", "content": "print(1)"},
        {"role": "user", "content": "now fix it"},
    ]


def test_tool_results_come_before_the_users_own_text():
    content = [
        {"type": "text", "text": "later"},
        {"type": "tool_result", "tool_use_id": "t", "content": [{"type": "text", "text": "ok"}]},
    ]
    roles = [
        m["role"] for m in convert(messages=[{"role": "user", "content": content}])["messages"]
    ]
    assert roles == ["tool", "user"]


def test_a_failed_tool_result_says_so():
    content = [{"type": "tool_result", "tool_use_id": "t", "content": "boom", "is_error": True}]
    message = convert(messages=[{"role": "user", "content": content}])["messages"][0]
    assert message["content"] == "Error: boom"


def test_an_assistant_turn_with_only_a_tool_call_has_no_text():
    content = [{"type": "tool_use", "id": "t", "name": "f", "input": {}}]
    message = convert(messages=[{"role": "assistant", "content": content}])["messages"][0]
    assert message["content"] is None and message["tool_calls"][0]["function"]["arguments"] == "{}"


def test_empty_turns_are_dropped():
    messages = [
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "x"}]},
        {"role": "user", "content": "  "},
        {"role": "system", "content": ""},
        {"role": "user", "content": "real"},
    ]
    assert convert(messages=messages)["messages"] == [{"role": "user", "content": "real"}]


def test_a_system_entry_in_the_middle_of_the_conversation_becomes_a_user_message():
    messages = [{"role": "user", "content": "a"}, {"role": "system", "content": "reminder"}]
    assert convert(messages=messages)["messages"][1] == {"role": "user", "content": "reminder"}


def test_images_are_kept():
    image = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "AAA"},
    }
    message = convert(
        messages=[{"role": "user", "content": [{"type": "text", "text": "see"}, image]}]
    )
    assert message["messages"][0]["content"] == [
        {"type": "text", "text": "see"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
    ]


def test_client_tools_are_kept_and_server_tools_dropped():
    tools = [
        {"name": "read", "description": "Read a file", "input_schema": {"type": "object"}},
        {"type": "web_search_20250305", "name": "web_search"},
        {"name": "no_schema"},
    ]
    assert convert(messages=[], tools=tools)["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file",
                "parameters": {"type": "object"},
            },
        }
    ]


@pytest.mark.parametrize(
    ("choice", "expected"),
    [
        ({"type": "auto"}, "auto"),
        ({"type": "any"}, "required"),
        ({"type": "none"}, "none"),
        ({"type": "tool", "name": "read"}, {"type": "function", "function": {"name": "read"}}),
    ],
)
def test_tool_choice(choice, expected):
    tools = [{"name": "read", "input_schema": {"type": "object"}}]
    assert convert(messages=[], tools=tools, tool_choice=choice)["tool_choice"] == expected


def test_parallel_tool_use_can_be_turned_off():
    tools = [{"name": "read", "input_schema": {"type": "object"}}]
    choice = {"type": "auto", "disable_parallel_tool_use": True}
    assert convert(messages=[], tools=tools, tool_choice=choice)["parallel_tool_calls"] is False


def test_settings_that_have_an_equivalent_are_passed_on_and_the_rest_dropped():
    body = convert(
        messages=[],
        max_tokens=64000,
        temperature=0.2,
        stop_sequences=["a", "b", "c", "d", "e"],
        thinking={"type": "adaptive"},
        output_config={"effort": "high"},
        context_management={"edits": []},
        metadata={"user_id": "u"},
        stream=True,
    )
    assert set(body) == {
        "model",
        "messages",
        "max_tokens",
        "temperature",
        "stop",
        "stream",
        "stream_options",
    }
    assert body["stop"] == ["a", "b", "c", "d"]
    assert body["stream_options"] == {"include_usage": True}


def test_max_tokens_is_capped_for_providers_that_cannot_take_more():
    assert to_openai({"messages": [], "max_tokens": 64000}, 16384)["max_tokens"] == 16384
    assert to_openai({"messages": [], "max_tokens": 100}, 16384)["max_tokens"] == 100


@pytest.mark.parametrize("bad", [None, [], "x", {"model": "m"}, {"messages": "no"}])
def test_nonsense_requests_are_refused(bad):
    with pytest.raises(InvalidRequest):
        to_openai(bad)


def test_token_counting_includes_tools():
    messages = [{"role": "user", "content": "hi"}]
    big = [{"name": "f", "description": "x" * 4000, "input_schema": {"type": "object"}}]
    assert count_tokens({"messages": messages, "tools": big}) > count_tokens({"messages": messages})


# ------------------------------------------------------------------ the whole answer


def test_a_text_answer():
    answer = from_openai(
        {
            "choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        },
        "claude-x",
    )
    assert answer["content"] == [{"type": "text", "text": "Hi"}]
    assert (answer["stop_reason"], answer["role"], answer["model"]) == (
        "end_turn",
        "assistant",
        "claude-x",
    )
    assert answer["usage"] == {"input_tokens": 5, "output_tokens": 2}


def test_tool_calls_become_tool_use_blocks():
    answer = from_openai(
        {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "read", "arguments": '{"path": "a"}'},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
        "m",
    )
    assert answer["content"] == [
        {"type": "tool_use", "id": "c1", "name": "read", "input": {"path": "a"}}
    ]
    assert answer["stop_reason"] == "tool_use"


@pytest.mark.parametrize(
    ("finish", "stop"), [("length", "max_tokens"), ("content_filter", "end_turn")]
)
def test_stop_reasons(finish, stop):
    answer = from_openai({"choices": [{"message": {"content": "x"}, "finish_reason": finish}]}, "m")
    assert answer["stop_reason"] == stop


def test_an_empty_answer_is_still_a_valid_message():
    assert from_openai({"choices": []}, "m")["content"] == [{"type": "text", "text": ""}]


def test_unreadable_tool_arguments_do_not_crash():
    call = {"id": "c", "function": {"name": "f", "arguments": "{broken"}}
    answer = from_openai({"choices": [{"message": {"tool_calls": [call]}}]}, "m")
    assert answer["content"][0]["input"] == {}


# --------------------------------------------------------------------- the stream


def sse(*payloads) -> bytes:
    return b"".join(
        b"data: " + (p if isinstance(p, bytes) else json.dumps(p).encode()) + b"\n\n"
        for p in payloads
    )


def delta(**fields):
    return {"choices": [{"index": 0, "delta": fields, "finish_reason": None}]}


def finish(reason):
    return {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}


def parse(events: list[bytes]) -> list[tuple[str, dict]]:
    out = []
    for raw in events:
        head, _, data = raw.decode().partition("\ndata: ")
        out.append((head.removeprefix("event: "), json.loads(data)))
    return out


def translate(stream: bytes, piece: int | None = None, model="m"):
    translator = StreamTranslator(model, input_tokens=7)
    events = translator.start()
    for start in range(0, len(stream), piece or len(stream)):
        events += translator.feed(stream[start : start + (piece or len(stream))])
    return parse(events + translator.finish()), translator


def kinds(events):
    return [kind for kind, _ in events]


TEXT = sse(
    delta(role="assistant"),
    delta(content="Hel"),
    delta(content="lo"),
    finish("stop"),
    {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 4}},
    b"[DONE]",
)


def test_a_text_stream_has_the_complete_event_sequence():
    events, translator = translate(TEXT)
    assert kinds(events) == [
        "message_start",
        "ping",
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    text = "".join(d["delta"]["text"] for k, d in events if k == "content_block_delta")
    assert text == "Hello"
    last = events[-2][1]
    assert last["delta"]["stop_reason"] == "end_turn"
    assert last["usage"] == {"input_tokens": 20, "output_tokens": 4}
    assert translator.done


TOOL = sse(
    delta(role="assistant", content=""),
    delta(content="Reading."),
    delta(
        tool_calls=[
            {
                "index": 0,
                "id": "c1",
                "type": "function",
                "function": {"name": "read", "arguments": ""},
            }
        ]
    ),
    delta(tool_calls=[{"index": 0, "function": {"arguments": '{"pa'}}]),
    delta(tool_calls=[{"index": 0, "function": {"arguments": 'th": "a.py"}'}}]),
    delta(
        tool_calls=[
            {
                "index": 1,
                "id": "c2",
                "type": "function",
                "function": {"name": "ls", "arguments": "{}"},
            }
        ]
    ),
    finish("tool_calls"),
    b"[DONE]",
)


def test_a_tool_call_streams_as_partial_json_that_adds_up():
    events, _ = translate(TOOL, piece=5)
    starts = [d["content_block"] for k, d in events if k == "content_block_start"]
    assert [b["type"] for b in starts] == ["text", "tool_use", "tool_use"]
    assert [b.get("name") for b in starts[1:]] == ["read", "ls"]
    by_block: dict[int, str] = {}
    for kind, data in events:
        if kind == "content_block_delta" and data["delta"]["type"] == "input_json_delta":
            by_block[data["index"]] = (
                by_block.get(data["index"], "") + data["delta"]["partial_json"]
            )
    assert json.loads(by_block[1]) == {"path": "a.py"}
    assert json.loads(by_block[2]) == {}
    assert events[-2][1]["delta"]["stop_reason"] == "tool_use"


def without_ids(events):
    return [
        (k, {**d, "message": {**d["message"], "id": ""}} if k == "message_start" else d)
        for k, d in events
    ]


@pytest.mark.parametrize("stream", [TEXT, TOOL], ids=["text", "tool"])
@pytest.mark.parametrize("piece", [1, 2, 3, 7, 50])
def test_the_result_does_not_depend_on_how_the_bytes_arrive(stream, piece):
    assert without_ids(translate(stream, piece)[0]) == without_ids(translate(stream)[0])


def test_blocks_are_closed_in_order_and_never_overlap():
    events, _ = translate(TOOL)
    open_block = None
    for kind, data in events:
        if kind == "content_block_start":
            assert open_block is None
            open_block = data["index"]
        elif kind == "content_block_delta":
            assert data["index"] == open_block
        elif kind == "content_block_stop":
            assert data["index"] == open_block
            open_block = None
    assert open_block is None


def test_a_stream_with_no_content_is_still_a_valid_message():
    events, _ = translate(sse(finish("stop"), b"[DONE]"))
    assert kinds(events) == [
        "message_start",
        "ping",
        "content_block_start",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]


def test_a_tool_call_without_a_finish_reason_still_ends_as_tool_use():
    events, _ = translate(
        sse(
            delta(
                tool_calls=[{"index": 0, "id": "c", "function": {"name": "f", "arguments": "{}"}}]
            ),
            b"[DONE]",
        )
    )
    assert events[-2][1]["delta"]["stop_reason"] == "tool_use"


def test_a_stream_that_never_finished_is_not_done():
    translator = StreamTranslator("m")
    translator.feed(sse(delta(content="Hel")))
    assert not translator.done
    assert kinds(parse(translator.error(502, "cut"))) == ["error"]


# ------------------------------------------------------- through the gateway, with the SDK


def client_for(url: str) -> anthropic.Anthropic:
    return anthropic.Anthropic(base_url=url, api_key="unused", max_retries=0)


def test_a_plain_message(tmp_path):
    with setup(tmp_path) as s:
        reply = client_for(s.url).messages.create(
            model="coding", max_tokens=100, messages=[{"role": "user", "content": "hi"}]
        )
    assert reply.content[0].text == "first"
    assert reply.stop_reason == "end_turn"


def test_a_claude_model_name_means_the_coding_model(tmp_path):
    with setup(tmp_path) as s:
        reply = client_for(s.url).messages.create(
            model="claude-sonnet-4-5", max_tokens=100, messages=[{"role": "user", "content": "hi"}]
        )
        assert s.first.calls[0]["model"] == "m"
    assert reply.model == "claude-sonnet-4-5"  # what the client asked for is what it sees


def test_streaming_with_the_sdk(tmp_path):
    with setup(tmp_path) as s:
        s.first.text_stream = True
        with client_for(s.url).messages.stream(
            model="coding", max_tokens=100, messages=[{"role": "user", "content": "hi"}]
        ) as stream:
            text = "".join(stream.text_stream)
            final = stream.get_final_message()
    assert text == "Hello from first"
    assert final.stop_reason == "end_turn"
    assert final.usage.output_tokens == 3


def test_claude_code_style_tool_loop(tmp_path):
    """Ask, get a tool call, send its result back, and the provider sees a valid OpenAI turn."""
    tools = [
        {
            "name": "write_file",
            "description": "Write a file",
            "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
        }
    ]
    with setup(tmp_path) as s:
        s.first.calls_tools = True
        sdk = client_for(s.url)
        history = [{"role": "user", "content": "create calc.py"}]
        first = sdk.messages.create(model="coding", max_tokens=100, messages=history, tools=tools)
        call = next(b for b in first.content if b.type == "tool_use")
        assert (first.stop_reason, call.name) == ("tool_use", "write_file")
        assert call.input["path"] == "calc.py"
        history += [
            {"role": "assistant", "content": [b.model_dump() for b in first.content]},
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": call.id, "content": "written"}],
            },
        ]
        s.first.calls_tools = False
        second = sdk.messages.create(model="coding", max_tokens=100, messages=history, tools=tools)
        sent = s.first.calls[-1]["messages"]
    assert second.content[0].text == "first"
    assert [m["role"] for m in sent] == ["user", "assistant", "tool"]
    assert sent[2] == {"role": "tool", "tool_call_id": call.id, "content": "written"}
    assert sent[1]["tool_calls"][0]["id"] == call.id


def test_a_streamed_tool_call_with_the_sdk(tmp_path):
    tools = [
        {"name": "write_file", "description": "w", "input_schema": {"type": "object"}},
    ]
    with setup(tmp_path) as s:
        with client_for(s.url).messages.stream(
            model="coding",
            max_tokens=100,
            tools=tools,
            messages=[{"role": "user", "content": "go"}],
        ) as stream:
            final = stream.get_final_message()
    call = next(b for b in final.content if b.type == "tool_use")
    assert call.name == "write_file" and call.input["path"] == "calc.py"
    assert final.stop_reason == "tool_use"


@pytest.mark.parametrize("stream", [False, True])
def test_switching_providers_is_invisible_to_the_client(tmp_path, stream):
    with setup(tmp_path) as s:
        s.first.status = 429
        s.second.text_stream = True
        sdk = client_for(s.url)
        if stream:
            with sdk.messages.stream(
                model="coding", max_tokens=100, messages=[{"role": "user", "content": "hi"}]
            ) as events:
                text = "".join(events.text_stream)
        else:
            text = (
                sdk.messages.create(
                    model="coding", max_tokens=100, messages=[{"role": "user", "content": "hi"}]
                )
                .content[0]
                .text
            )
    assert text.startswith("Hello from second") or text == "second"


def test_everyone_busy_is_a_rate_limit_error_with_a_wait(tmp_path):
    with setup(tmp_path, {"requests_per_minute": 1}, {"requests_per_minute": 1}) as s:
        sdk = client_for(s.url)
        for _ in range(2):
            sdk.messages.create(
                model="coding", max_tokens=10, messages=[{"role": "user", "content": "hi"}]
            )
        with pytest.raises(anthropic.RateLimitError) as problem:
            sdk.messages.create(
                model="coding", max_tokens=10, messages=[{"role": "user", "content": "hi"}]
            )
    assert 1 <= int(problem.value.response.headers["retry-after"]) <= 60


def test_a_conversation_too_long_for_every_model_is_reported_the_way_claude_code_expects(tmp_path):
    small = {"max_request_tokens": 500}
    with setup(tmp_path, small, small) as s:
        with pytest.raises(anthropic.BadRequestError) as problem:
            client_for(s.url).messages.create(
                model="coding", max_tokens=10, messages=[{"role": "user", "content": "x" * 40_000}]
            )
        assert s.first.calls == [] and s.second.calls == []
    assert problem.value.status_code == 400
    assert (
        "prompt is too long" in problem.value.message and "> 500 maximum" in problem.value.message
    )


def test_a_provider_that_says_the_context_is_too_long_gets_the_same_treatment(tmp_path):
    with setup(tmp_path) as s:
        for script in (s.first, s.second):
            script.status = 400
            script.error_text = "maximum context length is 8192 tokens"
        with pytest.raises(anthropic.BadRequestError, match="prompt is too long"):
            client_for(s.url).messages.create(
                model="coding", max_tokens=10, messages=[{"role": "user", "content": "hi"}]
            )


def test_a_bad_request_is_an_anthropic_shaped_error(tmp_path):
    with setup(tmp_path) as s:
        response = httpx.post(f"{s.url}/v1/messages", json={"model": "coding"}, timeout=10)
    assert response.status_code == 400
    assert response.json()["type"] == "error"
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_a_web_page_cannot_post_here_either(tmp_path):
    with setup(tmp_path) as s:
        response = httpx.post(
            f"{s.url}/v1/messages", content="{}", headers={"content-type": "text/plain"}
        )
        assert s.first.calls == []
    assert response.status_code == 415


def test_count_tokens(tmp_path):
    with setup(tmp_path) as s:
        response = httpx.post(
            f"{s.url}/v1/messages/count_tokens",
            json={"model": "coding", "messages": [{"role": "user", "content": "x" * 400}]},
            timeout=10,
        )
    assert response.status_code == 200 and 90 <= response.json()["input_tokens"] <= 130


def test_the_receipt_shows_who_answered(tmp_path):
    from llm_relay_kit.receipts import describe, open_database

    with setup(tmp_path) as s:
        s.first.status = 500
        client_for(s.url).messages.create(
            model="claude-opus-4-8", max_tokens=10, messages=[{"role": "user", "content": "hi"}]
        )
        engine = open_database(s.database)
        for _ in range(100):  # receipts are written in the background
            if (text := describe(engine, None)) is not None:
                break
            time.sleep(0.05)
        engine.dispose()
    assert "claude-opus-4-8" in text and "second/m" in text and "http_500" in text


# ------------------------------------------------------------- streams that go wrong


def raw_stream(url: str, text: str = "hi") -> list[tuple[str, dict]]:
    body = {
        "model": "coding",
        "max_tokens": 50,
        "stream": True,
        "messages": [{"role": "user", "content": text}],
    }
    with httpx.stream("POST", f"{url}/v1/messages", json=body, timeout=10) as response:
        raw = b"".join(response.iter_bytes())
    return parse([e for e in raw.split(b"\n\n") if e.strip()])


def test_a_provider_that_drops_mid_answer_ends_with_an_error_event(tmp_path):
    with setup(tmp_path) as s:
        s.first.text_stream = s.first.cut_after_text = True
        events = raw_stream(s.url)
    assert kinds(events)[-1] == "error"
    assert "message_stop" not in kinds(events)
    assert events[-1][1]["error"]["type"] == "api_error"


def test_pings_keep_the_stream_alive_while_the_provider_is_quiet(tmp_path, monkeypatch):
    monkeypatch.setattr(app_module, "PING_SECONDS", 0.05)
    with setup(tmp_path) as s:
        s.first.text_stream = True
        s.first.chunk_delay = 0.3
        events = raw_stream(s.url)
    assert kinds(events).count("ping") >= 3
    assert kinds(events)[-1] == "message_stop"
