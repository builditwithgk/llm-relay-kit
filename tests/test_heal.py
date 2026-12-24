"""Models come and go: the gateway tests them, and replaces the ones that stop working."""

from __future__ import annotations

import asyncio
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from test_gateway import free_port, running

from llm_relay_kit import app as app_module
from llm_relay_kit import heal
from llm_relay_kit.app import create_app
from llm_relay_kit.auto import ModelInfo, rank_models
from llm_relay_kit.catalog import CatalogEntry
from llm_relay_kit.config import DEFAULT_ALIAS, Config, Provider, Target
from llm_relay_kit.router import Attempt


class Models:
    """A provider where each model name behaves in its own way."""

    def __init__(self, **behaviour: str):
        self.behaviour = behaviour
        self.asked: list[str] = []

    def app(self) -> FastAPI:
        app = FastAPI()

        @app.post("/v1/chat/completions")
        async def chat(request: Request):
            model = (await request.json())["model"]
            self.asked.append(model)
            how = self.behaviour.get(model, "works")
            if how.isdigit():
                return JSONResponse({"error": {"message": "no"}}, int(how))
            message = {"role": "assistant", "content": "hello"}
            if how == "works":
                call = {"name": "write_file", "arguments": '{"path": "a", "content": "hi"}'}
                message["tool_calls"] = [{"id": "1", "type": "function", "function": call}]
            return {
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": model,
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            }

        return app


def target(model: str) -> Target:
    return Target(provider="p", model=model)


def setup(port: int, *bench: str, take: int = 1, named: int | None = None) -> Config:
    config = Config(
        providers={"p": Provider(base_url=f"http://127.0.0.1:{port}/v1")},
        models={DEFAULT_ALIAS: [target(m) for m in bench[:take]]},
        database=":memory:",
    )
    named = len(bench) if named is None else named
    config._bench["p"] = (take, [target(m) for m in bench], named)
    config._managed = True
    return config


def in_use(config: Config) -> list[str]:
    return [t.model for t in config.models[DEFAULT_ALIAS]]


class Unlimited:
    def try_reserve(self, target, tokens):
        return True


def maintain(config: Config, port: int, health: heal.Health) -> None:
    async def run():
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}/v1") as client:
            await heal.maintain(config, {"p": client}, Unlimited(), health)

    asyncio.run(run())


def test_a_model_with_an_unfamiliar_name_is_still_offered():
    entry = CatalogEntry(base_url="http://x.test/v1", prefer=["old-favourite"])
    models = [
        ModelInfo("brand-new-9", context=200_000),
        ModelInfo("tiny", context=4_000),
        ModelInfo("chat-only", context=200_000, tools=False),
    ]
    assert [m.id for m in rank_models(entry, models)] == ["brand-new-9"]


def test_models_that_fail_their_test_are_replaced_by_one_that_passes():
    fake = Models(gone="404", chatty="no tool", good="works")
    port = free_port()
    config = setup(port, "gone", "chatty", "good", "spare")
    with running(fake.app(), port):
        maintain(config, port, heal.Health())
    assert in_use(config) == ["good"]
    assert fake.asked == ["gone", "chatty", "good"]  # the spare is not tested for nothing


def test_what_was_learnt_survives_a_restart():
    fake = Models(gone="404")
    port = free_port()
    with running(fake.app(), port):
        maintain(setup(port, "gone", "good"), port, heal.Health())
        fake.asked.clear()
        again = setup(port, "gone", "good")
        maintain(again, port, heal.Health())
    assert in_use(again) == ["good"] and fake.asked == []


def test_old_findings_expire():
    health = heal.Health()
    health.mark(target("a"), False, -1)
    assert health.state(target("a")) == "unknown"
    health.mark(target("a"), False, 60)
    assert heal.Health().state(target("a")) == "bad"
    health.path.write_text("{ damaged", encoding="utf-8")
    assert heal.Health().state(target("a")) == "unknown"


def test_a_refused_key_stops_the_testing():
    fake = Models(a="401", b="works")
    port = free_port()
    with running(fake.app(), port):
        maintain(setup(port, "a", "b"), port, heal.Health())
    assert fake.asked == ["a"]


def test_testing_is_limited_so_it_cannot_drain_a_quota():
    fake = Models(**{f"m{i}": "503" for i in range(10)})
    port = free_port()
    with running(fake.app(), port):
        maintain(setup(port, *[f"m{i}" for i in range(10)]), port, heal.Health())
    assert len(fake.asked) == heal.MAX_PROBES


def test_if_everything_has_failed_it_still_tries():
    health = heal.Health()
    health.mark(target("a"), False, 60)
    config = setup(1, "a")
    heal.assemble(config, health)
    assert in_use(config) == ["a"]


def test_a_not_found_during_a_real_request_swaps_the_model_at_once():
    config = setup(1, "a", "b")
    attempts = [Attempt(target("a"), "http_404", 5)]
    assert heal.observe(config, attempts, heal.Health()) is True
    assert in_use(config) == ["b"]


def test_a_list_you_wrote_yourself_is_never_rebuilt():
    config = setup(1, "a", "b")
    config._managed = False
    heal.observe(config, [Attempt(target("a"), "http_404", 5)], heal.Health())
    assert in_use(config) == ["a"]


def test_the_running_gateway_replaces_a_broken_model_by_itself(monkeypatch):
    monkeypatch.setattr(app_module, "MIN_ROUND_SECONDS", 0)
    fake = Models(broken="404", good="works")
    upstream, port = free_port(), free_port()
    config = setup(upstream, "broken", "good")
    with running(fake.app(), upstream):
        with running(create_app(config, port, keep_healthy=True), port) as url:
            for _ in range(100):
                if "good" in fake.asked:
                    break
                time.sleep(0.05)
            body = {"model": DEFAULT_ALIAS, "messages": [{"role": "user", "content": "hi"}]}
            answer = httpx.post(f"{url}/v1/chat/completions", json=body, timeout=10)
    assert answer.headers["x-relay-served-by"] == "p/good"


def test_an_unfamiliar_model_is_used_only_after_it_passes():
    health = heal.Health()
    bench = [target("familiar"), target("stranger")]
    health.mark(target("familiar"), False, 60)
    assert heal.pick(bench, 1, health, named=1) == []
    health.mark(target("stranger"), True, 60)
    assert heal.pick(bench, 1, health, named=1) == [target("stranger")]


def test_proven_models_come_before_untested_ones_from_any_provider():
    config = setup(1, "untested")
    other = Target(provider="q", model="proven")
    config._bench["q"] = (1, [other], 1)
    health = heal.Health()
    health.mark(other, True, 60)
    heal.assemble(config, health)
    assert in_use(config) == ["proven", "untested"]


def test_tests_per_day_are_capped():
    health = heal.Health()
    for _ in range(heal.MAX_PROBES_PER_DAY):
        health.probed("p")
    assert not heal.Health().may_probe("p") and health.may_probe("q")


def test_the_lists_are_fetched_again_while_it_runs(monkeypatch):
    monkeypatch.setattr(app_module, "MIN_ROUND_SECONDS", 0)
    monkeypatch.setattr(app_module, "CHECK_SECONDS", 0.05)
    monkeypatch.setattr(app_module, "REFRESH_SECONDS", 0.1)
    fake = Models()
    upstream, port = free_port(), free_port()
    with running(fake.app(), upstream):
        app = create_app(
            setup(upstream, "old"),
            port,
            reload=lambda: setup(upstream, "new"),
            keep_healthy=True,
        )
        with running(app, port) as url:
            for _ in range(100):
                if "new" in fake.asked:
                    break
                time.sleep(0.05)
            body = {"model": DEFAULT_ALIAS, "messages": [{"role": "user", "content": "hi"}]}
            answer = httpx.post(f"{url}/v1/chat/completions", json=body, timeout=10)
    assert answer.headers["x-relay-served-by"] == "p/new"
