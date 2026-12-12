"""Pruebas unitarias para src.telemetria e instrumentacion de seo-programmatic-agent."""

from __future__ import annotations

import asyncio
import io
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

import src.telemetria as telemetria_mod
from src.agent.chat_agent import ChatConversation
from src.agent.memory_manager import InMemoryRunLock
from src.agent.prompts import PR04
from src.agent.schemas import PR04Output
from src.agent.subagents import AdkStructuredLLM, GenAIEmbedder
from src.chat_app import ERROR_TEXT, WORKING_TEXT, ChatBot
from src.config import Settings
from src.telemetria import (
    SCHEMA_VERSION,
    AgentTelemetry,
    hash_identifier,
    parse_cloud_trace_context,
    reset_active_turn,
    set_active_turn,
    should_enable_otel,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class FakeCall:
    name: str | None


@dataclass
class FakeResponse:
    name: str | None
    response: dict[str, Any] | None = None


@dataclass
class FakeUsage:
    prompt_token_count: int | None = None
    candidates_token_count: int | None = None
    thoughts_token_count: int | None = None
    cached_content_token_count: int | None = None
    total_token_count: int | None = None


class FakeAdkEvent:
    """Evento minimo compatible con la interfaz de ADK."""

    def __init__(
        self,
        *,
        calls: list[FakeCall] | None = None,
        responses: list[FakeResponse] | None = None,
        usage_metadata: Any = None,
        author: str = "seo_programatico",
        text: str = "",
        final: bool = True,
    ) -> None:
        self._calls = calls or []
        self._responses = responses or []
        self.usage_metadata = usage_metadata
        self.author = author
        self._final = final
        self.content = (
            SimpleNamespace(parts=[SimpleNamespace(text=text, thought=False)])
            if text
            else None
        )

    def get_function_calls(self) -> list[FakeCall]:
        return self._calls

    def get_function_responses(self) -> list[FakeResponse]:
        return self._responses

    def is_final_response(self) -> bool:
        return self._final


def _build_telemetry(
    *,
    agent_name: str = "seo-programmatic-agent",
    stream: io.StringIO | None = None,
    **kwargs: Any,
) -> tuple[AgentTelemetry, io.StringIO]:
    buf = stream if stream is not None else io.StringIO()
    telemetry = AgentTelemetry(agent_name, stream=buf, **kwargs)
    return telemetry, buf


def _parse_json_lines(buf: io.StringIO) -> list[dict[str, Any]]:
    return [json.loads(line) for line in buf.getvalue().splitlines() if line.strip()]


def test_import_does_not_load_heavy_sdks() -> None:
    """Importar src.telemetria no debe cargar ADK, GenAI ni OpenTelemetry."""
    code = (
        "import sys, src.telemetria; "
        "heavy = [m for m in ('google.adk', 'google.genai', 'vertexai', 'opentelemetry') "
        "if m in sys.modules]; "
        "print(heavy)"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "[]"


def test_hash_identifier_and_salt(monkeypatch: pytest.MonkeyPatch) -> None:
    assert hash_identifier(None) is None
    assert hash_identifier("   ") is None
    first = hash_identifier("  Ana@D2B.cl ")
    second = hash_identifier("ana@d2b.cl")
    assert first == second
    assert first is not None and len(first) == 16
    assert "ana" not in first

    monkeypatch.setenv("AGENT_TELEMETRY_SALT", "sal-seo")
    salted = hash_identifier("ana@d2b.cl")
    assert salted != first


@pytest.mark.parametrize(
    ("otel_to_cloud", "k_service", "expected"),
    [
        ("true", "", True),
        ("si", "", True),
        ("false", "seo-programmatic-agent", False),
        ("", "seo-programmatic-agent", True),
        ("", "", False),
    ],
)
def test_should_enable_otel(
    monkeypatch: pytest.MonkeyPatch, otel_to_cloud: str, k_service: str, expected: bool
) -> None:
    if otel_to_cloud:
        monkeypatch.setenv("OTEL_TO_CLOUD", otel_to_cloud)
    else:
        monkeypatch.delenv("OTEL_TO_CLOUD", raising=False)
    if k_service:
        monkeypatch.setenv("K_SERVICE", k_service)
    else:
        monkeypatch.delenv("K_SERVICE", raising=False)
    assert should_enable_otel() is expected


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("105445aa7843bc8bf206b12000100000/12345;o=1", ("105445aa7843bc8bf206b12000100000", "0000000000003039")),
        ("abcdef1234567890", ("abcdef1234567890", None)),
        ("not-hex/123", (None, None)),
        (None, (None, None)),
        ("", (None, None)),
    ],
)
def test_parse_cloud_trace_context(
    header: str | None, expected: tuple[str | None, str | None]
) -> None:
    assert parse_cloud_trace_context(header) == expected


def test_turn_tracker_observes_adk_events_and_tool_errors() -> None:
    telemetry, buf = _build_telemetry(
        model="gemini-4-neon", project_id="your-gcp-project"
    )
    with telemetry.track_turn(
        channel="google_chat",
        session_id="spaces/A/threads/1",
        user_id="users/1",
        space_id="spaces/A",
        trace_id="105445aa7843bc8bf206b12000100000",
        span_id="0000000000000001",
    ) as tracker:
        tracker.seed_trigger_tool("PR-04")
        tracker.observe_adk_event(
            FakeAdkEvent(
                calls=[FakeCall("search_console")],
                usage_metadata=FakeUsage(
                    prompt_token_count=100,
                    candidates_token_count=20,
                    thoughts_token_count=5,
                    cached_content_token_count=40,
                    total_token_count=125,
                ),
            )
        )
        tracker.observe_adk_event(
            FakeAdkEvent(
                responses=[
                    FakeResponse("search_console", {"ok": False, "error": "403"}),
                    FakeResponse("other_tool", {"estado": "no_disponible"}),
                ]
            )
        )
        tracker.observe_adk_event(
            FakeAdkEvent(
                usage_metadata=FakeUsage(
                    prompt_token_count=150,
                    candidates_token_count=30,
                    thoughts_token_count=0,
                    cached_content_token_count=0,
                    total_token_count=0,
                )
            )
        )

    events = _parse_json_lines(buf)
    assert len(events) == 1
    ev = events[0]
    assert ev["telemetry_schema"] == SCHEMA_VERSION
    assert ev["event_type"] == "agent_turn"
    assert ev["agent_name"] == "seo-programmatic-agent"
    assert ev["model"] == "gemini-4-neon"
    assert ev["llm_calls"] == 2
    assert ev["input_tokens"] == 250
    assert ev["output_tokens"] == 50
    assert ev["thought_tokens"] == 5
    assert ev["cached_tokens"] == 40
    assert ev["total_tokens"] == 305
    assert ev["tool_calls"] == ["search_console"]
    assert ev["tool_call_count"] == 1
    assert ev["tool_errors"] == [
        {"tool": "search_console", "status": "error"},
        {"tool": "other_tool", "status": "no_disponible"},
    ]
    assert ev["tool_error_count"] == 2
    assert ev["llm_steps"][0]["trigger_tools"] == ["PR-04"]
    assert ev["llm_steps"][0]["requested_tools"] == ["search_console"]
    assert ev["llm_steps"][1]["trigger_tools"] == ["search_console", "other_tool"]
    assert (
        ev["logging.googleapis.com/trace"]
        == "projects/your-gcp-project/traces/105445aa7843bc8bf206b12000100000"
    )
    assert ev["logging.googleapis.com/spanId"] == "0000000000000001"


class _StubConversation:
    def __init__(self, *, reply: str = "Listo", delay: float = 0.0, fail: bool = False):
        self.reply = reply
        self.delay = delay
        self.fail = fail

    async def run(self, conversation_id: str, text: str, user_display_name: str | None = None) -> str:
        from src.telemetria import get_active_turn

        turn = get_active_turn()
        if turn is not None:
            turn.observe_adk_event(
                FakeAdkEvent(
                    calls=[FakeCall("use_site")],
                    usage_metadata=FakeUsage(
                        prompt_token_count=300,
                        candidates_token_count=50,
                        total_token_count=350,
                    ),
                )
            )
        await asyncio.sleep(self.delay)
        if self.fail:
            raise RuntimeError("boom")
        return self.reply


class _StubPoster:
    def __init__(self) -> None:
        self.posts: list[tuple[str, str | None, dict[str, Any]]] = []

    async def post(self, space_name: str, thread_name: str | None, message: dict[str, Any]) -> dict[str, Any]:
        self.posts.append((space_name, thread_name, message))
        return {"name": "spaces/AAA/messages/1"}


def _chat_app_with_telemetry(
    monkeypatch: pytest.MonkeyPatch,
    *,
    conversation: Any = None,
    chat_sync_seconds: float = 5.0,
) -> tuple[TestClient, io.StringIO, ChatBot]:
    from src import chat_app

    telemetry, buf = _build_telemetry(
        model="gemini-4-neon", project_id="your-gcp-project"
    )
    monkeypatch.setattr(chat_app, "obtener_telemetria", lambda: telemetry)
    app = chat_app.create_app(
        conversation=conversation or _StubConversation(),
        poster=_StubPoster(),
        settings=Settings(chat_sync_seconds=chat_sync_seconds),
        lock=InMemoryRunLock(),
    )
    return TestClient(app), buf, app.state.bot


def test_chatbot_emits_sync_async_error_and_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    client, buf, bot = _chat_app_with_telemetry(monkeypatch, chat_sync_seconds=0.05)

    # 1) ADDED_TO_SPACE -> agent_action
    resp = client.post(
        "/chat",
        json={"type": "ADDED_TO_SPACE", "space": {"name": "spaces/AAA"}, "user": {"name": "users/9"}},
    )
    assert resp.status_code == 200

    # 2) Sync turn (cold_start=True on first turn, with X-Cloud-Trace-Context)
    msg_event = {
        "type": "MESSAGE",
        "space": {"name": "spaces/AAA", "spaceType": "SPACE"},
        "user": {"name": "users/9", "displayName": "Nacho", "type": "HUMAN"},
        "message": {"text": "hola", "thread": {"name": "spaces/AAA/threads/T1"}},
    }
    resp = client.post(
        "/chat",
        json=msg_event,
        headers={"X-Cloud-Trace-Context": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/42;o=1"},
    )
    assert resp.json()["text"] == "Listo"

    # 3) Busy lock -> busy_rejected action
    asyncio.run(bot.lock.acquire(bot.lock_key("spaces/AAA/threads/T1"), "other", 60))
    resp = client.post("/chat", json=msg_event)
    assert resp.status_code == 200
    asyncio.run(bot.lock.release(bot.lock_key("spaces/AAA/threads/T1"), "other"))

    events = _parse_json_lines(buf)
    assert [e["event_type"] for e in events] == ["agent_action", "agent_turn", "agent_action"]
    assert events[0]["action"] == "added_to_space"
    assert events[0]["outcome"] == "ok"
    assert events[1]["cold_start"] is True
    assert events[1]["delivery_mode"] == "sync"
    assert events[1]["input_tokens"] == 300
    assert events[1]["trace_id"] == "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    assert events[2]["action"] == "busy_rejected"
    assert events[2]["outcome"] == "rechazado"

    # 4) Async fallback turn (second turn -> cold_start=False)
    buf.truncate(0)
    buf.seek(0)
    bot.conversation = _StubConversation(reply="Listo async", delay=0.2)
    resp = client.post("/chat", json=msg_event)
    assert resp.json()["text"] == WORKING_TEXT
    events = _parse_json_lines(buf)
    assert len(events) == 1
    assert events[0]["cold_start"] is False
    assert events[0]["delivery_mode"] == "async_fallback"
    assert events[0]["outcome"] == "answered"

    # 5) Error turn still returns ERROR_TEXT and logs outcome="error"
    buf.truncate(0)
    buf.seek(0)
    bot.conversation = _StubConversation(fail=True)
    resp = client.post("/chat", json=msg_event)
    assert resp.json()["text"] == ERROR_TEXT
    events = _parse_json_lines(buf)
    assert len(events) == 1
    assert events[0]["outcome"] == "error"
    assert events[0]["error_type"] == "RuntimeError"
    assert events[0]["severity"] == "ERROR"


async def test_chat_conversation_run_observes_active_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    telemetry, buf = _build_telemetry(model="gemini-4-neon")
    agent = SimpleNamespace(name="seo_programatico")

    class FakeStore:
        async def load(self, conversation_id: str) -> dict[str, Any]:
            return {}

        async def save(self, conversation_id: str, data: dict[str, Any]) -> None:
            return None

    class FakeRunner:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def run_async(self, **kwargs: Any):
            yield FakeAdkEvent(
                usage_metadata=FakeUsage(
                    prompt_token_count=80,
                    candidates_token_count=20,
                    total_token_count=100,
                ),
                text="Respuesta final",
            )

    import src.agent.chat_agent as chat_agent_mod

    monkeypatch.setattr(chat_agent_mod, "Runner", FakeRunner)
    conv = ChatConversation(agent=agent, store=FakeStore(), settings=Settings())

    async with telemetry.track_turn(channel="google_chat", session_id="s1") as tracker:
        token = set_active_turn(tracker)
        try:
            reply = await conv.run("s1", "hola")
        finally:
            reset_active_turn(token)

    assert reply == "Respuesta final"
    events = _parse_json_lines(buf)
    assert len(events) == 1
    assert events[0]["input_tokens"] == 80
    assert events[0]["output_tokens"] == 20
    assert events[0]["total_tokens"] == 100


async def test_subagent_and_embedder_emit_pipeline_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    telemetry, buf = _build_telemetry(
        model="gemini-4-neon", project_id="your-gcp-project"
    )
    monkeypatch.setattr(telemetria_mod, "obtener_telemetria", lambda: telemetry)

    class FakeSessionService:
        async def create_session(self, app_name: str, user_id: str) -> Any:
            return SimpleNamespace(id="sub-sess-1")

    class FakeSubRunner:
        def __init__(self) -> None:
            self.session_service = FakeSessionService()

        async def run_async(self, **kwargs: Any):
            payload = PR04Output(
                score=5,
                motivo="ok",
                cifras_no_respaldadas=[],
                frases_genericas=[],
                cobertura_intencion=True,
            ).model_dump_json()
            yield FakeAdkEvent(
                author=PR04.agent_name,
                text=payload,
                usage_metadata=FakeUsage(
                    prompt_token_count=410,
                    candidates_token_count=65,
                    thoughts_token_count=15,
                    cached_content_token_count=100,
                    total_token_count=490,
                ),
            )

    settings = Settings()
    llm = AdkStructuredLLM(settings)
    llm._runners["PR-04"] = FakeSubRunner()

    class FakeEmbedClient:
        def __init__(self) -> None:
            self.aio = SimpleNamespace(models=self)

        async def embed_content(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                embeddings=[
                    SimpleNamespace(
                        values=[0.1, 0.2],
                        statistics=SimpleNamespace(token_count=12),
                    ),
                    SimpleNamespace(
                        values=[0.3, 0.4],
                        statistics=None,
                    ),
                ]
            )

    embedder = GenAIEmbedder(settings, client=FakeEmbedClient())

    parent = telemetry.track_turn(
        channel="google_chat",
        session_id="spaces/A/threads/99",
        user_id="users/77",
        space_id="spaces/A",
        trace_id="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
        span_id="0000000000000007",
    )
    token = set_active_turn(parent)
    try:
        out = await llm.generate("PR-04", {"x": 1})
        vecs = await embedder.embed(["uno", "dos"])
    finally:
        reset_active_turn(token)

    assert out.score == 5
    assert vecs == [[0.1, 0.2], [0.3, 0.4]]

    events = _parse_json_lines(buf)
    assert len(events) == 2

    sub_ev, emb_ev = events
    assert sub_ev["channel"] == "pipeline"
    assert sub_ev["delivery_mode"] == "subagent"
    assert sub_ev["model"] == settings.judge_model
    assert sub_ev["session_id"] == "spaces/A/threads/99"
    assert sub_ev["user_hash"] == parent.user_hash
    assert sub_ev["space_hash"] == parent.space_hash
    assert sub_ev["trace_id"] == "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    assert sub_ev["input_tokens"] == 410
    assert sub_ev["output_tokens"] == 65
    assert sub_ev["thought_tokens"] == 15
    assert sub_ev["cached_tokens"] == 100
    assert sub_ev["llm_steps"][0]["trigger_tools"] == ["PR-04"]

    assert emb_ev["channel"] == "pipeline"
    assert emb_ev["delivery_mode"] == "embedding"
    assert emb_ev["model"] == settings.embedding_model
    assert emb_ev["session_id"] == "spaces/A/threads/99"
    assert emb_ev["input_tokens"] == 12
    assert emb_ev["total_tokens"] == 12
    assert emb_ev["llm_steps"][0]["trigger_tools"] == ["embed_content"]
