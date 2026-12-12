"""Repite una conversación real contra el agente actual y mide cómo responde.

Toma los mensajes de la persona de una transcripción exportada (`scripts/export_chat.py`) y se los
manda, en el mismo orden, al agente de verdad: Gemini, Search Console y el sitio son reales. La Google
Sheet es una planilla en memoria: ninguna Sheet de cliente se lee ni se escribe.

Uso:
    uv run python scripts/benchmark_chat.py pruebas/2026-11-09-AAAAxxxxxxx.md
    uv run python scripts/benchmark_chat.py pruebas/X.md --extra "hola" --extra "qué URLs nuevas puedo crear"
    uv run python scripts/benchmark_chat.py pruebas/X.md --max-turns 5

Deja en `pruebas/benchmark/` la transcripción nueva (.md) y las métricas por turno de la conversación
original y de la nueva (.json): herramientas, segundos, largo y frases de «portero».
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import datetime as dt
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent import chat_agent
from src.agent.chat_actions import SeoChatActions
from src.agent.chat_agent import ChatConversation, build_chat_agent
from src.agent.memory_manager import InMemoryConversationStore
from src.agent.orchestrator import SeoProgrammaticOrchestrator
from src.agent.service import SeoRunService
from src.config import Settings
from src.tools.sheets_tool import SeoParameters, _rows_to_dicts, _rows_to_kv

SECTION = re.compile(r"^### (Persona|Agente) · (.+)$", re.MULTILINE)
TOOL_CALL = re.compile(r"^> 🔧 `(\w+)`", re.MULTILINE)
# El agente se niega, justifica con «su sistema» o devuelve el trabajo a la persona
GATEKEEPING = ("no puedo", "no es posible", "insisto", "mi sistema", "mi función es", "no es una opción",
               "no tengo cómo", "está pensado para", "cometí un error")
ASKS_USER = re.compile(r"necesito que me (pases|des|indiques)|necesito (alg[uú]n|un|una|la|el) (dato|direcci[oó]n|tabla|lista)"
                       r"|tabla de datos|si tienes una lista|me pasas (la|las|el|los|una|un) (url|direcci|lista|dato)",
                       re.IGNORECASE)
FIGURES = re.compile(r"\d{2,}")
TURN_TIMEOUT_S = 40 * 60


class MemorySheets:
    """Google Sheet en memoria con el mismo contrato que `GoogleSheetsGateway`."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.raw: dict[str, list[list]] = {}

    async def read_parameters_and_brief(self, spreadsheet_id: str) -> dict:
        s = self.settings
        parameters = SeoParameters(
            scoring_weights={}, min_judge_score=s.default_min_judge_score,
            similarity_threshold=s.default_similarity_threshold, min_keyword_score=s.default_min_keyword_score,
            min_search_volume=s.default_min_search_volume)
        return {"parameters": parameters.model_dump(), "brief": _rows_to_kv(self.raw.get(s.brief_tab, [])),
                "raw_parameters": _rows_to_kv(self.raw.get(s.parameters_tab, []))}

    async def read_tab(self, spreadsheet_id: str, tab_name: str) -> list[dict]:
        return _rows_to_dicts(copy.deepcopy(self.raw.get(tab_name, [])))

    async def write_tabs(self, spreadsheet_id: str, tabs: dict[str, list[list]]) -> dict:
        for name, rows in tabs.items():
            self.raw[name] = copy.deepcopy(rows)
        return {"tabs": {name: len(rows) for name, rows in tabs.items()}}

    async def read_raw(self, spreadsheet_id: str, tab_name: str) -> list[list]:
        return copy.deepcopy(self.raw.get(tab_name, []))


def parse_transcript(text: str) -> list[dict[str, Any]]:
    """Transcripción exportada -> turnos [{"user", "at", "tools", "reply"}]."""
    parts = SECTION.split(text)
    turns: list[dict[str, Any]] = []
    for who, when, body in zip(parts[1::3], parts[2::3], parts[3::3]):
        plain = "\n".join(line for line in body.splitlines() if not line.startswith(">")).strip()
        tools = TOOL_CALL.findall(body)
        if who == "Persona":
            turns.append({"user": plain, "at": when.strip(), "tools": tools, "reply": ""})
        elif turns:
            turns[-1]["tools"] += tools
            turns[-1]["reply"] = (turns[-1]["reply"] + "\n\n" + plain).strip()
    return turns


def score(turn: dict[str, Any]) -> dict[str, Any]:
    """Señales automáticas de un turno. La lectura fina se hace leyendo la transcripción."""
    reply = turn["reply"]
    low = reply.lower()
    return {
        "herramientas": turn["tools"],
        "uso_herramientas": bool(turn["tools"]),
        "caracteres": len(reply),
        "con_cifras": bool(FIGURES.search(reply)),
        "portero": [p for p in GATEKEEPING if p in low],
        "pide_datos_a_la_persona": bool(ASKS_USER.search(reply)),
        **({"segundos": turn["seconds"]} if "seconds" in turn else {}),
    }


def summary(turns: list[dict[str, Any]]) -> dict[str, Any]:
    scores = [score(t) for t in turns]
    n = len(scores) or 1
    out = {
        "turnos": len(scores),
        "turnos_con_herramientas": sum(s["uso_herramientas"] for s in scores),
        "turnos_con_cifras": sum(s["con_cifras"] for s in scores),
        "turnos_de_portero": sum(bool(s["portero"]) for s in scores),
        "turnos_que_piden_datos": sum(s["pide_datos_a_la_persona"] for s in scores),
        "llamadas_a_herramientas": sum(len(s["herramientas"]) for s in scores),
        "caracteres_promedio": round(sum(s["caracteres"] for s in scores) / n),
    }
    if all("segundos" in s for s in scores) and scores:
        seconds = sorted(s["segundos"] for s in scores)
        out.update(segundos_mediana=seconds[len(seconds) // 2], segundos_maximo=seconds[-1],
                   turnos_sobre_25_s=sum(s > 25 for s in seconds))
    return out


async def replay(messages: list[str], name: str) -> tuple[list[dict[str, Any]], MemorySheets]:
    """Manda los mensajes al agente real en una conversación nueva. La Sheet vive en memoria."""
    state_dir = tempfile.mkdtemp(prefix="seo-benchmark-")
    settings = Settings(state_backend="json", local_state_dir=state_dir, agent_engine_id=None)
    sheets = MemorySheets(settings)
    from src.agent.subagents import AdkStructuredLLM, GenAIEmbedder

    orchestrator = SeoProgrammaticOrchestrator(AdkStructuredLLM(settings), GenAIEmbedder(settings), sheets=sheets,
                                               settings=settings)
    chat_agent.set_actions(SeoChatActions(SeoRunService(orchestrator=orchestrator, settings=settings)))
    conversation = ChatConversation(build_chat_agent(settings), InMemoryConversationStore(), settings)
    notices: list[str] = []

    async def notifier(text: str) -> None:
        notices.append(text)

    chat_agent.set_notifier(notifier)
    turns: list[dict[str, Any]] = []
    for i, message in enumerate(messages, 1):
        notices.clear()
        started = time.monotonic()
        try:
            reply = await asyncio.wait_for(conversation.run("spaces/BENCHMARK", message, name), TURN_TIMEOUT_S)
            tools = list(conversation.last_tool_calls)
        except Exception as e:  # noqa: BLE001 - un turno fallido también es un resultado
            reply, tools = f"[ERROR] {type(e).__name__}: {e}"[:600], []
        turn = {"user": message, "reply": reply, "tools": tools, "notices": list(notices),
                "seconds": round(time.monotonic() - started, 1)}
        turns.append(turn)
        print(f"\n[{i}/{len(messages)}] > {message[:160]}\n    {turn['seconds']} s · {', '.join(tools) or 'sin herramientas'}"
              f"\n{reply}", flush=True)
    return turns, sheets


def to_markdown(source: str, turns: list[dict[str, Any]], sheets: MemorySheets) -> str:
    lines = [f"# Benchmark: {source}", "", f"Corrida del {dt.datetime.now():%Y-%m-%d %H:%M}.", ""]  # noqa: DTZ005
    for i, turn in enumerate(turns, 1):
        lines += [f"## Turno {i}", "", f"**Persona:** {turn['user']}", "",
                  f"**Agente** ({turn['seconds']} s · {', '.join(turn['tools']) or 'sin herramientas'}):", ""]
        lines += [f"_{notice}_" for notice in turn["notices"]] + ([""] if turn["notices"] else [])
        lines += [turn["reply"], ""]
    lines += ["## Lo que quedó en la Sheet (en memoria)", ""]
    for tab, rows in sheets.raw.items():
        lines += [f"### {tab} ({max(len(rows) - 1, 0)} filas)", ""]
        lines += [" | ".join(str(c)[:300] for c in row) for row in rows[:12]] + [""]
    return "\n".join(lines)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("transcript", help="transcripción exportada (pruebas/<fecha>-<espacio>.md)")
    parser.add_argument("--extra", action="append", default=[], help="mensaje adicional al final (repetible)")
    parser.add_argument("--max-turns", type=int, default=0, help="solo los primeros N mensajes")
    parser.add_argument("--name", default="Ana", help="nombre de la persona")
    args = parser.parse_args()

    source = Path(args.transcript)
    original = parse_transcript(source.read_text())
    messages = [t["user"] for t in original][: args.max_turns or None] + args.extra
    turns, sheets = await replay(messages, args.name)

    out_dir = source.parent / "benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{dt.datetime.now():%Y-%m-%d-%H%M}-{source.stem}"  # noqa: DTZ005 - nombre de archivo local
    (out_dir / f"{stem}.md").write_text(to_markdown(source.name, turns, sheets))
    compared = original[: args.max_turns or None]
    report = {
        "original": {"resumen": summary(compared), "turnos": [score(t) for t in compared]},
        "nuevo": {"resumen": summary(turns), "turnos": [score(t) for t in turns]},
        "pestanas_sheet": {tab: max(len(rows) - 1, 0) for tab, rows in sheets.raw.items()},
    }
    (out_dir / f"{stem}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"\n=== ORIGINAL ===\n{json.dumps(report['original']['resumen'], ensure_ascii=False, indent=1)}")
    print(f"=== NUEVO ===\n{json.dumps(report['nuevo']['resumen'], ensure_ascii=False, indent=1)}")
    print(f"\nGuardado en {out_dir / stem}.md y .json")


if __name__ == "__main__":
    asyncio.run(main())
