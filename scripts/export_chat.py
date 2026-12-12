"""Exporta una conversación de Google Chat con el agente (Firestore `seo_chats`) a Markdown.

Uso:
    uv run python scripts/export_chat.py                      # lista las conversaciones recientes
    uv run python scripts/export_chat.py spaces/AAAAxxxxxxx   # exporta a pruebas/<fecha>-<espacio>.md
    uv run python scripts/export_chat.py spaces/X -o archivo.md

Incluye los mensajes de la persona, las respuestas del agente y cada llamada a herramienta con
su respuesta (recortada), para revisar cómo se usa el agente y dónde se equivoca.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent.memory_manager import _unpack, firestore_client
from src.config import Settings

TOOL_RESPONSE_CHARS = 1500


def _time(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def to_markdown(conversation_id: str, data: dict) -> str:
    """Conversación guardada -> Markdown legible."""
    state = data.get("state") or {}
    lines = [f"# Conversación {conversation_id}", ""]
    if name := state.get("user_display_name"):
        lines.append(f"- Persona: {name}")
    if sheet := state.get("sheet_id"):
        lines.append(f"- Sheet: https://docs.google.com/spreadsheets/d/{sheet}/edit")
    lines.append("")
    for event in data.get("events") or []:
        author = "Persona" if event.get("author") == "user" else "Agente"
        when = _time(event["timestamp"]) if event.get("timestamp") else ""
        for part in (event.get("content") or {}).get("parts") or []:
            if part.get("text"):
                lines += [f"### {author} · {when}", "", part["text"].strip(), ""]
            if call := part.get("function_call"):
                args = json.dumps(call.get("args") or {}, ensure_ascii=False)
                lines += [f"> 🔧 `{call['name']}` {args}", ""]
            if resp := part.get("function_response"):
                body = json.dumps(resp.get("response"), ensure_ascii=False)
                cut = "…" if len(body) > TOOL_RESPONSE_CHARS else ""
                lines += [f"> ↩️ `{resp['name']}`: `{body[:TOOL_RESPONSE_CHARS]}{cut}`", ""]
    return "\n".join(lines)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("conversation_id", nargs="?", help="ej. spaces/AAAAxxxxxxx")
    parser.add_argument("-o", "--output", help="archivo de salida (por defecto pruebas/<fecha>-<espacio>.md)")
    args = parser.parse_args()

    collection = firestore_client(Settings()).collection("seo_chats")
    if not args.conversation_id:
        async for doc in collection.order_by("updated_at", direction="DESCENDING").limit(15).stream():
            d = doc.to_dict()
            name = (_unpack(d["data"]).get("state") or {}).get("user_display_name", "")
            print(f"{d['updated_at']:%Y-%m-%d %H:%M}  {d['conversation_id']}  {name}")
        return

    snapshot = None
    async for doc in collection.where("conversation_id", "==", args.conversation_id).limit(1).stream():
        snapshot = doc
    if snapshot is None:
        sys.exit(f"No encontré la conversación {args.conversation_id}")
    record = snapshot.to_dict()
    text = to_markdown(args.conversation_id, _unpack(record["data"]))
    out = Path(args.output or f"pruebas/{record['updated_at']:%Y-%m-%d}-{args.conversation_id.split('/')[-1]}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"Guardada en {out}")


if __name__ == "__main__":
    asyncio.run(main())
