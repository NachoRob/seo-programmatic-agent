"""Copia la memoria por cliente de Firestore (`seo_client_memory`) al Memory Bank de Vertex AI.

    SEO_AGENT_AGENT_ENGINE_ID=<id> uv run python -m scripts.migrate_memory

Se puede repetir: cada hecho lleva un ID derivado de su texto y no se duplica.
Firestore queda intacto (es el respaldo si se quita `SEO_AGENT_AGENT_ENGINE_ID`).
"""

from __future__ import annotations

import asyncio

from src.agent.memory_manager import VertexMemoryBankStore, firestore_client
from src.config import get_settings


async def main() -> None:
    settings = get_settings()
    if not settings.agent_engine_id:
        raise SystemExit("Falta SEO_AGENT_AGENT_ENGINE_ID.")
    bank = VertexMemoryBankStore(settings.vertex_project_id, settings.location, settings.agent_engine_id)
    async for doc in firestore_client(settings).collection("seo_client_memory").stream():
        facts = doc.to_dict().get("facts", [])
        await bank.remember(doc.id, facts)
        print(f"{doc.id}: {len(facts)} en Firestore, {len(await bank.recall(doc.id, 'reglas del cliente'))} en Memory Bank")


if __name__ == "__main__":
    asyncio.run(main())
