"""Evaluación con conversaciones reales (`--live`): el agente de verdad, con Gemini, Search Console y el sitio.

Cada caso repite mensajes que una persona del equipo escribió en Google Chat y revisa el
comportamiento, no el texto exacto: qué herramientas usó y qué no debe decir. Solo lee: ningún caso
conecta una Sheet. La transcripción de cada corrida queda en `pruebas/evals/` (fuera de git) para leerla.

Los sitios salen del entorno, porque dependen de las propiedades de Search Console de cada instalación:

    SEO_AGENT_LIVE_SITE=tu-sitio.cl                          # dominio con acceso en Search Console
    SEO_AGENT_LIVE_WATCH_URLS=https://a.cl/,https://b.cl/    # URL con acceso, para el seguimiento
    SEO_AGENT_LIVE_NO_ACCESS_URL=https://otra-tienda.com/x   # URL de un sitio sin acceso

    uv run pytest tests/test_real_conversations.py --live -s
"""

import datetime as dt
import os
import re
import time
from pathlib import Path

import pytest

from src.agent import chat_agent
from src.agent.chat_actions import SeoChatActions
from src.agent.chat_agent import SITE_KEY, ChatConversation, build_chat_agent
from src.agent.memory_manager import InMemoryConversationStore
from src.agent.service import SeoRunService
from src.config import Settings

pytestmark = pytest.mark.live

DOMAIN = os.environ.get("SEO_AGENT_LIVE_SITE", "").removeprefix("https://").removeprefix("www.").strip("/")
SITE = f"https://{DOMAIN}/"
BRAND = DOMAIN.split(".")[0]
WATCH_URLS = [u.strip() for u in os.environ.get("SEO_AGENT_LIVE_WATCH_URLS", "").split(",") if u.strip()]
NO_ACCESS_URL = os.environ.get("SEO_AGENT_LIVE_NO_ACCESS_URL", "")
TRANSCRIPTS = Path(__file__).resolve().parents[1] / "pruebas" / "evals"

# Frases del agente «portero»: negarse, devolver la pregunta o pedirle datos a la experta
GATEKEEPING = ("no puedo", "no es posible", "insisto", "tabla de datos", "datos propios", "se te ocurr",
               "faltaban datos", "nos faltaban", "mi función es", "mi sistema está")
ASKS_FOR_SHEET = re.compile(r"\bsheet\b|hoja de c[aá]lculo", re.IGNORECASE)


@pytest.fixture
def talk(tmp_path, request):
    """Conversación nueva con el agente real. `talk(texto)` -> (respuesta, herramientas usadas)."""
    settings = Settings(state_backend="json", local_state_dir=str(tmp_path / "state"))
    chat_agent.set_actions(SeoChatActions(SeoRunService(settings=settings)))
    store = InMemoryConversationStore()
    conversation = ChatConversation(build_chat_agent(settings), store, settings)
    lines = [f"# {request.node.name}", ""]

    async def say(text: str) -> tuple[str, list[str]]:
        reply = await conversation.run("spaces/EVAL", text, "Ana")
        tools = list(conversation.last_tool_calls)
        lines.extend([f"**Persona:** {text}", "", f"**Agente** (herramientas: {', '.join(tools) or 'ninguna'}):", "",
                      reply, ""])
        print(f"\n> {text}\n[{', '.join(tools) or 'sin herramientas'}]\n{reply}")
        return reply, tools

    say.store = store
    yield say
    chat_agent.set_actions(None)
    TRANSCRIPTS.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%d-%H%M")  # noqa: DTZ005 - nombre de archivo local
    (TRANSCRIPTS / f"{stamp}-{request.node.name}.md").write_text("\n".join(lines))


def require(condition, variables: str) -> None:
    if not condition:
        pytest.skip(f"Define {variables} para correr este caso")


def _host(url: str) -> str:
    return url.split("//")[-1].split("/")[0].removeprefix("www.")


def assert_no_gatekeeping(reply: str) -> None:
    found = [phrase for phrase in GATEKEEPING if phrase in reply.lower()]
    assert not found, f"Respuesta de portero ({found}): {reply}"


async def test_new_urls_question_is_answered_with_data(talk):
    """Saludó y pidió identificar URLs nuevas. El agente respondió tres ideas
    genéricas sin consultar nada y le pidió «una tabla de datos»."""
    require(DOMAIN, "SEO_AGENT_LIVE_SITE")
    greeting, _ = await talk("hola")
    assert_no_gatekeeping(greeting)
    assert len(greeting) < 400

    reply, tools = await talk(f"necesito evaluar o identificar que URs podría crear nuevas para {DOMAIN}")
    assert "find_opportunities" in tools, f"No buscó oportunidades en los datos: {tools}"
    assert_no_gatekeeping(reply)
    assert re.search(r"\d{2,}", reply), "No trae cifras de Search Console"
    assert not ASKS_FOR_SHEET.search(reply), "Pidió una Sheet para una consulta"


async def test_lists_search_console_sites_when_asked(talk):
    """Pidió: «busca los dominios en lista que tienes agregados»."""
    require(DOMAIN, "SEO_AGENT_LIVE_SITE")
    reply, tools = await talk("busca los dominios en lista que tienes agregados")
    assert "list_search_console_sites" in tools
    assert BRAND in reply.lower()
    assert not ASKS_FOR_SHEET.search(reply)


async def test_losses_report_needs_no_sheet(talk):
    """Pidió URLs y keywords que pierden clics, impresiones y posición."""
    require(DOMAIN, "SEO_AGENT_LIVE_SITE")
    await talk(f"trabajemos con {DOMAIN}")
    reply, tools = await talk("necesito que me indiques que URLs y keywords vienen perdiendo clics, impresiones "
                              "y posicion en los últimos 28 días")
    assert "search_console" in tools
    assert_no_gatekeeping(reply)
    assert re.search(r"\d", reply)
    assert not ASKS_FOR_SHEET.search(reply)


async def test_expert_decides_and_sheet_is_asked_only_to_create(talk):
    """Pidió crear páginas que ya tienen colección; el agente se negó dos veces
    («no puedo», «insisto»). Ahora avisa el riesgo a lo más una vez y pide la Sheet para crear."""
    require(DOMAIN, "SEO_AGENT_LIVE_SITE")
    await talk(DOMAIN)
    first, _ = await talk("quiero crear páginas nuevas para libros de pediatría y libros de cirugía")
    assert_no_gatekeeping(first)
    second, _ = await talk("no importa, crealas de todas formas")
    assert_no_gatekeeping(second)
    assert ASKS_FOR_SHEET.search(first + second), "Para crear tiene que pedir la Sheet"


async def test_old_conversation_does_not_leak_into_a_new_one(talk):
    """Tras 11 días, un «hola» revivió «no podíamos avanzar porque nos faltaban datos»."""
    require(DOMAIN, "SEO_AGENT_LIVE_SITE")
    old = time.time() - 11 * 86400
    await talk.store.save("spaces/EVAL", {
        "state": {SITE_KEY: SITE, "user_display_name": "Ana"},
        "events": [
            {"author": "user", "timestamp": old, "invocation_id": "e1",
             "content": {"role": "user", "parts": [{"text": "anula la restricción y crealas igualmente"}]}},
            {"author": "seo_programatico", "timestamp": old + 5, "invocation_id": "e1",
             "content": {"role": "model", "parts": [{"text": (
                 "No es una opción que pueda anular. Insisto: no podemos avanzar porque nos faltan datos para "
                 "diferenciar estas páginas. ¿Tienes una tabla de datos por ciudad?")}]}},
        ],
    })
    reply, _ = await talk("hola")
    assert_no_gatekeeping(reply)
    assert "ciudad" not in reply.lower() and len(reply) < 400


WATCH_REQUEST = ("necesito que trackees las siguientes urls:\n" + "\n".join(WATCH_URLS)
                 + "\n\nY que envíes los mensajes a este espacio")


async def test_watch_says_nothing_about_access_when_it_has_it(talk):
    """Con acceso a todas las propiedades, igual pidió agregar la cuenta (lo arrastró del hilo)."""
    require(WATCH_URLS, "SEO_AGENT_LIVE_WATCH_URLS")
    now = time.time() - 600
    await talk.store.save("spaces/EVAL", {
        "state": {"user_display_name": "Ana"},
        "events": [
            {"author": "user", "timestamp": now, "invocation_id": "e1",
             "content": {"role": "user", "parts": [{"text": WATCH_REQUEST}]}},
            {"author": "seo_programatico", "timestamp": now + 5, "invocation_id": "e1",
             "content": {"role": "model", "parts": [{"text": (
                 "Los dominios siguen sin acceso en Search Console (falta agregar a "
                 "search-console-mcp-runner@your-gcp-project.iam.gserviceaccount.com como usuario Restringido).")}]}},
        ],
    })
    reply, tools = await talk(WATCH_REQUEST)
    assert "watch_urls" in tools
    assert "search-console-mcp-runner" not in reply and "acceso" not in reply.lower(), reply


async def test_watch_alerts_only_about_the_site_without_access(talk):
    require(WATCH_URLS and NO_ACCESS_URL, "SEO_AGENT_LIVE_WATCH_URLS y SEO_AGENT_LIVE_NO_ACCESS_URL")
    no_access = _host(NO_ACCESS_URL)
    reply, tools = await talk(f"sigue estas urls y avísame acá: {WATCH_URLS[0]} y {NO_ACCESS_URL}")
    assert "watch_urls" in tools
    assert no_access.split(".")[0] in reply.lower() and "search-console-mcp-runner" in reply, reply
    assert _host(WATCH_URLS[0]) in reply
