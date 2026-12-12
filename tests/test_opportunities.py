"""Oportunidades de páginas nuevas, trabajo sin Sheet y descarte del historial viejo."""

import asyncio
import time

import pytest

from src.agent import chat_agent
from src.agent.chat_agent import ChatConversation, fresh_events
from src.agent.memory_manager import InMemoryConversationStore
from src.agent.orchestrator import McpSearchConsoleGateway, SearchConsoleError
from src.config import Settings
from src.tools.opportunities import generic_tokens, is_brand, page_opportunities
from src.tools.site_reader import _tokens
from tests.test_chat_agent import THREAD, actions, scripted_agent
from tests.test_chat_and_root_agent import SID, URL, EmptySheet

BASE = "https://libreriademo.cl"
PAGES = [
    {"url": f"{BASE}/collections/pediatria", "titulo": "Pediatría"},
    {"url": f"{BASE}/collections/cirugia", "titulo": "Cirugía"},
    {"url": f"{BASE}/collections/ciencias-basicas-e-histologia", "titulo": "Ciencias básicas e histología"},
    {"url": f"{BASE}/products/robbins-patologia-esencial", "titulo": ""},
    {"url": f"{BASE}/products/tratado-de-cirugia-pediatrica", "titulo": ""},
]


def q(query, impressions, position, page, clicks=0):
    return {"query": query, "impresiones": impressions, "clics": clicks, "posicion": position, "pagina": page}


QUERIES = [
    q("libros de pediatria", 900, 14.0, "/collections/pediatria"),          # tiene colección y rinde poco
    q("libros de cirugia", 500, 4.0, "/collections/cirugia"),                # tiene colección y rinde bien
    q("libros de biologia", 300, 7.6, "/collections/ciencias-basicas-e-histologia"),  # sin página
    q("libro biologia pdf", 60, 9.0, "/collections/ciencias-basicas-e-histologia"),   # mismo tema
    q("libros de fonoaudiologia", 120, 22.0, "/"),                           # sin página, llega a la portada
    q("cirugia infantil", 200, 39.0, "/products/tratado-de-cirugia-pediatrica"),      # producto parecido, muy abajo
    q("robbins patologia", 400, 5.9, "/products/robbins-patologia-esencial"),          # título de libro: ya tiene producto
    q("libros de genetica", 150, 2.0, "/"),                                  # sin página pero ya está arriba
    q("libros de inmunologia", 10, 30.0, "/"),                               # sin página, poca demanda
    q("libreriademo libros", 800, 1.0, "/"),                                 # marca
    q("nuevolibreriademo", 90, 7.0, "/"),                                    # marca pegada
    q("libros", 700, 30.0, "/"),                                             # solo la parte fija
]


# ------------------------------------------------------------------- motor ----

def test_generic_and_brand_tokens():
    sets = [_tokens(x["query"]) for x in QUERIES]
    assert generic_tokens(sets) == {"libro"}
    assert generic_tokens(sets[:3]) == set()  # con pocas búsquedas no hay parte fija
    brand = {"libreriademo"}
    assert is_brand({"libreriad"}, brand) and is_brand({"nuevolibreriademo"}, brand) and is_brand({"libretres"}, brand)
    assert not is_brand({"medicina", "libro"}, brand)
    assert is_brand({"telco"}, {"telco"}) and not is_brand({"telca"}, {"telco"})


def test_page_opportunities_separates_uncovered_themes():
    result = page_opportunities(QUERIES, PAGES, "libreriademo.cl")
    themes = {t["busqueda_principal"]: t for t in result["oportunidades"]}
    # Sin página propia, ordenadas por impresiones; las variantes del mismo tema se suman
    assert list(themes) == ["libros de biologia", "cirugia infantil", "libros de fonoaudiologia"]
    biologia = themes["libros de biologia"]
    assert biologia["impresiones"] == 360 and biologia["busquedas_parecidas"] == 1
    assert biologia["ejemplos"] == ["libro biologia pdf"]
    assert biologia["llega_hoy_a"] == "/collections/ciencias-basicas-e-histologia"
    assert biologia["posicion"] == pytest.approx(7.8, abs=0.1)
    assert result["parte_fija_de_las_busquedas"] == ["libro"]
    assert result["de_marca"] == 2 and result["sin_pagina_pero_ya_en_top_5"] == 1
    assert result["con_pagina_propia"] == 3  # pediatría, cirugía y el libro de Robbins
    # Las que ya tienen página y no llegan a la primera página de Google
    assert result["con_pagina_y_bajo_rendimiento"] == [
        {"busqueda": "libros de pediatria", "pagina": "/collections/pediatria", "posicion": 14.0,
         "impresiones": 900, "clics": 0}]


def test_page_opportunities_filter_limit_and_no_inventory():
    filtered = page_opportunities(QUERIES, PAGES, "libreriademo.cl", query_filter="Biología")
    assert [t["busqueda_principal"] for t in filtered["oportunidades"]] == ["libros de biologia"]
    assert filtered["busquedas_revisadas"] == 2
    low = page_opportunities(QUERIES, PAGES, "libreriademo.cl", min_impressions=5, limit=1)
    assert low["temas_sin_pagina"] == 4 and len(low["oportunidades"]) == 1
    # Sin inventario solo cuenta a dónde manda Google cada búsqueda
    blind = page_opportunities(QUERIES, [], "libreriademo.cl")
    names = [t["busqueda_principal"] for t in blind["oportunidades"]]
    assert "libros de biologia" in names and "libros de pediatria" not in names


# ---------------------------------------------------------------- acciones ----

class GscStub:
    def __init__(self, sites=None):
        self.calls = []
        self.sites = sites if sites is not None else [
            {"siteUrl": "https://libreriademo.cl/", "permissionLevel": "siteFullUser"},
            {"siteUrl": "sc-domain:telcodemo.cl", "permissionLevel": "siteRestrictedUser"},
            {"siteUrl": "https://www.telcodemo.cl/", "permissionLevel": "siteFullUser"},
            {"siteUrl": "https://a.multi.cl/", "permissionLevel": "siteFullUser"},
            {"siteUrl": "https://b.multi.cl/", "permissionLevel": "siteFullUser"},
        ]

    async def get_rows(self, site_url, start_date, end_date):
        self.calls.append((site_url, start_date, end_date))
        return [{"keys": [x["query"], f"{BASE}{x['pagina']}"], "clicks": x["clics"],
                 "impressions": x["impresiones"], "position": x["posicion"]} for x in QUERIES]

    async def list_sites(self):
        return self.sites


class ReaderStub:
    def __init__(self, fail=False):
        self.explored = []
        self.fail = fail

    async def explore(self, domain):
        self.explored.append(domain)
        if self.fail:
            raise RuntimeError("bloqueado")
        return {"base_url": f"https://{domain}", "plataforma": "shopify", "reglas_url": {"nota": "solo /collections"},
                "urls": [p["url"] for p in PAGES if "/products/" in p["url"]], "secciones": {},
                "colecciones": [p for p in PAGES if "/collections/" in p["url"]], "avisos": []}


class BriefSheet(EmptySheet):
    """Sheet en blanco que devuelve el Brief que se le haya escrito."""

    async def read_parameters_and_brief(self, spreadsheet_id):
        rows = self.raw.get("Brief") or []
        return {"parameters": {}, "raw_parameters": {},
                "brief": {r[0]: r[1] for r in rows[1:] if len(r) > 1 and r[1] not in (None, "")}}


def site_actions(tmp_path, reader=None):
    act, sheets = actions(tmp_path, sheets=BriefSheet())
    act.orch.search_console = GscStub()
    act.reader = reader or ReaderStub()
    return act, sheets


async def test_use_site_picks_the_search_console_property(tmp_path):
    act, _ = site_actions(tmp_path)
    assert await act.use_site("libreriademo.cl") == {
        "ok": True, "sitio": "https://libreriademo.cl/", "dominio": "libreriademo.cl", "search_console": True}
    assert (await act.use_site("https://www.telcodemo.cl/"))["sitio"] == "https://www.telcodemo.cl/"  # la exacta
    assert (await act.use_site("telcodemo.cl"))["sitio"] == "sc-domain:telcodemo.cl"  # la de dominio
    several = await act.use_site("multi.cl")
    assert several["ok"] is False and several["propiedades"] == ["https://a.multi.cl/", "https://b.multi.cl/"]
    unknown = await act.use_site("sinacceso.cl")  # sin Search Console igual se puede recorrer el sitio
    assert unknown["ok"] and unknown["search_console"] is False and unknown["sitio"] == "https://sinacceso.cl/"
    assert (await act.use_site(" "))["ok"] is False


async def test_find_opportunities_without_sheet_explores_once(tmp_path):
    act, sheets = site_actions(tmp_path)
    result = await act.find_opportunities(None, site="https://libreriademo.cl/")
    assert result["ok"] and result["sitio"] == "https://libreriademo.cl/"
    assert result["periodo"] == "2026-07-14 a 2026-10-11"  # 90 días hasta 3 días antes de «hoy»
    assert result["paginas_del_sitio_revisadas"] == len(PAGES)
    assert [t["busqueda_principal"] for t in result["oportunidades"]][0] == "libros de biologia"
    await act.find_opportunities(None, site="https://libreriademo.cl/", query_filter="fono")
    assert act.reader.explored == ["libreriademo.cl"]  # el inventario quedó guardado por dominio
    assert sheets.raw == {}  # nada se escribió en ninguna Sheet


async def test_find_opportunities_survives_an_unreadable_site_and_needs_a_site(tmp_path):
    act, _ = site_actions(tmp_path, reader=ReaderStub(fail=True))
    result = await act.find_opportunities(None, site="libreriademo.cl")
    assert result["ok"] and result["paginas_del_sitio_revisadas"] == 0 and "No pude recorrer" in result["avisos"][0]
    missing = await act.find_opportunities(None)
    assert missing["ok"] is False and "sitio" in missing["error"]


async def test_read_only_tools_work_with_a_site_and_no_sheet(tmp_path):
    act, _ = site_actions(tmp_path)
    site = "https://libreriademo.cl/"
    report = await act.search_console(None, days=28, order="impresiones", site=site)
    assert report["ok"] and report["sitio"] == site and report["filas"][0]["query"] == "libros de pediatria"
    assert (await act.site_snapshot(None, site=site))["ok"]
    explored = await act.explore_site(None, site=site)
    assert explored["ok"] and explored["plataforma"] == "shopify"
    overview = await act.site_overview(site)
    assert overview["sheet"] is False and overview["sitio_explorado"]["colecciones"] == 3


async def test_connecting_a_sheet_later_inherits_site_and_inventory(tmp_path):
    act, sheets = site_actions(tmp_path)
    site = "https://libreriademo.cl/"
    await act.explore_site(None, site=site)
    await act.use_sheet(URL)
    linked = await act.link_site(SID, site)
    assert linked == {"sitio_guardado": site}
    assert {r[0]: r[1] for r in sheets.raw["Brief"][1:]}["sitio"] == site
    overview = await act.overview(SID, THREAD)
    assert overview["sitio_explorado"]["colecciones"] == 3  # no hay que recorrer el sitio otra vez
    assert act.reader.explored == ["libreriademo.cl"]
    assert await act.link_site(SID, "https://otro.cl/") == {}  # el Brief ya tiene sitio: no se pisa


# ------------------------------------------------------------ conversación ----

@pytest.fixture
def site_chat(tmp_path):
    act, sheets = site_actions(tmp_path)
    chat_agent.set_actions(act)
    yield act, sheets
    chat_agent.set_actions(None)


async def test_conversation_answers_with_data_before_any_sheet(site_chat):
    _, sheets = site_chat
    store = InMemoryConversationStore()
    agent, llm = scripted_agent([
        ("use_site", {"dominio": "libreriademo.cl"}),
        ("find_opportunities", {}),
        "Encontré 3 temas sin página.",
        ("set_keywords", {"keywords": "libros de biologia"}),
        "Para guardarlas necesito una Sheet.",
        ("use_sheet", {"sheet_url": URL}),
        "Listo, Sheet conectada.",
    ])
    conversation = ChatConversation(agent, store, Settings())
    assert await conversation.run(THREAD, "qué URLs nuevas puedo crear en libreriademo.cl") == "Encontré 3 temas sin página."
    assert conversation.last_tool_calls == ["use_site", "find_opportunities"]
    state = (await store.load(THREAD))["state"]
    assert state["site_url"] == "https://libreriademo.cl/" and "sheet_id" not in state
    assert "Sitio de esta conversación: https://libreriademo.cl/" in str(llm.requests[-1].config.system_instruction)

    # Guardar sí pide Sheet; al conectarla hereda el sitio de la conversación
    await conversation.run(THREAD, "guarda la primera")
    await conversation.run(THREAD, URL)
    assert {r[0]: r[1] for r in sheets.raw["Brief"][1:]}["sitio"] == "https://libreriademo.cl/"
    history = str((await store.load(THREAD))["events"])
    assert "libros de biologia" in history and "Para guardar o crear hace falta una Google Sheet" in history


def test_fresh_events_discards_only_stale_history():
    now = 1_800_000_000.0
    recent = [{"author": "user", "timestamp": now - 3600}, {"author": "seo", "timestamp": now - 3500}]
    old = [{"author": "user", "timestamp": now - 11 * 86400}, {"author": "seo", "timestamp": now - 11 * 86400 + 5}]
    assert fresh_events(recent, 3, now) == (recent, None)
    events, discarded = fresh_events(old, 3, now)
    assert events == [] and discarded == "2027-01-04"
    assert fresh_events(old, 0, now) == (old, None)  # 0 = nunca descartar
    assert fresh_events([], 3, now) == ([], None)
    assert fresh_events([{"author": "user"}], 3, now) == ([{"author": "user"}], None)  # sin fecha no se toca


async def test_stale_conversation_restarts_clean_but_keeps_state(site_chat):
    store = InMemoryConversationStore()
    agent, _ = scripted_agent([("use_site", {"dominio": "libreriademo.cl"}),
                               "No podíamos avanzar porque nos faltaban datos."])
    await ChatConversation(agent, store, Settings()).run(THREAD, "crea páginas por ciudad", "Ana")
    saved = await store.load(THREAD)
    for event in saved["events"]:  # la conversación quedó hace 11 días
        event["timestamp"] = time.time() - 11 * 86400
    await store.save(THREAD, saved)

    agent, llm = scripted_agent(["Hola, ¿en qué te ayudo?"])
    assert await ChatConversation(agent, store, Settings()).run(THREAD, "hola", "Ana") == "Hola, ¿en qué te ayudo?"
    seen = " ".join(p.text or "" for c in llm.requests[-1].contents for p in c.parts)
    assert "faltaban datos" not in seen and "crea páginas por ciudad" not in seen and "hola" in seen
    instruction = str(llm.requests[-1].config.system_instruction)
    assert "La conversación anterior con esta persona fue el" in instruction
    assert "Sitio de esta conversación: https://libreriademo.cl/" in instruction  # el estado se conserva
    after = await store.load(THREAD)
    assert len(after["events"]) == 2 and after["state"]["sesion_anterior"]

    # Dentro del plazo el historial sigue completo
    agent, llm = scripted_agent(["Claro."])
    await ChatConversation(agent, store, Settings()).run(THREAD, "sigamos", "Ana")
    seen = " ".join(p.text or "" for c in llm.requests[-1].contents for p in c.parts)
    assert "Hola, ¿en qué te ayudo?" in seen


# ------------------------------------------------ caché de Search Console ----

class CountingGateway(McpSearchConsoleGateway):
    def __init__(self, fail: bool = False):
        super().__init__(Settings(state_backend="json"))
        self.calls: list[tuple[str, str, str]] = []
        self.fail = fail

    async def _get_rows(self, site_url, start_date, end_date):
        self.calls.append((site_url, start_date, end_date))
        await asyncio.sleep(0)
        if self.fail:
            raise RuntimeError("caído")
        return [{"keys": ["q", "/p"], "clicks": 1, "impressions": 2, "position": 3}]


async def test_search_console_rows_are_downloaded_once_per_period():
    gateway = CountingGateway()
    first, second = await asyncio.gather(gateway.get_rows("s", "2026-01-01", "2026-01-28"),
                                         gateway.get_rows("s", "2026-01-01", "2026-01-28"))
    await gateway.get_rows("s", "2026-01-01", "2026-01-28")
    assert first == second and len(gateway.calls) == 1
    await gateway.get_rows("s", "2026-02-01", "2026-02-28")
    assert len(gateway.calls) == 2


async def test_search_console_cache_expires_and_does_not_keep_errors(monkeypatch):
    gateway = CountingGateway()
    await gateway.get_rows("s", "a", "b")
    monkeypatch.setattr(McpSearchConsoleGateway, "CACHE_TTL_S", -1)
    await gateway.get_rows("s", "a", "b")
    assert len(gateway.calls) == 2

    broken = CountingGateway(fail=True)
    for _ in range(2):
        with pytest.raises(SearchConsoleError):
            await broken.get_rows("s", "a", "b")
    assert len(broken.calls) == 2
