"""Agente conversacional: acciones sobre la Sheet, formato de Chat e historial por conversación."""

import pytest
from google.adk.agents import Agent
from google.adk.models import BaseLlm, LlmResponse
from google.genai import types

from src.agent import chat_agent
from src.agent.chat_actions import SeoChatActions, parse_keywords, parse_table
from src.agent.chat_agent import ChatConversation, split_chat_text, to_chat_text
from src.agent.memory_manager import InMemoryConversationStore
from src.agent.orchestrator import RunState
from src.config import Settings
from src.tools.site_reader import url_rules
from tests.test_chat_and_root_agent import (
    SA,
    SID,
    URL,
    AnySheet,
    EmptySheet,
    make_service,
)

THREAD = "spaces/AAA/threads/T1"


def actions(tmp_path, sheets=None):
    service, sheets = make_service(tmp_path, sheets=sheets)
    return SeoChatActions(service), sheets


# ------------------------------------------------------------------ parsers ----

def test_parse_keywords_plain_bullets_and_columns():
    text = "- seguro auto temuco | 150 | 20 | transaccional\n• seguro auto santiago\t1.600\n3. seguro auto talca"
    assert parse_keywords(text) == [
        {"keyword": "seguro auto temuco", "search_volume": 150, "difficulty": 20, "intent": "transaccional"},
        {"keyword": "seguro auto santiago", "search_volume": 1600},
        {"keyword": "seguro auto talca"},
    ]


def test_parse_keywords_with_header_and_markdown_table():
    text = "| Keyword | Volumen | KD |\n|---|---|---|\n| libros de pediatría | 320 | 22 |\n| libros de cardiología | 1,600 | 30 |"
    assert parse_keywords(text) == [
        {"keyword": "libros de pediatría", "search_volume": 320, "difficulty": 22},
        {"keyword": "libros de cardiología", "search_volume": 1600, "difficulty": 30},
    ]


def test_parse_table_from_sheets_copy_and_csv():
    tsv = "comuna\tplanes\tvelocidad_max\nMaipú\t4\t940 Mbps\nÑuñoa\t5\t1 Gbps"
    assert parse_table(tsv) == [{"comuna": "Maipú", "planes": 4, "velocidad_max": "940 Mbps"},
                                {"comuna": "Ñuñoa", "planes": 5, "velocidad_max": "1 Gbps"}]
    assert parse_table("ciudad,precio\nTemuco,\"$10.990\"") == [{"ciudad": "Temuco", "precio": "$10.990"}]
    assert parse_table("solo encabezado") == []


# ------------------------------------------------------------------ acciones ----

async def test_use_sheet_creates_missing_tabs_without_example_columns(tmp_path):
    act, sheets = actions(tmp_path, sheets=EmptySheet())
    result = await act.use_sheet(URL)
    assert result == {"ok": True, "sheet_id": SID, "sheet_url": f"https://docs.google.com/spreadsheets/d/{SID}/edit"}
    assert {"Brief", "Semillas", "Parámetros", "Datos propios"} <= set(sheets.raw)
    assert sheets.raw["Datos propios"] == [[]]  # sin columnas de ejemplo que confundan
    assert (await act.use_sheet("no es una sheet"))["ok"] is False


async def test_set_client_updates_brief_rows(tmp_path):
    act, sheets = actions(tmp_path, sheets=EmptySheet())
    await act.use_sheet(URL)
    result = await act.set_client(SID, {"cliente": "Telco Demo", "sitio": "telcodemo.cl", "trato": "de usted",
                                        "pais": ""})
    assert result == {"ok": True, "guardado": {"cliente": "Telco Demo", "sitio": "https://telcodemo.cl/",
                                               "trato": "usted"}}
    brief = {r[0]: r[1] for r in sheets.raw["Brief"][1:]}
    assert brief["cliente"] == "Telco Demo" and brief["sitio"] == "https://telcodemo.cl/" and brief["pais"] == "Chile"
    bad = await act.set_client(SID, {"tipo_schema": "Producto raro"})
    assert bad["ok"] is False and "Service" in bad["error"]


async def test_set_keywords_replace_add_remove(tmp_path):
    act, sheets = actions(tmp_path, sheets=EmptySheet())
    assert (await act.set_keywords(SID, "seguro auto temuco | 150\nseguro auto talca", "reemplazar", "cliente"))["total"] == 2
    added = await act.set_keywords(SID, "Seguro Auto Temuco | 180\nseguro auto arica", "agregar")
    assert added == {"ok": True, "total": 3, "recibidas": 2, "con_volumen": 1}
    rows = sheets.raw["Semillas"]
    assert rows[0] == ["keyword", "fuente", "volumen", "dificultad", "intencion"]
    assert ["Seguro Auto Temuco", "cliente", 180, "", ""] in rows
    removed = await act.set_keywords(SID, "seguro auto talca", "quitar")
    assert removed["total"] == 2 and all(r[0] != "seguro auto talca" for r in sheets.raw["Semillas"])
    assert (await act.set_keywords(SID, "  \n ", "agregar"))["ok"] is False


async def test_set_own_data_replace_and_add(tmp_path):
    act, sheets = actions(tmp_path, sheets=EmptySheet())
    await act.set_own_data(SID, "ciudad\tprecio_desde\nTemuco\t$10.990", "reemplazar")
    result = await act.set_own_data(SID, "ciudad\ttalleres\nTalca\t5", "agregar")
    assert result == {"ok": True, "filas": 2, "columnas": ["ciudad", "precio_desde", "talleres"]}
    assert sheets.raw["Datos propios"][2] == ["Talca", "", 5]
    replaced = await act.set_own_data(SID, "ciudad\tprecio_desde\nArica\t$9.990", "reemplazar")
    assert replaced == {"ok": True, "filas": 1, "columnas": ["ciudad", "precio_desde"], "filas_anteriores_borradas": 2}


async def test_site_snapshot_summarizes_search_console(tmp_path):
    act, _ = actions(tmp_path)
    snap = await act.site_snapshot(SID)
    assert snap["ok"] and snap["sitio"] == "https://www.acme.cl/" and snap["busquedas_distintas"] == 2
    assert snap["top_por_clics"][0]["query"] == "acme seguros"
    assert snap["secciones"] == {"seguros": 1, "(inicio)": 1}
    assert snap["periodo"] == "2026-09-14 a 2026-10-11"


async def test_search_console_sites_filters_and_suggests(tmp_path):
    act, _ = actions(tmp_path)
    med = await act.search_console_sites("www.LibreriaDemo.cl")
    assert med == {"ok": True, "propiedades": [{"sitio": "https://libreriademo.cl/", "acceso": "completo"}],
                   "total": 1, "sugerida": "https://libreriademo.cl/"}
    telco = await act.search_console_sites("sc-domain:telcodemo.cl")
    assert telco["total"] == 3 and telco["sugerida"] == "sc-domain:telcodemo.cl"  # la de dominio cubre todo
    assert {"sitio": "sc-domain:telcodemo.cl", "acceso": "restringido"} in telco["propiedades"]
    acme = await act.search_console_sites("acme.cl")  # sin verificar = sin datos
    assert acme["total"] == 0 and acme["sugerida"] is None and "search-console-mcp-runner@" in acme["que_hacer"]
    assert (await act.search_console_sites())["total"] == 4


async def test_conversational_flow_with_rewinds(tmp_path):
    act, sheets = actions(tmp_path)
    report = await act.analyze_keywords(SID, THREAD)
    assert report["ok"] and report["totales"] == {"nuevas": 4, "ya_tienen_pagina": 1, "descartadas": 2}
    assert report["ya_tienen_pagina"] == [{"keyword": "seguro de auto", "volumen": 5000, "pagina_actual": "/seguros/auto",
                                           "posicion": 3.2}]
    assert report["grupos"][0]["dato_que_cambia"] and "paginas_posibles" not in report["grupos"][0]
    assert report["pestanas"] == ["Keywords", "Descartados"]
    assert "optimize_existing" not in str(report) and "coverage_status" not in str(report)

    # Elegir conversando: el agente marca Aprobado en la Sheet por la persona
    plan = await act.plan_urls(SID, THREAD, ["Seguro auto Santiago"], ["seguro auto temuco"], "sin cobertura")
    assert plan["ok"] and plan["total_urls"] == 1 and plan["urls"][0]["keyword"] == "seguro auto santiago"
    decisions = {r["keyword"]: (r["Aprobado"], r["Motivo rechazo"]) for r in sheets.tabs["Keywords"]}
    assert decisions["seguro auto santiago"] == (True, "") and decisions["seguro auto temuco"] == (False, "sin cobertura")

    # Cambiar la selección rehace el plan (volver atrás sin reiniciar)
    replan = await act.plan_urls(SID, THREAD, None, ["seguro auto temuco"], "")
    assert replan["ok"] and replan["total_urls"] >= 1
    assert (await act.overview(SID, THREAD))["paso_actual"] == "plan de URLs listo, falta elegir cuáles generar"

    done = await act.generate_content(SID, THREAD, ["u001"], [], "")
    assert done["ok"] and done["generadas"] == 1 and done["aprobadas_por_el_juez"] == 1
    page = await act.page_detail(SID, "u001")
    assert page["ok"] and page["title"] and page["h1"]

    # Regenerar después de terminar también funciona
    again = await act.generate_content(SID, THREAD, None, [], "")
    assert again["ok"]
    assert (await act.page_detail(SID, "U999"))["ok"] is False


async def test_plan_without_new_keywords_explains(tmp_path):
    class OnlyCovered(AnySheet):
        def __init__(self):
            super().__init__()
            self.tabs["Semillas"] = [{"Keyword": "seguro de auto", "Volumen": 5000}]

    act, _ = actions(tmp_path, sheets=OnlyCovered())
    report = await act.analyze_keywords(SID, THREAD)
    assert report["totales"]["nuevas"] == 0
    result = await act.plan_urls(SID, THREAD, None, [], "")
    assert result["ok"] is False and "variantes" in result["que_hacer"]


async def test_unknown_keywords_are_reported(tmp_path):
    act, _ = actions(tmp_path)
    await act.analyze_keywords(SID, THREAD)
    result = await act.plan_urls(SID, THREAD, ["seguro de mascotas en marte"], [], "")
    assert result["ok"] is False and result["no_encontradas"] == ["seguro de mascotas en marte"]
    assert "seguro auto santiago" in result["nuevas_disponibles"]


async def test_errors_are_explained_for_chat(tmp_path):
    from tests.test_chat_and_root_agent import Forbidden

    act, _ = actions(tmp_path, sheets=Forbidden())
    result = await act.use_sheet(URL)
    assert result["ok"] is False and result["error"] == "No tengo acceso a la Sheet." and SA in result["que_hacer"]
    assert "Avanzar" not in str(result) and "TRUE" not in str(result)


# ------------------------------------------------------------- formato ----

def test_to_chat_text_converts_markdown():
    md = "## Resultado\n**12 keywords** sirven, ver [la Sheet](https://docs.google.com/x)\n* una\n- dos\n\n\n| a | b |\n|---|---|\n| 1 | 2 |"
    assert to_chat_text(md) == ("*Resultado*\n*12 keywords* sirven, ver <https://docs.google.com/x|la Sheet>\n• una\n"
                                "• dos\n\n• a · b\n• 1 · 2")


def test_to_chat_text_drops_tab_ids_from_sheet_links():
    sheet = "https://docs.google.com/spreadsheets/d/abc-123/edit"
    assert to_chat_text(f"en la <{sheet}#gid=1588667688|pestaña Keywords>") == f"en la <{sheet}|pestaña Keywords>"
    assert to_chat_text(f"[Sheet]({sheet}?gid=0#gid=0)") == f"<{sheet}|Sheet>"
    assert to_chat_text("*ya en formato Chat*") == "*ya en formato Chat*"


def test_split_chat_text_respects_limit():
    text = "\n".join("x" * 50 for _ in range(10))
    chunks = split_chat_text(text, limit=120)
    assert all(len(c) <= 120 for c in chunks) and "".join(chunks).replace("\n", "") == text.replace("\n", "")
    assert split_chat_text("y" * 250, limit=100) == ["y" * 100, "y" * 100, "y" * 50]


# --------------------------------------------------------- conversación ----

class ScriptedLlm(BaseLlm):
    """Modelo falso: cada llamada devuelve la siguiente respuesta del guion."""

    script: list = []
    requests: list = []

    async def generate_content_async(self, llm_request, stream=False):
        self.requests.append(llm_request)
        step = self.script.pop(0)
        if isinstance(step, tuple):
            name, args = step
            part = types.Part(function_call=types.FunctionCall(name=name, args=args))
        else:
            part = types.Part(text=step)
        yield LlmResponse(content=types.Content(role="model", parts=[part]))


def scripted_agent(script):
    llm = ScriptedLlm(model="fake", script=list(script), requests=[])
    agent = Agent(name="seo_programatico", model=llm, instruction=chat_agent._instruction(Settings()),
                  tools=list(chat_agent.TOOLS))
    return agent, llm


@pytest.fixture
def chat_actions(tmp_path):
    act, sheets = actions(tmp_path, sheets=EmptySheet())
    chat_agent.set_actions(act)
    yield act, sheets
    chat_agent.set_actions(None)


async def test_conversation_keeps_sheet_and_history_between_turns(chat_actions):
    _, sheets = chat_actions
    store = InMemoryConversationStore()
    agent, llm = scripted_agent([
        ("use_sheet", {"sheet_url": URL}),
        "**Listo**, conecté la Sheet. ¿Cuál es el cliente?",
        ("set_client_info", {"cliente": "ACME", "sitio": "acme.cl"}),
        "Guardé ACME.",
    ])
    conversation = ChatConversation(agent, store, Settings())

    first = await conversation.run(THREAD, f"hola, usa esta {URL}", "Ignacio")
    assert first == "*Listo*, conecté la Sheet. ¿Cuál es el cliente?"

    # Otra instancia (store compartido): recuerda la Sheet y la conversación
    second = await ChatConversation(agent, store, Settings()).run(THREAD, "ACME, acme.cl", "Ignacio")
    assert second == "Guardé ACME."
    assert {r[0]: r[1] for r in sheets.raw["Brief"][1:]}["sitio"] == "https://acme.cl/"

    saved = await store.load(THREAD)
    assert saved["state"]["sheet_id"] == SID and saved["state"]["conversation_id"] == THREAD
    instruction = llm.requests[-1].config.system_instruction
    assert SID in str(instruction) and "Ignacio" in str(instruction) and SA in str(instruction)
    # El modelo recibe el historial del turno anterior
    history = " ".join(p.text or "" for c in llm.requests[-1].contents for p in c.parts)
    assert "hola, usa esta" in history and "ACME, acme.cl" in history


async def test_history_is_trimmed_at_a_user_message(chat_actions):
    store = InMemoryConversationStore()
    settings = Settings(chat_history_events=4)
    for i in range(4):
        agent, _ = scripted_agent([("get_overview", {}), f"respuesta {i}"])
        await ChatConversation(agent, store, settings).run(THREAD, f"mensaje {i}")
    events = (await store.load(THREAD))["events"]
    assert len(events) <= 4 and events[0]["author"] == "user"


async def test_long_tool_notifies(chat_actions):
    act, _ = chat_actions
    await act.use_sheet(URL)
    seen = []

    async def notifier(text):
        seen.append(text)

    token = chat_agent.set_notifier(notifier)
    try:
        await chat_agent.notify("⏳ prueba")
    finally:
        chat_agent._notifier.reset(token)
    await chat_agent.notify("sin chat: no hace nada")
    assert seen == ["⏳ prueba"]


def test_root_agent_is_the_chat_agent():
    from google.adk.agents import BaseAgent

    import src.agent

    agent = src.agent.root_agent
    assert isinstance(agent, BaseAgent) and agent.name == "seo_programatico"
    assert [t.__name__ for t in agent.tools] == [t.__name__ for t in chat_agent.TOOLS]


# ------------------------------------------- referencias al plan y plan viejo ----

PLAN = [
    {"url_id": "U001", "url": "/libros-de-medicina/libros-de-pediatria", "slug": "libros-de-pediatria",
     "keyword_principal": "pediatria"},
    {"url_id": "U002", "url": "/collections/libros-de-dermatologia", "slug": "libros-de-dermatologia",
     "keyword_principal": "libros de dermatologia"},
]


def test_resolve_plan_refs_accepts_id_url_and_keyword():
    from src.agent.chat_actions import resolve_plan_refs

    ids, unknown = resolve_plan_refs(PLAN, ["u001", "https://libreriademo.cl/collections/libros-de-dermatologia/",
                                            "Pediatría", "cardiologia", ""])
    assert ids == {"U001", "U002"} and unknown == ["cardiologia"]
    assert resolve_plan_refs(PLAN, ["/libros-de-medicina/libros-de-pediatria/"])[0] == {"U001"}
    assert resolve_plan_refs(PLAN, ["libros-de-dermatologia"])[0] == {"U002"}


def _inventory():

    return {"plataforma": "shopify", "reglas_url": url_rules("shopify"),
            "urls": ["https://libreriademo.cl/", "https://libreriademo.cl/collections/pediatria"],
            "colecciones": [{"url": "https://libreriademo.cl/collections/pediatria", "titulo": "Pediatría"}]}


def test_stale_plan_issues_flags_old_plan_against_site():
    from src.agent.chat_actions import stale_plan_issues

    state = RunState(run_id="r", spreadsheet_id=SID, thread_id=THREAD, plan=PLAN,
                     patrones=[{"keywords": ["pediatria", "libros de dermatologia"]}])
    issues = stale_plan_issues(state, _inventory(), {"U001", "U002"})
    assert [i["id"] for i in issues] == ["U001"]
    text = " ".join(issues[0]["problemas"])
    assert "no admite esa carpeta" in text and "/collections/pediatria" in text
    # Plan armado después de explorar: ya viene validado, no se revisa de nuevo
    state.plataforma = "shopify"
    assert stale_plan_issues(state, _inventory(), {"U001"}) == []
    # Sin inventario no hay con qué comparar
    state.plataforma = None
    assert stale_plan_issues(state, {}, {"U001"}) == []


async def test_generate_content_by_keyword_and_unknown_ref(tmp_path):
    act, _ = actions(tmp_path)
    await act.analyze_keywords(SID, THREAD)
    await act.plan_urls(SID, THREAD, ["Seguro auto Santiago"], [], "")
    started = []

    async def on_start():
        started.append(True)

    missing = await act.generate_content(SID, THREAD, ["seguro de moto"], [], "", on_start=on_start)
    assert missing["ok"] is False and missing["no_encontradas"] == ["seguro de moto"]
    assert missing["urls_del_plan"][0]["id"] == "U001" and not started
    done = await act.generate_content(SID, THREAD, ["seguro auto santiago"], [], "", on_start=on_start)
    assert done["ok"] and done["generadas"] == 1 and started == [True]


async def test_generate_content_blocks_plan_made_before_exploring(tmp_path):
    act, _ = actions(tmp_path)
    await act.analyze_keywords(SID, THREAD)
    await act.plan_urls(SID, THREAD, ["Seguro auto Santiago"], [], "")
    state = await act.orch.get_state(SID, THREAD)
    assert state.plataforma is None
    path = state.plan[0]["url"]
    await act.orch.state_store.save(SID, "inventario-sitio", {
        "plataforma": "shopify", "reglas_url": url_rules("shopify"),
        "urls": [], "colecciones": []})
    blocked = await act.generate_content(SID, THREAD, ["U001"], [], "")
    assert blocked["ok"] is False and blocked["urls_con_problemas"][0]["url"] == path
    assert (await act.orch.get_state(SID, THREAD)).status.value == "WAITING_URL_APPROVAL"


async def test_overview_warns_about_old_run(tmp_path):
    act, _ = actions(tmp_path)
    await act.analyze_keywords(SID, THREAD)
    fresh = await act.overview(SID, THREAD)
    assert fresh["dias_sin_avance"] == 0 and "aviso" not in fresh
    state = await act.orch.get_state(SID, THREAD)
    state.history[-1]["at"] = "2026-01-01T00:00:00+00:00"
    await act.orch._save(state)
    old = await act.overview(SID, THREAD)
    assert old["ultimo_avance"] == "2026-01-01" and "retoman o parten de nuevo" in old["aviso"]


def test_tool_failures_are_logged(caplog):
    from types import SimpleNamespace

    from src.agent.chat_agent import log_tool_failure

    ctx = SimpleNamespace(state={"conversation_id": "spaces/x"})
    with caplog.at_level("WARNING"):
        assert log_tool_failure(SimpleNamespace(name="generate_content"), {"url_ids": ["pediatria"]}, ctx,
                                {"ok": False, "error": "No encontré esas URLs en el plan."}) is None
        log_tool_failure(SimpleNamespace(name="get_overview"), {}, ctx, {"ok": True})
    assert len(caplog.records) == 1 and "pediatria" in caplog.text and "generate_content" in caplog.text


# ------------------------------------------------ Search Console libre ----

def _gsc_row(query, page, clicks, impressions, position):
    return {"keys": [query, page], "clicks": clicks, "impressions": impressions, "position": position}


NOW_ROWS = [_gsc_row("libros de cirugia", "https://m.cl/collections/cirugia", 5, 100, 12.0),
            _gsc_row("libros de cirugia", "https://m.cl/", 1, 100, 20.0),
            _gsc_row("netter", "https://m.cl/collections/netter", 50, 500, 3.0)]
BEFORE_ROWS = [_gsc_row("libros de cirugia", "https://m.cl/collections/cirugia", 20, 150, 6.0),
               _gsc_row("netter", "https://m.cl/collections/netter", 40, 400, 3.5),
               _gsc_row("pediatria", "https://m.cl/collections/pediatria", 7, 70, 9.0)]


def test_aggregate_compare_and_sort_gsc():
    from src.agent.chat_actions import aggregate_gsc, compare_gsc, sort_gsc

    by_query = aggregate_gsc(NOW_ROWS, ("query",))
    assert by_query[("libros de cirugia",)] == {"query": "libros de cirugia", "clics": 6, "impresiones": 200,
                                                "posicion": 16.0, "ctr": 3.0}
    assert list(aggregate_gsc(NOW_ROWS, ("page",), page_filter="/collections/")) == [
        ("/collections/cirugia",), ("/collections/netter",)]
    merged = compare_gsc(by_query, aggregate_gsc(BEFORE_ROWS, ("query",)), ("query",))
    losers = sort_gsc(merged, "perdida_clics")
    assert [i["query"] for i in losers] == ["libros de cirugia", "pediatria"]
    assert losers[0]["cambio_clics"] == -14 and losers[0]["cambio_posicion"] == 10.0
    assert [i["query"] for i in sort_gsc(merged, "perdida_posicion")] == ["libros de cirugia"]
    assert [i["query"] for i in sort_gsc(merged, "ganancia_clics")] == ["netter"]
    assert sort_gsc(merged, "perdida_posicion", min_impressions=1000) == []


async def test_search_console_any_range_and_comparison(tmp_path):
    act, _ = actions(tmp_path)

    class PeriodGSC:
        def __init__(self):
            self.calls = []

        async def get_rows(self, site_url, start_date, end_date):
            self.calls.append((start_date, end_date))
            return NOW_ROWS if len(self.calls) == 1 else BEFORE_ROWS

    act.orch.search_console = gsc = PeriodGSC()
    out = await act.search_console(SID, days=90, group="query", order="perdida_clics")
    assert out["ok"] and out["dias"] == 90 and out["periodo"] == "2026-07-14 a 2026-10-11"
    assert out["periodo_anterior"] == "2026-04-15 a 2026-07-13"  # mismo largo, justo antes
    assert gsc.calls == [("2026-07-14", "2026-10-11"), ("2026-04-15", "2026-07-13")]
    assert out["filas"][0]["query"] == "libros de cirugia" and out["totales_anterior"]["clics"] == 67
    year = await act.search_console(SID, start="2024-01-01", group="page")
    assert year["periodo"].startswith("2025-06-21")  # recortado a 16 meses
    assert (await act.search_console(SID, order="nada"))["ok"] is False
    assert (await act.search_console(SID, start="2026-13-01"))["ok"] is False


# ----------------------------------------------- la persona decide ----

async def test_force_keyword_that_already_has_a_page(tmp_path):
    act, sheets = actions(tmp_path)
    report = await act.analyze_keywords(SID, THREAD)
    assert report["ya_tienen_pagina"][0]["keyword"] == "seguro de auto"
    plan = await act.plan_urls(SID, THREAD, ["seguro auto santiago"], [], "la persona lo pidió",
                               force=["seguro de auto"])
    assert plan["ok"], plan
    assert plan["forzadas_por_la_persona"] == [{"keyword": "seguro de auto",
                                                "riesgo": "puede competir con https://www.acme.cl/seguros/auto"}]
    keywords = {r["keyword"]: r for r in sheets.tabs["Keywords"]}
    assert keywords["seguro de auto"]["ruta"] == "create_new_url" and keywords["seguro de auto"]["forzada"] is True
    state = await act.orch.get_state(SID, THREAD)
    assert state.history[-2]["event"] == "forzadas"
    forced_url = next(u for u in plan["urls"] if u["keyword"] == "seguro de auto")
    assert forced_url.get("forzada") is True and plan["sin_datos_propios"] == 0
    done = await act.generate_content(SID, THREAD, None, [], "")
    assert done["ok"] and done["generadas"] == 2, done
    missing = await act.plan_urls(SID, THREAD, None, [], "", force=["seguro de helicoptero"])
    assert missing["ok"] is False and missing["no_encontradas"] == ["seguro de helicoptero"]


def test_unbacked_claim_detects_actions_without_tools():
    from src.agent.chat_agent import unbacked_claim

    assert unbacked_claim("Ajusté la lista para que todas empiecen con «libros de».", []) == "Ajusté"
    assert unbacked_claim("Guardé las 10 keywords.", ["set_keywords"]) is None
    assert unbacked_claim("¿Quieres que guarde la lista?", []) is None
