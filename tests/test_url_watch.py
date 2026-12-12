"""Seguimiento de URL críticas: regla de aviso, lista por conversación y revisión programada."""

import datetime as dt
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from src.agent import chat_agent
from src.agent.chat_actions import SeoChatActions
from src.chat_app import create_app
from src.config import Settings
from src.tools.url_watch import WatchRule, alert_text, compare_urls, page_totals, periods, recently_alerted, url_key
from tests.test_chat_and_root_agent import SID, FakeConversation, FakePoster, make_service

SPACE = "spaces/AAA"
SITE = "https://www.acme.cl/"
PLANES, HOGAR, CHICA = "https://www.acme.cl/planes/", "/hogar", "https://www.acme.cl/chica"


def row(query, page, clicks, impressions, position):
    return {"keys": [query, page], "clicks": clicks, "impressions": impressions, "position": position}


BEFORE = [row("planes", "https://acme.cl/planes", 100, 1000, 4.0), row("plan movil", "https://www.acme.cl/planes/", 20, 500, 6.0),
          row("internet hogar", "https://www.acme.cl/hogar/", 50, 400, 5.0), row("chica", "https://www.acme.cl/chica", 3, 30, 9.0)]
NOW = [row("planes", "https://www.acme.cl/planes/", 60, 900, 5.0), row("internet hogar", "https://www.acme.cl/hogar/", 48, 390, 9.5),
       row("chica", "https://www.acme.cl/chica", 1, 10, 9.0), row("otra", "https://www.acme.cl/otra", 500, 9000, 1.0)]


class PeriodGSC:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    async def get_rows(self, site_url, start_date, end_date):
        self.calls.append((site_url, start_date, end_date))
        if self.fail:
            raise RuntimeError("sin acceso")
        return NOW if start_date == "2026-10-05" else BEFORE


def make_actions(tmp_path, gsc=None):
    service, _ = make_service(tmp_path)
    act = SeoChatActions(service)
    act.orch.search_console = gsc or PeriodGSC()
    return act


def test_url_key_and_totals_match_www_slash_and_path_only():
    assert url_key("https://WWW.acme.cl/Planes/?a=1") == "acme.cl/planes" and url_key("/hogar/") == "/hogar"
    assert url_key("https://www.acme.cl/") == "acme.cl" and url_key("/") == "/"
    totals = page_totals(BEFORE, [PLANES, HOGAR])
    assert totals[PLANES] == {"clics": 120, "impresiones": 1500, "posicion": 4.7}
    assert totals[HOGAR]["clics"] == 50  # una ruta sola calza con cualquier host


def test_rule_needs_drop_and_volume():
    urls = [PLANES, HOGAR, CHICA]
    by_url = {c["url"]: c for c in compare_urls(page_totals(NOW, urls), page_totals(BEFORE, urls), WatchRule())}
    assert by_url[PLANES]["motivos"] == ["clics 120 → 60 (−50 %)", "impresiones 1.500 → 900 (−40 %)"]
    assert by_url[HOGAR]["motivos"] == ["posición 5 → 9,5"]  # clics casi iguales, pero perdió posiciones
    assert by_url[CHICA]["motivos"] == []  # cayó 66 %, sin volumen: no es noticia


def test_periods_and_realert_window():
    current, previous = periods(dt.date(2026, 10, 11), 7)
    assert current == (dt.date(2026, 10, 5), dt.date(2026, 10, 11))
    assert previous == (dt.date(2026, 9, 28), dt.date(2026, 10, 4))
    alerted = {PLANES: "2026-10-08"}
    assert recently_alerted(alerted, PLANES, dt.date(2026, 10, 11), 7)
    assert not recently_alerted(alerted, PLANES, dt.date(2026, 10, 15), 7)
    assert not recently_alerted(alerted, HOGAR, dt.date(2026, 10, 11), 7)


def test_alert_text_for_chat():
    text = alert_text("acme.cl", (dt.date(2026, 10, 5), dt.date(2026, 10, 11)),
                      [{"url": PLANES, "motivos": ["clics 120 → 60 (−50 %)"]}], 3)
    assert "*Cambios en URL críticas de acme.cl*" in text and "1 de 3 URL" in text
    assert "• <https://www.acme.cl/planes/|/planes>: clics 120 → 60 (−50 %)" in text
    assert alert_text("acme.cl", (dt.date(2026, 10, 5), dt.date(2026, 10, 11)), [], 3).startswith("✅ Sin cambios")


async def test_watch_list_add_remove_and_stop(tmp_path):
    act = make_actions(tmp_path)
    saved = await act.watch_urls(SID, "", SPACE, [PLANES, HOGAR, "https://otro.cl/x", " "])
    assert saved["ok"] and saved["sitio"] == SITE and saved["urls"] == [PLANES, HOGAR]
    assert saved["no_son_del_sitio"] == ["https://otro.cl/x"] and "30 %" in saved["avisa_cuando"]
    again = await act.watch_urls(SID, "", SPACE, ["https://acme.cl/planes", CHICA])  # la misma URL no se duplica
    assert again["urls"] == [PLANES, HOGAR, CHICA]
    removed = await act.watch_urls(SID, "", SPACE, ["/hogar/", "/nada"], "quitar")
    assert removed["urls"] == [PLANES, CHICA] and removed["no_estaban_en_la_lista"] == ["/nada"]
    assert (await act.watched(SPACE))["total"] == 1 and (await act.watched("spaces/OTRO"))["total"] == 0
    assert (await act.watch_urls(SID, "", SPACE, [], "agregar"))["ok"] is False
    assert (await act.watch_urls(SID, "", SPACE, [], "detener")) == {
        "ok": True, "sitio": SITE, "detenido": True, "urls_que_dejo_de_seguir": 2, "avisos_registrados": 0}
    assert (await act.watched(SPACE))["total"] == 0
    assert (await act.watch_urls(SID, "", SPACE, [], "detener"))["ok"] is False


async def test_check_now_returns_figures_without_posting(tmp_path):
    act = make_actions(tmp_path)
    assert (await act.check_watched(SPACE))["ok"] is False
    await act.watch_urls(SID, "", SPACE, [PLANES, HOGAR, CHICA])
    out = (await act.check_watched(SPACE))["revisiones"][0]
    assert out["periodo"] == "2026-10-05 a 2026-10-11" and out["periodo_anterior"] == "2026-09-28 a 2026-10-04"
    assert [u["url"] for u in out["con_cambio_importante"]] == [PLANES, HOGAR]
    assert out["sin_cambio_importante"] == [{"url": CHICA, "clics": 1, "clics_antes": 3, "impresiones": 10,
                                             "impresiones_antes": 30, "posicion": 9.0, "posicion_antes": 9.0}]


async def test_scheduled_run_alerts_once_and_stays_silent(tmp_path):
    act, poster = make_actions(tmp_path), FakePoster()
    assert await act.run_watches(poster) == {"ok": True, "seguimientos": 0, "avisos": 0, "errores": 0, "detalle": []}
    await act.watch_urls(SID, "", SPACE, [PLANES, CHICA])
    await act.watch_urls(SID, "", "spaces/QUIETO", [CHICA])
    first = await act.run_watches(poster)
    assert first["avisos"] == 1 and first["errores"] == 0
    assert [p[:2] for p in poster.posts] == [(SPACE, None)] and "/planes" in poster.posts[0][2]["text"]
    assert (await act.run_watches(poster))["avisos"] == 0 and len(poster.posts) == 1  # ya avisada: no repite
    forced = await act.run_watches(poster, force=True)  # demo: publica siempre, también «sin cambios»
    assert forced["avisos"] == 2 and poster.posts[-1][2]["text"].startswith("✅ Sin cambios")


async def test_alerts_are_recorded_and_survive_stopping(tmp_path):
    act, poster = make_actions(tmp_path), FakePoster()
    await act.watch_urls(SID, "", SPACE, [PLANES, HOGAR, CHICA])
    assert (await act.watch_history(SPACE))["nota"] == "No hay avisos registrados."
    await act.run_watches(poster)
    history = await act.watch_history(SPACE)
    assert history["total"] == 2 and {a["url"] for a in history["avisos"]} == {PLANES, HOGAR}
    planes = (await act.watch_history(SPACE, "/planes"))["avisos"]
    assert planes == [{"sitio": SITE, "fecha": "2026-10-14", "periodo": "2026-10-05 a 2026-10-11", "url": PLANES,
                       "clics": 60, "clics_antes": 120, "impresiones": 900, "impresiones_antes": 1500,
                       "posicion": 5.0, "posicion_antes": 4.7,
                       "motivos": ["clics 120 → 60 (−50 %)", "impresiones 1.500 → 900 (−40 %)"]}]
    assert (await act.watch_history("spaces/OTRO"))["total"] == 0  # cada espacio ve solo lo suyo
    view = (await act.watched(SPACE))["seguimientos"][0]
    assert view["avisos_registrados"] == 2 and view["ultimo_aviso"] == "2026-10-14"
    # Dejar de seguir no borra el registro, y un seguimiento detenido no se revisa
    assert (await act.watch_urls(SID, "", SPACE, [], "detener"))["avisos_registrados"] == 2
    assert (await act.watched(SPACE))["total"] == 0 and (await act.watch_history(SPACE))["total"] == 2
    assert (await act.run_watches(poster))["seguimientos"] == 0
    again = await act.watch_urls(SID, "", SPACE, [PLANES])  # al retomar, el registro sigue ahí
    assert again["avisos_registrados"] == 2


async def test_scheduled_run_reports_failure_in_the_space(tmp_path):
    act, poster = make_actions(tmp_path, gsc=PeriodGSC(fail=True)), FakePoster()
    act.orch.search_console.fail = False
    await act.watch_urls(SID, "", SPACE, [PLANES])
    act.orch.search_console.fail = True
    out = await act.run_watches(poster)
    assert out["errores"] == 1 and out["avisos"] == 0 and "sin acceso" in out["detalle"][0]["error"]
    assert poster.posts[0][2]["text"].startswith("⚠️ Hoy no pude revisar")


def test_cron_endpoint_runs_and_is_closed_without_audience_in_production(tmp_path):
    act, poster = make_actions(tmp_path), FakePoster()
    chat_agent.set_actions(act)
    try:
        local = TestClient(create_app(conversation=FakeConversation(), poster=poster, settings=Settings()))
        assert local.post("/cron/seguimiento").json()["seguimientos"] == 0
        prod = TestClient(create_app(conversation=FakeConversation(), poster=poster,
                                     settings=Settings(chat_audience="123")))
        assert prod.post("/cron/seguimiento").status_code == 403
        guarded = TestClient(create_app(conversation=FakeConversation(), poster=poster,
                                        settings=Settings(chat_audience="123", cron_audience="https://x/cron/seguimiento")))
        assert guarded.post("/cron/seguimiento").status_code == 401
        assert guarded.post("/cron/seguimiento", headers={"authorization": "Bearer nada"}).status_code == 401
    finally:
        chat_agent.set_actions(None)


def test_agent_has_the_watch_tools():
    names = {t.__name__ for t in chat_agent.TOOLS}
    assert {"watch_urls", "list_watched_urls", "check_watched_urls", "watch_history"} <= names


class TelcoGSC(PeriodGSC):
    """Como en producción: tres propiedades de prefijo de URL, sin propiedad de dominio."""

    async def list_sites(self):
        return [{"siteUrl": u, "permissionLevel": "siteFullUser"} for u in (
            "https://www.telcodemo.cl/", "https://tienda.telcodemo.cl/", "https://telcodemopromociones.com/")]


async def test_watch_urls_of_several_sites_without_a_site_set(tmp_path):
    act = make_actions(tmp_path, TelcoGSC())
    urls = ["https://tienda.telcodemo.cl/", "https://www.telcodemo.cl/", " https://telcodemopromociones.com/",
            "https://sin-acceso.cl/x"]
    out = await act.watch_urls_by_site(None, "", SPACE, urls)
    assert out["ok"] and out["total_urls"] == 3
    assert [w["sitio"] for w in out["seguimientos"]] == [
        "https://tienda.telcodemo.cl/", "https://www.telcodemo.cl/", "https://telcodemopromociones.com/"]
    assert "search-console-mcp-runner@" not in str(out["seguimientos"])  # con acceso no se habla de accesos
    assert out["sin_seguimiento"][0]["urls"] == ["https://sin-acceso.cl/x"]
    assert "search-console-mcp-runner@" in out["sin_seguimiento"][0]["motivo"]
    assert (await act.watched(SPACE))["total"] == 3
    # Una sola propiedad: responde igual que antes. Rutas solas sin sitio: no se pueden guardar.
    one = await act.watch_urls_by_site(None, "", SPACE, ["https://www.telcodemo.cl/planes"])
    assert one["sitio"] == "https://www.telcodemo.cl/" and one["total"] == 2
    assert (await act.watch_urls_by_site(None, "", SPACE, ["/planes"]))["ok"] is False
    # Con sitio en la conversación, sus URL y las rutas solas siguen yendo a ese sitio
    gsc = act.orch.search_console
    sites = await gsc.list_sites()
    gsc.list_sites = AsyncMock(return_value=[*sites, {"siteUrl": SITE, "permissionLevel": "siteFullUser"}])
    own = await act.watch_urls_by_site(SID, "", "spaces/B", [PLANES, HOGAR])
    assert own["sitio"] == SITE and own["urls"] == [PLANES, HOGAR]


async def test_watch_alerts_when_the_conversation_site_has_no_search_console(tmp_path):
    act = make_actions(tmp_path, TelcoGSC())
    out = await act.watch_urls(None, "https://sin-acceso.cl/", SPACE, ["https://sin-acceso.cl/x"])
    assert out["ok"] is False and "sin-acceso.cl" in out["error"]
    assert "search-console-mcp-runner@" in out["que_hacer"] and out["urls"] == ["https://sin-acceso.cl/x"]
    assert (await act.watched(SPACE))["total"] == 0


async def test_search_console_sites_by_name(tmp_path):
    act = make_actions(tmp_path, TelcoGSC())
    telco = await act.search_console_sites("telcodemo")
    assert telco["total"] == 3 and telco["sugerida"] is None and "que_hacer" not in telco
    nada = await act.search_console_sites("acme")
    assert nada["total"] == 0 and "search-console-mcp-runner@" not in nada["que_hacer"]
