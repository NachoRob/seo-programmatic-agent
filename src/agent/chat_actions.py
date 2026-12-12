"""Acciones del agente conversacional sobre la Sheet del cliente y el run.

La persona conversa en Google Chat y el agente llena por ella las pestañas de
entrada (Brief, Semillas, Datos propios), corre las etapas del orquestador y
registra las aprobaciones en las pestañas Keywords y Plan de URLs. Cada acción
devuelve un dict corto, pensado para que el LLM lo explique en palabras simples:
sin códigos internos (`optimize_existing`, `coverage_status`, ...).
"""

from __future__ import annotations

import asyncio
import csv
import datetime as dt
import io
import logging
import re
from collections import Counter
from collections.abc import Awaitable, Callable
from typing import Any, Literal
from urllib.parse import urlparse

from src.agent.orchestrator import (
    _SEED_ALIASES,
    APPROVED_COL,
    REJECT_REASON_COL,
    SITE_INVENTORY_KEY,
    TAB_DESCARTADOS,
    TAB_KEYWORDS,
    TAB_PLAN,
    InvalidRunState,
    RunState,
    RunStatus,
    SearchConsoleError,
    site_from_brief,
)
from src.agent.service import (
    SeoRunService,
    is_sheet_permission_error,
    normalize_domain,
    parse_sheet_id,
    sheet_url,
    template_tabs,
)
from src.tools.opportunities import page_opportunities
from src.tools.seo_deterministic import dedupe_key, normalize_text
from src.tools.url_watch import (
    WatchRule,
    alert_text,
    compare_urls,
    page_totals,
    periods,
    recently_alerted,
    url_key,
)
from src.tools.site_reader import (
    SiteReader,
    SiteUnavailable,
    match_existing_pages,
    site_pages,
)

logger = logging.getLogger(__name__)

GSC_ACCOUNT = "search-console-mcp-runner@your-gcp-project.iam.gserviceaccount.com"  # cuenta del MCP
SEED_COLUMNS = ["keyword", "fuente", "volumen", "dificultad", "intencion"]
BRIEF_KEYS = ("cliente", "sitio", "pais", "idioma", "trato", "tipo_schema")
SCHEMA_TYPES = ("Service", "Product", "LocalBusiness", "Article", "BreadcrumbList")
GSC_SNAPSHOT_DAYS = 28
GSC_MAX_DAYS = 480  # Search Console guarda 16 meses
GSC_MAX_ROWS = 50
GSC_GROUPS = {"query": ("query",), "page": ("page",), "ambas": ("query", "page")}
GSC_ORDERS = ("clics", "impresiones", "posicion", "perdida_clics", "perdida_impresiones", "perdida_posicion",
              "ganancia_clics", "ganancia_impresiones", "ganancia_posicion")
MAX_ITEMS = 25  # tope de filas por lista que vuelve al LLM
MAX_COLLECTIONS_SHOWN = 60  # colecciones que ve el LLM al explorar (el resto queda guardado)
OPPORTUNITY_DAYS = 90  # ventana por defecto para buscar oportunidades de páginas nuevas
WATCH_STORE = ("seguimientos", "registro")  # un solo documento con todos los seguimientos de URL
WATCH_MAX_URLS = 200  # por seguimiento
WATCH_HISTORY_MAX = 300  # avisos que se conservan por seguimiento (los más recientes)
STALE_RUN_DAYS = 3  # un run sin avances por más días se retoma solo si la persona lo confirma

# Problemas del slug en palabras simples (el LLM no debe mostrar los códigos)
SLUG_ISSUES = {
    "hub_invalido": "la carpeta padre no es válida",
    "hub_no_permitido": "la plataforma no admite esa carpeta",
    "variable_faltante": "falta un dato para armar la URL",
    "slug_vacio": "la URL quedó vacía",
    "excede_largo": "la URL es demasiado larga",
    "duplicado_en_plan": "otra página del plan tiene la misma URL",
    "colision_url_existente": "esa URL ya existe en el sitio",
}

Mode = Literal["reemplazar", "agregar", "quitar"]
_BULLET = re.compile(r"^\s*(?:[-•*·]|\d+[.)])\s+")
_MD_RULE = re.compile(r"^\s*\|?\s*:?-{3,}")


# ------------------------------------------------------------------ parsers ----

def _split(line: str) -> list[str]:
    for sep in ("\t", "|", ";"):
        if sep in line:
            return [c.strip() for c in line.strip().strip("|").split(sep)]
    return [line.strip()]


def _number(value: str) -> float | int | str:
    """"1.600" y "1,600" son miles; "12,5" es decimal; lo demás queda como texto."""
    text = value.strip()
    text = re.sub(r"[.,]", "", text) if re.fullmatch(r"\d{1,3}([.,]\d{3})+", text) else text.replace(",", ".")
    try:
        number = float(text)
    except ValueError:
        return value.strip()
    return int(number) if number.is_integer() else number


def parse_keywords(text: str) -> list[dict]:
    """Keywords pegadas en el chat: una por línea, con columnas opcionales.

    Acepta "keyword", "keyword | volumen | dificultad | intención" (también con
    tabulaciones, como se copia desde Sheets) o una tabla con encabezado.
    """
    lines = [_BULLET.sub("", line) for line in (text or "").splitlines()]
    lines = [line for line in lines if line.strip() and not _MD_RULE.match(line)]
    if not lines:
        return []
    header = [normalize_text(c).replace(" ", "_") for c in _split(lines[0])]
    columns = ["keyword", "search_volume", "difficulty", "intent"]
    if any(_SEED_ALIASES.get(h) == "keyword" for h in header):
        columns = [_SEED_ALIASES.get(h, h) for h in header]
        lines = lines[1:]
    out = []
    for line in lines:
        cells = _split(line)
        row = {col: cells[i] for i, col in enumerate(columns) if i < len(cells) and cells[i]}
        if not row.get("keyword"):
            continue
        for key in ("search_volume", "difficulty"):
            if key in row:
                row[key] = _number(row[key])
        out.append(row)
    return out


def parse_table(text: str) -> list[dict]:
    """Tabla pegada en el chat (TSV de Sheets, markdown o CSV); la 1ª línea es el encabezado."""
    lines = [line for line in (text or "").splitlines() if line.strip() and not _MD_RULE.match(line)]
    if len(lines) < 2:
        return []
    if any(sep in lines[0] for sep in ("\t", "|", ";")):
        rows = [_split(line) for line in lines]
    else:
        rows = [[c.strip() for c in r] for r in csv.reader(io.StringIO("\n".join(lines)))]
    header = [h for h in rows[0]]
    return [{h: _number(r[i]) if i < len(r) else "" for i, h in enumerate(header) if h}
            for r in rows[1:] if any(c.strip() for c in r)]


# ------------------------------------------------------------------ helpers ----

def _path(url: str | None) -> str:
    return urlparse(url or "").path or "/"


def _site_domain(site: str) -> str:
    """`sc-domain:x.cl`, `https://www.x.cl/` o `x.cl` -> `x.cl`."""
    return normalize_domain(site.strip().removeprefix("sc-domain:"))


def _gsc_parts(row: dict) -> tuple[str, str | None]:
    keys = row.get("keys") or [row.get("query"), row.get("page")]
    return str(keys[0] or ""), (keys[1] if len(keys) > 1 else None)


def _norm_path(value: str) -> str:
    return _path(value.strip()).strip("/").lower()


def resolve_plan_refs(plan: list[dict], refs: list[str]) -> tuple[set[str], list[str]]:
    """IDs del plan para lo que nombró el modelo: `U001`, la URL (completa o ruta) o la keyword principal.

    Returns:
        (url_ids encontrados, referencias sin coincidencia tal como llegaron).
    """
    found: set[str] = set()
    unknown: list[str] = []
    for ref in refs:
        text = str(ref or "").strip()
        if not text:
            continue
        hits = {p["url_id"] for p in plan if str(p.get("url_id", "")).upper() == text.upper()}
        if not hits:
            path = _norm_path(text)
            hits = {p["url_id"] for p in plan if path and path in (_norm_path(str(p.get("url") or "")),
                                                                    str(p.get("slug") or "").lower())}
        if not hits:
            key = dedupe_key(text)
            hits = {p["url_id"] for p in plan if dedupe_key(p.get("keyword_principal") or p.get("keyword")) == key}
        if hits:
            found |= hits
        else:
            unknown.append(text)
    return found, unknown


def stale_plan_issues(state: RunState, inventory: dict[str, Any], url_ids: set[str]) -> list[dict]:
    """Problemas de un plan armado antes de explorar el sitio, comparado con el inventario actual.

    Un plan hecho después de explorar ya trae estas validaciones (hub permitido, colisiones y
    keywords con página existente): solo se revisa si `state.plataforma` está vacío.
    """
    if state.plataforma or not inventory:
        return []
    reglas = inventory.get("reglas_url") or {}
    allowed = [h.rstrip("/") for h in reglas.get("hubs_permitidos") or []]
    existing = {_norm_path(u) for u in inventory.get("urls") or []}
    existing |= {_norm_path(c["url"]) for c in inventory.get("colecciones") or [] if c.get("url")}
    pages = site_pages(inventory)
    groups = [p.get("keywords") or [] for p in state.patrones] + [[k["keyword"] for k in state.keywords]]
    issues = []
    for page in state.plan:
        if page["url_id"] not in url_ids:
            continue
        path = _path(str(page.get("url") or ""))
        problems = []
        if allowed and not reglas.get("subcarpetas_libres", True) and \
                not any(path == h or path.startswith(h + "/") for h in allowed):
            problems.append(f"la plataforma ({inventory.get('plataforma')}) no admite esa carpeta; "
                            f"solo {', '.join(allowed)}")
        if _norm_path(path) in existing:
            problems.append("esa URL ya existe en el sitio")
        keyword = page.get("keyword_principal") or page.get("keyword") or ""
        if match := match_existing_pages([keyword], pages, groups).get(keyword):
            problems.append(f"ya existe {_path(match['url'])} para «{keyword}»: conviene mejorar esa página")
        if problems:
            issues.append({"id": page["url_id"], "url": path, "problemas": problems})
    return issues


def aggregate_gsc(rows: list[dict], group: tuple[str, ...], page_filter: str = "",
                  query_filter: str = "") -> dict[tuple, dict]:
    """Suma filas query+page de Search Console por `group`; la posición se pondera por impresiones."""
    page_filter, query_filter = normalize_text(page_filter), normalize_text(query_filter)
    out: dict[tuple, dict] = {}
    for row in rows:
        query, page = _gsc_parts(row)
        path = _path(page) if page else ""
        if page_filter and page_filter not in normalize_text(path):
            continue
        if query_filter and query_filter not in normalize_text(query):
            continue
        values = {"query": query, "page": path}
        key = tuple(values[g] for g in group)
        item = out.setdefault(key, {**{g: values[g] for g in group}, "clics": 0, "impresiones": 0, "_pos": 0.0})
        impressions = int(row.get("impressions") or 0)
        item["clics"] += int(row.get("clicks") or 0)
        item["impresiones"] += impressions
        item["_pos"] += float(row.get("position") or 0) * impressions
    for item in out.values():
        pos = item.pop("_pos")
        item["posicion"] = round(pos / item["impresiones"], 1) if item["impresiones"] else None
        item["ctr"] = round(100 * item["clics"] / item["impresiones"], 2) if item["impresiones"] else 0
    return out


def compare_gsc(now: dict[tuple, dict], before: dict[tuple, dict], group: tuple[str, ...]) -> list[dict]:
    """Une dos períodos agregados. `cambio_posicion` > 0 = bajó en el ranking (empeoró)."""
    merged = []
    for key in now.keys() | before.keys():
        a, b = now.get(key), before.get(key)
        item = {g: (a or b)[g] for g in group}
        item.update(
            clics=a["clics"] if a else 0, clics_antes=b["clics"] if b else 0,
            impresiones=a["impresiones"] if a else 0, impresiones_antes=b["impresiones"] if b else 0,
            posicion=a["posicion"] if a else None, posicion_antes=b["posicion"] if b else None,
        )
        item["cambio_clics"] = item["clics"] - item["clics_antes"]
        item["cambio_impresiones"] = item["impresiones"] - item["impresiones_antes"]
        item["cambio_posicion"] = (round(item["posicion"] - item["posicion_antes"], 1)
                                   if item["posicion"] is not None and item["posicion_antes"] is not None else None)
        merged.append(item)
    return merged


def sort_gsc(items: list[dict], order: str, min_impressions: int = 0) -> list[dict]:
    """Ordena por métrica o por cambio. En posición, solo cuenta lo que tiene impresiones suficientes."""
    def visible(i: dict) -> bool:
        return max(i.get("impresiones", 0), i.get("impresiones_antes", 0)) >= min_impressions

    metric = {"clics": "clics", "impresiones": "impresiones", "posicion": "posicion"}
    if order in metric:
        field = metric[order]
        pool = [i for i in items if i.get(field) is not None and visible(i)]
        return sorted(pool, key=lambda i: i[field] if field == "posicion" else -i[field])
    kind, _, field = order.partition("_")
    change = {"clics": "cambio_clics", "impresiones": "cambio_impresiones", "posicion": "cambio_posicion"}[field]
    pool = [i for i in items if i.get(change) is not None and visible(i)]
    worse = (lambda i: -i[change]) if field == "posicion" else (lambda i: i[change])
    pool = [i for i in pool if (worse(i) < 0 if kind == "perdida" else worse(i) > 0)]
    return sorted(pool, key=worse if kind == "perdida" else (lambda i: -worse(i)))


def _site_key(domain: str) -> str:
    """Clave con la que se guarda el inventario de un sitio cuando la conversación no tiene Sheet."""
    return f"site:{domain}"


def _top_pages(rows: list[dict]) -> dict[str, str]:
    """Para cada búsqueda, la ruta a la que Google la manda más (por impresiones)."""
    best: dict[str, tuple[int, str]] = {}
    for row in rows:
        query, page = _gsc_parts(row)
        impressions = int(row.get("impressions") or 0)
        if page and impressions > best.get(query, (-1, ""))[0]:
            best[query] = (impressions, _path(page))
    return {query: path for query, (_, path) in best.items()}


def _keyword_view(kw: dict) -> dict:
    view = {"keyword": kw["keyword"], "volumen": kw.get("search_volume")}
    if kw.get("ruta") == "create_new_url":
        view.update(grupo=kw.get("patron"), puntaje=kw.get("score"))
    elif kw.get("existe_en_sitio"):
        view.update(pagina_actual=_path(kw.get("existing_url")), motivo="ya existe esa página en el sitio")
    else:
        view.update(pagina_actual=_path(kw.get("existing_url")), posicion=kw.get("gsc_position"))
    return {k: v for k, v in view.items() if v not in (None, "")}


class SeoChatActions:
    """Lo que el agente conversacional puede hacer. `thread_id` = la conversación."""

    def __init__(self, service: SeoRunService, reader: SiteReader | None = None):
        self.service = service
        self.reader = reader or SiteReader()

    @property
    def orch(self):
        return self.service.orchestrator

    @property
    def settings(self):
        return self.orch.settings

    # ---------------------------------------------------------- errores ----

    def explain(self, sheet_id: str | None, exc: BaseException) -> dict[str, Any]:
        """Error en palabras para el chat (sin botones ni pestañas que llenar a mano)."""
        detail = f"{type(exc).__name__}: {exc}"[:400]
        logger.error("Error en una herramienta (Sheet %s): %s", sheet_id, detail, exc_info=exc)
        out: dict[str, Any] = {"ok": False, "detalle_tecnico": detail}
        if sheet_id:
            out["sheet_url"] = sheet_url(sheet_id)
        if is_sheet_permission_error(exc):
            out.update(error="No tengo acceso a la Sheet.",
                       que_hacer=f"Compartirla como Editor con {self.settings.service_account}.")
        elif isinstance(exc, SearchConsoleError) or "Search Console" in str(exc):
            out.update(error=f"No pude leer Search Console de {getattr(exc, 'site_url', 'ese sitio')}.",
                       que_hacer="Buscar la propiedad exacta con la lista de propiedades de Search Console; "
                                 f"si no aparece, agregar {GSC_ACCOUNT} como usuario Restringido en Search Console.")
        elif "El Brief no define el sitio" in str(exc):
            out.update(error="Todavía no sé con qué sitio trabajar.",
                       que_hacer="Preguntar el dominio del cliente y fijarlo con use_site.")
        elif isinstance(exc, InvalidRunState):
            out.update(error="Ese paso todavía no corresponde.", que_hacer="Revisar el estado con get_overview.")
        elif any(k in str(exc) for k in ("RESOURCE_EXHAUSTED", "429", "503", "UNAVAILABLE", "DEADLINE_EXCEEDED")):
            out.update(error="Gemini está saturado o no respondió a tiempo.",
                       que_hacer="Reintentar en un par de minutos. El avance quedó guardado.")
        else:
            out.update(error="Algo falló de forma inesperada.", que_hacer="Reintentar; si se repite, avisar a datos.")
        return out

    async def _state(self, sheet_id: str, thread_id: str) -> RunState | None:
        return await self.orch.get_state(sheet_id, thread_id)

    # ------------------------------------------------------------ sitio ----

    async def _site(self, sheet_id: str | None, site: str = "") -> tuple[str, str]:
        """(propiedad de Search Console, dominio). Manda el Brief de la Sheet; sin Sheet, o si el
        Brief no trae sitio, vale el sitio fijado en la conversación (`site`)."""
        if sheet_id:
            brief = (await self.orch.sheets.read_parameters_and_brief(sheet_id)).get("brief") or {}
            try:
                return site_from_brief(brief)
            except ValueError:
                if not site.strip():
                    raise
        return site_from_brief({"sitio": site.strip()})

    async def use_site(self, domain: str) -> dict[str, Any]:
        """Fija el sitio de la conversación: busca su propiedad de Search Console (no hace falta Sheet)."""
        raw = (domain or "").strip()
        if not raw:
            return {"ok": False, "error": "Falta el dominio.", "que_hacer": "Preguntar el dominio del cliente."}
        found = await self.search_console_sites(raw)
        if not found.get("ok"):
            return found
        properties = [p["sitio"] for p in found["propiedades"]]
        site = raw if raw in properties else found.get("sugerida")
        if not site and len(properties) > 1:
            return {"ok": False, "error": "Hay varias propiedades de Search Console para ese dominio.",
                    "propiedades": properties, "que_hacer": "Mostrar las propiedades y preguntar cuál usar."}
        if not site and properties:
            site = properties[0]
        if not site:  # sin Search Console igual se puede recorrer el sitio
            url, name = site_from_brief({"sitio": _site_domain(raw)})
            return {"ok": True, "sitio": url, "dominio": name, "search_console": False,
                    "aviso": (f"No tengo acceso a Search Console de {name}: puedo recorrer el sitio, pero no ver su "
                              f"rendimiento. Para verlo hay que agregar {GSC_ACCOUNT} como usuario Restringido.")}
        return {"ok": True, "sitio": site, "dominio": _site_domain(site), "search_console": True}

    async def site_overview(self, site: str) -> dict[str, Any]:
        """Estado de una conversación sin Sheet: el sitio fijado y si ya se recorrió."""
        try:
            site_url, domain = await self._site(None, site)
        except ValueError as e:
            return self.explain(None, e)
        inventory = await self._inventory(None, domain)
        return {
            "ok": True, "sheet": False, "sitio": site_url,
            "sitio_explorado": {"plataforma": inventory.get("plataforma"), "urls": len(inventory.get("urls") or []),
                                "colecciones": len(inventory.get("colecciones") or [])} if inventory else False,
            "nota": "Sin Sheet se puede consultar Search Console, recorrer el sitio y buscar oportunidades. "
                    "La Sheet hace falta solo para guardar keywords, armar el plan o generar contenido.",
        }

    async def link_site(self, sheet_id: str, site: str) -> dict[str, Any]:
        """Al conectar una Sheet en una conversación que ya tenía sitio: lo guarda en el Brief si está
        vacío y le pasa el inventario ya recorrido, para no explorar de nuevo."""
        out: dict[str, Any] = {}
        try:
            brief = (await self.orch.sheets.read_parameters_and_brief(sheet_id)).get("brief") or {}
            try:
                site_url, domain = site_from_brief(brief)
            except ValueError:
                site_url, domain = site_from_brief({"sitio": site})
                saved = await self.set_client(sheet_id, {"sitio": site_url})
                if saved.get("ok"):
                    out["sitio_guardado"] = site_url
            if not await self.orch.state_store.load(sheet_id, SITE_INVENTORY_KEY) and (
                    inventory := await self.orch.state_store.load(_site_key(domain), SITE_INVENTORY_KEY)):
                await self.orch.state_store.save(sheet_id, SITE_INVENTORY_KEY, inventory)
        except Exception as e:  # noqa: BLE001 - enlazar es un atajo: si falla, la Sheet igual quedó conectada
            logger.warning("No pude pasar el sitio de la conversación a la Sheet %s: %s", sheet_id, e)
        return out

    # ------------------------------------------------------------ Sheet ----

    async def use_sheet(self, sheet: str) -> dict[str, Any]:
        """Revisa el acceso y crea las pestañas de entrada que falten (sin pisar datos)."""
        try:
            sheet_id = parse_sheet_id(sheet)
        except ValueError as e:
            return {"ok": False, "error": str(e), "que_hacer": "Pedir la URL completa de la Google Sheet."}
        sheets = self.orch.sheets
        try:
            tabs = template_tabs(self.settings)
            missing = {name: rows for name, rows in tabs.items()
                       if not any(any(str(c).strip() for c in r) for r in await sheets.read_raw(sheet_id, name))}
            # La plantilla de Datos propios trae columnas de ejemplo: se crea vacía
            if self.settings.own_data_tab in missing:
                missing[self.settings.own_data_tab] = [[]]
            if missing:
                await sheets.write_tabs(sheet_id, missing)
        except Exception as e:  # noqa: BLE001
            return self.explain(sheet_id, e)
        return {"ok": True, "sheet_id": sheet_id, "sheet_url": sheet_url(sheet_id)}

    async def overview(self, sheet_id: str, thread_id: str) -> dict[str, Any]:
        """Qué hay hoy en la Sheet y en qué va el trabajo."""
        sheets = self.orch.sheets
        try:
            brief = (await sheets.read_parameters_and_brief(sheet_id)).get("brief") or {}
            seeds = await sheets.read_tab(sheet_id, self.settings.seeds_tab)
            own = await sheets.read_tab(sheet_id, self.settings.own_data_tab)
        except Exception as e:  # noqa: BLE001
            return self.explain(sheet_id, e)
        state = await self._state(sheet_id, thread_id)
        inventory = await self._inventory(sheet_id)
        keywords = [str(r.get("keyword") or r.get("Keyword") or "").strip() for r in seeds]
        keywords = [k for k in keywords if k]
        return {
            "ok": True, "sheet_url": sheet_url(sheet_id),
            "cliente": {k: brief.get(k) for k in BRIEF_KEYS if brief.get(k) not in (None, "")},
            "keywords": {"total": len(keywords), "muestra": keywords[:15]},
            "datos_propios": {"filas": len(own), "columnas": list(own[0].keys()) if own else [],
                              "muestra": own[:3]},
            "paso_actual": self._step(state),
            **self._run_age(state),
            "sitio_explorado": {"plataforma": inventory.get("plataforma"), "urls": len(inventory.get("urls") or []),
                                "colecciones": len(inventory.get("colecciones") or [])} if inventory else False,
        }

    def _run_age(self, state: RunState | None) -> dict[str, Any]:
        """Cuándo fue el último avance del run y, si es viejo, el aviso para preguntar antes de retomarlo."""
        if state is None or state.status == RunStatus.NEW or not state.history:
            return {}
        try:
            last = dt.datetime.fromisoformat(state.history[-1]["at"])
        except (KeyError, TypeError, ValueError):
            return {}
        days = (dt.datetime.now(dt.timezone.utc) - last).days
        out: dict[str, Any] = {"ultimo_avance": last.date().isoformat(), "dias_sin_avance": days}
        if days >= STALE_RUN_DAYS:
            out["aviso"] = (f"Este trabajo quedó pausado el {last.date().isoformat()} ({days} días). Antes de seguir, "
                            "pregunta si lo retoman o parten de nuevo (partir de nuevo = volver a analizar keywords).")
        if state.plan and not state.plataforma:
            out["plan_sin_revisar_sitio"] = True
        return out

    @staticmethod
    def _step(state: RunState | None) -> str:
        if state is None or state.status == RunStatus.NEW:
            return "sin analizar"
        return {
            RunStatus.WAITING_KEYWORD_APPROVAL: "keywords analizadas, falta elegir cuáles van",
            RunStatus.WAITING_URL_APPROVAL: "plan de URLs listo, falta elegir cuáles generar",
            RunStatus.DONE: "contenido generado",
        }[state.status]

    async def set_client(self, sheet_id: str, values: dict[str, Any]) -> dict[str, Any]:
        """Escribe o actualiza claves del Brief (cliente, sitio, país, trato, tipo de schema)."""
        values = {k: str(v).strip() for k, v in values.items() if k in BRIEF_KEYS and v not in (None, "")}
        if "trato" in values:
            values["trato"] = "usted" if "usted" in normalize_text(values["trato"]) else "tuteo"
        if "tipo_schema" in values:
            match = next((t for t in SCHEMA_TYPES if normalize_text(t) == normalize_text(values["tipo_schema"])), None)
            if not match:
                return {"ok": False, "error": f"tipo_schema debe ser uno de: {', '.join(SCHEMA_TYPES)}."}
            values["tipo_schema"] = match
        if "sitio" in values:
            values["sitio"], _ = site_from_brief({"sitio": values["sitio"]})
        sheets = self.orch.sheets
        try:
            rows = await sheets.read_raw(sheet_id, self.settings.brief_tab) or [["clave", "valor"]]
            seen = set()
            for row in rows:
                key = normalize_text(row[0]).replace(" ", "_") if row else ""
                if key in values:
                    row[1:2] = [values[key]] if len(row) > 1 else [values[key]]
                    seen.add(key)
            rows += [[k, v] for k, v in values.items() if k not in seen]
            await sheets.write_tabs(sheet_id, {self.settings.brief_tab: rows})
        except Exception as e:  # noqa: BLE001
            return self.explain(sheet_id, e)
        return {"ok": True, "guardado": values}

    async def site_snapshot(self, sheet_id: str | None, site: str = "") -> dict[str, Any]:
        """Resumen de Search Console (últimos 28 días) para conversar sobre el sitio."""
        try:
            site_url, _ = await self._site(sheet_id, site)
            end = self.orch.today() - dt.timedelta(days=self.settings.gsc_lag_days)
            start = end - dt.timedelta(days=GSC_SNAPSHOT_DAYS - 1)
            rows = await self.orch.search_console.get_rows(site_url, start.isoformat(), end.isoformat())
        except Exception as e:  # noqa: BLE001
            return self.explain(sheet_id, e)
        by_query: dict[str, dict] = {}
        pages: Counter[str] = Counter()
        for row in rows:
            query, page = _gsc_parts(row)
            if page:
                pages[_path(page).strip("/").split("/")[0] or "(inicio)"] += 1
            item = by_query.setdefault(query, {"query": query, "clics": 0, "impresiones": 0, "pos": None,
                                               "_best": -1, "pagina": None})
            item["clics"] += int(row.get("clicks") or 0)
            impressions = int(row.get("impressions") or 0)
            item["impresiones"] += impressions
            if impressions > item["_best"]:
                item["_best"], item["pos"], item["pagina"] = impressions, round(float(row.get("position") or 0), 1), _path(page)
        queries = [{k: v for k, v in q.items() if k != "_best"} for q in by_query.values()]
        top = sorted(queries, key=lambda q: -q["clics"])[:10]
        opportunities = sorted((q for q in queries if (q["pos"] or 0) > 10), key=lambda q: -q["impresiones"])[:15]
        return {
            "ok": True, "sitio": site_url, "periodo": f"{start.isoformat()} a {end.isoformat()}",
            "busquedas_distintas": len(queries), "paginas_con_trafico": len({_gsc_parts(r)[1] for r in rows}),
            "secciones": dict(pages.most_common(8)),
            "top_por_clics": top,
            "oportunidades_pos_mayor_10": opportunities,
        }

    async def search_console(self, sheet_id: str | None, days: int = 28, start: str = "", end: str = "",
                             compare: bool = False, group: str = "query", page_filter: str = "",
                             query_filter: str = "", order: str = "clics", limit: int = 25,
                             min_impressions: int = 10, site: str = "") -> dict[str, Any]:
        """Consulta libre de Search Console: cualquier rango (hasta 16 meses), filtros, orden y comparación.

        Con `compare`, el período anterior tiene el mismo largo y termina el día antes de `start`.
        """
        if group not in GSC_GROUPS:
            return {"ok": False, "error": f"agrupar debe ser uno de: {', '.join(GSC_GROUPS)}."}
        if order not in GSC_ORDERS:
            return {"ok": False, "error": f"orden debe ser uno de: {', '.join(GSC_ORDERS)}."}
        if order.startswith(("perdida", "ganancia")):
            compare = True
        latest = self.orch.today() - dt.timedelta(days=self.settings.gsc_lag_days)
        earliest = self.orch.today() - dt.timedelta(days=GSC_MAX_DAYS)
        try:
            end_d = min(dt.date.fromisoformat(end), latest) if end else latest
            start_d = dt.date.fromisoformat(start) if start else end_d - dt.timedelta(days=max(1, int(days)) - 1)
        except ValueError:
            return {"ok": False, "error": "Las fechas van como AAAA-MM-DD."}
        start_d = max(start_d, earliest)
        if start_d > end_d:
            return {"ok": False, "error": f"El rango quedó vacío: Search Console tiene datos hasta {latest.isoformat()}."}
        span = (end_d - start_d).days + 1
        prev_end = start_d - dt.timedelta(days=1)
        prev_start = max(prev_end - dt.timedelta(days=span - 1), earliest)
        try:
            site_url, _ = await self._site(sheet_id, site)
            gsc = self.orch.search_console
            fetches = [gsc.get_rows(site_url, start_d.isoformat(), end_d.isoformat())]
            if compare and prev_start <= prev_end:
                fetches.append(gsc.get_rows(site_url, prev_start.isoformat(), prev_end.isoformat()))
            rows, *prev = await asyncio.gather(*fetches)
            prev_rows = prev[0] if prev else []
        except Exception as e:  # noqa: BLE001
            return self.explain(sheet_id, e)
        dims = GSC_GROUPS[group]
        now = aggregate_gsc(rows, dims, page_filter, query_filter)
        totals = {k: sum(i[k] for i in now.values()) for k in ("clics", "impresiones")}
        out: dict[str, Any] = {"ok": True, "sitio": site_url, "periodo": f"{start_d.isoformat()} a {end_d.isoformat()}",
                               "dias": span, "totales": totals, "filas_distintas": len(now)}
        if compare:
            before = aggregate_gsc(prev_rows, dims, page_filter, query_filter)
            out["periodo_anterior"] = f"{prev_start.isoformat()} a {prev_end.isoformat()}"
            out["totales_anterior"] = {k: sum(i[k] for i in before.values()) for k in ("clics", "impresiones")}
            items = compare_gsc(now, before, dims)
        else:
            items = list(now.values())
        limit = max(1, min(int(limit), GSC_MAX_ROWS))
        ranked = sort_gsc(items, order, min_impressions if order.endswith("posicion") else 0)
        out.update(orden=order, filas=ranked[:limit], total_que_cumplen=len(ranked),
                   datos_hasta=latest.isoformat(), historia_desde=earliest.isoformat())
        return out

    # ----------------------------------------------------------- sitio ----

    async def _inventory(self, sheet_id: str | None, domain: str = "") -> dict[str, Any]:
        """Inventario del sitio: el de la Sheet y, si no hay, el guardado por dominio (conversación sin Sheet)."""
        inventory = await self.orch.state_store.load(sheet_id, SITE_INVENTORY_KEY) if sheet_id else None
        if not inventory and domain:
            inventory = await self.orch.state_store.load(_site_key(domain), SITE_INVENTORY_KEY)
        return inventory or {}

    async def _save_inventory(self, sheet_id: str | None, domain: str, inventory: dict[str, Any]) -> None:
        await self.orch.state_store.save(_site_key(domain), SITE_INVENTORY_KEY, inventory)
        if sheet_id:
            await self.orch.state_store.save(sheet_id, SITE_INVENTORY_KEY, inventory)

    async def _domain(self, sheet_id: str | None, domain: str = "", site: str = "") -> str:
        if domain.strip():
            return _site_domain(domain)
        return (await self._site(sheet_id, site))[1]

    async def explore_site(self, sheet_id: str | None, domain: str = "", site: str = "") -> dict[str, Any]:
        """Lee el sitio (plataforma, sitemap, colecciones) y guarda el inventario para el análisis."""
        try:
            domain = await self._domain(sheet_id, domain, site)
        except Exception as e:  # noqa: BLE001
            return self.explain(sheet_id, e)
        try:
            inventory = await self.reader.explore(domain)
        except SiteUnavailable as e:
            return {"ok": False, "accesible": False, "error": str(e),
                    "que_hacer": ("Seguir con Search Console (review_site) y pedir a la persona las secciones "
                                  "y colecciones principales del sitio.")}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": f"No pude leer {domain}.", "detalle_tecnico": f"{type(e).__name__}: {e}"[:400]}
        try:
            await self._save_inventory(sheet_id, domain, inventory)
        except Exception as e:  # noqa: BLE001
            return self.explain(sheet_id, e)
        collections = sorted(inventory["colecciones"], key=lambda c: -(c.get("productos") or 0))
        return {
            "ok": True, "sitio": inventory["base_url"], "plataforma": inventory["plataforma"],
            "como_se_crean_urls": inventory["reglas_url"]["nota"],
            "urls_en_sitemap": len(inventory["urls"]), "secciones": inventory["secciones"],
            "colecciones_total": len(collections),
            "colecciones": [{"titulo": c["titulo"], "url": _path(c["url"]),
                             **({"productos": c["productos"]} if c.get("productos") is not None else {})}
                            for c in collections[:MAX_COLLECTIONS_SHOWN]],
            "avisos": inventory["avisos"],
        }

    async def read_page(self, sheet_id: str | None, url: str, site: str = "") -> dict[str, Any]:
        """Lee una página del sitio del cliente (title, H1, H2, texto, enlaces internos)."""
        try:
            domain = await self._domain(sheet_id, site=site)
        except Exception as e:  # noqa: BLE001
            return self.explain(sheet_id, e)
        try:
            return {"ok": True, **await self.reader.read_page(url, domain)}
        except (ValueError, SiteUnavailable) as e:
            return {"ok": False, "error": str(e)}
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": "No pude leer esa página.", "detalle_tecnico": f"{type(e).__name__}: {e}"[:400]}

    async def find_opportunities(self, sheet_id: str | None, site: str = "", days: int = OPPORTUNITY_DAYS,
                                 query_filter: str = "", min_impressions: int = 20,
                                 limit: int = MAX_ITEMS) -> dict[str, Any]:
        """Temas con demanda en Search Console que el sitio no cubre con una página propia.

        Si el sitio todavía no se recorrió, lo recorre (y guarda el inventario). Sin inventario
        igual responde, usando solo a qué página manda Google cada búsqueda.
        """
        try:
            site_url, domain = await self._site(sheet_id, site)
            end = self.orch.today() - dt.timedelta(days=self.settings.gsc_lag_days)
            start = end - dt.timedelta(days=max(7, min(int(days), GSC_MAX_DAYS)) - 1)
            rows = await self.orch.search_console.get_rows(site_url, start.isoformat(), end.isoformat())
        except Exception as e:  # noqa: BLE001
            return self.explain(sheet_id, e)
        warnings: list[str] = []
        inventory = await self._inventory(sheet_id, domain)
        if not inventory:
            try:
                inventory = await self.reader.explore(domain)
                await self._save_inventory(sheet_id, domain, inventory)
            except Exception as e:  # noqa: BLE001 - sin inventario se sigue con Search Console
                logger.warning("No pude recorrer %s para buscar oportunidades: %s", domain, e)
                inventory = {}
                warnings.append("No pude recorrer el sitio: no descarto las búsquedas que ya tienen una página "
                                "que Google todavía no muestra.")
        queries = list(aggregate_gsc(rows, ("query",)).values())
        landing = _top_pages(rows)
        for item in queries:
            item["pagina"] = landing.get(item["query"], "")
        result = page_opportunities(queries, site_pages(inventory), domain, query_filter=query_filter,
                                    min_impressions=max(1, int(min_impressions)),
                                    limit=max(1, min(int(limit), GSC_MAX_ROWS)))
        return {
            "ok": True, "sitio": site_url, "periodo": f"{start.isoformat()} a {end.isoformat()}",
            "paginas_del_sitio_revisadas": len(site_pages(inventory)),
            **result,
            "como_leerlo": ("«oportunidades» son temas que la gente busca y por los que el sitio aparece sin tener una "
                            "página dedicada (llega_hoy_a = la página que Google muestra hoy). Impresiones es demanda "
                            "real de Search Console, no volumen de búsqueda del mercado."),
            **({"avisos": warnings} if warnings else {}),
        }

    async def search_console_sites(self, domain: str = "") -> dict[str, Any]:
        """Propiedades de Search Console con acceso a datos, filtradas por dominio (incluye subdominios)."""
        try:
            sites = await self.orch.search_console.list_sites()
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "error": "No pude consultar las propiedades de Search Console.",
                    "que_hacer": "Reintentar; si se repite, avisar a datos.",
                    "detalle_tecnico": f"{type(e).__name__}: {e}"[:400]}
        wanted = _site_domain(domain) if domain.strip() else ""
        accessible = [
            {"sitio": s["siteUrl"], "acceso": "restringido" if s.get("permissionLevel") == "siteRestrictedUser" else "completo"}
            for s in sites
            if s.get("siteUrl") and s.get("permissionLevel") != "siteUnverifiedUser"  # sin acceso a datos
        ]
        found = [p for p in accessible
                 if not wanted or _site_domain(p["sitio"]) == wanted or _site_domain(p["sitio"]).endswith(f".{wanted}")]
        by_name = bool(wanted) and "." not in wanted  # «telcodemo» es un nombre, no un dominio
        if by_name:
            found = [p for p in accessible if wanted in _site_domain(p["sitio"])]
        out: dict[str, Any] = {"ok": True, "propiedades": found[:MAX_ITEMS], "total": len(found)}
        if wanted:
            exact = [p["sitio"] for p in found if _site_domain(p["sitio"]) == wanted]
            # La propiedad de dominio cubre todo el sitio; si no, solo una propiedad sin ambigüedad
            out["sugerida"] = next((s for s in exact if s.startswith("sc-domain:")), exact[0] if len(exact) == 1 else None)
            if by_name:
                out["nota"] = f"«{domain.strip()}» no es un dominio: son las propiedades cuyo dominio lo contiene."
                if not found:
                    out["que_hacer"] = "Preguntar el dominio completo o listar todas las propiedades (sin filtro)."
            elif not found:
                out["que_hacer"] = f"Agregar {GSC_ACCOUNT} como usuario Restringido en la propiedad del cliente en Search Console."
        return out

    # -------------------------------------------------------------- datos ----

    async def set_keywords(self, sheet_id: str, text: str, mode: Mode, source: str = "") -> dict[str, Any]:
        """Escribe la pestaña Semillas desde texto pegado en el chat."""
        incoming = parse_keywords(text)
        if not incoming:
            return {"ok": False, "error": "No encontré keywords en el texto (una por línea)."}
        for kw in incoming:
            if source and not kw.get("source"):
                kw["source"] = source
        sheets = self.orch.sheets
        try:
            current = [] if mode == "reemplazar" else [
                {"keyword": r.get("keyword") or r.get("Keyword"), "source": r.get("fuente"),
                 "search_volume": r.get("volumen"), "difficulty": r.get("dificultad"), "intent": r.get("intencion")}
                for r in await sheets.read_tab(sheet_id, self.settings.seeds_tab)
                if str(r.get("keyword") or r.get("Keyword") or "").strip()
            ]
            if mode == "quitar":
                drop = {dedupe_key(k["keyword"]) for k in incoming}
                result = [k for k in current if dedupe_key(k["keyword"]) not in drop]
            else:
                by_key = {dedupe_key(k["keyword"]): k for k in current}
                for kw in incoming:
                    by_key[dedupe_key(kw["keyword"])] = {**by_key.get(dedupe_key(kw["keyword"]), {}), **kw}
                result = list(by_key.values())
            rows = [SEED_COLUMNS] + [[k.get("keyword"), k.get("source") or "", k.get("search_volume") or "",
                                      k.get("difficulty") or "", k.get("intent") or ""] for k in result]
            await sheets.write_tabs(sheet_id, {self.settings.seeds_tab: rows})
        except Exception as e:  # noqa: BLE001
            return self.explain(sheet_id, e)
        return {"ok": True, "total": len(result), "recibidas": len(incoming),
                "con_volumen": sum(bool(k.get("search_volume")) for k in result)}

    async def set_own_data(self, sheet_id: str, table: str, mode: Literal["reemplazar", "agregar"]) -> dict[str, Any]:
        """Escribe la pestaña Datos propios desde una tabla pegada en el chat."""
        incoming = parse_table(table)
        if not incoming:
            return {"ok": False, "error": "No encontré una tabla: necesito encabezado y al menos una fila."}
        sheets = self.orch.sheets
        try:
            current = await sheets.read_tab(sheet_id, self.settings.own_data_tab)
            rows_in = incoming if mode == "reemplazar" else current + incoming
            columns = list(dict.fromkeys(c for r in rows_in for c in r))
            await sheets.write_tabs(sheet_id, {
                self.settings.own_data_tab: [columns] + [[r.get(c, "") for c in columns] for r in rows_in],
            })
        except Exception as e:  # noqa: BLE001
            return self.explain(sheet_id, e)
        out = {"ok": True, "filas": len(rows_in), "columnas": columns}
        if mode == "reemplazar" and current:
            out["filas_anteriores_borradas"] = len(current)  # el agente debe contarlo
        return out

    # ------------------------------------------------------------ etapas ----

    async def analyze_keywords(self, sheet_id: str, thread_id: str) -> dict[str, Any]:
        """Etapa A desde cero con lo que hay en la Sheet."""
        try:
            state = await self.orch.run_phase_1_and_2(sheet_id, thread_id, force=True)
        except Exception as e:  # noqa: BLE001
            return self.explain(sheet_id, e)
        return {"ok": True, "sheet_url": sheet_url(sheet_id), "pestanas": [TAB_KEYWORDS, TAB_DESCARTADOS],
                **self.keyword_report(state)}

    @staticmethod
    def keyword_report(state: RunState) -> dict[str, Any]:
        new = [k for k in state.keywords if k.get("ruta") == "create_new_url"]
        existing = [k for k in state.keywords if k.get("ruta") != "create_new_url"]
        # Sin `paginas_estimadas` (= filas de Datos propios): el modelo lo leía como páginas por keyword.
        # Cuántas URLs habrá lo dice el plan de URLs, no el análisis.
        avisos = [] if state.plataforma else ["El sitio no se exploró antes del análisis: no pude descartar keywords "
                                             "que ya tienen colección o página sin tráfico."]
        groups = [{"nombre": p["nombre"], "variables": p["variables"], "dato_que_cambia": p["dato_diferenciador"]}
                  for p in state.patrones if not p.get("descartado")]
        rejected_groups = [{"nombre": p["nombre"], "motivo": p.get("motivo")} for p in state.patrones if p.get("descartado")]
        return {
            "para_paginas_nuevas": [_keyword_view(k) for k in sorted(new, key=lambda k: -(k.get("score") or 0))][:MAX_ITEMS],
            "ya_tienen_pagina": [_keyword_view(k) for k in existing][:MAX_ITEMS],
            "descartadas": [{"keyword": d[3], "motivo": d[5]} for d in state.descartados if d[0] == "A"][:MAX_ITEMS],
            "grupos": groups, "grupos_descartados": rejected_groups,
            "totales": {"nuevas": len(new), "ya_tienen_pagina": len(existing),
                        "descartadas": sum(d[0] == "A" for d in state.descartados)},
            **({"avisos": avisos} if avisos else {}),
        }

    async def _write_decisions(self, sheet_id: str, tab: str, key_col: str, approve: set[str] | None,
                               reject: set[str], reason: str, keep=lambda r: True,
                               norm=dedupe_key) -> tuple[list[str], list[str]]:
        """Marca Aprobado en la pestaña; `approve=None` aprueba todo lo que no se rechaza."""
        rows = await self.orch.sheets.read_raw(sheet_id, tab)
        if not rows:
            raise InvalidRunState(f"La pestaña {tab} está vacía.")
        header = list(rows[0])
        for col in (APPROVED_COL, REJECT_REASON_COL):
            if col not in header:
                header.append(col)
        idx = {c: header.index(c) for c in header}
        approved, unknown = [], set(approve or set()) | set(reject)
        out = [header]
        for raw in rows[1:]:
            row = list(raw) + [""] * (len(header) - len(raw))
            record = dict(zip(header, row))
            value = norm(record.get(key_col))
            unknown.discard(value)
            if keep(record):
                if value in reject:
                    row[idx[APPROVED_COL]], row[idx[REJECT_REASON_COL]] = False, reason
                elif approve is None or value in approve:
                    row[idx[APPROVED_COL]], row[idx[REJECT_REASON_COL]] = True, ""
                    approved.append(str(record.get(key_col)))
                else:
                    row[idx[APPROVED_COL]], row[idx[REJECT_REASON_COL]] = "", ""
            out.append(row)
        await self.orch.sheets.write_tabs(sheet_id, {tab: out})
        return approved, sorted(unknown)

    async def plan_urls(self, sheet_id: str, thread_id: str, approve: list[str] | None,
                        reject: list[str], reason: str, force: list[str] | None = None) -> dict[str, Any]:
        """Registra qué keywords van y corre la Etapa B (rehace B si ya existía).

        `force`: keywords que la persona quiere como página nueva aunque el análisis las mandó a
        optimizar o las descartó. Se agregan a la selección y el plan lleva el riesgo anotado.
        """
        forced: list[dict] = []
        try:
            state = await self.orch.rewind(sheet_id, thread_id, RunStatus.WAITING_KEYWORD_APPROVAL)
            if force:
                forced, not_found = await self.orch.force_keywords(sheet_id, thread_id, force, reason)
                if not_found:
                    return {"ok": False, "error": "Esas keywords no están en el análisis.", "no_encontradas": not_found,
                            "que_hacer": "Guardarlas (set_keywords en modo agregar), volver a analizar y forzarlas."}
                state = await self.orch.get_state(sheet_id, thread_id)
                if approve is not None:
                    approve = [*approve, *force]
            new = {k["dedupe_key"] for k in state.keywords if k.get("ruta") == "create_new_url"}
            if not new:
                return {"ok": False, "error": "No hay keywords para páginas nuevas en este análisis.",
                        "que_hacer": "Cambiar o agregar keywords (con variantes, ej. «{servicio} en {ciudad}»)."}
            approved, unknown = await self._write_decisions(
                sheet_id, TAB_KEYWORDS, "keyword",
                None if approve is None else {dedupe_key(k) for k in approve},
                {dedupe_key(k) for k in reject}, reason or "rechazada en el chat",
                keep=lambda r: r.get("ruta") == "create_new_url",
            )
            typed = {dedupe_key(k): k for k in [*(approve or []), *reject]}
            unknown = [typed.get(u, u) for u in unknown]
            if not approved:
                return {"ok": False, "error": "Ninguna de esas keywords es de las que sirven para páginas nuevas.",
                        "no_encontradas": unknown, "nuevas_disponibles": [k["keyword"] for k in state.keywords
                                                                          if k["dedupe_key"] in new][:MAX_ITEMS]}
            state = await self.orch.run_phase_3(sheet_id, thread_id)
        except Exception as e:  # noqa: BLE001
            return self.explain(sheet_id, e)
        report = self.plan_report(state)
        if unknown:
            report["no_encontradas"] = unknown
        if forced:
            report["forzadas_por_la_persona"] = forced
        return {"ok": True, "sheet_url": sheet_url(sheet_id), "pestanas": [TAB_PLAN], **report}

    @staticmethod
    def plan_report(state: RunState) -> dict[str, Any]:
        urls = [{"id": p["url_id"], "url": _path(p["url"]), "keyword": p["keyword_principal"],
                 "otras_keywords": p.get("keywords_secundarias") or [],
                 "con_datos_propios": p.get("datos_propios") == "ok",
                 **({"forzada": True} if p.get("forzada") else {}),
                 **({"problema_url": [SLUG_ISSUES.get(i, i) for i in p.get("slug_issues") or []]}
                    if not p.get("slug_valid") else {})}
                for p in state.plan]
        return {"urls": urls[:MAX_ITEMS], "total_urls": len(urls),
                "sin_datos_propios": sum(not u["con_datos_propios"] and not u.get("forzada") for u in urls),
                "descartadas": [{"elemento": d[3], "motivo": d[5]} for d in state.descartados if d[0] == "B"][:MAX_ITEMS]}

    async def generate_content(self, sheet_id: str, thread_id: str, approve: list[str] | None,
                               reject: list[str], reason: str,
                               on_start: Callable[[], Awaitable[None]] | None = None,
                               force: bool = False) -> dict[str, Any]:
        """Registra qué URLs van y corre la Etapa C (rehace C si ya existía)."""
        try:
            state = await self.orch.rewind(sheet_id, thread_id, RunStatus.WAITING_URL_APPROVAL)
            available = [{"id": p["url_id"], "url": _path(p["url"]), "keyword": p.get("keyword_principal")}
                         for p in state.plan][:MAX_ITEMS]
            approve_ids, unknown = (None, []) if approve is None else resolve_plan_refs(state.plan, approve)
            reject_ids, unknown_rejected = resolve_plan_refs(state.plan, reject)
            unknown += unknown_rejected
            if approve is not None and not approve_ids:
                return {"ok": False, "error": "No encontré esas URLs en el plan.", "no_encontradas": unknown,
                        "urls_del_plan": available, "que_hacer": "Llamar de nuevo con el id de la lista (U001...)."}
            chosen = ({p["url_id"] for p in state.plan} if approve_ids is None else approve_ids) - reject_ids
            issues = stale_plan_issues(state, await self._inventory(sheet_id), chosen)
            if issues and not force:
                return {"ok": False, "error": "El plan se armó antes de revisar el sitio y tiene URLs con problemas.",
                        "urls_con_problemas": issues,
                        "que_hacer": ("Contar los problemas en una línea y preguntar: volver a analizar las keywords, "
                                      "o generar igual (llamar de nuevo con forzar=true) si la persona lo decide.")}
            if force:
                for page in state.plan:
                    if page["url_id"] in chosen:
                        page["forzada"] = True
                await self.orch._save(state)
            upper = lambda v: str(v or "").strip().upper()  # noqa: E731
            approved, _ = await self._write_decisions(
                sheet_id, TAB_PLAN, "url_id", approve_ids, reject_ids, reason or "rechazada en el chat", norm=upper,
            )
            if not approved:
                return {"ok": False, "error": "No quedó ninguna URL aprobada.", "no_encontradas": unknown,
                        "urls_del_plan": available}
            if on_start:
                await on_start()
            state = await self.orch.run_phase_4_to_7(sheet_id, thread_id)
        except Exception as e:  # noqa: BLE001
            return self.explain(sheet_id, e)
        summary = state.content_summary or {}
        return {"ok": True, "sheet_url": sheet_url(sheet_id), **({"no_encontradas": unknown} if unknown else {}),
                "generadas": summary.get("paginas_generadas"),
                "aprobadas_por_el_juez": summary.get("aprobadas"), "nota_promedio_juez": summary.get("score_promedio_juez"),
                "para_revision_humana": summary.get("revision_humana"), "errores": summary.get("errores"),
                "descartadas": [{"elemento": d[3], "motivo": d[5]} for d in state.descartados if d[0] == "C"][:MAX_ITEMS]}

    async def page_detail(self, sheet_id: str, url_id: str) -> dict[str, Any]:
        """Title, meta, H1 e intro de una URL generada, para revisarla en el chat."""
        url_id = url_id.strip().upper()
        try:
            content = await self.orch.sheets.read_tab(sheet_id, "Contenido")
            onpage = await self.orch.sheets.read_tab(sheet_id, "On-page")
        except Exception as e:  # noqa: BLE001
            return self.explain(sheet_id, e)
        c = next((r for r in content if str(r.get("url_id")).upper() == url_id), None)
        if c is None:
            return {"ok": False, "error": f"No hay contenido generado para {url_id}.",
                    "disponibles": [r.get("url_id") for r in content][:MAX_ITEMS]}
        o = next((r for r in onpage if str(r.get("url_id")).upper() == url_id), {})
        intro = str(c.get("intro") or "")
        return {"ok": True, "url": c.get("url"), "estado": c.get("estado"), "nota_juez": c.get("score_juez"),
                "comentario_juez": c.get("motivo_juez"), "title": o.get("title"),
                "meta_description": o.get("meta_description"), "h1": c.get("h1"),
                "intro": intro[:600] + ("…" if len(intro) > 600 else "")}

    async def keywords_status(self, sheet_id: str, thread_id: str) -> dict[str, Any]:
        """Último análisis de keywords guardado (sin volver a correrlo)."""
        state = await self._state(sheet_id, thread_id)
        if state is None or not state.keywords and state.status == RunStatus.NEW:
            return {"ok": False, "error": "Todavía no hay un análisis de keywords en esta conversación."}
        return {"ok": True, "paso_actual": self._step(state), **self.keyword_report(state),
                **({"plan": self.plan_report(state)} if state.plan else {})}

    # ------------------------------------------- seguimiento de URL críticas ----

    def watch_rule(self) -> WatchRule:
        s = self.settings
        return WatchRule(drop_pct=s.watch_drop_pct, min_clicks=s.watch_min_clicks,
                         min_impressions=s.watch_min_impressions, position_drop=s.watch_position_drop)

    async def _watches(self) -> dict[str, dict]:
        return (await self.orch.state_store.load(*WATCH_STORE) or {}).get("seguimientos") or {}

    async def _save_watches(self, watches: dict[str, dict]) -> None:
        await self.orch.state_store.save(*WATCH_STORE, {"seguimientos": watches})

    def _watch_view(self, watch: dict) -> dict[str, Any]:
        history = watch.get("historial") or []
        return {"sitio": watch["sitio"], "urls": watch["urls"], "total": len(watch["urls"]),
                "avisos_registrados": len(history),
                **({"ultimo_aviso": history[-1]["fecha"]} if history else {}),
                "revision": f"todos los días: últimos {self.settings.watch_days} días contra los "
                            f"{self.settings.watch_days} anteriores",
                "avisa_cuando": self.watch_rule().describe()}

    async def watch_urls(self, sheet_id: str | None, site: str, space: str, urls: list[str],
                         mode: Literal["agregar", "reemplazar", "quitar", "detener"] = "agregar") -> dict[str, Any]:
        """Guarda qué URL del sitio se siguen y en qué espacio de Chat se avisa (un seguimiento por espacio y sitio)."""
        if mode not in ("agregar", "reemplazar", "quitar", "detener"):
            return {"ok": False, "error": "modo debe ser agregar, reemplazar, quitar o detener."}
        try:
            site_url, domain = await self._site(sheet_id, site)
        except Exception as e:  # noqa: BLE001
            return self.explain(sheet_id, e)
        watches = await self._watches()
        key = f"{space}|{site_url}"
        watch = watches.get(key) or {"sitio": site_url, "dominio": domain, "espacio": space, "urls": [],
                                     "avisado": {}, "creado": self.orch.today().isoformat()}
        if mode == "detener":
            if not watch["urls"]:
                return {"ok": False, "error": f"No estoy siguiendo URL de {domain} en esta conversación."}
            stopped = len(watch["urls"])
            self._keep_or_drop(watches, key, {**watch, "urls": [], "avisado": {}})
            await self._save_watches(watches)
            return {"ok": True, "sitio": site_url, "detenido": True, "urls_que_dejo_de_seguir": stopped,
                    "avisos_registrados": len(watch.get("historial") or [])}

        clean, foreign = [], []
        for raw in urls or []:
            url = str(raw).strip()
            if not url:
                continue
            host = "" if url.startswith("/") else url_key(url).split("/", 1)[0]
            (foreign if host and host != domain and not host.endswith(f".{domain}") else clean).append(url)
        if not clean:
            return {"ok": False, "error": "No recibí URL de este sitio." if foreign else "Faltan las URL.",
                    **({"no_son_del_sitio": foreign} if foreign else {}),
                    "que_hacer": f"Pedir las URL de {domain} que hay que seguir."}
        current = {url_key(u): u for u in ([] if mode == "reemplazar" else watch["urls"])}
        if mode == "quitar":
            missing = [u for u in clean if url_key(u) not in current]
            for u in clean:
                current.pop(url_key(u), None)
        else:
            missing = []
            for u in clean:
                current.setdefault(url_key(u), u)
        if mode != "quitar" and await self._has_search_console(site_url) is False:
            return {"ok": False, "urls": clean,
                    "error": f"No tengo acceso a Search Console de {domain}: sin eso no puedo seguir sus URL.",
                    "que_hacer": f"Avisar que estas URL no quedaron en seguimiento y que para seguirlas hay que agregar "
                                 f"{GSC_ACCOUNT} como usuario Restringido en la propiedad {site_url}."}
        if len(current) > WATCH_MAX_URLS:
            return {"ok": False, "error": f"Sigo como máximo {WATCH_MAX_URLS} URL por sitio en una conversación."}
        watch["urls"] = list(current.values())
        watch["avisado"] = {u: d for u, d in watch.get("avisado", {}).items() if u in watch["urls"]}
        self._keep_or_drop(watches, key, watch)
        await self._save_watches(watches)
        out = {"ok": True, **self._watch_view(watch), "avisos_en": "esta conversación"}
        if foreign:
            out["no_son_del_sitio"] = foreign
        if missing:
            out["no_estaban_en_la_lista"] = missing
        return out

    async def watch_urls_by_site(self, sheet_id: str | None, site: str, space: str, urls: list[str],
                                 mode: Literal["agregar", "reemplazar", "quitar", "detener"] = "agregar") -> dict[str, Any]:
        """Como `watch_urls`, pero cada URL completa va al seguimiento de la propiedad de Search Console de
        su host. Así un mismo mensaje puede traer URL de varios sitios, y no hace falta fijar el sitio antes.
        Las rutas solas (`/planes`) y las URL del sitio de la conversación siguen yendo a ese sitio."""
        own_domain, covers_subdomains = "", False
        if sheet_id or site:
            try:
                own_site, own_domain = await self._site(sheet_id, site)
                covers_subdomains = own_site.startswith("sc-domain:")
            except Exception:  # noqa: BLE001 - sin sitio válido, cada URL se resuelve por su host
                own_domain = ""
        own: list[str] = []
        by_host: dict[str, list[str]] = {}
        for raw in urls or []:
            url = str(raw).strip()
            host = "" if not url or url.startswith("/") else url_key(url).split("/", 1)[0]
            if not host or host == own_domain or (covers_subdomains and host.endswith(f".{own_domain}")):
                own.append(url)
            else:
                by_host.setdefault(host, []).append(url)
        if mode == "detener" or not by_host:
            if not (sheet_id or site):
                return {"ok": False, "error": "Todavía no sé con qué sitio trabajar.",
                        "que_hacer": "Pedir las URL completas (con dominio) o el dominio del sitio."}
            return await self.watch_urls(sheet_id, site, space, urls, mode)

        results: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        if any(u for u in own):
            if own_domain:
                results.append(await self.watch_urls(sheet_id, site, space, own, mode))
            else:
                skipped.append({"urls": own, "motivo": "Son rutas sin dominio y la conversación no tiene sitio."})
        for host, group in by_host.items():
            resolved = await self.use_site(host)
            if not resolved.get("ok"):
                skipped.append({"urls": group, "motivo": resolved.get("error"),
                                **({"propiedades": resolved["propiedades"]} if resolved.get("propiedades") else {})})
            elif not resolved.get("search_console"):
                skipped.append({"urls": group, "motivo": resolved["aviso"]})
            else:
                results.append(await self.watch_urls(None, resolved["sitio"], space, group, mode))
        saved = [r for r in results if r.get("ok")]
        skipped += [{"motivo": r.get("error"), **{k: v for k, v in r.items() if k not in ("ok", "error")}}
                    for r in results if not r.get("ok")]
        if len(saved) == 1 and not skipped:
            return saved[0]
        return {"ok": bool(saved), "seguimientos": saved, "total_urls": sum(r["total"] for r in saved),
                **({"sin_seguimiento": skipped} if skipped else {}),
                **({} if saved else {"error": "No pude dejar ninguna URL en seguimiento."})}

    async def _has_search_console(self, site_url: str) -> bool | None:
        """¿La cuenta del agente ve datos de esa propiedad? None si no se pudo consultar (no se afirma nada)."""
        try:
            sites = await self.orch.search_console.list_sites()
        except Exception:  # noqa: BLE001
            return None
        wanted = site_url.rstrip("/")
        return any(str(s.get("siteUrl") or "").rstrip("/") == wanted
                   and s.get("permissionLevel") != "siteUnverifiedUser" for s in sites)

    @staticmethod
    def _keep_or_drop(watches: dict[str, dict], key: str, watch: dict) -> None:
        """Un seguimiento sin URL se borra, salvo que tenga avisos registrados: el historial se conserva."""
        if watch["urls"] or watch.get("historial"):
            watches[key] = watch
        else:
            watches.pop(key, None)

    async def watched(self, space: str) -> dict[str, Any]:
        """Seguimientos que avisan en este espacio de Chat."""
        found = [self._watch_view(w) for w in (await self._watches()).values()
                 if w["espacio"] == space and w["urls"]]
        return {"ok": True, "seguimientos": found, "total": len(found)}

    async def watch_history(self, space: str, url: str = "", limit: int = MAX_ITEMS) -> dict[str, Any]:
        """Avisos que se han enviado en este espacio (el registro de caídas), del más reciente al más antiguo."""
        wanted = url_key(url) if url.strip() else ""
        entries = []
        for watch in (await self._watches()).values():
            if watch["espacio"] != space:
                continue
            for entry in watch.get("historial") or []:
                key = url_key(entry["url"])
                if not wanted or key == wanted or key.endswith(wanted):
                    entries.append({"sitio": watch["sitio"], **entry})
        entries.sort(key=lambda e: e["fecha"], reverse=True)
        limit = max(1, min(int(limit), GSC_MAX_ROWS))
        return {"ok": True, "avisos": entries[:limit], "total": len(entries),
                **({} if entries else {"nota": "No hay avisos registrados" + (" para esa URL." if wanted else ".")})}

    async def check_watch(self, watch: dict) -> dict[str, Any]:
        """Compara los últimos `watch_days` días con datos contra los anteriores para las URL de un seguimiento."""
        latest = self.orch.today() - dt.timedelta(days=self.settings.gsc_lag_days)
        current, previous = periods(latest, self.settings.watch_days)
        gsc = self.orch.search_console
        rows, prev_rows = await asyncio.gather(
            gsc.get_rows(watch["sitio"], current[0].isoformat(), current[1].isoformat()),
            gsc.get_rows(watch["sitio"], previous[0].isoformat(), previous[1].isoformat()))
        compared = compare_urls(page_totals(rows, watch["urls"]), page_totals(prev_rows, watch["urls"]),
                                self.watch_rule())
        return {"sitio": watch["sitio"], "dominio": watch["dominio"], "actual": current, "anterior": previous,
                "urls": compared}

    async def check_watched(self, space: str) -> dict[str, Any]:
        """Revisión a pedido, para la conversación: devuelve las cifras de todas las URL seguidas (no publica)."""
        watches = [w for w in (await self._watches()).values() if w["espacio"] == space and w["urls"]]
        if not watches:
            return {"ok": False, "error": "No estoy siguiendo ninguna URL en esta conversación.",
                    "que_hacer": "Preguntar qué URL hay que seguir."}
        out = []
        for watch in watches:
            try:
                result = await self.check_watch(watch)
            except Exception as e:  # noqa: BLE001
                return self.explain(None, e)
            out.append({"sitio": result["sitio"],
                        "periodo": f"{result['actual'][0].isoformat()} a {result['actual'][1].isoformat()}",
                        "periodo_anterior": f"{result['anterior'][0].isoformat()} a {result['anterior'][1].isoformat()}",
                        "con_cambio_importante": [u for u in result["urls"] if u["motivos"]][:MAX_ITEMS],
                        "sin_cambio_importante": [{k: v for k, v in u.items() if k != "motivos"}
                                                  for u in result["urls"] if not u["motivos"]][:MAX_ITEMS],
                        "total_urls": len(result["urls"])})
        return {"ok": True, "revisiones": out}

    async def run_watches(self, poster: Any, force: bool = False) -> dict[str, Any]:
        """Revisión programada: recorre todos los seguimientos y publica en su espacio solo si hay un cambio
        importante que no se haya avisado hace poco. Con `force` publica siempre (también «sin cambios»)."""
        watches = await self._watches()
        active = {k: w for k, w in watches.items() if w["urls"]}
        summary: dict[str, Any] = {"ok": True, "seguimientos": len(active), "avisos": 0, "errores": 0, "detalle": []}
        for key, watch in active.items():
            entry: dict[str, Any] = {"sitio": watch["sitio"], "espacio": watch["espacio"]}
            try:
                result = await self.check_watch(watch)
                latest = result["actual"][1]
                alerted = watch.setdefault("avisado", {})
                changes = [u for u in result["urls"] if u["motivos"] and (
                    force or not recently_alerted(alerted, u["url"], latest, self.settings.watch_realert_days))]
                entry["cambios"] = len(changes)
                if changes or force:
                    text = alert_text(watch["dominio"], result["actual"], changes, len(watch["urls"]))
                    await poster.post(watch["espacio"], None, {"text": text})
                    summary["avisos"] += 1
                    span = f"{result['actual'][0].isoformat()} a {result['actual'][1].isoformat()}"
                    history = watch.setdefault("historial", [])
                    for change in changes:
                        alerted[change["url"]] = latest.isoformat()
                        history.append({"fecha": self.orch.today().isoformat(), "periodo": span, **change})
                    del history[:-WATCH_HISTORY_MAX]
                watch["ultima_revision"] = self.orch.today().isoformat()
            except Exception as e:  # noqa: BLE001 - un seguimiento que falla no corta los demás
                logger.exception("Falló el seguimiento %s", key)
                summary["errores"] += 1
                entry["error"] = f"{type(e).__name__}: {e}"[:300]
                try:  # el silencio no debe confundirse con «todo bien»
                    await poster.post(watch["espacio"], None, {"text": (
                        f"⚠️ Hoy no pude revisar las URL que sigo de {watch['dominio']}. Lo vuelvo a intentar mañana.")})
                except Exception:  # noqa: BLE001
                    logger.exception("Tampoco pude avisar en %s", watch["espacio"])
            summary["detalle"].append(entry)
        if active:
            await self._save_watches(watches)
        return summary
