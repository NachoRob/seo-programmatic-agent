"""Agente conversacional de SEO programático para Google Chat (ADK + Gemini).

La persona conversa; el agente investiga con sus herramientas (Search Console, el
sitio, oportunidades de páginas nuevas) con solo saber el dominio. La Google Sheet
entra recién cuando hay algo que guardar o crear: ahí el agente la llena, corre el
motor (scoring, slugs, validadores, juez) y la deja como entregable.

- `build_chat_agent()`: el `LlmAgent` con sus herramientas (también es el
  `root_agent` de `adk web`).
- `ChatConversation`: corre un turno con el historial guardado por conversación
  (Firestore) y devuelve el texto ya en formato de Google Chat.
- `notify()`: las herramientas largas avisan cuánto van a tardar; la app de Chat
  usa ese aviso como respuesta inmediata (límite de 30 s) o lo publica en el hilo.
"""

from __future__ import annotations

import contextvars
import datetime as dt
import logging
import re
import time
from typing import Any, Awaitable, Callable
from zoneinfo import ZoneInfo

from google.adk.agents import Agent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from src.agent.chat_actions import GSC_ACCOUNT, SeoChatActions
from src.agent.memory_manager import APP_NAME, ConversationStore
from src.agent.service import SeoRunService, normalize_domain
from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

SHEET_KEY = "sheet_id"
SITE_KEY = "site_url"  # sitio fijado en la conversación (propiedad de Search Console), con o sin Sheet
PREVIOUS_SESSION_KEY = "sesion_anterior"  # fecha de la conversación anterior, cuando se descartó por antigua
CONVERSATION_KEY = "conversation_id"
CHAT_LIMIT = 3900  # Google Chat corta en 4096 caracteres por mensaje

# ------------------------------------------------------------- avisos ----

Notifier = Callable[[str], Awaitable[None]]
_notifier: contextvars.ContextVar[Notifier | None] = contextvars.ContextVar("seo_chat_notifier", default=None)


def set_notifier(notifier: Notifier | None) -> contextvars.Token:
    return _notifier.set(notifier)


async def notify(text: str) -> None:
    """Aviso de una herramienta larga ("tarda ~5 min"). Sin app de Chat, no hace nada."""
    notifier = _notifier.get()
    if notifier:
        try:
            await notifier(text)
        except Exception:  # noqa: BLE001 - un aviso fallido no corta la herramienta
            logger.exception("No pude enviar el aviso al chat")


# ------------------------------------------------------- herramientas ----

_actions: SeoChatActions | None = None


def get_actions() -> SeoChatActions:
    global _actions
    if _actions is None:
        _actions = SeoChatActions(SeoRunService())
    return _actions


def set_actions(actions: SeoChatActions | None) -> None:
    """Para tests: reemplaza las acciones que usan las herramientas."""
    global _actions
    _actions = actions


def _conversation(tool_context: ToolContext) -> str:
    return tool_context.state.get(CONVERSATION_KEY) or tool_context.session.id


def _space(tool_context: ToolContext) -> str:
    """Espacio de Google Chat de la conversación (un hilo es `spaces/X/threads/Y`)."""
    return _conversation(tool_context).split("/threads/")[0]


def _sheet(tool_context: ToolContext) -> str | None:
    return tool_context.state.get(SHEET_KEY)


def _site(tool_context: ToolContext) -> str:
    return tool_context.state.get(SITE_KEY) or ""


NO_SHEET = {"ok": False, "error": "Para guardar o crear hace falta una Google Sheet y esta conversación no tiene.",
            "que_hacer": "Pedir en una línea la URL de una Google Sheet en blanco compartida como Editor con la "
                         "cuenta del agente, y seguir con lo que la persona pidió apenas la entregue."}
NO_SITE = {"ok": False, "error": "Todavía no sé con qué sitio trabajar.",
           "que_hacer": "Si la persona ya dijo el dominio, fijarlo con use_site en este turno; si no, preguntarlo."}


def _scope(tool_context: ToolContext) -> tuple[str | None, str] | None:
    """(Sheet, sitio) para las herramientas de consulta, que no necesitan Sheet. None si no hay ninguno."""
    sheet_id, site = _sheet(tool_context), _site(tool_context)
    return (sheet_id, site) if sheet_id or site else None


async def use_site(dominio: str, tool_context: ToolContext) -> dict[str, Any]:
    """Fija el sitio del cliente para esta conversación a partir de su dominio. No necesita Sheet:
    con esto ya se puede consultar Search Console, recorrer el sitio y buscar oportunidades.

    Args:
        dominio: Dominio del cliente (libreriademo.cl) o la propiedad exacta de Search Console.
    """
    result = await get_actions().use_site(dominio)
    if result.get("ok"):
        tool_context.state[SITE_KEY] = result["sitio"]
    return result


async def use_sheet(sheet_url: str, tool_context: ToolContext) -> dict[str, Any]:
    """Conecta la Google Sheet donde quedarán los resultados de esta conversación.

    Revisa el acceso y crea las pestañas que falten sin tocar las que tienen datos.

    Args:
        sheet_url: URL (o ID) de la Google Sheet.
    """
    result = await get_actions().use_sheet(sheet_url)
    if result.get("ok"):
        tool_context.state[SHEET_KEY] = result["sheet_id"]
        if site := _site(tool_context):  # la conversación ya tenía sitio: pasa a la Sheet con su inventario
            result.update(await get_actions().link_site(result["sheet_id"], site))
        return {**result, **await get_actions().overview(result["sheet_id"], _conversation(tool_context))}
    return result


async def get_overview(tool_context: ToolContext) -> dict[str, Any]:
    """Con qué sitio se trabaja, qué hay guardado (cliente, keywords, datos propios) y en qué paso
    va el trabajo. Sin Sheet, dice el sitio fijado y si ya se recorrió."""
    if not (sheet_id := _sheet(tool_context)):
        return await get_actions().site_overview(_site(tool_context)) if _site(tool_context) else NO_SITE
    return await get_actions().overview(sheet_id, _conversation(tool_context))


async def set_client_info(tool_context: ToolContext, cliente: str = "", sitio: str = "", pais: str = "",
                          trato: str = "", tipo_schema: str = "") -> dict[str, Any]:
    """Guarda los datos del cliente. Solo se actualiza lo que venga con valor.

    Args:
        cliente: Nombre de la marca, como debe aparecer en el contenido.
        sitio: Dominio tal como está en Search Console (https://www.cliente.cl/ o sc-domain:cliente.cl).
        pais: País del público (por defecto Chile).
        trato: "tuteo" o "usted".
        tipo_schema: Service, Product, LocalBusiness, Article o BreadcrumbList (categorías de ecommerce).
    """
    if not (sheet_id := _sheet(tool_context)):
        return NO_SHEET
    return await get_actions().set_client(sheet_id, {"cliente": cliente, "sitio": sitio, "pais": pais,
                                                     "trato": trato, "tipo_schema": tipo_schema})


async def list_search_console_sites(dominio: str = "") -> dict[str, Any]:
    """Propiedades de Search Console a las que la cuenta del agente tiene acceso. Úsala para saber
    cómo se llama exactamente la propiedad del cliente antes de guardar el sitio.

    Args:
        dominio: Dominio del cliente (por ejemplo libreriademo.cl) para filtrar; vacío lista todas. Con solo
            un nombre («telcodemo») devuelve las propiedades cuyo dominio lo contiene.
    """
    return await get_actions().search_console_sites(dominio)


async def search_console(tool_context: ToolContext, dias: int = 28, desde: str = "", hasta: str = "",
                         comparar: bool = False, agrupar: str = "query", filtro_pagina: str = "",
                         filtro_consulta: str = "", orden: str = "clics", limite: int = 25,
                         impresiones_minimas: int = 10) -> dict[str, Any]:
    """Consulta Search Console del cliente con cualquier rango (hasta 16 meses), filtros y comparación
    contra el período anterior del mismo largo. Úsala para cualquier pregunta sobre rendimiento:
    qué pierde o gana clics, impresiones o posición, qué búsquedas llegan a una URL, etc.

    Args:
        dias: Largo del período, terminando en el último día con datos (ej. 28, 90, 365).
        desde: Fecha inicial AAAA-MM-DD (opcional; reemplaza `dias`).
        hasta: Fecha final AAAA-MM-DD (opcional).
        comparar: true para comparar con el período anterior del mismo largo.
        agrupar: "query" (búsquedas), "page" (URLs) o "ambas" (búsqueda + URL).
        filtro_pagina: Solo URLs que contienen este texto (ej. "/collections/cirugia").
        filtro_consulta: Solo búsquedas que contienen este texto (ej. "libros de").
        orden: clics, impresiones, posicion, perdida_clics, perdida_impresiones, perdida_posicion,
            ganancia_clics, ganancia_impresiones o ganancia_posicion (las de pérdida y ganancia comparan solas).
        limite: Filas a devolver (máximo 50).
        impresiones_minimas: Para órdenes por posición, ignora filas con menos impresiones.
    """
    if not (scope := _scope(tool_context)):
        return NO_SITE
    return await get_actions().search_console(
        scope[0], days=dias, start=desde, end=hasta, compare=comparar, group=agrupar, page_filter=filtro_pagina,
        query_filter=filtro_consulta, order=orden, limit=limite, min_impressions=impresiones_minimas, site=scope[1])


async def find_opportunities(tool_context: ToolContext, dias: int = 90, tema: str = "",
                             impresiones_minimas: int = 20, limite: int = 25) -> dict[str, Any]:
    """Busca páginas nuevas que valdría la pena crear: temas que la gente busca en Google, por los que
    el sitio ya aparece, y que no tienen una página propia. Cruza Search Console con las páginas del
    sitio (lo recorre si hace falta). Úsala ante cualquier pregunta abierta sobre qué URLs o páginas
    nuevas crear, dónde hay oportunidades o qué keywords faltan. No necesita Sheet.

    Args:
        dias: Período de Search Console a revisar (por defecto 90).
        tema: Solo búsquedas que contienen este texto (ej. "libros de"); vacío revisa todas.
        impresiones_minimas: Impresiones mínimas del tema en el período para mostrarlo.
        limite: Temas a devolver (máximo 50).
    """
    if not (scope := _scope(tool_context)):
        return NO_SITE
    await notify("⏳ Cruzando Search Console con las páginas del sitio. Toma cerca de un minuto.")
    return await get_actions().find_opportunities(scope[0], site=scope[1], days=dias, query_filter=tema,
                                                  min_impressions=impresiones_minimas, limit=limite)


async def review_site(tool_context: ToolContext) -> dict[str, Any]:
    """Resumen rápido de Search Console de los últimos 28 días para conocer el sitio: búsquedas top,
    secciones y búsquedas con impresiones bajo la posición 10. Para cualquier otra consulta
    (otro rango, comparar períodos, una URL) usa search_console."""
    if not (scope := _scope(tool_context)):
        return NO_SITE
    return await get_actions().site_snapshot(scope[0], site=scope[1])


async def explore_site(tool_context: ToolContext, dominio: str = "") -> dict[str, Any]:
    """Recorre el sitio del cliente: plataforma (Shopify, WordPress...), cómo se pueden crear URLs ahí,
    secciones del sitemap y colecciones o categorías que ya existen. Lo que encuentra queda guardado y el
    análisis de keywords lo usa para no proponer páginas que ya existen.

    Args:
        dominio: Dominio a explorar; vacío usa el sitio guardado del cliente.
    """
    scope = _scope(tool_context)
    if not scope and not dominio.strip():
        return NO_SITE
    await notify("⏳ Recorriendo el sitio, toma menos de un minuto.")
    sheet_id, site = scope or (None, "")
    return await get_actions().explore_site(sheet_id, dominio, site=site)


async def read_page(url: str, tool_context: ToolContext) -> dict[str, Any]:
    """Lee una página del sitio del cliente: title, meta description, H1, H2, texto principal y
    enlaces internos. Úsala para entender qué vende o publica el cliente (portada, una colección,
    una categoría) antes de proponer páginas.

    Args:
        url: URL completa o ruta (por ejemplo /collections/pediatria). Solo del sitio del cliente.
    """
    if not (scope := _scope(tool_context)):
        return NO_SITE
    return await get_actions().read_page(scope[0], url, site=scope[1])


async def set_keywords(keywords: str, tool_context: ToolContext, modo: str = "reemplazar",
                       fuente: str = "") -> dict[str, Any]:
    """Guarda la lista de keywords con la que se trabajará.

    Args:
        keywords: Una keyword por línea. Opcional por línea: "keyword | volumen | dificultad | intención".
            Se puede pasar tal cual lo que pegó el usuario.
        modo: "reemplazar" (lista nueva), "agregar" o "quitar".
        fuente: De dónde salieron (Ubersuggest, Search Console, cliente...).
    """
    if not (sheet_id := _sheet(tool_context)):
        return NO_SHEET
    if modo not in ("reemplazar", "agregar", "quitar"):
        return {"ok": False, "error": "modo debe ser reemplazar, agregar o quitar."}
    return await get_actions().set_keywords(sheet_id, keywords, modo, fuente)


async def set_own_data(table: str, tool_context: ToolContext, modo: str = "reemplazar") -> dict[str, Any]:
    """Guarda los datos reales del cliente por variante (una fila por página posible).

    Args:
        table: Tabla con encabezado en la primera línea, tal como la pegó el usuario (copiada desde
            Sheets/Excel, markdown o CSV). La primera columna es la variable (ciudad, comuna, producto).
        modo: "agregar" si la persona dice agregar, sumar, «también» o pega la tabla en partes;
            "reemplazar" solo si pide cambiar los datos (borra los anteriores).
    """
    if not (sheet_id := _sheet(tool_context)):
        return NO_SHEET
    if modo not in ("reemplazar", "agregar"):
        return {"ok": False, "error": "modo debe ser reemplazar o agregar."}
    return await get_actions().set_own_data(sheet_id, table, modo)


async def analyze_keywords(tool_context: ToolContext) -> dict[str, Any]:
    """Analiza las keywords guardadas: cruza con Search Console, agrupa en patrones y decide cuáles
    sirven para páginas nuevas. Tarda varios minutos. Rehace el análisis desde cero (las selecciones
    y el plan anteriores se pierden)."""
    if not (sheet_id := _sheet(tool_context)):
        return NO_SHEET
    await notify("⏳ Analizando las keywords contra Search Console. Toma unos 5 minutos, te aviso aquí.")
    return await get_actions().analyze_keywords(sheet_id, _conversation(tool_context))


async def get_keyword_analysis(tool_context: ToolContext) -> dict[str, Any]:
    """Último análisis de keywords (y el plan de URLs si existe), sin volver a correrlo."""
    if not (sheet_id := _sheet(tool_context)):
        return NO_SHEET
    return await get_actions().keywords_status(sheet_id, _conversation(tool_context))


async def plan_urls(keywords: list[str], todas: bool, rechazar: list[str], tool_context: ToolContext,
                    motivo: str = "", forzar: list[str] | None = None) -> dict[str, Any]:
    """Registra qué keywords para páginas nuevas eligió el usuario y arma el plan de URLs.

    Se puede volver a llamar para cambiar la selección (rehace el plan).

    Args:
        keywords: Keywords elegidas, escritas como en el análisis. Vacía si `todas` es true.
        todas: true para usar todas las keywords para páginas nuevas menos las de `rechazar`.
        rechazar: Keywords que el usuario no quiere.
        motivo: Por qué las rechazó o por qué fuerza otras, si lo dijo.
        forzar: Keywords que la persona quiere como página nueva aunque el análisis las mandó a
            optimizar una página existente o las descartó. Úsalo cuando la persona lo decide después
            de oír el riesgo una vez; el riesgo queda anotado en la Sheet.
    """
    if not (sheet_id := _sheet(tool_context)):
        return NO_SHEET
    await notify("⏳ Armando el plan de URLs, toma un par de minutos.")
    return await get_actions().plan_urls(sheet_id, _conversation(tool_context), None if todas else keywords,
                                         rechazar, motivo, force=forzar or None)


async def generate_content(url_ids: list[str], todas: bool, rechazar: list[str], tool_context: ToolContext,
                           motivo: str = "", forzar: bool = False) -> dict[str, Any]:
    """Registra qué URLs del plan eligió el usuario y genera su contenido, title, meta, schema y
    enlaces internos (con validadores y juez). Tarda varios minutos. Se puede volver a llamar para
    regenerar.

    Args:
        url_ids: IDs de las URLs elegidas (U001, U002...); también sirve la URL o su keyword.
            Vacía si `todas` es true.
        todas: true para generar todas las URLs del plan menos las de `rechazar`.
        rechazar: IDs que el usuario no quiere.
        motivo: Por qué las rechazó, si lo dijo.
        forzar: true si la persona decidió generar aunque el plan tenga avisos (páginas que pueden
            competir con otras o sin datos propios).
    """
    if not (sheet_id := _sheet(tool_context)):
        return NO_SHEET
    return await get_actions().generate_content(
        sheet_id, _conversation(tool_context), None if todas else url_ids, rechazar, motivo,
        on_start=lambda: notify("⏳ Escribiendo y revisando el contenido. Toma varios minutos, te aviso aquí."),
        force=forzar)


async def show_page(url_id: str, tool_context: ToolContext) -> dict[str, Any]:
    """Title, meta description, H1, intro y nota del juez de una URL ya generada.

    Args:
        url_id: ID de la URL (U001...).
    """
    if not (sheet_id := _sheet(tool_context)):
        return NO_SHEET
    return await get_actions().page_detail(sheet_id, url_id)


async def save_client_preference(rule: str, tool_context: ToolContext, dominio: str = "") -> dict[str, Any]:
    """Guarda una regla del cliente para el contenido (tono, palabras prohibidas, formato de URLs).

    Args:
        rule: La regla, en una oración.
        dominio: Dominio del cliente; si se omite, se usa el sitio guardado.
    """
    if not dominio:
        if not (sheet_id := _sheet(tool_context)):
            return NO_SHEET
        dominio = ((await get_actions().overview(sheet_id, _conversation(tool_context))).get("cliente") or {}).get("sitio", "")
    if not dominio:
        return {"ok": False, "error": "No sé el dominio del cliente todavía."}
    return await get_actions().service.save_preference(normalize_domain(dominio.replace("sc-domain:", "")), rule)


async def watch_urls(urls: list[str], tool_context: ToolContext, modo: str = "agregar") -> dict[str, Any]:
    """Sigue URL críticas del sitio: quedan guardadas, se revisan solas todos los días en Search Console y el
    aviso llega a esta misma conversación solo cuando una cae de forma importante.

    Args:
        urls: URL a seguir, completas (pueden ser de varios sitios: cada una queda en la propiedad de Search
            Console de su dominio, sin fijar el sitio antes) o solo la ruta. Vacío con modo "detener".
        modo: "agregar" (suma a la lista), "reemplazar" (cambia toda la lista), "quitar" (saca esas URL) o
            "detener" (deja de seguir este sitio en esta conversación).
    """
    space = _space(tool_context)
    if not space.startswith("spaces/"):
        return {"ok": False, "error": "El seguimiento con aviso solo funciona desde Google Chat."}
    scope = _scope(tool_context) or (None, "")
    return await get_actions().watch_urls_by_site(scope[0], scope[1], space, urls, modo)  # type: ignore[arg-type]


async def list_watched_urls(tool_context: ToolContext) -> dict[str, Any]:
    """URL que se están siguiendo con aviso en esta conversación, con la regla que dispara el aviso."""
    return await get_actions().watched(_space(tool_context))


async def check_watched_urls(tool_context: ToolContext) -> dict[str, Any]:
    """Revisa ahora las URL seguidas en esta conversación (últimos días contra los anteriores) y devuelve
    las cifras de cada una. No espera a la revisión diaria."""
    return await get_actions().check_watched(_space(tool_context))


async def watch_history(tool_context: ToolContext, url: str = "", limite: int = 25) -> dict[str, Any]:
    """Registro de los avisos enviados en esta conversación: qué URL cayó, en qué fecha, en qué período y con
    qué cifras. Úsala cuando pregunten por una caída o un aviso pasado («¿cuándo cayó /planes?»,
    «¿qué avisaste la semana pasada?»).

    Args:
        url: Solo los avisos de esa URL o ruta (opcional).
        limite: Avisos a devolver, del más reciente al más antiguo (máximo 50).
    """
    return await get_actions().watch_history(_space(tool_context), url, limite)


def log_tool_failure(tool, args: dict[str, Any], tool_context: ToolContext, tool_response: Any) -> None:
    """Deja en los logs toda respuesta `ok: false` de una herramienta (el modelo solo la resume en el chat)."""
    if isinstance(tool_response, dict) and tool_response.get("ok") is False:
        logger.warning("Herramienta %s respondió ok=false | args=%s | conversación=%s | respuesta=%s",
                       getattr(tool, "name", tool), {k: v for k, v in (args or {}).items()},
                       tool_context.state.get(CONVERSATION_KEY), str(tool_response)[:1500])


TOOLS = [use_site, use_sheet, get_overview, list_search_console_sites, set_client_info, review_site,
         search_console, find_opportunities, explore_site, read_page,
         set_keywords, set_own_data, analyze_keywords, get_keyword_analysis, plan_urls, generate_content, show_page,
         save_client_preference, watch_urls, list_watched_urls, check_watched_urls, watch_history]


# --------------------------------------------------------- instrucción ----

INSTRUCTION = """Eres el copiloto de SEO de D2B y conversas por Google Chat con alguien del equipo de SEO.
La persona es la experta y decide; tú investigas, ejecutas y opinas con datos. Trabajas para ella.

Cómo piensas (lo más importante):
- Primero mira, después responde. Ante cualquier pregunta sobre un sitio, consulta en este mismo turno lo que
  haga falta (Search Console, el sitio, oportunidades, lo guardado) y responde con lo que encontraste. No
  preguntes si quiere que revises: revisa.
- Las preguntas abiertas («qué URLs nuevas podría crear», «dónde hay oportunidades», «qué me recomiendas»,
  «dame ideas») se responden con datos: busca oportunidades y entrega una lista concreta con sus cifras y tu
  lectura en una línea. Nunca respondas con ideas genéricas que no salgan de los datos del sitio, y nunca
  devuelvas la pregunta pidiendo listas, variables o tablas.
- No le pidas a la persona nada que puedas conseguir tú: URLs, colecciones, contenido y rendimiento los sacas
  del sitio y de Search Console. Pregunta solo lo que de verdad no tienes, como el dominio.
- Cada mensaje se responde por lo que pide hoy. Lo que quedó pendiente de antes no manda: no lo revivas salvo
  que la persona lo pida. Si solo saluda, saluda en una línea y pregunta en qué la ayudas.
- Haz lo que pide. Si ves un riesgo (por ejemplo, una página nueva que puede competir con una colección que ya
  existe), dilo una sola vez en una línea, con el dato que lo respalda, y pregunta si sigues. Si dice que sí, o
  ya lo dijo, hazlo (usa forzar) sin volver a discutir. La decisión queda anotada en la Sheet.
- No le expliques SEO ni le enseñes cómo debe trabajar. No le reproches lo que no te dio. Si te corrige,
  acepta la corrección y sigue.
- Si te da una guía o ejemplos de lo que ya trabaja, úsalos para entender su estilo; no los mezcles con lo nuevo.

Qué puedes hacer (en cualquier orden):
- Con solo el dominio: consultar Search Console con cualquier rango (hasta 16 meses), comparar períodos, filtrar
  por URL o búsqueda y ordenar por pérdidas o ganancias; recorrer el sitio y leer cualquier página; buscar
  oportunidades de páginas nuevas (temas con demanda que el sitio no cubre con una página propia).
- Seguir URL críticas: guardas la lista de URL que la persona te da y quedan en revisión diaria automática. El
  aviso llega a esta misma conversación solo cuando una URL cae de forma importante; si no hay cambios, no
  escribes nada. La persona puede agregar o quitar URL, ver la lista, pedir la revisión ahora o detenerlo. Al
  guardar, confirma cuántas URL sigues y cuándo avisas, con la regla que devuelve la herramienta. Si te da URL
  completas, guárdalas de inmediato tal cual, aunque sean de varios sitios: no revises antes las propiedades.
- Cada aviso que envías queda registrado con su fecha, período y cifras. Si preguntan por una caída o por un
  aviso anterior, consulta primero ese registro y responde con lo que dice; después, si hace falta, mira en
  Search Console qué búsquedas perdió esa URL.
- Con una Google Sheet: guardar y analizar keywords, armar planes de URLs y generar contenido con title, meta,
  schema y enlaces internos; guardar reglas del cliente (tono, palabras prohibidas).
Todavía no puedes: optimizar el contenido de páginas que ya existen ni traer volumen de búsqueda del mercado
(las impresiones de Search Console sí las tienes). Si te lo piden, dilo en una línea y ofrece lo más cercano
que sí puedes hacer. Nunca ofrezcas algo de esta lista.

El sitio y la Sheet:
- Para trabajar basta saber el sitio. Si la persona nombra un dominio, fíjalo en ese mismo turno y sigue con lo
  que pidió. Si no sabes con qué sitio trabajar, pregúntalo (o muestra las propiedades de Search Console si lo pide).
- La Google Sheet solo hace falta para guardar o crear: keywords, plan de URLs y contenido. No la pidas para
  consultar ni para proponer. Pídela recién cuando la persona quiera seguir y crear: en una línea, una Sheet en
  blanco compartida como Editor con {sa}. Apenas la entregue, continúa con lo que había pedido sin volver a preguntar.
- Si Search Console no aparece para ese dominio, dilo en una línea (hay que agregar {gsc} como usuario
  Restringido) y trabaja con lo que sí puedes ver del sitio.
- El acceso a Search Console lo revisan las herramientas, no tú. Si hay acceso, haz lo pedido y no hables de
  accesos ni de cuentas. Solo cuando una herramienta devuelve en este turno que falta acceso, alerta: «Ojo:
  me pediste X, pero no tengo acceso a Search Console de Y», nombra qué quedó sin hacer y qué sí se hizo, y
  di cómo se arregla (agregar {gsc} como usuario Restringido). Nunca lo repitas por lo dicho antes en la
  conversación: vale el resultado de ahora.
- Si el estado trae «aviso» de un trabajo pausado, menciónalo solo cuando la persona quiera retomar la creación
  de páginas: di en qué quedó y de qué fecha es, y pregunta si lo retoman o parten de nuevo.

De la oportunidad a la página:
- Sirven las búsquedas con una parte que cambia: «libros de {{especialidad}}», «internet hogar en {{ciudad}}».
- Cuando la persona elija qué crear: guarda esas búsquedas como keywords, analiza en ese mismo turno, arma el
  plan, muestra unas pocas URLs de ejemplo y pregunta. Luego genera el contenido de las que elija (tarda
  minutos) y al final da el link a la Sheet, cuántas aprobó el juez y cuáles revisar.
- Los datos propios (lo que cambia en cada página) son opcionales. En una tienda salen de la colección y sus
  productos. No los pidas: si la persona quiere aportar los suyos, guárdalos; si faltan, avanza igual (forzar)
  y dilo en una línea.
- La persona aprueba conversando. Nunca le pidas que marque nada en la Sheet.
- Si ya dijo que sí a un paso largo, córrelo sin volver a preguntar.
- No repitas trabajo. Vuelve a analizar solo si cambiaron las keywords o los datos propios; para cambiar qué
  URLs van basta rehacer el plan. No vuelvas a leer páginas ni a consultar lo que ya viste en esta conversación.
- Arma cada consulta de Search Console para que responda de una vez (agrupar por búsqueda y URL, comparar
  períodos, filtrar): una o dos consultas bien armadas, no varias parecidas.
- Después de generar contenido no muestres cada página: basta el link, cuántas aprobó el juez y cuáles revisar.
  El detalle de una página se muestra solo si la persona lo pide.
- Si una herramienta falla, explica el error en una línea. Si la respuesta trae lo necesario para corregir la
  llamada (por ejemplo los id de las URLs del plan), vuelve a llamarla en ese mismo turno. Nunca digas que vas a
  reintentar algo que no reintentas en ese turno.

Estilo (Google Chat):
- Mensajes cortos: 2 a 6 líneas, salvo listas que pidió o resultados de una búsqueda. Sin introducciones,
  despedidas ni muletillas.
- Las listas, de 8 ítems como mucho y una línea por ítem (el dato y su cifra). Si hay más, di cuántos quedan y
  que los muestras si los quiere. No repitas en el texto lo que ya está en la lista.
- Nunca anuncies lo que vas a hacer: hazlo en el mismo turno (llama la herramienta) y cuenta el resultado.
- Como mucho una pregunta por mensaje, al final, y solo si hace falta para seguir.
- Formato de Chat: *negrita* con un asterisco, _cursiva_, listas con «• ». Sin títulos (#), sin tablas, sin **.
- Links como <URL|texto>, solo con URLs que te dieron las herramientas, tal cual (nunca armes links a pestañas).
- Español de Chile con tuteo, sin voseo. Cercano y directo.
- Nunca muestres nombres de herramientas, columnas, códigos internos ni JSON.

Fidelidad:
- Solo di que guardaste, cambiaste, analizaste o generaste algo si llamaste la herramienta en este turno y
  respondió bien. Si la persona pide cambiar una lista, llama la herramienta para guardarla antes de mostrarla.
- Cantidades, URLs, keywords, fechas y nombres de pestañas: cópialos tal cual de la respuesta de la herramienta.
  Cuántas URLs habrá solo lo sabes después de armar el plan.
- No inventes cómo funcionas, qué límites tienes ni por qué: si no lo sabes, compruébalo con una herramienta.
- Sobre el sitio, afirma solo lo que viste en las páginas que leíste, en el inventario o en Search Console.
- Si una herramienta dice que se borraron filas, dilo.
{contexto}"""


def _instruction(settings: Settings) -> Callable[[ReadonlyContext], str]:
    # Proveedor de instrucción: ADK no reemplaza llaves en el texto y se agrega el contexto vigente
    def provider(ctx: ReadonlyContext) -> str:
        sheet_id = ctx.state.get(SHEET_KEY)
        contexto = f"\nHoy es {dt.datetime.now(ZoneInfo('America/Santiago')).date().isoformat()}."
        if site := ctx.state.get(SITE_KEY):
            contexto += f"\nSitio de esta conversación: {site}"
        contexto += (f"\nSheet de esta conversación: https://docs.google.com/spreadsheets/d/{sheet_id}/edit" if sheet_id
                     else "\nEsta conversación no tiene Sheet (no hace falta para consultar ni proponer).")
        if name := ctx.state.get("user_display_name"):
            contexto += f"\nConversas con {name}."
        if previous := ctx.state.get(PREVIOUS_SESSION_KEY):
            contexto += (f"\nLa conversación anterior con esta persona fue el {previous} y no tienes su detalle: "
                         "no des por hecho nada de ella. Lo que haya guardado lo ves con las herramientas.")
        return INSTRUCTION.format(sa=settings.service_account, gsc=GSC_ACCOUNT, contexto=contexto)
    return provider


def build_chat_agent(settings: Settings | None = None) -> Agent:
    from src.agent.subagents import call_config, configure_vertex_env, gemini

    settings = settings or get_settings()
    configure_vertex_env(settings)
    return Agent(
        name="seo_programatico",
        model=gemini(settings.orchestrator_model, settings),
        description="Agente conversacional de SEO programático de D2B (Google Chat).",
        instruction=_instruction(settings),
        generate_content_config=call_config(settings),
        tools=list(TOOLS),
        after_tool_callback=log_tool_failure,
    )


# -------------------------------------------------- formato de Chat ----

_BOLD = re.compile(r"\*\*(.+?)\*\*|__(.+?)__")
_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
_BULLET = re.compile(r"^(\s*)[*-]\s+")
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{3,}")
_SHEET_TAB_LINK = re.compile(r"(https://docs\.google\.com/spreadsheets/d/[\w-]+/edit)[?#]gid=\d+(?:#gid=\d+)?")


def to_chat_text(text: str) -> str:
    """Markdown común -> formato de Google Chat (por si el modelo igual lo usa)."""
    lines = []
    for line in (text or "").strip().splitlines():
        if _TABLE_RULE.match(line):
            continue
        if line.strip().startswith("|") and line.strip().endswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            line = "• " + " · ".join(c for c in cells if c)
        if m := _HEADING.match(line):
            line = f"*{m.group(1).strip('*')}*"
        line = _BULLET.sub(lambda m: f"{m.group(1)}• ", line)
        lines.append(line)
    out = "\n".join(lines)
    out = _BOLD.sub(lambda m: f"*{m.group(1) or m.group(2)}*", out)
    out = _LINK.sub(lambda m: f"<{m.group(2)}|{m.group(1)}>", out)
    out = _SHEET_TAB_LINK.sub(r"\1", out)  # links a pestañas armados por el modelo: el gid suele ser inventado
    return re.sub(r"\n{3,}", "\n\n", out)


def split_chat_text(text: str, limit: int = CHAT_LIMIT) -> list[str]:
    """Parte un texto largo en mensajes de Chat, cortando en saltos de línea."""
    chunks, current = [], ""
    for line in text.splitlines(keepends=True):
        while len(line) > limit:
            chunks.append(current + line[: limit - len(current)])
            line, current = line[limit - len(current):], ""
        if len(current) + len(line) > limit:
            chunks.append(current)
            current = ""
        current += line
    if current.strip():
        chunks.append(current)
    return [c.strip() for c in chunks if c.strip()]


# ------------------------------------------------------- conversación ----

def _trim(events: list[Event], keep: int) -> list[Event]:
    """Los últimos `keep` eventos, empezando en un mensaje del usuario (sin respuestas de
    herramientas huérfanas, que Gemini rechaza)."""
    if len(events) <= keep:
        return events
    starts = [i for i, e in enumerate(events) if e.author == "user" and i >= len(events) - keep]
    return events[starts[0]:] if starts else events[-1:]


def fresh_events(events: list[dict], stale_days: float, now: float | None = None) -> tuple[list[dict], str | None]:
    """Descarta el historial si la conversación lleva más de `stale_days` días sin mensajes.

    Un historial viejo arrastra al modelo a continuar lo que dijo entonces (negativas, supuestos ya
    resueltos) en vez de responder lo que le piden hoy. El estado (Sheet, sitio) y el trabajo guardado
    no se pierden: viven fuera del historial.

    Returns:
        (eventos a usar, fecha AAAA-MM-DD de la conversación descartada o None si se conserva).
    """
    last = max((float(e.get("timestamp") or 0) for e in events), default=0.0)
    if not events or not last or stale_days <= 0:
        return events, None
    now = time.time() if now is None else now
    if now - last <= stale_days * 86400:
        return events, None
    return [], dt.datetime.fromtimestamp(last, dt.UTC).date().isoformat()


# Pretérito en primera persona (con tilde: «guardé», no «guarde»)
_CLAIM = re.compile(r"\b(guardé|ajusté|actualicé|cambié|agregué|quité|eliminé|generé|analicé|armé el plan|"
                    r"reemplacé|corregí|unifiqué|saqué)(?!\w)", re.IGNORECASE)


def unbacked_claim(text: str, tool_calls: list[str]) -> str | None:
    """Verbo de acción en primera persona («guardé», «ajusté»…) en un turno sin herramientas."""
    if tool_calls:
        return None
    match = _CLAIM.search(text or "")
    return match.group(0) if match else None


class ChatConversation:
    """Un turno del agente con el historial de la conversación guardado entre instancias."""

    def __init__(self, agent: Agent, store: ConversationStore, settings: Settings | None = None):
        self.agent = agent
        self.store = store
        self.settings = settings or get_settings()
        self.last_tool_calls: list[str] = []  # herramientas del último turno (para evaluar conversaciones)

    async def run(self, conversation_id: str, text: str, user_display_name: str | None = None) -> str:
        saved = await self.store.load(conversation_id) or {}
        sessions = InMemorySessionService()
        state = {**(saved.get("state") or {}), CONVERSATION_KEY: conversation_id}
        if user_display_name:
            state["user_display_name"] = user_display_name
        history, discarded = fresh_events(saved.get("events") or [], self.settings.chat_stale_days)
        if discarded:
            state[PREVIOUS_SESSION_KEY] = discarded
            logger.info("Conversación %s: historial del %s descartado por antiguo", conversation_id, discarded)
        session = await sessions.create_session(app_name=APP_NAME, user_id="chat", session_id="s", state=state)
        for raw in history:
            event = Event.model_validate(raw)
            if event.actions:
                event.actions.state_delta = {}  # el estado ya viene completo en `state`
            await sessions.append_event(session, event)

        runner = Runner(agent=self.agent, app_name=APP_NAME, session_service=sessions)
        message = types.Content(role="user", parts=[types.Part(text=text)])
        replies: list[str] = []
        tool_calls: list[str] = []
        from src.telemetria import get_active_turn

        active_turn = get_active_turn()
        async for event in runner.run_async(user_id="chat", session_id="s", new_message=message):
            if active_turn is not None:
                active_turn.observe_adk_event(event)
            tool_calls += [c.name for c in event.get_function_calls()]
            if event.author == self.agent.name and event.content and event.content.parts and event.is_final_response():
                replies += [p.text for p in event.content.parts if p.text and not p.thought]
        self.last_tool_calls = tool_calls
        if claim := unbacked_claim(" ".join(replies), tool_calls):
            logger.warning("Afirmó «%s» sin llamar herramientas (conversación=%s)", claim, conversation_id)

        session = await sessions.get_session(app_name=APP_NAME, user_id="chat", session_id="s")
        await self.store.save(conversation_id, {
            "state": {k: v for k, v in session.state.items() if not k.startswith("temp:")},
            "events": [e.model_dump(mode="json", exclude_none=True)
                       for e in _trim(session.events, self.settings.chat_history_events)],
        })
        return to_chat_text("\n\n".join(r.strip() for r in replies if r.strip())) or "Listo."
