"""Oportunidades de páginas nuevas (determinista, sin LLM).

Cruza las búsquedas con demanda en Search Console contra las páginas que el sitio
ya tiene. Una búsqueda es una oportunidad cuando nadie la cubre: no hay una página
propia en el inventario, Google no la manda a una página que hable de eso y el
sitio no está ya en los primeros lugares. Las búsquedas que piden lo mismo se
agrupan en un tema («libros de fonoaudiología», «libro fonoaudiologia pdf»).
"""

from __future__ import annotations

from collections import Counter
from typing import Any
from urllib.parse import urlparse

from src.tools.seo_deterministic import normalize_text
from src.tools.site_reader import _page_label, _tokens

# Palabras que no cambian de qué trata la página (formato, precio, intención de descarga)
NOISE = frozenset({"pdf", "gratis", "gratuito", "descargar", "descarga", "online", "precio", "comprar",
                   "compra", "venta", "barato", "oferta", "mejor", "mejore"})
GENERIC_SHARE = 0.15  # una palabra presente en esta fracción de las búsquedas es la parte fija («libros»)
GENERIC_MIN_QUERIES = 5
GENERIC_MAX = 3
MAX_EXTRA_TOKENS = 2  # más palabras de sobra en la página ya es otra cosa (un producto puntual)
GOOD_POSITION = 5.0  # ya está arriba: no hace falta una página nueva
WEAK_POSITION = 10.0  # tiene página pero no llega a la primera página de Google
MAX_QUERIES = 3000  # búsquedas que se revisan (las de más impresiones)
EXAMPLES = 3
BRAND_PREFIX = 5


def brand_tokens(domain: str) -> set[str]:
    """Palabras de la marca según el dominio (`libreriademo.cl` -> {"libreriademo"})."""
    label = (domain or "").removeprefix("www.").split(".")[0]
    return _tokens(label) | ({normalize_text(label)} if label else set())


def is_brand(tokens: set[str], brand: set[str]) -> bool:
    """¿La búsqueda nombra la marca? Cuenta también cuando viene pegada o mal escrita
    («nuevolibreriademo», «libreriad», «libretres»): mismo comienzo de 5 letras o más."""
    for token in tokens:
        for name in brand:
            common = next((i for i, (a, b) in enumerate(zip(token, name)) if a != b), min(len(token), len(name)))
            if name in token or common >= min(len(name), BRAND_PREFIX):
                return True
    return False


def generic_tokens(token_sets: list[set[str]]) -> set[str]:
    """La parte fija del sitio: palabras que se repiten en una fracción grande de las búsquedas."""
    if len(token_sets) < GENERIC_MIN_QUERIES:
        return set()
    counts = Counter(t for tokens in token_sets for t in tokens)
    floor = max(GENERIC_MIN_QUERIES, GENERIC_SHARE * len(token_sets))
    return {t for t, n in counts.most_common(GENERIC_MAX) if n >= floor}


class _PageIndex:
    """Páginas del sitio indexadas por palabra (del último tramo de la URL y del título)."""

    def __init__(self, pages: list[dict[str, str]]):
        self.candidates: list[tuple[dict[str, str], set[str]]] = []
        self.by_token: dict[str, set[int]] = {}
        for page in pages:
            for tokens in (_tokens(_page_label(page["url"])), _tokens(page.get("titulo") or "")):
                if not tokens:
                    continue
                idx = len(self.candidates)
                self.candidates.append((page, tokens))
                for token in tokens:
                    self.by_token.setdefault(token, set()).add(idx)

    def match(self, distinctive: set[str], generic: set[str]) -> dict[str, str] | None:
        """La página más específica que contiene todas las palabras que distinguen la búsqueda."""
        hits: set[int] | None = None
        for token in distinctive:
            ids = self.by_token.get(token)
            if not ids:
                return None
            hits = set(ids) if hits is None else hits & ids
            if not hits:
                return None
        best: tuple[int, int, dict[str, str]] | None = None
        for idx in hits or ():
            page, tokens = self.candidates[idx]
            extra = len(tokens - distinctive - generic - NOISE)
            if extra <= MAX_EXTRA_TOKENS and (best is None or (extra, idx) < best[:2]):
                best = (extra, idx, page)
        return best[2] if best else None


def _path(url: str) -> str:
    return urlparse(url or "").path or "/"


def _landing_covers(distinctive: set[str], landing: str, position: float | None) -> bool:
    """¿La página a la que Google manda la búsqueda ya trata de eso?

    Sí cuando su URL comparte la mayoría de las palabras que distinguen la búsqueda, o la mitad si
    además está en la primera página («robbins patologia» -> /products/robbins-patologia-esencial).
    Así los títulos de libros y autores, que ya tienen su producto, no pasan por páginas nuevas.
    """
    if not landing.strip("/"):
        return False  # la portada no es una página dedicada
    share = len(distinctive & _tokens(_page_label(landing))) / len(distinctive)
    return share > 0.5 or (share == 0.5 and position is not None and position <= WEAK_POSITION)


def page_opportunities(
    queries: list[dict[str, Any]],
    pages: list[dict[str, str]],
    domain: str,
    query_filter: str = "",
    min_impressions: int = 20,
    limit: int = 25,
) -> dict[str, Any]:
    """Temas con demanda que el sitio no cubre con una página propia.

    Args:
        queries: Una fila por búsqueda: {"query", "impresiones", "clics", "posicion", "pagina"},
            donde `pagina` es la ruta a la que Google manda más esa búsqueda.
        pages: Páginas del sitio como {"url", "titulo"} (`site_pages` del inventario). Vacío si
            el sitio no se pudo recorrer: entonces solo se usa a dónde llega cada búsqueda.
        domain: Dominio del cliente (para apartar las búsquedas de marca).
        query_filter: Solo búsquedas que contienen este texto.
        min_impressions: Impresiones mínimas de un tema para mostrarlo.
        limit: Temas a devolver.

    Returns:
        Resumen con `oportunidades` (temas sin página, por impresiones) y
        `con_pagina_y_bajo_rendimiento` (ya tienen página pero no están en la primera página).
    """
    wanted = normalize_text(query_filter)
    brand = brand_tokens(domain)
    rows = sorted((q for q in queries if q.get("query")), key=lambda q: -int(q.get("impresiones") or 0))[:MAX_QUERIES]
    tokenized = [(q, _tokens(q["query"])) for q in rows]
    generic = generic_tokens([t for _, t in tokenized if not is_brand(t, brand)]) - brand
    index = _PageIndex(pages)

    clusters: dict[frozenset[str], dict[str, Any]] = {}
    weak: list[dict[str, Any]] = []
    counts = Counter()
    for query, tokens in tokenized:
        if wanted and wanted not in normalize_text(query["query"]):
            continue
        counts["revisadas"] += 1
        if is_brand(tokens, brand):
            counts["de_marca"] += 1
            continue
        distinctive = tokens - generic - NOISE
        if not distinctive:
            counts["genericas"] += 1
            continue
        impressions = int(query.get("impresiones") or 0)
        position = query.get("posicion")
        landing = query.get("pagina") or ""
        page = index.match(distinctive, generic)
        covered_by = _path(page["url"]) if page else None
        if not covered_by and _landing_covers(distinctive, landing, position):
            covered_by = landing  # Google ya la manda a una página que habla de eso
        if covered_by:
            counts["con_pagina"] += 1
            if position is not None and position > WEAK_POSITION:
                weak.append({"busqueda": query["query"], "pagina": covered_by, "posicion": position,
                             "impresiones": impressions, "clics": int(query.get("clics") or 0)})
            continue
        if position is not None and position <= GOOD_POSITION:
            counts["ya_posicionan"] += 1
            continue
        cluster = clusters.setdefault(frozenset(distinctive), {"queries": [], "impresiones": 0, "clics": 0, "_pos": 0.0})
        cluster["queries"].append(query)
        cluster["impresiones"] += impressions
        cluster["clics"] += int(query.get("clics") or 0)
        cluster["_pos"] += float(position or 0) * impressions

    themes = []
    for cluster in clusters.values():
        if cluster["impresiones"] < min_impressions:
            continue
        main = max(cluster["queries"], key=lambda q: int(q.get("impresiones") or 0))
        others = [q["query"] for q in cluster["queries"] if q is not main]
        themes.append({
            "busqueda_principal": main["query"],
            "impresiones": cluster["impresiones"],
            "clics": cluster["clics"],
            "posicion": round(cluster["_pos"] / cluster["impresiones"], 1) if cluster["impresiones"] else None,
            "busquedas_parecidas": len(others),
            **({"ejemplos": others[:EXAMPLES]} if others else {}),
            "llega_hoy_a": main.get("pagina") or None,
        })
    themes.sort(key=lambda t: -t["impresiones"])
    weak.sort(key=lambda w: -w["impresiones"])
    limit = max(1, int(limit))
    return {
        "busquedas_revisadas": counts["revisadas"],
        "de_marca": counts["de_marca"],
        "con_pagina_propia": counts["con_pagina"],
        "sin_pagina_pero_ya_en_top_5": counts["ya_posicionan"],
        "parte_fija_de_las_busquedas": sorted(generic),
        "temas_sin_pagina": len(themes),
        "oportunidades": themes[:limit],
        "con_pagina_y_bajo_rendimiento": weak[:10],
    }
