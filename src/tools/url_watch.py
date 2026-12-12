"""Seguimiento de URL críticas: compara dos períodos de Search Console y decide qué avisar.

Todo por código (sin LLM): el resultado es reproducible y la revisión diaria no gasta modelo.
Una URL se avisa cuando cae de forma importante y además tenía volumen suficiente antes:
una página que pasa de 3 clics a 1 cayó 66 %, pero no es noticia.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse


@dataclass(frozen=True)
class WatchRule:
    """Qué cuenta como cambio importante entre un período y el anterior."""

    drop_pct: float = 30.0  # caída mínima de clics o impresiones, en %
    min_clicks: int = 20  # clics del período anterior para que la caída de clics cuente
    min_impressions: int = 200  # impresiones del período anterior para que cuente la caída de impresiones o posición
    position_drop: float = 3.0  # posiciones perdidas en el ranking

    def describe(self) -> str:
        return (f"clics o impresiones caen {self.drop_pct:g} % o más (con al menos {self.min_clicks} clics o "
                f"{self.min_impressions} impresiones antes), o la posición empeora {self.position_drop:g} o más")


def url_key(url: str) -> str:
    """Clave para comparar URL: host sin `www.` + ruta sin `/` final, en minúsculas.

    Una ruta sola (`/planes/`) queda como ruta (`/planes`) y calza con cualquier host del sitio.
    """
    raw = (url or "").strip()
    if raw.startswith("/"):
        return raw.split("?")[0].split("#")[0].rstrip("/").lower() or "/"
    parsed = urlparse(raw if "://" in raw else f"https://{raw}")
    host = (parsed.hostname or "").lower().removeprefix("www.")
    return f"{host}{parsed.path.rstrip('/').lower()}"


def _path_of(key: str) -> str:
    """Ruta de una clave `host/ruta` (la portada es `/`)."""
    return "/" + key.split("/", 1)[1] if "/" in key else "/"


def page_totals(rows: list[dict], urls: list[str]) -> dict[str, dict[str, Any]]:
    """Clics, impresiones y posición (ponderada por impresiones) de cada URL seguida.

    Args:
        rows: Filas de Search Console con dimensiones `query` y `page`.
        urls: URL seguidas (completas o solo la ruta).
    """
    wanted = {url_key(u): u for u in urls}
    out: dict[str, dict[str, Any]] = {u: {"clics": 0, "impresiones": 0, "_pos": 0.0} for u in urls}
    for row in rows:
        keys = row.get("keys") or [row.get("query"), row.get("page")]
        page = keys[1] if len(keys) > 1 else None
        if not page:
            continue
        key = url_key(str(page))
        target = wanted.get(key) or wanted.get(_path_of(key))
        if target is None:
            continue
        impressions = int(row.get("impressions") or 0)
        item = out[target]
        item["clics"] += int(row.get("clicks") or 0)
        item["impresiones"] += impressions
        item["_pos"] += float(row.get("position") or 0) * impressions
    for item in out.values():
        pos = item.pop("_pos")
        item["posicion"] = round(pos / item["impresiones"], 1) if item["impresiones"] else None
    return out


def _num(value: float) -> str:
    return f"{value:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".").removesuffix(",0")


def _drop(now: int, before: int) -> float:
    return 100 * (before - now) / before if before else 0.0


def compare_urls(now: dict[str, dict], before: dict[str, dict], rule: WatchRule) -> list[dict[str, Any]]:
    """Une los dos períodos por URL y agrega `motivos`: por qué esa URL merece aviso (vacío = sin cambio importante)."""
    out = []
    for url, a in now.items():
        b = before.get(url) or {"clics": 0, "impresiones": 0, "posicion": None}
        reasons = []
        if b["clics"] >= rule.min_clicks and (drop := _drop(a["clics"], b["clics"])) >= rule.drop_pct:
            reasons.append(f"clics {_num(b['clics'])} → {_num(a['clics'])} (−{drop:.0f} %)")
        if b["impresiones"] >= rule.min_impressions:
            if (drop := _drop(a["impresiones"], b["impresiones"])) >= rule.drop_pct:
                reasons.append(f"impresiones {_num(b['impresiones'])} → {_num(a['impresiones'])} (−{drop:.0f} %)")
            if (a["posicion"] is not None and b["posicion"] is not None
                    and a["posicion"] - b["posicion"] >= rule.position_drop):
                reasons.append(f"posición {_num(b['posicion'])} → {_num(a['posicion'])}")
        out.append({"url": url, "clics": a["clics"], "clics_antes": b["clics"],
                    "impresiones": a["impresiones"], "impresiones_antes": b["impresiones"],
                    "posicion": a["posicion"], "posicion_antes": b["posicion"], "motivos": reasons})
    return out


def periods(latest: dt.date, days: int) -> tuple[tuple[dt.date, dt.date], tuple[dt.date, dt.date]]:
    """((inicio, fin) del período actual, (inicio, fin) del anterior), ambos de `days` días."""
    start = latest - dt.timedelta(days=days - 1)
    prev_end = start - dt.timedelta(days=1)
    return (start, latest), (prev_end - dt.timedelta(days=days - 1), prev_end)


def recently_alerted(alerted: dict[str, str], url: str, latest: dt.date, realert_days: int) -> bool:
    """True si esa URL ya se avisó hace menos de `realert_days` (una caída de una semana no se avisa cada día)."""
    try:
        last = dt.date.fromisoformat(alerted.get(url, ""))
    except ValueError:
        return False
    return (latest - last).days < realert_days


def _short(day: dt.date) -> str:
    return day.strftime("%d-%m")


def _link(url: str) -> str:
    return f"<{url}|{_path_of(url_key(url))}>" if "://" in url else url


def alert_text(domain: str, current: tuple[dt.date, dt.date], changes: list[dict], total_urls: int) -> str:
    """Mensaje de Google Chat. Sin `changes` dice que no hubo cambios (solo se publica en una revisión forzada)."""
    span = f"{_short(current[0])} a {_short(current[1])}"
    if not changes:
        return f"✅ Sin cambios importantes en las {total_urls} URL que sigo de {domain} ({span} contra los días anteriores)."
    lines = [f"🔔 *Cambios en URL críticas de {domain}*",
             f"Del {span} contra el mismo número de días anteriores. {len(changes)} de {total_urls} URL:"]
    lines += [f"• {_link(c['url'])}: {'; '.join(c['motivos'])}" for c in changes]
    return "\n".join(lines)
