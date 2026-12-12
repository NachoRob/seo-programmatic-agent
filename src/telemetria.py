"""Telemetria unificada para agentes ADK sobre Cloud Run y BigQuery."""

from __future__ import annotations

import contextvars
import datetime
import hashlib
import hmac
import json
import logging
import os
import sys
import time
from typing import Any

SCHEMA_VERSION = "d2b.agent.v1"
DEFAULT_ERROR_STATUSES: frozenset[str] = frozenset(
    {"error", "rechazado", "no_disponible"}
)

_MODULE_LOGGER = logging.getLogger(__name__)
_USAGE_KEYS = (
    ("input_tokens", "prompt_token_count"),
    ("output_tokens", "candidates_token_count"),
    ("thought_tokens", "thoughts_token_count"),
    ("cached_tokens", "cached_content_token_count"),
    ("total_tokens", "total_token_count"),
)

_active_turn: contextvars.ContextVar[TurnTracker | None] = contextvars.ContextVar(
    "d2b_active_turn", default=None
)


def get_active_turn() -> TurnTracker | None:
    """Devuelve el TurnTracker activo en el contexto asincronico actual."""
    return _active_turn.get()


def set_active_turn(turn: TurnTracker | None) -> contextvars.Token[TurnTracker | None]:
    """Asocia un TurnTracker al contexto asincronico actual."""
    return _active_turn.set(turn)


def reset_active_turn(token: contextvars.Token[TurnTracker | None]) -> None:
    """Restaura el TurnTracker previo en el contexto asincronico."""
    _active_turn.reset(token)


def hash_identifier(
    value: str | None, *, salt: str | None = None, length: int = 16
) -> str | None:
    """Devuelve un hash corto e irreversible para identificadores de usuario o espacio."""
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return None
    normalized = stripped.lower().encode("utf-8")
    effective_salt = (
        salt if salt is not None else os.getenv("AGENT_TELEMETRY_SALT", "")
    )
    if effective_salt:
        digest = hmac.new(
            effective_salt.encode("utf-8"), normalized, hashlib.sha256
        ).hexdigest()
    else:
        digest = hashlib.sha256(normalized).hexdigest()
    return digest[:length]


def should_enable_otel() -> bool:
    """Indica si OpenTelemetry debe exportarse a Google Cloud."""
    valor = os.getenv("OTEL_TO_CLOUD", "").strip().lower()
    if valor in ("true", "1", "yes", "si"):
        return True
    if valor in ("false", "0", "no"):
        return False
    return bool(os.getenv("K_SERVICE"))


def parse_cloud_trace_context(header: str | None) -> tuple[str | None, str | None]:
    """Extrae trace_id y span_id desde el encabezado X-Cloud-Trace-Context."""
    if not header or not isinstance(header, str):
        return None, None
    main_part = header.split(";", 1)[0].strip()
    if not main_part:
        return None, None
    if "/" in main_part:
        trace_raw, span_raw = main_part.split("/", 1)
    else:
        trace_raw, span_raw = main_part, ""
    trace_id = trace_raw.strip() or None
    if trace_id is not None and not all(
        ch in "0123456789abcdefABCDEF" for ch in trace_id
    ):
        return None, None
    span_clean = span_raw.strip()
    span_id: str | None = None
    if span_clean:
        try:
            span_id = f"{int(span_clean):016x}"
        except ValueError:
            if all(ch in "0123456789abcdefABCDEF" for ch in span_clean):
                span_id = span_clean
    return trace_id.lower() if trace_id else None, span_id


def _coerce_non_negative_int(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return None


def _extract_usage(usage_metadata: Any) -> dict[str, int] | None:
    """Extrae contadores de tokens desde un objeto UsageMetadata o dict."""
    if usage_metadata is None:
        return None

    extracted: dict[str, int] = {}
    has_any = False
    for out_key, src_key in _USAGE_KEYS:
        raw = (
            usage_metadata.get(src_key)
            if isinstance(usage_metadata, dict)
            else getattr(usage_metadata, src_key, None)
        )
        coerced = _coerce_non_negative_int(raw)
        if coerced is not None:
            has_any = True
            extracted[out_key] = coerced
        else:
            extracted[out_key] = 0

    if not has_any:
        return None

    if extracted["total_tokens"] == 0:
        extracted["total_tokens"] = (
            extracted["input_tokens"]
            + extracted["output_tokens"]
            + extracted["thought_tokens"]
        )
    return extracted


def _get_active_trace_context() -> tuple[str | None, str | None]:
    """Lee trace_id y span_id activos solo si opentelemetry.trace ya esta cargado."""
    trace_mod = sys.modules.get("opentelemetry.trace")
    if trace_mod is None:
        return None, None
    try:
        span = trace_mod.get_current_span()
        ctx = span.get_span_context() if span is not None else None
        if ctx is not None and getattr(ctx, "is_valid", False):
            return f"{ctx.trace_id:032x}", f"{ctx.span_id:016x}"
    except Exception:
        return None, None
    return None, None


def _trace_correlation_fields(
    trace_id: str | None, span_id: str | None, project_id: str | None
) -> dict[str, Any]:
    """Agrega campos estandar de Cloud Logging para enlazar logs con Cloud Trace."""
    if not trace_id or not project_id:
        return {}
    fields: dict[str, Any] = {
        "logging.googleapis.com/trace": f"projects/{project_id}/traces/{trace_id}",
        "logging.googleapis.com/trace_sampled": True,
    }
    if span_id:
        fields["logging.googleapis.com/spanId"] = span_id
    return fields


def _utc_now_iso() -> str:
    return (
        datetime.datetime.now(datetime.UTC)
        .isoformat()
        .replace("+00:00", "Z")
    )


class TurnTracker:
    """Context manager sincronico y asincronico para medir un turno completo del agente."""

    def __init__(
        self,
        telemetry: AgentTelemetry,
        *,
        channel: str = "unknown",
        session_id: str | None = None,
        user_hash: str | None = None,
        space_hash: str | None = None,
        model: str | None = None,
        cold_start: bool = False,
        delivery_mode: str = "sync",
        trace_id: str | None = None,
        span_id: str | None = None,
    ) -> None:
        self._telemetry = telemetry
        self.channel = channel
        self.session_id = session_id
        self.user_hash = user_hash
        self.space_hash = space_hash
        self.model = model
        self.cold_start = cold_start
        self.delivery_mode = delivery_mode
        self.trace_id = trace_id
        self.span_id = span_id
        self.outcome = "answered"
        self.error_type: str | None = None
        self.tool_calls: list[str] = []
        self.tool_errors: list[dict[str, str]] = []
        self.llm_steps: list[dict[str, Any]] = []
        self.input_tokens = 0
        self.output_tokens = 0
        self.thought_tokens = 0
        self.cached_tokens = 0
        self.total_tokens = 0
        self.llm_calls = 0

        self._pending_response_tools: list[str] = []
        self._span_cm: Any = None
        self._span: Any = None
        self._start_monotonic = time.monotonic()
        self._finished = False

    def set_delivery_mode(self, mode: str) -> None:
        """Actualiza el modo de entrega del turno (ej. sync o async_fallback)."""
        self.delivery_mode = mode

    def set_outcome(self, outcome: str) -> None:
        """Actualiza el resultado funcional del turno."""
        self.outcome = outcome

    def set_cold_start(self, cold_start: bool) -> None:
        """Marca si el turno sufrio arranque en frio."""
        self.cold_start = cold_start

    def seed_trigger_tool(self, name: str) -> None:
        """Asocia una etiqueta disparadora al siguiente paso LLM del turno."""
        if name:
            self._pending_response_tools.append(name)

    def record_tool_call(self, name: str) -> None:
        """Registra manualmente una llamada a herramienta."""
        if name:
            self.tool_calls.append(name)

    def record_tool_error(self, name: str, status: str = "error") -> None:
        """Registra una falla funcional reportada por una herramienta."""
        self.tool_errors.append({"tool": name or "unknown", "status": status})

    def observe_usage(
        self,
        usage_metadata: Any,
        *,
        trigger_tools: list[str] | None = None,
        requested_tools: list[str] | None = None,
    ) -> None:
        """Registra uso de tokens proveniente de llamadas fuera de eventos ADK."""
        usage = _extract_usage(usage_metadata)
        if usage is None:
            return
        self.llm_calls += 1
        self.input_tokens += usage["input_tokens"]
        self.output_tokens += usage["output_tokens"]
        self.thought_tokens += usage["thought_tokens"]
        self.cached_tokens += usage["cached_tokens"]
        self.total_tokens += usage["total_tokens"]
        effective_triggers = (
            list(trigger_tools)
            if trigger_tools is not None
            else list(self._pending_response_tools)
        )
        self.llm_steps.append(
            {
                "step": self.llm_calls,
                "trigger_tools": effective_triggers,
                "requested_tools": list(requested_tools or ()),
                **usage,
            }
        )
        if trigger_tools is None:
            self._pending_response_tools.clear()

    def observe_adk_event(self, event: Any) -> None:
        """Inspecciona un evento de ADK para acumular herramientas, errores y tokens."""
        called_tools: list[str] = []
        get_calls = getattr(event, "get_function_calls", None)
        if callable(get_calls):
            for call in get_calls() or ():
                name = getattr(call, "name", None)
                if name:
                    called_tools.append(name)
                    self.tool_calls.append(name)

        usage = _extract_usage(getattr(event, "usage_metadata", None))
        if usage is not None:
            self.llm_calls += 1
            self.input_tokens += usage["input_tokens"]
            self.output_tokens += usage["output_tokens"]
            self.thought_tokens += usage["thought_tokens"]
            self.cached_tokens += usage["cached_tokens"]
            self.total_tokens += usage["total_tokens"]
            self.llm_steps.append(
                {
                    "step": self.llm_calls,
                    "trigger_tools": list(self._pending_response_tools),
                    "requested_tools": called_tools,
                    **usage,
                }
            )
            self._pending_response_tools.clear()

        get_responses = getattr(event, "get_function_responses", None)
        if callable(get_responses):
            for resp in get_responses() or ():
                name = getattr(resp, "name", None) or "unknown"
                self._pending_response_tools.append(name)
                payload = getattr(resp, "response", None)
                if isinstance(payload, dict):
                    status = payload.get("estado") or payload.get("status")
                    if (
                        isinstance(status, str)
                        and status.lower() in self._telemetry.error_statuses
                    ):
                        self.record_tool_error(name, status.lower())
                    elif payload.get("ok") is False:
                        self.record_tool_error(name, "error")

    def _start(self) -> TurnTracker:
        self._start_monotonic = time.monotonic()
        trace_mod = sys.modules.get("opentelemetry.trace")
        if self._telemetry.otel_enabled or trace_mod is not None:
            try:
                if trace_mod is None:
                    from opentelemetry import trace as trace_mod
                tracer = trace_mod.get_tracer("src.telemetria")
                self._span_cm = tracer.start_as_current_span("d2b.agent.turn")
                self._span = self._span_cm.__enter__()
            except Exception as error:
                _MODULE_LOGGER.debug("No se pudo abrir span de turno: %s", error)
                self._span_cm = None
                self._span = None
        return self

    def _finish(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if self._finished:
            return False
        self._finished = True

        duration_ms = max(
            0, round((time.monotonic() - self._start_monotonic) * 1000)
        )
        if exc_type is not None:
            self.outcome = "error"
            self.error_type = exc_type.__name__

        active_trace_id, active_span_id = _get_active_trace_context()
        trace_id = active_trace_id or self.trace_id
        span_id = active_span_id or self.span_id
        self.trace_id = trace_id
        self.span_id = span_id

        if self._span is not None:
            try:
                attrs = {
                    "d2b.agent.name": self._telemetry.agent_name,
                    "d2b.agent.version": self._telemetry.agent_version,
                    "d2b.agent.channel": self.channel,
                    "d2b.turn.cold_start": self.cold_start,
                    "d2b.turn.delivery_mode": self.delivery_mode,
                    "d2b.turn.outcome": self.outcome,
                    "d2b.turn.duration_ms": duration_ms,
                    "d2b.turn.tool_call_count": len(self.tool_calls),
                    "d2b.turn.tool_error_count": len(self.tool_errors),
                    "d2b.turn.llm_calls": self.llm_calls,
                    "gen_ai.usage.input_tokens": self.input_tokens,
                    "gen_ai.usage.output_tokens": self.output_tokens,
                }
                for key, val in attrs.items():
                    self._span.set_attribute(key, val)
                if exc_val is not None and hasattr(self._span, "record_exception"):
                    self._span.record_exception(exc_val)
            except Exception as error:
                _MODULE_LOGGER.debug(
                    "No se pudieron fijar atributos del span: %s", error
                )

        if self._span_cm is not None:
            try:
                self._span_cm.__exit__(exc_type, exc_val, exc_tb)
            except Exception as error:
                _MODULE_LOGGER.debug("No se pudo cerrar span de turno: %s", error)

        severity = "ERROR" if self.outcome == "error" else "INFO"
        payload: dict[str, Any] = {
            "telemetry_schema": SCHEMA_VERSION,
            "event_type": "agent_turn",
            "timestamp_utc": _utc_now_iso(),
            "severity": severity,
            "agent_name": self._telemetry.agent_name,
            "agent_version": self._telemetry.agent_version,
            "model": self.model or self._telemetry.model,
            "channel": self.channel,
            "session_id": self.session_id,
            "user_hash": self.user_hash,
            "space_hash": self.space_hash,
            "cold_start": self.cold_start,
            "delivery_mode": self.delivery_mode,
            "outcome": self.outcome,
            "error_type": self.error_type,
            "duration_ms": duration_ms,
            "llm_calls": self.llm_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "thought_tokens": self.thought_tokens,
            "cached_tokens": self.cached_tokens,
            "total_tokens": self.total_tokens,
            "tool_calls": list(self.tool_calls),
            "tool_call_count": len(self.tool_calls),
            "tool_errors": list(self.tool_errors),
            "tool_error_count": len(self.tool_errors),
            "llm_steps": list(self.llm_steps),
            "trace_id": trace_id,
            "span_id": span_id,
            **_trace_correlation_fields(
                trace_id, span_id, self._telemetry.project_id
            ),
        }
        self._telemetry._emit_json(payload)
        self._telemetry._record_turn_metrics(self, duration_ms)
        return False

    def __enter__(self) -> TurnTracker:
        return self._start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        return self._finish(exc_type, exc_val, exc_tb)

    async def __aenter__(self) -> TurnTracker:
        return self._start()

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        return self._finish(exc_type, exc_val, exc_tb)


class AgentTelemetry:
    """Envoltorio liviano sobre OpenTelemetry para emitir eventos de agentes ADK."""

    def __init__(
        self,
        agent_name: str,
        *,
        agent_version: str | None = None,
        model: str | None = None,
        project_id: str | None = None,
        hash_salt: str | None = None,
        error_statuses: frozenset[str] = DEFAULT_ERROR_STATUSES,
        active: bool = True,
        stream: Any = None,
    ) -> None:
        self.agent_name = agent_name
        self.agent_version = (
            agent_version
            if agent_version is not None
            else os.getenv("AGENT_VERSION", "0.1.0")
        )
        self.model = model
        self.project_id = (
            project_id
            if project_id is not None
            else (
                os.getenv("SEO_AGENT_PROJECT_ID")
                or os.getenv("GOOGLE_CLOUD_PROJECT")
            )
        )
        self.hash_salt = hash_salt
        self.error_statuses = frozenset(s.lower() for s in error_statuses)
        self.active = active

        self.logger = logging.Logger(f"d2b.agent_telemetry.{agent_name}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        handler = logging.StreamHandler(stream if stream is not None else sys.stdout)
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter("%(message)s"))
        self.logger.addHandler(handler)

        self._otel_configured = False
        self._metrics: dict[str, Any] = {}

    @property
    def otel_enabled(self) -> bool:
        """Indica si OpenTelemetry quedo inicializado para GCP."""
        return self._otel_configured

    def reset_otel_state(self) -> None:
        """Reinicia el estado interno de OpenTelemetry para pruebas."""
        self._otel_configured = False
        self._metrics = {}

    def setup(
        self,
        *,
        enable_cloud_tracing: bool = True,
        enable_cloud_metrics: bool = True,
        enable_cloud_logging: bool = True,
        instrument_genai: bool = True,
    ) -> bool:
        """Configura exportadores de OpenTelemetry para GCP de forma diferida."""
        if self._otel_configured:
            return True
        if not should_enable_otel():
            return False

        try:
            import google.auth
            from google.adk.telemetry.google_cloud import (
                get_gcp_exporters,
                get_gcp_resource,
            )
            from google.adk.telemetry.setup import maybe_set_otel_providers

            credentials, default_project = google.auth.default()
            project = self.project_id or default_project
            self.project_id = project

            hooks = get_gcp_exporters(
                enable_cloud_tracing=enable_cloud_tracing,
                enable_cloud_metrics=enable_cloud_metrics,
                enable_cloud_logging=enable_cloud_logging,
                google_auth=(credentials, project),
            )
            resource = get_gcp_resource(project)
            maybe_set_otel_providers(
                otel_hooks_to_setup=[hooks],
                otel_resource=resource,
            )
            if instrument_genai:
                from opentelemetry.instrumentation.google_genai import (
                    GoogleGenAiSdkInstrumentor,
                )

                GoogleGenAiSdkInstrumentor().instrument()

            self._init_metrics()
            self._otel_configured = True
            _MODULE_LOGGER.info(
                "OpenTelemetry habilitado para %s (%s)", self.agent_name, project
            )
            return True
        except Exception as error:
            _MODULE_LOGGER.warning("No se pudo habilitar OpenTelemetry: %s", error)
            return False

    def _init_metrics(self) -> None:
        try:
            from opentelemetry import metrics

            meter = metrics.get_meter("src.telemetria")
            self._metrics = {
                "turns": meter.create_counter(
                    "d2b.agent.turns",
                    unit="1",
                    description="Turnos procesados por el agente.",
                ),
                "duration_ms": meter.create_histogram(
                    "d2b.agent.turn.duration_ms",
                    unit="ms",
                    description="Duracion total de cada turno del agente.",
                ),
                "tokens": meter.create_counter(
                    "d2b.agent.tokens",
                    unit="1",
                    description="Tokens consumidos por el agente.",
                ),
                "tool_calls": meter.create_counter(
                    "d2b.agent.tool.calls",
                    unit="1",
                    description="Llamadas a herramientas ejecutadas por el agente.",
                ),
                "actions": meter.create_counter(
                    "d2b.agent.actions",
                    unit="1",
                    description="Acciones directas del agente fuera del modelo.",
                ),
            }
        except Exception as error:
            _MODULE_LOGGER.debug("No se pudieron iniciar metricas OTel: %s", error)
            self._metrics = {}

    def flush(self) -> None:
        """Fuerza el envio de trazas, metricas y logs pendientes al apagar."""
        if not self._otel_configured:
            return
        try:
            from opentelemetry import _logs, metrics, trace

            for provider in (
                trace.get_tracer_provider(),
                metrics.get_meter_provider(),
                _logs.get_logger_provider(),
            ):
                force_flush = getattr(provider, "force_flush", None)
                if callable(force_flush):
                    force_flush()
        except Exception as error:
            _MODULE_LOGGER.warning(
                "No se pudo vaciar OpenTelemetry al cerrar: %s", error
            )

    def hash_id(self, value: str | None) -> str | None:
        """Genera un hash anonimizado con la sal configurada de la instancia."""
        return hash_identifier(value, salt=self.hash_salt)

    def track_turn(
        self,
        *,
        channel: str = "unknown",
        session_id: str | None = None,
        user_id: str | None = None,
        space_id: str | None = None,
        user_hash: str | None = None,
        space_hash: str | None = None,
        model: str | None = None,
        cold_start: bool = False,
        delivery_mode: str = "sync",
        trace_id: str | None = None,
        span_id: str | None = None,
    ) -> TurnTracker:
        """Crea un TurnTracker anonimizando usuario y espacio de inmediato."""
        effective_user_hash = (
            user_hash if user_hash is not None else self.hash_id(user_id)
        )
        effective_space_hash = (
            space_hash if space_hash is not None else self.hash_id(space_id)
        )
        return TurnTracker(
            self,
            channel=channel,
            session_id=session_id,
            user_hash=effective_user_hash,
            space_hash=effective_space_hash,
            model=model,
            cold_start=cold_start,
            delivery_mode=delivery_mode,
            trace_id=trace_id,
            span_id=span_id,
        )

    def record_action(
        self,
        action: str,
        *,
        outcome: str = "ok",
        channel: str = "unknown",
        user_id: str | None = None,
        space_id: str | None = None,
        duration_ms: int | None = None,
        metadata: dict[str, str | int | float | bool | None] | None = None,
        trace_id: str | None = None,
        span_id: str | None = None,
    ) -> dict[str, Any]:
        """Emite un evento estructurado para acciones directas fuera del modelo."""
        active_trace_id, active_span_id = _get_active_trace_context()
        effective_trace_id = active_trace_id or trace_id
        effective_span_id = active_span_id or span_id
        severity = "ERROR" if outcome == "error" else "INFO"
        payload: dict[str, Any] = {
            "telemetry_schema": SCHEMA_VERSION,
            "event_type": "agent_action",
            "timestamp_utc": _utc_now_iso(),
            "severity": severity,
            "agent_name": self.agent_name,
            "agent_version": self.agent_version,
            "channel": channel,
            "action": action,
            "outcome": outcome,
            "user_hash": self.hash_id(user_id),
            "space_hash": self.hash_id(space_id),
            "duration_ms": duration_ms,
            "metadata": dict(metadata) if metadata is not None else {},
            "trace_id": effective_trace_id,
            "span_id": effective_span_id,
            **_trace_correlation_fields(
                effective_trace_id, effective_span_id, self.project_id
            ),
        }
        self._emit_json(payload)
        self._record_action_metrics(action=action, outcome=outcome, channel=channel)
        return payload

    def _emit_json(self, payload: dict[str, Any]) -> None:
        if not self.active:
            return
        severity = payload.get("severity", "INFO")
        if severity == "ERROR":
            level = logging.ERROR
        elif severity == "WARNING":
            level = logging.WARNING
        else:
            level = logging.INFO
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        self.logger.log(level, line)

    def _record_turn_metrics(self, tracker: TurnTracker, duration_ms: int) -> None:
        if not self._metrics:
            return
        try:
            common = {
                "agent_name": self.agent_name,
                "channel": tracker.channel,
                "outcome": tracker.outcome,
                "delivery_mode": tracker.delivery_mode,
            }
            self._metrics["turns"].add(1, common)
            self._metrics["duration_ms"].record(duration_ms, common)
            if tracker.input_tokens:
                self._metrics["tokens"].add(
                    tracker.input_tokens,
                    {
                        "agent_name": self.agent_name,
                        "token_type": "input",
                        "model": tracker.model or self.model or "unknown",
                    },
                )
            if tracker.output_tokens:
                self._metrics["tokens"].add(
                    tracker.output_tokens,
                    {
                        "agent_name": self.agent_name,
                        "token_type": "output",
                        "model": tracker.model or self.model or "unknown",
                    },
                )
            error_tools = {err["tool"] for err in tracker.tool_errors}
            for tool in tracker.tool_calls:
                self._metrics["tool_calls"].add(
                    1,
                    {
                        "agent_name": self.agent_name,
                        "tool_name": tool,
                        "has_error": tool in error_tools,
                    },
                )
        except Exception as error:
            _MODULE_LOGGER.debug(
                "No se pudieron registrar metricas de turno: %s", error
            )

    def _record_action_metrics(
        self, *, action: str, outcome: str, channel: str
    ) -> None:
        if not self._metrics:
            return
        try:
            self._metrics["actions"].add(
                1,
                {
                    "agent_name": self.agent_name,
                    "action": action,
                    "outcome": outcome,
                    "channel": channel,
                },
            )
        except Exception as error:
            _MODULE_LOGGER.debug(
                "No se pudieron registrar metricas de accion: %s", error
            )


_telemetria_por_defecto: AgentTelemetry | None = None


def set_telemetria(instance: AgentTelemetry | None) -> None:
    """Reemplaza la instancia compartida de telemetria (util para pruebas)."""
    global _telemetria_por_defecto
    _telemetria_por_defecto = instance


def obtener_telemetria() -> AgentTelemetry:
    """Devuelve la instancia compartida de telemetria para este agente."""
    global _telemetria_por_defecto
    if _telemetria_por_defecto is None:
        _telemetria_por_defecto = AgentTelemetry(
            agent_name=os.getenv("OTEL_SERVICE_NAME", "seo-programmatic-agent"),
            agent_version=os.getenv("AGENT_VERSION", "0.1.0"),
            model=os.getenv("SEO_AGENT_ORCHESTRATOR_MODEL", "gemini-4-neon"),
            project_id=(
                os.getenv("SEO_AGENT_PROJECT_ID")
                or os.getenv("GOOGLE_CLOUD_PROJECT")
                or "your-gcp-project"
            ),
        )
    return _telemetria_por_defecto
