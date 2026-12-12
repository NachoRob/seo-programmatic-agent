#!/usr/bin/env bash
# Configura y verifica la telemetria centralizada d2b.agent.v1 hacia your-ops-project.agent_ops.
#
# Nota: si otro proyecto (OPS_PROJECT) ya tiene un sink con el mismo nombre hacia el dataset central,
# este script verifica ambos y crea/actualiza solo el sink del proyecto del agente (SEO_PROJECT).
#
# apply-views necesita VIEWS_SQL: la ruta al SQL de las vistas del dataset (no viene en este repo).
#
# Uso:
#   ./scripts/setup_agent_ops_telemetry.sh verify       # solo lectura: sinks, dataset IAM y vistas
#   ./scripts/setup_agent_ops_telemetry.sh apply-sink   # crea/actualiza sink en your-gcp-project + IAM en BigQuery
#   ./scripts/setup_agent_ops_telemetry.sh apply-views  # actualiza las vistas en your-ops-project.agent_ops
#   ./scripts/setup_agent_ops_telemetry.sh all          # apply-sink + apply-views + verify
set -euo pipefail

SEO_PROJECT="${SEO_PROJECT:-your-gcp-project}"
OPS_PROJECT="${OPS_PROJECT:-your-monitor-project}"
AGENT_OPS_PROJECT="${AGENT_OPS_PROJECT:-your-ops-project}"
AGENT_OPS_DATASET="${AGENT_OPS_DATASET:-agent_ops}"
SINK_NAME="${SINK_NAME:-agent-ops-events-to-bq}"
SINK_FILTER='jsonPayload.telemetry_schema="d2b.agent.v1"'
SINK_DEST="bigquery.googleapis.com/projects/${AGENT_OPS_PROJECT}/datasets/${AGENT_OPS_DATASET}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
VIEWS_SQL="${VIEWS_SQL:-${REPO_ROOT}/deployment/agent_ops_views.sql}"

verify() {
  echo "=== Sink en ${SEO_PROJECT} ==="
  gcloud logging sinks describe "$SINK_NAME" --project "$SEO_PROJECT" \
    --format='yaml(name,destination,filter,writerIdentity,bigqueryOptions)' || true

  echo "=== Sink en ${OPS_PROJECT} (sink compartido) ==="
  gcloud logging sinks describe "$SINK_NAME" --project "$OPS_PROJECT" \
    --format='yaml(name,destination,filter,writerIdentity,bigqueryOptions)' || true

  echo "=== Dataset ${AGENT_OPS_PROJECT}:${AGENT_OPS_DATASET} ==="
  bq show --format=prettyjson "${AGENT_OPS_PROJECT}:${AGENT_OPS_DATASET}" | \
    python3 -c 'import json,sys; d=json.load(sys.stdin); print(json.dumps(d.get("access", []), indent=2))'

  echo "=== Tablas/Vistas en ${AGENT_OPS_PROJECT}:${AGENT_OPS_DATASET} ==="
  bq ls "${AGENT_OPS_PROJECT}:${AGENT_OPS_DATASET}"
}

apply_sink() {
  if gcloud logging sinks describe "$SINK_NAME" --project "$SEO_PROJECT" >/dev/null 2>&1; then
    echo "Actualizando sink ${SINK_NAME} en ${SEO_PROJECT}..."
    gcloud logging sinks update "$SINK_NAME" "$SINK_DEST" \
      --project "$SEO_PROJECT" \
      --log-filter="$SINK_FILTER" \
      --use-partitioned-tables
  else
    echo "Creando sink ${SINK_NAME} en ${SEO_PROJECT}..."
    gcloud logging sinks create "$SINK_NAME" "$SINK_DEST" \
      --project "$SEO_PROJECT" \
      --log-filter="$SINK_FILTER" \
      --use-partitioned-tables
  fi

  local writer_identity
  writer_identity="$(gcloud logging sinks describe "$SINK_NAME" --project "$SEO_PROJECT" --format='value(writerIdentity)')"
  local writer_email="${writer_identity#serviceAccount:}"
  echo "Writer identity: ${writer_identity}"

  local tmp_json
  tmp_json="$(mktemp)"
  trap 'rm -f "$tmp_json"' RETURN

  bq show --format=json "${AGENT_OPS_PROJECT}:${AGENT_OPS_DATASET}" | \
    python3 -c '
import json, sys
email = sys.argv[1]
ds = json.load(sys.stdin)
access = ds.get("access", [])
already = any(a.get("userByEmail") == email and a.get("role") in ("WRITER", "OWNER") for a in access)
if not already:
    access.append({"role": "WRITER", "userByEmail": email})
ds["access"] = access
json.dump(ds, sys.stdout)
' "$writer_email" > "$tmp_json"

  bq update --source "$tmp_json" "${AGENT_OPS_PROJECT}:${AGENT_OPS_DATASET}"
  echo "Permiso WRITER otorgado a ${writer_email} en ${AGENT_OPS_PROJECT}:${AGENT_OPS_DATASET}"
}

apply_views() {
  if [[ ! -f "$VIEWS_SQL" ]]; then
    echo "No se encontro ${VIEWS_SQL}" >&2
    exit 1
  fi
  echo "Actualizando vistas en ${AGENT_OPS_PROJECT}.${AGENT_OPS_DATASET} desde ${VIEWS_SQL}..."
  bq query --use_legacy_sql=false --project_id="$AGENT_OPS_PROJECT" < "$VIEWS_SQL"
}

case "${1:-}" in
  verify) verify ;;
  apply-sink) apply_sink ;;
  apply-views) apply_views ;;
  all) apply_sink; apply_views; verify ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
