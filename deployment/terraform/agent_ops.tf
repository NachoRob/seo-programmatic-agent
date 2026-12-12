# Copyright 2026 D2B Innovation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Cloud Logging sink in your-gcp-project exporting d2b.agent.v1 events to
# existing central dataset your-ops-project.agent_ops.

resource "google_logging_project_sink" "agent_ops_events_to_bq" {
  name        = var.sink_name
  project     = var.project_id
  destination = "bigquery.googleapis.com/projects/${var.agent_ops_project_id}/datasets/${var.agent_ops_dataset_id}"
  filter      = "jsonPayload.telemetry_schema=\"d2b.agent.v1\""

  unique_writer_identity = true

  bigquery_options {
    use_partitioned_tables = true
  }
}

resource "google_bigquery_dataset_iam_member" "agent_ops_bq_writer" {
  project    = var.agent_ops_project_id
  dataset_id = var.agent_ops_dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = google_logging_project_sink.agent_ops_events_to_bq.writer_identity
}

resource "google_project_iam_member" "sa_telemetry_roles" {
  for_each = var.manage_sa_telemetry_roles ? toset([
    "roles/cloudtrace.agent",
    "roles/monitoring.metricWriter",
  ]) : toset([])

  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${var.service_account_email}"
}
