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

output "sink_name" {
  description = "Cloud Logging sink name in the agent project."
  value       = google_logging_project_sink.agent_ops_events_to_bq.name
}

output "sink_writer_identity" {
  description = "Writer service account generated for the Cloud Logging sink."
  value       = google_logging_project_sink.agent_ops_events_to_bq.writer_identity
}

output "agent_ops_destination" {
  description = "Central BigQuery destination URI for d2b.agent.v1 events."
  value       = google_logging_project_sink.agent_ops_events_to_bq.destination
}
