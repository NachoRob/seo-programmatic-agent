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

variable "project_id" {
  type        = string
  description = "GCP project ID where seo-programmatic-agent runs."
  default     = "your-gcp-project"
}

variable "region" {
  type        = string
  description = "GCP region for seo-programmatic-agent."
  default     = "us-central1"
}

variable "agent_ops_project_id" {
  type        = string
  description = "Central GCP project ID hosting the BigQuery agent_ops dataset."
  default     = "your-ops-project"
}

variable "agent_ops_dataset_id" {
  type        = string
  description = "BigQuery dataset ID for Agent Ops telemetry events."
  default     = "agent_ops"
}

variable "sink_name" {
  type        = string
  description = "Cloud Logging sink name in the agent project."
  default     = "agent-ops-events-to-bq"
}

variable "service_account_email" {
  type        = string
  description = "Service account email used by seo-programmatic-agent on Cloud Run."
  default     = "seo-programmatic-agent@your-gcp-project.iam.gserviceaccount.com"
}

variable "manage_sa_telemetry_roles" {
  type        = bool
  description = "Whether Terraform should grant Cloud Trace and Cloud Monitoring writer roles to the service account."
  default     = true
}
