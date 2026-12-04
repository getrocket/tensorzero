//! Reads the provider's own view of a batch from the provider batch status JSON stored in
//! `BatchRequest.raw_response`.
//!
//! Handles the OpenAI batch object, the Anthropic message batch object and the Vertex AI batch
//! prediction job (used by both Vertex Gemini and Vertex Anthropic). JSON that is unknown or does
//! not parse gives empty fields.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

/// Provider-reported details of a batch, read from the latest provider status JSON.
#[derive(ts_rs::TS, Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[ts(export, optional_fields)]
pub struct BatchProviderStatus {
    /// The provider's own state for the batch (e.g. `in_progress`, `JOB_STATE_RUNNING`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider_state: Option<String>,
    /// The provider's reason for failing the batch.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub failure_reason: Option<String>,
    /// Per-request counts reported by the provider.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub request_counts: Option<BatchProviderRequestCounts>,
    /// When the provider finished processing the batch.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ended_at: Option<DateTime<Utc>>,
}

/// Per-request counts reported by the provider.
#[derive(ts_rs::TS, Clone, Debug, Deserialize, PartialEq, Serialize)]
#[ts(export)]
pub struct BatchProviderRequestCounts {
    pub total: u32,
    pub succeeded: u32,
    pub failed: u32,
    pub pending: u32,
}

/// Reads the provider status JSON stored in `BatchRequest.raw_response`.
pub fn parse_batch_provider_status(raw_response: &str) -> BatchProviderStatus {
    let Ok(value) = serde_json::from_str::<Value>(raw_response) else {
        return BatchProviderStatus::default();
    };
    if value.get("object").and_then(Value::as_str) == Some("batch") {
        return serde_json::from_value::<OpenAIBatchStatus>(value)
            .map(BatchProviderStatus::from)
            .unwrap_or_default();
    }
    if value.get("type").and_then(Value::as_str) == Some("message_batch") {
        return serde_json::from_value::<AnthropicBatchStatus>(value)
            .map(BatchProviderStatus::from)
            .unwrap_or_default();
    }
    if value
        .get("state")
        .and_then(Value::as_str)
        .is_some_and(|state| state.starts_with("JOB_STATE_"))
    {
        return serde_json::from_value::<VertexBatchStatus>(value)
            .map(BatchProviderStatus::from)
            .unwrap_or_default();
    }
    BatchProviderStatus::default()
}

/// OpenAI batch object (`"object": "batch"`).
#[derive(Deserialize)]
struct OpenAIBatchStatus {
    status: Option<String>,
    errors: Option<OpenAIBatchErrors>,
    request_counts: Option<OpenAIBatchRequestCounts>,
    completed_at: Option<i64>,
    failed_at: Option<i64>,
    expired_at: Option<i64>,
    cancelled_at: Option<i64>,
}

#[derive(Deserialize)]
struct OpenAIBatchErrors {
    #[serde(default)]
    data: Vec<OpenAIBatchError>,
}

#[derive(Deserialize)]
struct OpenAIBatchError {
    message: Option<String>,
}

#[derive(Deserialize)]
struct OpenAIBatchRequestCounts {
    total: u32,
    completed: u32,
    failed: u32,
}

impl From<OpenAIBatchStatus> for BatchProviderStatus {
    fn from(status: OpenAIBatchStatus) -> Self {
        let messages: Vec<String> = status
            .errors
            .map(|errors| {
                errors
                    .data
                    .into_iter()
                    .filter_map(|error| error.message)
                    .collect()
            })
            .unwrap_or_default();
        let failure_reason = if messages.is_empty() {
            None
        } else {
            Some(messages.join("; "))
        };
        let ended_at = status
            .completed_at
            .or(status.failed_at)
            .or(status.expired_at)
            .or(status.cancelled_at)
            .and_then(|seconds| DateTime::from_timestamp(seconds, 0));
        BatchProviderStatus {
            provider_state: status.status,
            failure_reason,
            request_counts: status
                .request_counts
                .map(|counts| BatchProviderRequestCounts {
                    total: counts.total,
                    succeeded: counts.completed,
                    failed: counts.failed,
                    pending: counts
                        .total
                        .saturating_sub(counts.completed)
                        .saturating_sub(counts.failed),
                }),
            ended_at,
        }
    }
}

/// Anthropic message batch object (`"type": "message_batch"`).
#[derive(Deserialize)]
struct AnthropicBatchStatus {
    processing_status: Option<String>,
    request_counts: Option<AnthropicBatchRequestCounts>,
    ended_at: Option<DateTime<Utc>>,
}

#[derive(Deserialize)]
struct AnthropicBatchRequestCounts {
    processing: u32,
    succeeded: u32,
    errored: u32,
    canceled: u32,
    expired: u32,
}

impl From<AnthropicBatchStatus> for BatchProviderStatus {
    fn from(status: AnthropicBatchStatus) -> Self {
        BatchProviderStatus {
            provider_state: status.processing_status,
            failure_reason: None,
            request_counts: status.request_counts.map(|counts| {
                let failed = counts.errored + counts.canceled + counts.expired;
                BatchProviderRequestCounts {
                    total: counts.processing + counts.succeeded + failed,
                    succeeded: counts.succeeded,
                    failed,
                    pending: counts.processing,
                }
            }),
            ended_at: status.ended_at,
        }
    }
}

/// Vertex AI batch prediction job (`"state": "JOB_STATE_..."`).
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct VertexBatchStatus {
    state: Option<String>,
    error: Option<VertexBatchError>,
    completion_stats: Option<VertexCompletionStats>,
    end_time: Option<DateTime<Utc>>,
}

#[derive(Deserialize)]
struct VertexBatchError {
    message: Option<String>,
}

/// Vertex encodes these int64 counts as JSON strings and omits zero counts.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct VertexCompletionStats {
    #[serde(default, deserialize_with = "deserialize_count")]
    successful_count: u32,
    #[serde(default, deserialize_with = "deserialize_count")]
    failed_count: u32,
    #[serde(default, deserialize_with = "deserialize_count")]
    incomplete_count: u32,
}

impl From<VertexBatchStatus> for BatchProviderStatus {
    fn from(status: VertexBatchStatus) -> Self {
        BatchProviderStatus {
            provider_state: status.state,
            failure_reason: status.error.and_then(|error| error.message),
            request_counts: status
                .completion_stats
                .map(|stats| BatchProviderRequestCounts {
                    total: stats.successful_count + stats.failed_count + stats.incomplete_count,
                    succeeded: stats.successful_count,
                    failed: stats.failed_count,
                    pending: stats.incomplete_count,
                }),
            ended_at: status.end_time,
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum JsonCount {
    Number(u32),
    String(String),
}

fn deserialize_count<'de, D>(deserializer: D) -> Result<u32, D::Error>
where
    D: Deserializer<'de>,
{
    match JsonCount::deserialize(deserializer)? {
        JsonCount::Number(count) => Ok(count),
        JsonCount::String(count) => count.parse().map_err(serde::de::Error::custom),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn parses_openai_in_progress_batch() {
        let raw = r#"{"id":"batch_abc","object":"batch","endpoint":"/v1/chat/completions","errors":null,"input_file_id":"file-abc","completion_window":"24h","status":"in_progress","output_file_id":null,"error_file_id":null,"created_at":1733300000,"in_progress_at":1733300010,"expires_at":1733386400,"finalizing_at":null,"completed_at":null,"failed_at":null,"expired_at":null,"cancelling_at":null,"cancelled_at":null,"request_counts":{"total":10,"completed":4,"failed":1},"metadata":null}"#;
        expect_that!(
            parse_batch_provider_status(raw),
            eq(&BatchProviderStatus {
                provider_state: Some("in_progress".to_string()),
                failure_reason: None,
                request_counts: Some(BatchProviderRequestCounts {
                    total: 10,
                    succeeded: 4,
                    failed: 1,
                    pending: 5,
                }),
                ended_at: None,
            })
        );
    }

    #[gtest]
    fn parses_openai_failed_batch() {
        let raw = r#"{"id":"batch_abc","object":"batch","errors":{"object":"list","data":[{"code":"invalid_json_line","message":"Line 1 is not valid JSON.","param":null,"line":1},{"code":"too_many_tasks","message":"Too many tasks.","param":null,"line":null}]},"status":"failed","failed_at":1733300100,"request_counts":{"total":0,"completed":0,"failed":0}}"#;
        let status = parse_batch_provider_status(raw);
        expect_that!(status.provider_state, some(eq("failed")));
        expect_that!(
            status.failure_reason,
            some(eq("Line 1 is not valid JSON.; Too many tasks."))
        );
        expect_that!(
            status.ended_at.map(|ended_at| ended_at.to_rfc3339()),
            some(eq("2024-12-04T08:15:00+00:00"))
        );
    }

    #[gtest]
    fn parses_anthropic_ended_batch() {
        let raw = r#"{"id":"msgbatch_123","type":"message_batch","processing_status":"ended","request_counts":{"processing":0,"succeeded":7,"errored":1,"canceled":1,"expired":1},"ended_at":"2024-08-20T18:37:24.100435Z","created_at":"2024-08-20T18:37:24.100435Z","expires_at":"2024-08-21T18:37:24.100435Z","cancel_initiated_at":null,"results_url":"https://api.anthropic.com/v1/messages/batches/msgbatch_123/results"}"#;
        let status = parse_batch_provider_status(raw);
        expect_that!(status.provider_state, some(eq("ended")));
        expect_that!(status.failure_reason, none());
        expect_that!(
            status.request_counts,
            some(eq(&BatchProviderRequestCounts {
                total: 10,
                succeeded: 7,
                failed: 3,
                pending: 0,
            }))
        );
        expect_that!(
            status.ended_at.map(|ended_at| ended_at.to_rfc3339()),
            some(eq("2024-08-20T18:37:24.100435+00:00"))
        );
    }

    #[gtest]
    fn parses_anthropic_in_progress_batch() {
        let raw = r#"{"id":"msgbatch_123","type":"message_batch","processing_status":"in_progress","request_counts":{"processing":1,"succeeded":0,"errored":0,"canceled":0,"expired":0},"ended_at":null,"results_url":null}"#;
        let status = parse_batch_provider_status(raw);
        expect_that!(status.provider_state, some(eq("in_progress")));
        expect_that!(
            status.request_counts,
            some(eq(&BatchProviderRequestCounts {
                total: 1,
                succeeded: 0,
                failed: 0,
                pending: 1,
            }))
        );
        expect_that!(status.ended_at, none());
    }

    #[gtest]
    fn parses_vertex_gemini_succeeded_job() {
        let raw = r#"{"name":"projects/123/locations/us-central1/batchPredictionJobs/456","displayName":"tensorzero-batch","model":"publishers/google/models/gemini-2.0-flash","state":"JOB_STATE_SUCCEEDED","completionStats":{"successfulCount":"8","failedCount":"2"},"createTime":"2024-12-04T10:00:00.000000Z","endTime":"2024-12-04T11:00:00.123456Z","outputInfo":{"gcsOutputDirectory":"gs://bucket/out"}}"#;
        let status = parse_batch_provider_status(raw);
        expect_that!(status.provider_state, some(eq("JOB_STATE_SUCCEEDED")));
        expect_that!(status.failure_reason, none());
        expect_that!(
            status.request_counts,
            some(eq(&BatchProviderRequestCounts {
                total: 10,
                succeeded: 8,
                failed: 2,
                pending: 0,
            }))
        );
        expect_that!(
            status.ended_at.map(|ended_at| ended_at.to_rfc3339()),
            some(eq("2024-12-04T11:00:00.123456+00:00"))
        );
    }

    #[gtest]
    fn parses_vertex_anthropic_failed_job() {
        let raw = r#"{"name":"projects/123/locations/us-east5/batchPredictionJobs/789","model":"publishers/anthropic/models/claude-sonnet-4","state":"JOB_STATE_FAILED","error":{"code":3,"message":"Invalid input file."},"endTime":"2024-12-04T11:00:00Z"}"#;
        let status = parse_batch_provider_status(raw);
        expect_that!(status.provider_state, some(eq("JOB_STATE_FAILED")));
        expect_that!(status.failure_reason, some(eq("Invalid input file.")));
        expect_that!(status.request_counts, none());
        expect_that!(
            status.ended_at.map(|ended_at| ended_at.to_rfc3339()),
            some(eq("2024-12-04T11:00:00+00:00"))
        );
    }

    #[gtest]
    fn parses_vertex_running_job_with_numeric_counts() {
        let raw = r#"{"name":"projects/123/locations/us-central1/batchPredictionJobs/456","state":"JOB_STATE_RUNNING","completionStats":{"successfulCount":3,"incompleteCount":"5"}}"#;
        let status = parse_batch_provider_status(raw);
        expect_that!(status.provider_state, some(eq("JOB_STATE_RUNNING")));
        expect_that!(
            status.request_counts,
            some(eq(&BatchProviderRequestCounts {
                total: 8,
                succeeded: 3,
                failed: 0,
                pending: 5,
            }))
        );
        expect_that!(status.ended_at, none());
    }

    #[gtest]
    fn unknown_or_invalid_json_gives_empty_fields() {
        expect_that!(
            parse_batch_provider_status("not json"),
            eq(&BatchProviderStatus::default())
        );
        expect_that!(
            parse_batch_provider_status(r#"{"status":"done"}"#),
            eq(&BatchProviderStatus::default())
        );
        expect_that!(
            parse_batch_provider_status(r#"{"object":"batch","request_counts":"bad"}"#),
            eq(&BatchProviderStatus::default())
        );
        expect_that!(
            parse_batch_provider_status(""),
            eq(&BatchProviderStatus::default())
        );
    }
}
