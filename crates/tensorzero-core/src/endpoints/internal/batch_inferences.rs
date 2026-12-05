//! Batch inference endpoints for listing batches and getting one batch with its status history
//! and inferences.

use axum::Json;
use axum::extract::{Path, Query, State};
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use tracing::instrument;
use uuid::Uuid;

use crate::db::batch_inference::{
    BatchInferenceQueries, BatchInferenceStatusFilter, BatchInferenceWrittenRow,
    BatchRequestHistoryRow, BatchRequestSummaryRow, ListBatchRequestsParams,
};
use crate::db::inferences::{DEFAULT_INFERENCE_QUERY_LIMIT, PaginationParams};
use crate::db::query_helpers::uuid_to_datetime;
use crate::endpoints::internal::batch_provider_status::{
    BatchProviderStatus, parse_batch_provider_status,
};
use crate::error::{Error, ErrorDetails};
use crate::inference::types::batch::BatchStatus;
use crate::utils::gateway::AppState;

/// A `pending` batch with no update for longer than this is shown as `stale`.
const STALE_AFTER_HOURS: i64 = 1;

/// Query parameters for the batch inferences list endpoint
#[derive(Debug, Deserialize)]
pub struct ListBatchInferencesQueryParams {
    /// Cursor to fetch batches before this batch ID (mutually exclusive with `after`)
    pub before: Option<Uuid>,
    /// Cursor to fetch batches after this batch ID (mutually exclusive with `before`)
    pub after: Option<Uuid>,
    /// Maximum number of batches to return (default: 20)
    pub limit: Option<u32>,
    pub function_name: Option<String>,
    pub variant_name: Option<String>,
    pub model_name: Option<String>,
    /// Status filter (default: `all`)
    pub status: Option<BatchInferenceStatusFilter>,
}

/// Query parameters for the batch inference detail endpoint
#[derive(Debug, Deserialize)]
pub struct GetBatchInferenceQueryParams {
    /// Maximum number of inferences to return (default: 20)
    pub limit: Option<u32>,
    /// Number of inferences to skip (default: 0)
    pub offset: Option<u32>,
}

/// Status of a batch as shown in the UI.
/// `stale` is a `pending` batch with no update for more than an hour.
#[derive(ts_rs::TS, Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
#[ts(export)]
pub enum BatchInferenceDisplayStatus {
    Pending,
    Collecting,
    Stale,
    Completed,
    Failed,
}

/// A batch inference with its current status.
#[derive(ts_rs::TS, Clone, Debug, Deserialize, PartialEq, Serialize)]
#[ts(export, optional_fields)]
pub struct BatchInferenceSummary {
    pub batch_id: Uuid,
    pub status: BatchInferenceDisplayStatus,
    pub function_name: String,
    pub variant_name: String,
    pub model_name: String,
    pub model_provider_name: String,
    /// Number of inferences in the batch.
    pub inference_count: u32,
    /// When the batch was started.
    pub created_at: DateTime<Utc>,
    /// When the batch status was last written.
    pub last_updated_at: DateTime<Utc>,
    /// Number of status rows written after the batch was started.
    pub poll_count: u32,
    /// Evaluation run that started the batch, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evaluation_run_id: Option<Uuid>,
    /// Provider-reported details from the latest provider status JSON.
    pub provider_status: BatchProviderStatus,
}

/// Response containing a page of batch inferences
#[derive(ts_rs::TS, Debug, Deserialize, Serialize)]
#[ts(export)]
pub struct ListBatchInferencesResponse {
    pub batch_inferences: Vec<BatchInferenceSummary>,
}

/// One status row of a batch inference.
#[derive(ts_rs::TS, Clone, Debug, Deserialize, PartialEq, Serialize)]
#[ts(export, optional_fields)]
pub struct BatchInferenceStatusHistoryEntry {
    pub id: Uuid,
    pub status: BatchInferenceDisplayStatus,
    pub created_at: DateTime<Utc>,
    /// Only set on the newest entry.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_request: Option<String>,
    /// Only set on the newest entry.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_response: Option<String>,
}

/// One inference in a batch inference.
#[derive(ts_rs::TS, Clone, Debug, Deserialize, PartialEq, Serialize)]
#[ts(export)]
pub struct BatchInferenceItem {
    pub inference_id: Uuid,
    pub episode_id: Uuid,
    /// Whether the inference's output has been written.
    pub written: bool,
}

/// Response containing a batch inference, its status history and a page of its inferences
#[derive(ts_rs::TS, Debug, Deserialize, Serialize)]
#[ts(export)]
pub struct GetBatchInferenceResponse {
    pub batch_inference: BatchInferenceSummary,
    /// Every status row, newest first.
    pub status_history: Vec<BatchInferenceStatusHistoryEntry>,
    pub inferences: Vec<BatchInferenceItem>,
}

/// HTTP handler for listing batch inferences
#[instrument(name = "list_batch_inferences_handler", skip_all)]
pub async fn list_batch_inferences_handler(
    State(app_state): AppState,
    Query(params): Query<ListBatchInferencesQueryParams>,
) -> Result<Json<ListBatchInferencesResponse>, Error> {
    let pagination = match (params.before, params.after) {
        (Some(id), None) => Some(PaginationParams::Before { id }),
        (None, Some(id)) => Some(PaginationParams::After { id }),
        (None, None) => None,
        (Some(_), Some(_)) => {
            return Err(Error::new(ErrorDetails::InvalidRequest {
                message: "Cannot specify both 'before' and 'after' parameters".to_string(),
            }));
        }
    };

    let list_params = ListBatchRequestsParams {
        pagination,
        limit: params.limit.unwrap_or(DEFAULT_INFERENCE_QUERY_LIMIT),
        function_name: params.function_name,
        variant_name: params.variant_name,
        model_name: params.model_name,
        status: params.status.unwrap_or_default(),
    };

    let database = app_state.get_delegating_database();
    let rows = database.list_batch_requests(&list_params).await?;
    let now = Utc::now();
    let batch_inferences = rows
        .into_iter()
        .map(|row| to_batch_inference_summary(row, now))
        .collect();

    Ok(Json(ListBatchInferencesResponse { batch_inferences }))
}

/// HTTP handler for getting one batch inference
#[instrument(
    name = "get_batch_inference_handler",
    skip_all,
    fields(
        batch_id = %batch_id,
    )
)]
pub async fn get_batch_inference_handler(
    State(app_state): AppState,
    Path(batch_id): Path<Uuid>,
    Query(params): Query<GetBatchInferenceQueryParams>,
) -> Result<Json<GetBatchInferenceResponse>, Error> {
    let database = app_state.get_delegating_database();
    let Some(detail) = database
        .get_batch_request_detail(
            batch_id,
            params.limit.unwrap_or(DEFAULT_INFERENCE_QUERY_LIMIT),
            params.offset.unwrap_or(0),
        )
        .await?
    else {
        return Err(ErrorDetails::BatchNotFound { id: batch_id }.into());
    };

    let status_history = to_status_history(
        detail.history,
        detail.latest_raw_request,
        detail.summary.latest_raw_response.clone(),
    )?;
    let inferences = detail
        .inferences
        .into_iter()
        .map(to_batch_inference_item)
        .collect();
    let batch_inference = to_batch_inference_summary(detail.summary, Utc::now());

    Ok(Json(GetBatchInferenceResponse {
        batch_inference,
        status_history,
        inferences,
    }))
}

/// Maps a stored batch status to the status shown in the UI.
fn display_status(
    status: &BatchStatus,
    last_updated_at: DateTime<Utc>,
    now: DateTime<Utc>,
) -> BatchInferenceDisplayStatus {
    match status {
        BatchStatus::Pending if now - last_updated_at > Duration::hours(STALE_AFTER_HOURS) => {
            BatchInferenceDisplayStatus::Stale
        }
        BatchStatus::Pending => BatchInferenceDisplayStatus::Pending,
        BatchStatus::Collecting => BatchInferenceDisplayStatus::Collecting,
        BatchStatus::Completed => BatchInferenceDisplayStatus::Completed,
        BatchStatus::Failed => BatchInferenceDisplayStatus::Failed,
    }
}

fn history_status(status: &BatchStatus) -> BatchInferenceDisplayStatus {
    match status {
        BatchStatus::Pending => BatchInferenceDisplayStatus::Pending,
        BatchStatus::Collecting => BatchInferenceDisplayStatus::Collecting,
        BatchStatus::Completed => BatchInferenceDisplayStatus::Completed,
        BatchStatus::Failed => BatchInferenceDisplayStatus::Failed,
    }
}

fn to_batch_inference_summary(
    row: BatchRequestSummaryRow,
    now: DateTime<Utc>,
) -> BatchInferenceSummary {
    let provider_status = row
        .latest_raw_response
        .as_deref()
        .map(parse_batch_provider_status)
        .unwrap_or_default();
    BatchInferenceSummary {
        batch_id: row.batch_id,
        status: display_status(&row.status, row.last_updated_at, now),
        function_name: row.function_name,
        variant_name: row.variant_name,
        model_name: row.model_name,
        model_provider_name: row.model_provider_name,
        inference_count: row.inference_count,
        created_at: row.created_at,
        last_updated_at: row.last_updated_at,
        poll_count: row.poll_count,
        evaluation_run_id: row.evaluation_run_id,
        provider_status,
    }
}

/// Converts the history (newest first), attaching the raw request and response to the newest entry.
fn to_status_history(
    history: Vec<BatchRequestHistoryRow>,
    latest_raw_request: Option<String>,
    latest_raw_response: Option<String>,
) -> Result<Vec<BatchInferenceStatusHistoryEntry>, Error> {
    let mut latest_raw = Some((latest_raw_request, latest_raw_response));
    history
        .into_iter()
        .map(|row| {
            let (raw_request, raw_response) = latest_raw.take().unwrap_or_default();
            Ok(BatchInferenceStatusHistoryEntry {
                id: row.id,
                status: history_status(&row.status),
                created_at: uuid_to_datetime(row.id)?,
                raw_request,
                raw_response,
            })
        })
        .collect()
}

fn to_batch_inference_item(row: BatchInferenceWrittenRow) -> BatchInferenceItem {
    BatchInferenceItem {
        inference_id: row.inference_id,
        episode_id: row.episode_id,
        written: row.written,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use googletest::prelude::*;

    #[gtest]
    fn display_status_marks_old_pending_batches_stale() {
        let now = Utc::now();
        expect_that!(
            display_status(&BatchStatus::Pending, now - Duration::minutes(59), now),
            eq(BatchInferenceDisplayStatus::Pending)
        );
        expect_that!(
            display_status(&BatchStatus::Pending, now - Duration::minutes(61), now),
            eq(BatchInferenceDisplayStatus::Stale)
        );
        expect_that!(
            display_status(&BatchStatus::Collecting, now - Duration::hours(2), now),
            eq(BatchInferenceDisplayStatus::Collecting)
        );
        expect_that!(
            display_status(&BatchStatus::Completed, now - Duration::hours(2), now),
            eq(BatchInferenceDisplayStatus::Completed)
        );
        expect_that!(
            display_status(&BatchStatus::Failed, now, now),
            eq(BatchInferenceDisplayStatus::Failed)
        );
    }

    #[gtest]
    fn status_history_attaches_raw_fields_to_newest_entry_only() {
        let oldest = Uuid::now_v7();
        let newest = Uuid::now_v7();
        let history = vec![
            BatchRequestHistoryRow {
                id: newest,
                status: BatchStatus::Completed,
            },
            BatchRequestHistoryRow {
                id: oldest,
                status: BatchStatus::Pending,
            },
        ];
        let entries = to_status_history(
            history,
            Some("request".to_string()),
            Some("response".to_string()),
        )
        .expect("history ids are UUIDv7");
        expect_that!(
            &entries,
            elements_are![
                matches_pattern!(BatchInferenceStatusHistoryEntry {
                    id: eq(&newest),
                    status: eq(&BatchInferenceDisplayStatus::Completed),
                    created_at: anything(),
                    raw_request: some(eq("request")),
                    raw_response: some(eq("response")),
                }),
                matches_pattern!(BatchInferenceStatusHistoryEntry {
                    id: eq(&oldest),
                    status: eq(&BatchInferenceDisplayStatus::Pending),
                    created_at: anything(),
                    raw_request: none(),
                    raw_response: none(),
                }),
            ]
        );
    }
}
