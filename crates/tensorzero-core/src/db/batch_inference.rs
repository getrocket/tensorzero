/// Definitions for batch inference-related database queries.
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use rust_decimal::Decimal;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[cfg(test)]
use mockall::automock;

use crate::db::inferences::PaginationParams;
use crate::db::query_helpers::uuid_to_datetime;
use crate::error::{Error, ErrorDetails};
use crate::inference::types::FinishReason;
use crate::inference::types::batch::{BatchModelInferenceRow, BatchRequestRow, BatchStatus};

/// Maximum age (in days) of an open batch returned for background polling.
pub const OPEN_BATCH_MAX_AGE_DAYS: u32 = 3;

/// Age (in hours) after which a `collecting` batch is considered stale and retried.
pub const STALE_COLLECTING_AGE_HOURS: u32 = 1;

/// Status filter for listing batch inferences.
/// `active` is a `collecting` batch or a `pending` batch updated within the last hour;
/// `stale` is a `pending` batch with no update for more than an hour.
#[derive(ts_rs::TS, Clone, Copy, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
#[ts(export)]
pub enum BatchInferenceStatusFilter {
    #[default]
    All,
    Active,
    Stale,
    Completed,
    Failed,
}

/// Parameters for listing batches.
#[derive(Debug, Clone, Default)]
pub struct ListBatchRequestsParams {
    /// Cursor on `batch_id`.
    pub pagination: Option<PaginationParams>,
    pub limit: u32,
    pub function_name: Option<String>,
    pub variant_name: Option<String>,
    pub model_name: Option<String>,
    pub status: BatchInferenceStatusFilter,
}

/// A batch aggregated over its `BatchRequest` rows.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchRequestSummaryRow {
    pub batch_id: Uuid,
    pub function_name: String,
    pub variant_name: String,
    pub model_name: String,
    pub model_provider_name: String,
    /// Status of the newest `BatchRequest` row.
    pub status: BatchStatus,
    /// Timestamp of the oldest `BatchRequest` row.
    pub created_at: DateTime<Utc>,
    /// Timestamp of the newest `BatchRequest` row.
    pub last_updated_at: DateTime<Utc>,
    /// Number of `BatchRequest` rows after the first.
    pub poll_count: u32,
    pub inference_count: u32,
    pub evaluation_run_id: Option<Uuid>,
    /// `raw_response` of the newest `BatchRequest` row.
    pub latest_raw_response: Option<String>,
}

/// One `BatchRequest` row in a batch's status history.
#[derive(Debug, Clone, PartialEq, Deserialize, sqlx::FromRow)]
pub struct BatchRequestHistoryRow {
    pub id: Uuid,
    pub status: BatchStatus,
}

/// One inference in a batch, with whether its output has been written.
#[derive(Debug, Clone, PartialEq, Deserialize, sqlx::FromRow)]
pub struct BatchInferenceWrittenRow {
    pub inference_id: Uuid,
    pub episode_id: Uuid,
    pub written: bool,
}

/// A batch with its status history and one page of its inferences.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchRequestDetail {
    pub summary: BatchRequestSummaryRow,
    /// `raw_request` of the newest `BatchRequest` row.
    pub latest_raw_request: Option<String>,
    /// Every `BatchRequest` row, newest first.
    pub history: Vec<BatchRequestHistoryRow>,
    pub inferences: Vec<BatchInferenceWrittenRow>,
}

/// Assembles a `BatchRequestDetail` from the newest `BatchRequest` row and the batch's history
/// (newest first).
pub(crate) fn build_batch_request_detail(
    latest: BatchRequestRow<'static>,
    history: Vec<BatchRequestHistoryRow>,
    inference_count: u32,
    evaluation_run_id: Option<Uuid>,
    inferences: Vec<BatchInferenceWrittenRow>,
) -> Result<BatchRequestDetail, Error> {
    let Some(oldest) = history.last() else {
        return Err(Error::new(ErrorDetails::InternalError {
            message: format!(
                "Batch `{}` has a newest `BatchRequest` row but no history",
                latest.batch_id
            ),
        }));
    };
    let created_at = uuid_to_datetime(oldest.id)?;
    let last_updated_at = uuid_to_datetime(latest.id)?;
    let poll_count = u32::try_from(history.len() - 1).map_err(|e| {
        Error::new(ErrorDetails::InternalError {
            message: format!("Batch poll count does not fit in u32: {e}"),
        })
    })?;
    let summary = BatchRequestSummaryRow {
        batch_id: latest.batch_id,
        function_name: latest.function_name.into_owned(),
        variant_name: latest.variant_name.into_owned(),
        model_name: latest.model_name.to_string(),
        model_provider_name: latest.model_provider_name.into_owned(),
        status: latest.status,
        created_at,
        last_updated_at,
        poll_count,
        inference_count,
        evaluation_run_id,
        latest_raw_response: latest.raw_response.map(|r| r.into_owned()),
    };
    Ok(BatchRequestDetail {
        summary,
        latest_raw_request: latest.raw_request.map(|r| r.into_owned()),
        history,
        inferences,
    })
}

/// Response row for completed batch inferences (used for both Chat and Json).
/// The `output` field is optional because inference data tables may have shorter
/// retention than metadata tables; when IO rows are missing, `output` is `None`.
#[derive(Debug, serde::Deserialize)]
pub struct CompletedBatchInferenceRow {
    pub inference_id: Uuid,
    pub episode_id: Uuid,
    pub variant_name: String,
    pub output: Option<String>,
    pub input_tokens: Option<u32>,
    pub output_tokens: Option<u32>,
    pub finish_reason: Option<FinishReason>,
    pub cost: Option<Decimal>,
}

#[async_trait]
#[cfg_attr(test, automock)]
pub trait BatchInferenceQueries {
    /// Get a batch request by batch_id, optionally filtering by inference_id.
    /// If inference_id is provided, validates that the inference belongs to the batch.
    async fn get_batch_request(
        &self,
        batch_id: Uuid,
        inference_id: Option<Uuid>,
    ) -> Result<Option<BatchRequestRow<'static>>, Error>;

    /// Get batch model inferences for the given batch_id and inference_ids.
    async fn get_batch_model_inferences(
        &self,
        batch_id: Uuid,
        inference_ids: &[Uuid],
    ) -> Result<Vec<BatchModelInferenceRow<'static>>, Error>;

    // TODO(shuyangli): this should return a strongly typed response with input and output types.
    /// Get completed batch inference responses for Chat functions.
    /// If `inference_id` is Some, fetch only that specific inference. If None, fetch all inferences in the batch.
    async fn get_completed_chat_batch_inferences(
        &self,
        batch_id: Uuid,
        function_name: &str,
        variant_name: &str,
        inference_id: Option<Uuid>,
    ) -> Result<Vec<CompletedBatchInferenceRow>, Error>;

    // TODO(shuyangli): this should return a strongly typed response with input and output types.
    /// Get completed batch inference responses for Json functions.
    /// If `inference_id` is Some, fetch only that specific inference. If None, fetch all inferences in the batch.
    async fn get_completed_json_batch_inferences(
        &self,
        batch_id: Uuid,
        function_name: &str,
        variant_name: &str,
        inference_id: Option<Uuid>,
    ) -> Result<Vec<CompletedBatchInferenceRow>, Error>;

    /// List batches, newest `batch_id` first, aggregated over their `BatchRequest` rows.
    async fn list_batch_requests(
        &self,
        params: &ListBatchRequestsParams,
    ) -> Result<Vec<BatchRequestSummaryRow>, Error>;

    /// Get a batch with its status history and one page of its inferences.
    /// Returns `None` if the batch does not exist.
    async fn get_batch_request_detail(
        &self,
        batch_id: Uuid,
        limit: u32,
        offset: u32,
    ) -> Result<Option<BatchRequestDetail>, Error>;

    /// Returns the ids of open batches that should be polled: batches created within the last
    /// `max_age_days` days whose latest status is `pending`, or `collecting` with last update
    /// older than `stale_collecting_hours` hours.
    async fn list_open_batch_ids(
        &self,
        max_age_days: u32,
        stale_collecting_hours: u32,
    ) -> Result<Vec<Uuid>, Error>;

    // ===== Write methods =====

    /// Write a batch request row to the database.
    async fn write_batch_request(&self, row: &BatchRequestRow<'_>) -> Result<(), Error>;

    /// Write batch model inference rows to the database.
    async fn write_batch_model_inferences(
        &self,
        rows: &[BatchModelInferenceRow<'_>],
    ) -> Result<(), Error>;
}
