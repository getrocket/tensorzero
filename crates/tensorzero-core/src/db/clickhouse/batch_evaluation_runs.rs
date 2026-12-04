//! Inference evaluation runs whose inferences go through a provider batch (`BatchEvaluationRun`).
use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::db::clickhouse::{ClickHouseConnectionInfo, Rows, TableName};
use crate::error::{Error, ErrorDetails};

#[derive(ts_rs::TS, Clone, Copy, Debug, Deserialize, PartialEq, Eq, Serialize)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum BatchEvaluationRunStatus {
    /// The batch has not completed, or it has completed and the run is not scored yet. A non-empty
    /// `message` is the error from the last failed scoring attempt.
    Pending,
    /// The run is scored.
    Completed,
    /// The batch or the scoring failed; `message` says why.
    Failed,
}

/// One batch evaluation run. `datapoint_ids[i]` was inferred as `inference_ids[i]`.
/// `run_config` is the serialized configuration the run is scored with.
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct BatchEvaluationRunRow {
    pub evaluation_run_id: Uuid,
    pub batch_id: Uuid,
    pub status: BatchEvaluationRunStatus,
    pub message: String,
    pub run_config: String,
    pub datapoint_ids: Vec<Uuid>,
    pub inference_ids: Vec<Uuid>,
}

const SELECT_COLUMNS: &str =
    "evaluation_run_id, batch_id, status, message, run_config, datapoint_ids, inference_ids";

impl ClickHouseConnectionInfo {
    /// Writes a batch evaluation run. Writing a run again with a new status replaces it.
    pub async fn write_batch_evaluation_run(
        &self,
        row: &BatchEvaluationRunRow,
    ) -> Result<(), Error> {
        self.write_non_batched(
            Rows::Unserialized(std::slice::from_ref(row)),
            TableName::BatchEvaluationRun,
        )
        .await
        .map_err(|e| e.log())
    }

    pub async fn get_batch_evaluation_run(
        &self,
        evaluation_run_id: Uuid,
    ) -> Result<Option<BatchEvaluationRunRow>, Error> {
        let query = format!(
            "SELECT {SELECT_COLUMNS} FROM BatchEvaluationRun FINAL \
             WHERE evaluation_run_id = {{evaluation_run_id:UUID}} FORMAT JSONEachRow"
        );
        let evaluation_run_id = evaluation_run_id.to_string();
        let params = HashMap::from([("evaluation_run_id", evaluation_run_id.as_str())]);
        let rows = parse_rows(&self.run_query_synchronous(query, &params).await?.response)?;
        Ok(rows.into_iter().next())
    }

    pub async fn list_pending_batch_evaluation_runs(
        &self,
    ) -> Result<Vec<BatchEvaluationRunRow>, Error> {
        let query = format!(
            "SELECT {SELECT_COLUMNS} FROM BatchEvaluationRun FINAL \
             WHERE status = 'pending' FORMAT JSONEachRow"
        );
        parse_rows(
            &self
                .run_query_synchronous(query, &HashMap::new())
                .await?
                .response,
        )
    }
}

fn parse_rows(response: &str) -> Result<Vec<BatchEvaluationRunRow>, Error> {
    response
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<Result<Vec<BatchEvaluationRunRow>, _>>()
        .map_err(|e| {
            Error::new(ErrorDetails::ClickHouseDeserialization {
                message: format!("Failed to deserialize BatchEvaluationRun: {e}"),
            })
        })
}
