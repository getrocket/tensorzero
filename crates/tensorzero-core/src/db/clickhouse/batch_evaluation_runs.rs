//! Inference evaluation runs whose inferences go through a provider batch (`BatchEvaluationRun`).
use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::db::clickhouse::{
    ClickHouseConnectionInfo, Rows, TableName, escape_string_for_clickhouse_literal,
};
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

/// How many target ids are looked up per query. The ids are inlined into the query text, which
/// ClickHouse caps at `max_query_size` (256 KiB by default).
const TARGET_ID_CHUNK_SIZE: usize = 1000;

#[derive(Deserialize)]
struct MetricFeedbackTarget {
    target_id: Uuid,
    metric_name: String,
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

    /// Returns the `(target_id, metric_name)` pairs, out of `target_ids` and `metric_names`, that
    /// have boolean or float feedback.
    pub async fn get_metric_feedback_targets(
        &self,
        target_ids: &[Uuid],
        metric_names: &[String],
    ) -> Result<HashSet<(Uuid, String)>, Error> {
        let mut targets = HashSet::new();
        if metric_names.is_empty() {
            return Ok(targets);
        }
        let metric_names = format!(
            "[{}]",
            metric_names
                .iter()
                .map(|name| format!("'{}'", escape_string_for_clickhouse_literal(name)))
                .collect::<Vec<_>>()
                .join(",")
        );
        let params = HashMap::from([("metric_names", metric_names.as_str())]);
        for chunk in target_ids.chunks(TARGET_ID_CHUNK_SIZE) {
            let ids = chunk
                .iter()
                .map(|id| format!("'{id}'"))
                .collect::<Vec<_>>()
                .join(",");
            let query = format!(
                "SELECT DISTINCT target_id, metric_name FROM BooleanMetricFeedbackByTargetId \
                 WHERE target_id IN ({ids}) \
                 AND metric_name IN ({{metric_names:Array(String)}}) \
                 UNION ALL \
                 SELECT DISTINCT target_id, metric_name FROM FloatMetricFeedbackByTargetId \
                 WHERE target_id IN ({ids}) \
                 AND metric_name IN ({{metric_names:Array(String)}}) \
                 FORMAT JSONEachRow"
            );
            let response = self.run_query_synchronous(query, &params).await?.response;
            for line in response.lines().filter(|line| !line.trim().is_empty()) {
                let target: MetricFeedbackTarget = serde_json::from_str(line).map_err(|e| {
                    Error::new(ErrorDetails::ClickHouseDeserialization {
                        message: format!("Failed to deserialize metric feedback target: {e}"),
                    })
                })?;
                targets.insert((target.target_id, target.metric_name));
            }
        }
        Ok(targets)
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
