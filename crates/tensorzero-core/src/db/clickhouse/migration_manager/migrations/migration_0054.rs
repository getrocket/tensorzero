use super::check_table_exists;
use crate::db::clickhouse::migration_manager::migration_trait::Migration;
use crate::db::clickhouse::{ClickHouseConnectionInfo, GetMaybeReplicatedTableEngineNameArgs};
use crate::error::delayed_error::DelayedError;
use async_trait::async_trait;

/// Creates the `BatchEvaluationRun` table: one row per inference evaluation run whose inferences
/// go through a provider batch. It holds what the gateway needs to score the run once the batch
/// completes. A status change writes a new row; `ReplacingMergeTree(updated_at)` keeps the latest.
pub struct Migration0054<'a> {
    pub clickhouse: &'a ClickHouseConnectionInfo,
}

const MIGRATION_ID: &str = "0054";

#[async_trait]
impl Migration for Migration0054<'_> {
    async fn can_apply(&self) -> Result<(), DelayedError> {
        Ok(())
    }

    async fn should_apply(&self) -> Result<bool, DelayedError> {
        Ok(!check_table_exists(self.clickhouse, "BatchEvaluationRun", MIGRATION_ID).await?)
    }

    async fn apply(&self, _clean_start: bool) -> Result<(), DelayedError> {
        let on_cluster_name = self.clickhouse.get_on_cluster_name();
        let table_engine_name = self.clickhouse.get_maybe_replicated_table_engine_name(
            GetMaybeReplicatedTableEngineNameArgs {
                table_engine_name: "ReplacingMergeTree",
                table_name: "BatchEvaluationRun",
                engine_args: &["updated_at"],
            },
        );
        self.clickhouse
            .run_query_synchronous_no_params_delayed_err(format!(
                r"CREATE TABLE IF NOT EXISTS BatchEvaluationRun{on_cluster_name} (
                    evaluation_run_id UUID,
                    batch_id UUID,
                    status Enum8('pending' = 1, 'completed' = 2, 'failed' = 3),
                    message String DEFAULT '',
                    run_config String,
                    datapoint_ids Array(UUID),
                    inference_ids Array(UUID),
                    updated_at DateTime64(6, 'UTC') DEFAULT now64(6)
                ) ENGINE = {table_engine_name}
                ORDER BY evaluation_run_id"
            ))
            .await?;
        Ok(())
    }

    fn rollback_instructions(&self) -> String {
        let on_cluster_name = self.clickhouse.get_on_cluster_name();
        format!("DROP TABLE IF EXISTS BatchEvaluationRun{on_cluster_name} SYNC;")
    }

    async fn has_succeeded(&self) -> Result<bool, DelayedError> {
        let should_apply = self.should_apply().await?;
        Ok(!should_apply)
    }
}
