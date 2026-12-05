use super::get_column_type;
use crate::db::clickhouse::ClickHouseConnectionInfo;
use crate::db::clickhouse::migration_manager::migration_trait::Migration;
use crate::error::delayed_error::DelayedError;
use async_trait::async_trait;

/// Adds a `collecting` value to the `status` enum on `BatchRequest`. A batch is `collecting`
/// while the gateway downloads and writes its results.
pub struct Migration0055<'a> {
    pub clickhouse: &'a ClickHouseConnectionInfo,
}

const MIGRATION_ID: &str = "0055";

const NEW_COLUMN_TYPE: &str =
    "Enum8(\\'pending\\' = 1, \\'completed\\' = 2, \\'failed\\' = 3, \\'collecting\\' = 4)";

#[async_trait]
impl Migration for Migration0055<'_> {
    async fn can_apply(&self) -> Result<(), DelayedError> {
        Ok(())
    }

    async fn should_apply(&self) -> Result<bool, DelayedError> {
        let column_type =
            get_column_type(self.clickhouse, "BatchRequest", "status", MIGRATION_ID).await?;
        Ok(column_type != NEW_COLUMN_TYPE)
    }

    async fn apply(&self, _clean_start: bool) -> Result<(), DelayedError> {
        let on_cluster_name = self.clickhouse.get_on_cluster_name();
        self.clickhouse
            .run_query_synchronous_no_params_delayed_err(format!(
                r"ALTER TABLE BatchRequest{on_cluster_name}
                MODIFY COLUMN status Enum8('pending' = 1, 'completed' = 2, 'failed' = 3, 'collecting' = 4)"
            ))
            .await?;
        Ok(())
    }

    fn rollback_instructions(&self) -> String {
        let on_cluster_name = self.clickhouse.get_on_cluster_name();
        format!(
            "ALTER TABLE BatchRequest{on_cluster_name} MODIFY COLUMN status Enum8('pending' = 1, 'completed' = 2, 'failed' = 3);"
        )
    }

    async fn has_succeeded(&self) -> Result<bool, DelayedError> {
        let should_apply = self.should_apply().await?;
        Ok(!should_apply)
    }
}
