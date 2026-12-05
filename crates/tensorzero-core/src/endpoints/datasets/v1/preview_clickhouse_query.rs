use axum::Json;
use axum::extract::State;
use tracing::instrument;

use crate::db::inferences::InferenceQueries;
use crate::error::Error;
use crate::utils::gateway::{AppState, StructuredJson};

use super::create_from_inferences::CLICKHOUSE_QUERY_MAX_EXECUTION_TIME;
use super::types::{PreviewClickhouseQueryRequest, PreviewClickhouseQueryResponse};

/// Handler for the POST `/v1/datasets/preview_clickhouse_query` endpoint.
/// Runs a ClickHouse query the way the `clickhouse_query` request type of
/// `/v1/datasets/{dataset_name}/from_inferences` does, and returns only the number of inference IDs.
#[instrument(
    name = "datasets.v1.preview_clickhouse_query",
    skip(app_state, request)
)]
pub async fn preview_clickhouse_query_handler(
    State(app_state): AppState,
    StructuredJson(request): StructuredJson<PreviewClickhouseQueryRequest>,
) -> Result<Json<PreviewClickhouseQueryResponse>, Error> {
    let database = app_state.get_delegating_database();
    let response = preview_clickhouse_query(&database, request).await?;
    Ok(Json(response))
}

/// Counts the inference IDs a ClickHouse query returns, applying the same validation as dataset creation.
pub async fn preview_clickhouse_query(
    database: &impl InferenceQueries,
    request: PreviewClickhouseQueryRequest,
) -> Result<PreviewClickhouseQueryResponse, Error> {
    let ids = database
        .run_inference_id_query(&request.query, CLICKHOUSE_QUERY_MAX_EXECUTION_TIME)
        .await?;
    Ok(PreviewClickhouseQueryResponse {
        count: ids.len() as u32,
    })
}

#[cfg(test)]
mod tests {
    use googletest::prelude::*;
    use uuid::Uuid;

    use super::*;
    use crate::db::clickhouse::MockClickHouseConnectionInfo;

    #[gtest]
    #[tokio::test]
    async fn test_preview_returns_row_count() {
        let mut mock_clickhouse = MockClickHouseConnectionInfo::new();
        mock_clickhouse
            .inference_queries
            .expect_run_inference_id_query()
            .withf(|query, max_execution_time| {
                query == "SELECT id FROM ChatInference"
                    && *max_execution_time == CLICKHOUSE_QUERY_MAX_EXECUTION_TIME
            })
            .times(1)
            .returning(|_, _| {
                Box::pin(async move { Ok(vec![Uuid::now_v7(), Uuid::now_v7(), Uuid::now_v7()]) })
            });

        let response = preview_clickhouse_query(
            &mock_clickhouse,
            PreviewClickhouseQueryRequest {
                query: "SELECT id FROM ChatInference".to_string(),
            },
        )
        .await
        .expect("preview should succeed");

        expect_that!(response.count, eq(3));
    }
}
