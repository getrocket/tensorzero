/// ClickHouse implementation of BatchInferenceQueries trait.
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde::Deserialize;
use std::collections::HashMap;
use tokio::try_join;
use uuid::Uuid;

use crate::db::batch_inference::{
    BatchInferenceQueries, BatchInferenceStatusFilter, BatchInferenceWrittenRow,
    BatchRequestDetail, BatchRequestHistoryRow, BatchRequestSummaryRow, CompletedBatchInferenceRow,
    ListBatchRequestsParams, build_batch_request_detail,
};
use crate::db::clickhouse::{ClickHouseConnectionInfo, TableName, parse_json_rows};
use crate::db::inferences::{DEFAULT_INFERENCE_QUERY_LIMIT, PaginationParams};
use crate::error::{Error, ErrorDetails};
use crate::inference::types::batch::{BatchModelInferenceRow, BatchRequestRow, BatchStatus};

const BATCH_MODEL_INFERENCE_ID_CHUNK_SIZE: usize = 1000;

#[async_trait]
impl BatchInferenceQueries for ClickHouseConnectionInfo {
    async fn get_batch_request(
        &self,
        batch_id: Uuid,
        inference_id: Option<Uuid>,
    ) -> Result<Option<BatchRequestRow<'static>>, Error> {
        let (sql, params) = match inference_id {
            None => {
                let sql = r"
                    SELECT
                        batch_id,
                        id,
                        batch_params,
                        model_name,
                        model_provider_name,
                        status,
                        function_name,
                        variant_name,
                        raw_request,
                        raw_response,
                        errors,
                        snapshot_hash
                    FROM BatchRequest
                    WHERE batch_id = {batch_id:UUID}
                    ORDER BY toUInt128(id) DESC
                    LIMIT 1
                    FORMAT JSONEachRow
                "
                .to_string();
                let mut params = HashMap::new();
                params.insert("batch_id", batch_id.to_string());
                (sql, params)
            }
            Some(inference_id) => {
                let sql = r"
                    SELECT br.batch_id as batch_id,
                        br.id as id,
                        br.batch_params as batch_params,
                        br.model_name as model_name,
                        br.model_provider_name as model_provider_name,
                        br.status as status,
                        br.function_name as function_name,
                        br.variant_name as variant_name,
                        br.raw_request as raw_request,
                        br.raw_response as raw_response,
                        br.errors as errors,
                        br.snapshot_hash as snapshot_hash
                    FROM BatchIdByInferenceId bi
                    JOIN BatchRequest br ON bi.batch_id = br.batch_id
                    WHERE bi.inference_id = {inference_id:UUID} AND bi.batch_id = {batch_id:UUID}
                    ORDER BY toUInt128(br.id) DESC
                    LIMIT 1
                    FORMAT JSONEachRow
                "
                .to_string();
                let mut params = HashMap::new();
                params.insert("batch_id", batch_id.to_string());
                params.insert("inference_id", inference_id.to_string());
                (sql, params)
            }
        };

        let query_params: HashMap<&str, &str> =
            params.iter().map(|(k, v)| (*k, v.as_str())).collect();

        let response = self.run_query_synchronous(sql, &query_params).await?;

        if response.response.is_empty() {
            return Ok(None);
        }

        let batch_request =
            serde_json::from_str::<BatchRequestRow>(&response.response).map_err(|e| {
                Error::new(ErrorDetails::ClickHouseDeserialization {
                    message: e.to_string(),
                })
            })?;
        Ok(Some(batch_request))
    }

    async fn get_batch_model_inferences(
        &self,
        batch_id: Uuid,
        inference_ids: &[Uuid],
    ) -> Result<Vec<BatchModelInferenceRow<'static>>, Error> {
        let batch_id_str = batch_id.to_string();
        let mut params = HashMap::new();
        params.insert("batch_id", batch_id_str.as_str());

        // The ids are inlined into the query, so a whole batch is read in chunks that stay under
        // ClickHouse's `max_query_size`.
        let mut rows = Vec::with_capacity(inference_ids.len());
        for chunk in inference_ids.chunks(BATCH_MODEL_INFERENCE_ID_CHUNK_SIZE) {
            let inference_ids_str: String = chunk
                .iter()
                .map(|id| format!("'{id}'"))
                .collect::<Vec<_>>()
                .join(",");

            let sql = format!(
                r"SELECT * FROM BatchModelInference
                WHERE batch_id = {{batch_id:UUID}}
                AND inference_id IN ({inference_ids_str})
                FORMAT JSONEachRow"
            );

            let response = self.run_query_synchronous(sql, &params).await?;

            for line in response.response.lines().filter(|line| !line.is_empty()) {
                rows.push(
                    serde_json::from_str::<BatchModelInferenceRow>(line).map_err(|e| {
                        Error::new(ErrorDetails::Serialization {
                            message: format!(
                                "Failed to deserialize batch model inference row: {e}"
                            ),
                        })
                    })?,
                );
            }
        }
        Ok(rows)
    }

    async fn get_completed_chat_batch_inferences(
        &self,
        batch_id: Uuid,
        function_name: &str,
        variant_name: &str,
        inference_id: Option<Uuid>,
    ) -> Result<Vec<CompletedBatchInferenceRow>, Error> {
        let (sql, params) = match inference_id {
            None => {
                // Get all inferences for the batch
                let sql = r"
                    WITH batch_inferences AS (
                        SELECT inference_id
                        FROM BatchModelInference
                        WHERE batch_id = {batch_id:UUID}
                    )
                    SELECT
                        ci.id as inference_id,
                        ci.episode_id as episode_id,
                        ci.variant_name as variant_name,
                        ci.output as output,
                        toUInt32(SUM(mi.input_tokens)) as input_tokens,
                        toUInt32(SUM(mi.output_tokens)) as output_tokens,
                        argMax(mi.finish_reason, toUInt128(mi.id)) as finish_reason,
                        sumOrNull(mi.cost) as cost
                    FROM ChatInference ci
                    LEFT JOIN ModelInference mi ON ci.id = mi.inference_id
                    WHERE ci.id IN (SELECT inference_id FROM batch_inferences)
                    AND ci.function_name = {function_name:String}
                    AND ci.variant_name = {variant_name:String}
                    GROUP BY ci.id, ci.episode_id, ci.variant_name, ci.output
                    FORMAT JSONEachRow
                "
                .to_string();

                let mut params = HashMap::new();
                params.insert("batch_id".to_string(), batch_id.to_string());
                params.insert("function_name".to_string(), function_name.to_string());
                params.insert("variant_name".to_string(), variant_name.to_string());
                (sql, params)
            }
            Some(inference_id) => {
                // Get a specific inference
                let sql = r"
                    WITH inf_lookup AS (
                        SELECT episode_id
                        FROM InferenceById
                        WHERE id_uint = toUInt128(toUUID({inference_id:String}))
                        LIMIT 1
                    )
                    SELECT
                        ci.id as inference_id,
                        ci.episode_id as episode_id,
                        ci.variant_name as variant_name,
                        ci.output as output,
                        toUInt32(SUM(mi.input_tokens)) as input_tokens,
                        toUInt32(SUM(mi.output_tokens)) as output_tokens,
                        argMax(mi.finish_reason, toUInt128(mi.id)) as finish_reason,
                        sumOrNull(mi.cost) as cost
                    FROM ChatInference ci
                    LEFT JOIN ModelInference mi ON ci.id = mi.inference_id
                    JOIN inf_lookup ON ci.episode_id = inf_lookup.episode_id
                    WHERE ci.id = {inference_id:String}
                    AND ci.function_name = {function_name:String}
                    AND ci.variant_name = {variant_name:String}
                    GROUP BY ci.id, ci.episode_id, ci.variant_name, ci.output
                    FORMAT JSONEachRow
                "
                .to_string();

                let mut params = HashMap::new();
                params.insert("batch_id".to_string(), batch_id.to_string());
                params.insert("inference_id".to_string(), inference_id.to_string());
                params.insert("function_name".to_string(), function_name.to_string());
                params.insert("variant_name".to_string(), variant_name.to_string());
                (sql, params)
            }
        };

        let query_params: HashMap<&str, &str> = params
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();

        let response = self.run_query_synchronous(sql, &query_params).await?;

        response
            .response
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| {
                serde_json::from_str::<CompletedBatchInferenceRow>(line).map_err(|e| {
                    Error::new(ErrorDetails::Serialization {
                        message: e.to_string(),
                    })
                })
            })
            .collect()
    }

    async fn get_completed_json_batch_inferences(
        &self,
        batch_id: Uuid,
        function_name: &str,
        variant_name: &str,
        inference_id: Option<Uuid>,
    ) -> Result<Vec<CompletedBatchInferenceRow>, Error> {
        let (sql, params) = match inference_id {
            None => {
                // Get all inferences for the batch
                let sql = r"
                    WITH batch_inferences AS (
                        SELECT inference_id
                        FROM BatchModelInference
                        WHERE batch_id = {batch_id:UUID}
                    )
                    SELECT
                        ji.id as inference_id,
                        ji.episode_id as episode_id,
                        ji.variant_name as variant_name,
                        ji.output as output,
                        toUInt32(SUM(mi.input_tokens)) as input_tokens,
                        toUInt32(SUM(mi.output_tokens)) as output_tokens,
                        argMax(mi.finish_reason, toUInt128(mi.id)) as finish_reason,
                        sumOrNull(mi.cost) as cost
                    FROM JsonInference ji
                    LEFT JOIN ModelInference mi ON ji.id = mi.inference_id
                    WHERE ji.id IN (SELECT inference_id FROM batch_inferences)
                    AND ji.function_name = {function_name:String}
                    AND ji.variant_name = {variant_name:String}
                    GROUP BY ji.id, ji.episode_id, ji.variant_name, ji.output
                    FORMAT JSONEachRow
                "
                .to_string();

                let mut params = HashMap::new();
                params.insert("batch_id".to_string(), batch_id.to_string());
                params.insert("function_name".to_string(), function_name.to_string());
                params.insert("variant_name".to_string(), variant_name.to_string());
                (sql, params)
            }
            Some(inference_id) => {
                // Get a specific inference
                let sql = r"
                    WITH inf_lookup AS (
                        SELECT episode_id
                        FROM InferenceById
                        WHERE id_uint = toUInt128(toUUID({inference_id:String}))
                        LIMIT 1
                    )
                    SELECT
                        ji.id as inference_id,
                        ji.episode_id as episode_id,
                        ji.variant_name as variant_name,
                        ji.output as output,
                        toUInt32(SUM(mi.input_tokens)) as input_tokens,
                        toUInt32(SUM(mi.output_tokens)) as output_tokens,
                        argMax(mi.finish_reason, toUInt128(mi.id)) as finish_reason,
                        sumOrNull(mi.cost) as cost
                    FROM JsonInference ji
                    LEFT JOIN ModelInference mi ON ji.id = mi.inference_id
                    JOIN inf_lookup ON ji.episode_id = inf_lookup.episode_id
                    WHERE ji.id = {inference_id:String}
                    AND ji.function_name = {function_name:String}
                    AND ji.variant_name = {variant_name:String}
                    GROUP BY ji.id, ji.episode_id, ji.variant_name, ji.output
                    FORMAT JSONEachRow
                "
                .to_string();

                let mut params = HashMap::new();
                params.insert("batch_id".to_string(), batch_id.to_string());
                params.insert("inference_id".to_string(), inference_id.to_string());
                params.insert("function_name".to_string(), function_name.to_string());
                params.insert("variant_name".to_string(), variant_name.to_string());
                (sql, params)
            }
        };

        let query_params: HashMap<&str, &str> = params
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();

        let response = self.run_query_synchronous(sql, &query_params).await?;

        response
            .response
            .lines()
            .filter(|line| !line.is_empty())
            .map(|line| {
                serde_json::from_str::<CompletedBatchInferenceRow>(line).map_err(|e| {
                    Error::new(ErrorDetails::Serialization {
                        message: e.to_string(),
                    })
                })
            })
            .collect()
    }

    async fn list_batch_requests(
        &self,
        params: &ListBatchRequestsParams,
    ) -> Result<Vec<BatchRequestSummaryRow>, Error> {
        let (sql, query_params) = generate_list_batch_requests_sql(params);
        let query_params_refs: HashMap<&str, &str> = query_params
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let response = self.run_query_synchronous(sql, &query_params_refs).await?;
        let mut aggregates: Vec<BatchRequestAggregateRow> = parse_json_rows(&response.response)?;
        if aggregates.is_empty() {
            return Ok(vec![]);
        }
        // Queried in ascending order to get the rows after the cursor; return newest first.
        if matches!(params.pagination, Some(PaginationParams::After { .. })) {
            aggregates.reverse();
        }

        let batch_ids: Vec<Uuid> = aggregates.iter().map(|row| row.batch_id).collect();
        let (mut inference_counts, mut evaluation_run_ids, mut latest_raw_responses) = try_join!(
            self.get_batch_inference_counts(&batch_ids),
            self.get_batch_evaluation_run_ids(&batch_ids),
            self.get_latest_batch_raw_responses(&batch_ids)
        )?;

        Ok(aggregates
            .into_iter()
            .map(|row| {
                let batch_id = row.batch_id;
                BatchRequestSummaryRow {
                    batch_id,
                    function_name: row.function_name,
                    variant_name: row.variant_name,
                    model_name: row.model_name,
                    model_provider_name: row.model_provider_name,
                    status: row.latest_status,
                    created_at: row.created_at,
                    last_updated_at: row.last_updated_at,
                    poll_count: row.poll_count,
                    inference_count: inference_counts.remove(&batch_id).unwrap_or(0),
                    evaluation_run_id: evaluation_run_ids.remove(&batch_id),
                    latest_raw_response: latest_raw_responses.remove(&batch_id),
                }
            })
            .collect())
    }

    async fn get_batch_request_detail(
        &self,
        batch_id: Uuid,
        limit: u32,
        offset: u32,
    ) -> Result<Option<BatchRequestDetail>, Error> {
        let Some(latest) = self.get_batch_request(batch_id, None).await? else {
            return Ok(None);
        };
        let batch_ids = [batch_id];
        let (history, inferences, mut inference_counts, mut evaluation_run_ids) = try_join!(
            self.get_batch_request_history(batch_id),
            self.get_batch_inferences_page(batch_id, limit, offset),
            self.get_batch_inference_counts(&batch_ids),
            self.get_batch_evaluation_run_ids(&batch_ids)
        )?;
        build_batch_request_detail(
            latest,
            history,
            inference_counts.remove(&batch_id).unwrap_or(0),
            evaluation_run_ids.remove(&batch_id),
            inferences,
        )
        .map(Some)
    }

    async fn list_open_batch_ids(
        &self,
        max_age_days: u32,
        stale_collecting_hours: u32,
    ) -> Result<Vec<Uuid>, Error> {
        let (sql, query_params) =
            generate_list_open_batch_ids_sql(max_age_days, stale_collecting_hours);
        let query_params_refs: HashMap<&str, &str> = query_params
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let response = self.run_query_synchronous(sql, &query_params_refs).await?;
        let rows: Vec<OpenBatchIdRow> = parse_json_rows(&response.response)?;
        Ok(rows.into_iter().map(|row| row.batch_id).collect())
    }

    // ===== Write methods =====

    async fn write_batch_request(&self, row: &BatchRequestRow<'_>) -> Result<(), Error> {
        self.write_batched(&[row], TableName::BatchRequest).await
    }

    async fn write_batch_model_inferences(
        &self,
        rows: &[BatchModelInferenceRow<'_>],
    ) -> Result<(), Error> {
        self.write_batched(rows, TableName::BatchModelInference)
            .await
    }
}

/// One batch aggregated over its `BatchRequest` rows, before the per-page lookups.
#[derive(Debug, Deserialize)]
struct BatchRequestAggregateRow {
    batch_id: Uuid,
    function_name: String,
    variant_name: String,
    model_name: String,
    model_provider_name: String,
    latest_status: BatchStatus,
    created_at: DateTime<Utc>,
    last_updated_at: DateTime<Utc>,
    poll_count: u32,
}

#[derive(Debug, Deserialize)]
struct BatchInferenceCountRow {
    batch_id: Uuid,
    inference_count: u32,
}

#[derive(Debug, Deserialize)]
struct BatchEvaluationRunIdRow {
    batch_id: Uuid,
    evaluation_run_id: Uuid,
}

#[derive(Debug, Deserialize)]
struct LatestBatchRawResponseRow {
    batch_id: Uuid,
    latest_raw_response: String,
}

#[derive(Debug, Deserialize)]
struct OpenBatchIdRow {
    batch_id: Uuid,
}

fn generate_list_open_batch_ids_sql(
    max_age_days: u32,
    stale_collecting_hours: u32,
) -> (String, HashMap<String, String>) {
    let mut query_params = HashMap::new();
    query_params.insert("max_age_days".to_string(), max_age_days.to_string());
    query_params.insert(
        "stale_collecting_hours".to_string(),
        stale_collecting_hours.to_string(),
    );
    let query = r"
        SELECT batch_id
        FROM BatchRequest
        GROUP BY batch_id
        HAVING min(UUIDv7ToDateTime(id, 'UTC')) >= now() - INTERVAL {max_age_days:UInt32} DAY
        AND (
            argMax(status, toUInt128(id)) = 'pending'
            OR (
                argMax(status, toUInt128(id)) = 'collecting'
                AND max(UUIDv7ToDateTime(id, 'UTC')) <= now() - INTERVAL {stale_collecting_hours:UInt32} HOUR
            )
        )
        ORDER BY toUInt128(batch_id) ASC
        FORMAT JSONEachRow
    "
    .to_string();
    (query, query_params)
}

/// Formats ids as a ClickHouse `Array(UUID)` parameter value.
fn uuid_array_param(ids: &[Uuid]) -> String {
    format!(
        "[{}]",
        ids.iter()
            .map(|id| format!("'{id}'"))
            .collect::<Vec<_>>()
            .join(",")
    )
}

/// Generates the SQL and parameters that aggregate `BatchRequest` rows into one row per batch.
fn generate_list_batch_requests_sql(
    params: &ListBatchRequestsParams,
) -> (String, HashMap<String, String>) {
    let limit = if params.limit == 0 {
        DEFAULT_INFERENCE_QUERY_LIMIT
    } else {
        params.limit
    };

    let mut where_clauses: Vec<&str> = Vec::new();
    let mut query_params: HashMap<String, String> = HashMap::new();

    let order_direction = match &params.pagination {
        Some(PaginationParams::Before { id }) => {
            query_params.insert("cursor_id".to_string(), id.to_string());
            where_clauses.push("toUInt128(batch_id) < toUInt128({cursor_id:UUID})");
            "DESC"
        }
        Some(PaginationParams::After { id }) => {
            query_params.insert("cursor_id".to_string(), id.to_string());
            where_clauses.push("toUInt128(batch_id) > toUInt128({cursor_id:UUID})");
            "ASC"
        }
        None => "DESC",
    };

    if let Some(function_name) = &params.function_name {
        query_params.insert("function_name".to_string(), function_name.clone());
        where_clauses.push("function_name = {function_name:String}");
    }
    if let Some(variant_name) = &params.variant_name {
        query_params.insert("variant_name".to_string(), variant_name.clone());
        where_clauses.push("variant_name = {variant_name:String}");
    }
    if let Some(model_name) = &params.model_name {
        query_params.insert("model_name".to_string(), model_name.clone());
        where_clauses.push("model_name = {model_name:String}");
    }
    query_params.insert("limit".to_string(), limit.to_string());

    let where_clause = if where_clauses.is_empty() {
        String::new()
    } else {
        format!("WHERE {}", where_clauses.join(" AND "))
    };

    let having_clause = match params.status {
        BatchInferenceStatusFilter::All => "",
        BatchInferenceStatusFilter::Active => {
            "HAVING latest_status = 'collecting' OR (latest_status = 'pending' AND max(UUIDv7ToDateTime(id, 'UTC')) >= now() - INTERVAL 1 HOUR)"
        }
        BatchInferenceStatusFilter::Stale => {
            "HAVING latest_status = 'pending' AND max(UUIDv7ToDateTime(id, 'UTC')) < now() - INTERVAL 1 HOUR"
        }
        BatchInferenceStatusFilter::Completed => "HAVING latest_status = 'completed'",
        BatchInferenceStatusFilter::Failed => "HAVING latest_status = 'failed'",
    };

    let query = format!(
        r"
        SELECT
            batch_id,
            function_name,
            variant_name,
            model_name,
            model_provider_name,
            argMax(status, toUInt128(id)) AS latest_status,
            formatDateTime(min(UUIDv7ToDateTime(id, 'UTC')), '%Y-%m-%dT%H:%i:%SZ', 'UTC') AS created_at,
            formatDateTime(max(UUIDv7ToDateTime(id, 'UTC')), '%Y-%m-%dT%H:%i:%SZ', 'UTC') AS last_updated_at,
            toUInt32(count() - 1) AS poll_count
        FROM BatchRequest
        {where_clause}
        GROUP BY batch_id, function_name, variant_name, model_name, model_provider_name
        {having_clause}
        ORDER BY toUInt128(batch_id) {order_direction}
        LIMIT {{limit:UInt64}}
        FORMAT JSONEachRow
        "
    );

    (query, query_params)
}

const BATCH_INFERENCE_COUNTS_SQL: &str = r"
    SELECT batch_id, toUInt32(count()) AS inference_count
    FROM BatchModelInference
    WHERE batch_id IN ({batch_ids:Array(UUID)})
    GROUP BY batch_id
    FORMAT JSONEachRow
";

const BATCH_EVALUATION_RUN_IDS_SQL: &str = r"
    SELECT batch_id, evaluation_run_id
    FROM BatchEvaluationRun FINAL
    WHERE batch_id IN ({batch_ids:Array(UUID)})
    FORMAT JSONEachRow
";

const LATEST_BATCH_RAW_RESPONSES_SQL: &str = r"
    SELECT batch_id, argMax(raw_response, toUInt128(id)) AS latest_raw_response
    FROM BatchRequest
    WHERE batch_id IN ({batch_ids:Array(UUID)})
    GROUP BY batch_id
    FORMAT JSONEachRow
";

const BATCH_REQUEST_HISTORY_SQL: &str = r"
    SELECT id, status
    FROM BatchRequest
    WHERE batch_id = {batch_id:UUID}
    ORDER BY toUInt128(id) DESC
    FORMAT JSONEachRow
";

const BATCH_INFERENCES_PAGE_SQL: &str = r"
    SELECT
        inference_id,
        episode_id,
        toBool(toUInt128(inference_id) IN (
            SELECT id_uint FROM InferenceById
            WHERE id_uint IN (
                SELECT toUInt128(inference_id) FROM BatchModelInference
                WHERE batch_id = {batch_id:UUID}
            )
        )) AS written
    FROM BatchModelInference
    WHERE batch_id = {batch_id:UUID}
    ORDER BY toUInt128(inference_id)
    LIMIT {limit:UInt32} OFFSET {offset:UInt32}
    FORMAT JSONEachRow
";

impl ClickHouseConnectionInfo {
    async fn get_batch_inference_counts(
        &self,
        batch_ids: &[Uuid],
    ) -> Result<HashMap<Uuid, u32>, Error> {
        let batch_ids = uuid_array_param(batch_ids);
        let params = HashMap::from([("batch_ids", batch_ids.as_str())]);
        let response = self
            .run_query_synchronous(BATCH_INFERENCE_COUNTS_SQL.to_string(), &params)
            .await?;
        let rows: Vec<BatchInferenceCountRow> = parse_json_rows(&response.response)?;
        Ok(rows
            .into_iter()
            .map(|row| (row.batch_id, row.inference_count))
            .collect())
    }

    async fn get_batch_evaluation_run_ids(
        &self,
        batch_ids: &[Uuid],
    ) -> Result<HashMap<Uuid, Uuid>, Error> {
        let batch_ids = uuid_array_param(batch_ids);
        let params = HashMap::from([("batch_ids", batch_ids.as_str())]);
        let response = self
            .run_query_synchronous(BATCH_EVALUATION_RUN_IDS_SQL.to_string(), &params)
            .await?;
        let rows: Vec<BatchEvaluationRunIdRow> = parse_json_rows(&response.response)?;
        Ok(rows
            .into_iter()
            .map(|row| (row.batch_id, row.evaluation_run_id))
            .collect())
    }

    async fn get_latest_batch_raw_responses(
        &self,
        batch_ids: &[Uuid],
    ) -> Result<HashMap<Uuid, String>, Error> {
        let batch_ids = uuid_array_param(batch_ids);
        let params = HashMap::from([("batch_ids", batch_ids.as_str())]);
        let response = self
            .run_query_synchronous(LATEST_BATCH_RAW_RESPONSES_SQL.to_string(), &params)
            .await?;
        let rows: Vec<LatestBatchRawResponseRow> = parse_json_rows(&response.response)?;
        Ok(rows
            .into_iter()
            .map(|row| (row.batch_id, row.latest_raw_response))
            .collect())
    }

    async fn get_batch_request_history(
        &self,
        batch_id: Uuid,
    ) -> Result<Vec<BatchRequestHistoryRow>, Error> {
        let batch_id = batch_id.to_string();
        let params = HashMap::from([("batch_id", batch_id.as_str())]);
        let response = self
            .run_query_synchronous(BATCH_REQUEST_HISTORY_SQL.to_string(), &params)
            .await?;
        parse_json_rows(&response.response)
    }

    async fn get_batch_inferences_page(
        &self,
        batch_id: Uuid,
        limit: u32,
        offset: u32,
    ) -> Result<Vec<BatchInferenceWrittenRow>, Error> {
        let batch_id = batch_id.to_string();
        let limit = limit.to_string();
        let offset = offset.to_string();
        let params = HashMap::from([
            ("batch_id", batch_id.as_str()),
            ("limit", limit.as_str()),
            ("offset", offset.as_str()),
        ]);
        let response = self
            .run_query_synchronous(BATCH_INFERENCES_PAGE_SQL.to_string(), &params)
            .await?;
        parse_json_rows(&response.response)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::db::clickhouse::clickhouse_client::MockClickHouseClient;
    use crate::db::clickhouse::query_builder::test_util::{
        assert_query_contains, assert_query_does_not_contain,
    };
    use crate::db::clickhouse::{ClickHouseResponse, ClickHouseResponseMetadata};

    #[tokio::test]
    async fn test_get_batch_request_by_batch_id_only() {
        let batch_id = Uuid::now_v7();

        let mut mock_clickhouse_client = MockClickHouseClient::new();
        mock_clickhouse_client
            .expect_run_query_synchronous()
            .withf(move |query, parameters| {
                assert_query_contains(
                    query,
                    "SELECT
                        batch_id,
                        id,
                        batch_params,
                        model_name,
                        model_provider_name,
                        status,
                        function_name,
                        variant_name,
                        raw_request,
                        raw_response,
                        errors,
                        snapshot_hash
                    FROM BatchRequest
                    WHERE batch_id = {batch_id:UUID}
                    ORDER BY toUInt128(id) DESC
                    LIMIT 1",
                );
                assert_query_does_not_contain(query, "BatchIdByInferenceId");
                assert_query_does_not_contain(query, "inference_id");
                assert_eq!(
                    parameters.get("batch_id"),
                    Some(&batch_id.to_string().as_str())
                );
                assert_eq!(parameters.len(), 1, "should only have batch_id parameter");
                true
            })
            .returning(move |_, _| {
                let id = Uuid::now_v7();
                Ok(ClickHouseResponse {
                    response: format!(
                        r#"{{"batch_id":"{batch_id}","id":"{id}","batch_params":"{{}}","model_name":"gpt-4","model_provider_name":"openai","status":"pending","function_name":"test_fn","variant_name":"test_var","raw_request":"{{}}","raw_response":"{{}}","errors":[]}}"#
                    ),
                    metadata: ClickHouseResponseMetadata {
                        read_rows: 1,
                        written_rows: 0,
                    },
                })
            });

        let conn = ClickHouseConnectionInfo::new_mock(Arc::new(mock_clickhouse_client));
        let result = conn.get_batch_request(batch_id, None).await.unwrap();

        assert!(result.is_some(), "should return a batch request");
        let row = result.unwrap();
        assert_eq!(row.batch_id, batch_id);
        assert_eq!(row.function_name.as_ref(), "test_fn");
    }

    #[tokio::test]
    async fn test_get_batch_request_by_batch_id_and_inference_id() {
        let batch_id = Uuid::now_v7();
        let inference_id = Uuid::now_v7();

        let mut mock_clickhouse_client = MockClickHouseClient::new();
        mock_clickhouse_client
            .expect_run_query_synchronous()
            .withf(move |query, parameters| {
                assert_query_contains(query, "FROM BatchIdByInferenceId bi");
                assert_query_contains(query, "JOIN BatchRequest br ON bi.batch_id = br.batch_id");
                assert_query_contains(query, "br.snapshot_hash as snapshot_hash");
                assert_query_contains(
                    query,
                    "WHERE bi.inference_id = {inference_id:UUID} AND bi.batch_id = {batch_id:UUID}",
                );
                assert_eq!(
                    parameters.get("batch_id"),
                    Some(&batch_id.to_string().as_str())
                );
                assert_eq!(
                    parameters.get("inference_id"),
                    Some(&inference_id.to_string().as_str())
                );
                assert_eq!(parameters.len(), 2, "should have batch_id and inference_id");
                true
            })
            .returning(move |_, _| {
                let id = Uuid::now_v7();
                Ok(ClickHouseResponse {
                    response: format!(
                        r#"{{"batch_id":"{batch_id}","id":"{id}","batch_params":"{{}}","model_name":"gpt-4","model_provider_name":"openai","status":"completed","function_name":"my_function","variant_name":"my_variant","raw_request":"{{}}","raw_response":"{{}}","errors":[]}}"#
                    ),
                    metadata: ClickHouseResponseMetadata {
                        read_rows: 1,
                        written_rows: 0,
                    },
                })
            });

        let conn = ClickHouseConnectionInfo::new_mock(Arc::new(mock_clickhouse_client));
        let result = conn
            .get_batch_request(batch_id, Some(inference_id))
            .await
            .unwrap();

        assert!(result.is_some(), "should return a batch request");
        let row = result.unwrap();
        assert_eq!(row.batch_id, batch_id);
        assert_eq!(row.function_name.as_ref(), "my_function");
    }

    #[tokio::test]
    async fn test_get_batch_request_not_found() {
        let batch_id = Uuid::now_v7();

        let mut mock_clickhouse_client = MockClickHouseClient::new();
        mock_clickhouse_client
            .expect_run_query_synchronous()
            .returning(|_, _| {
                Ok(ClickHouseResponse {
                    response: String::new(),
                    metadata: ClickHouseResponseMetadata {
                        read_rows: 0,
                        written_rows: 0,
                    },
                })
            });

        let conn = ClickHouseConnectionInfo::new_mock(Arc::new(mock_clickhouse_client));
        let result = conn.get_batch_request(batch_id, None).await.unwrap();

        assert!(result.is_none(), "should return None when not found");
    }

    #[tokio::test]
    async fn test_get_batch_model_inferences_query_construction() {
        let batch_id = Uuid::now_v7();
        let inference_id_1 = Uuid::now_v7();
        let inference_id_2 = Uuid::now_v7();

        let mut mock_clickhouse_client = MockClickHouseClient::new();
        mock_clickhouse_client
            .expect_run_query_synchronous()
            .withf(move |query, parameters| {
                assert_query_contains(query, "SELECT * FROM BatchModelInference");
                assert_query_contains(query, "WHERE batch_id = {batch_id:UUID}");
                assert_query_contains(query, "AND inference_id IN (");
                assert_query_contains(query, &format!("'{inference_id_1}'"));
                assert_query_contains(query, &format!("'{inference_id_2}'"));
                assert_eq!(
                    parameters.get("batch_id"),
                    Some(&batch_id.to_string().as_str())
                );
                true
            })
            .returning(|_, _| {
                // Return empty response since we're testing query construction
                // BatchModelInferenceRow has complex nested types that are difficult to mock
                Ok(ClickHouseResponse {
                    response: String::new(),
                    metadata: ClickHouseResponseMetadata {
                        read_rows: 0,
                        written_rows: 0,
                    },
                })
            });

        let conn = ClickHouseConnectionInfo::new_mock(Arc::new(mock_clickhouse_client));
        let result = conn
            .get_batch_model_inferences(batch_id, &[inference_id_1, inference_id_2])
            .await
            .unwrap();

        assert!(
            result.is_empty(),
            "should return empty vec for empty response"
        );
    }

    #[tokio::test]
    async fn test_get_batch_model_inferences_empty_ids() {
        let batch_id = Uuid::now_v7();

        let mock_clickhouse_client = MockClickHouseClient::new();
        // No expectations set - should not be called

        let conn = ClickHouseConnectionInfo::new_mock(Arc::new(mock_clickhouse_client));
        let result = conn
            .get_batch_model_inferences(batch_id, &[])
            .await
            .unwrap();

        assert!(
            result.is_empty(),
            "should return empty vec for empty inference_ids"
        );
    }

    #[tokio::test]
    async fn test_get_completed_chat_batch_inferences_all() {
        let batch_id = Uuid::now_v7();
        let inference_id = Uuid::now_v7();
        let episode_id = Uuid::now_v7();

        let mut mock_clickhouse_client = MockClickHouseClient::new();
        mock_clickhouse_client
            .expect_run_query_synchronous()
            .withf(move |query, parameters| {
                assert_query_contains(
                    query,
                    "WITH batch_inferences AS (
                        SELECT inference_id
                        FROM BatchModelInference
                        WHERE batch_id = {batch_id:UUID}
                    )",
                );
                assert_query_contains(query, "FROM ChatInference ci");
                assert_query_contains(query, "LEFT JOIN ModelInference mi ON ci.id = mi.inference_id");
                assert_query_contains(
                    query,
                    "WHERE ci.id IN (SELECT inference_id FROM batch_inferences)",
                );
                assert_query_contains(query, "AND ci.function_name = {function_name:String}");
                assert_query_contains(query, "AND ci.variant_name = {variant_name:String}");
                assert_query_does_not_contain(query, "inf_lookup");
                assert_eq!(
                    parameters.get("batch_id"),
                    Some(&batch_id.to_string().as_str())
                );
                assert_eq!(parameters.get("function_name"), Some(&"test_function"));
                assert_eq!(parameters.get("variant_name"), Some(&"test_variant"));
                assert!(!parameters.contains_key("inference_id"));
                true
            })
            .returning(move |_, _| {
                Ok(ClickHouseResponse {
                    response: format!(
                        r#"{{"inference_id":"{inference_id}","episode_id":"{episode_id}","variant_name":"test_variant","output":"[]","input_tokens":100,"output_tokens":50,"finish_reason":"stop","cost":0.0015}}"#
                    ),
                    metadata: ClickHouseResponseMetadata {
                        read_rows: 1,
                        written_rows: 0,
                    },
                })
            });

        let conn = ClickHouseConnectionInfo::new_mock(Arc::new(mock_clickhouse_client));

        let result = conn
            .get_completed_chat_batch_inferences(batch_id, "test_function", "test_variant", None)
            .await
            .unwrap();

        assert_eq!(result.len(), 1, "should return one inference");
        assert_eq!(result[0].inference_id, inference_id);
        assert_eq!(result[0].episode_id, episode_id);
        assert_eq!(result[0].input_tokens, Some(100));
        assert_eq!(result[0].output_tokens, Some(50));
    }

    #[tokio::test]
    async fn test_get_completed_chat_batch_inferences_single() {
        let batch_id = Uuid::now_v7();
        let inference_id = Uuid::now_v7();
        let episode_id = Uuid::now_v7();

        let mut mock_clickhouse_client = MockClickHouseClient::new();
        mock_clickhouse_client
            .expect_run_query_synchronous()
            .withf(move |query, parameters| {
                assert_query_contains(
                    query,
                    "WITH inf_lookup AS (
                        SELECT episode_id
                        FROM InferenceById
                        WHERE id_uint = toUInt128(toUUID({inference_id:String}))
                        LIMIT 1
                    )",
                );
                assert_query_contains(query, "FROM ChatInference ci");
                assert_query_contains(query, "JOIN inf_lookup ON ci.episode_id = inf_lookup.episode_id");
                assert_query_contains(query, "WHERE ci.id = {inference_id:String}");
                assert_eq!(
                    parameters.get("inference_id"),
                    Some(&inference_id.to_string().as_str())
                );
                assert_eq!(parameters.get("function_name"), Some(&"chat_fn"));
                assert_eq!(parameters.get("variant_name"), Some(&"chat_var"));
                true
            })
            .returning(move |_, _| {
                Ok(ClickHouseResponse {
                    response: format!(
                        r#"{{"inference_id":"{inference_id}","episode_id":"{episode_id}","variant_name":"chat_var","output":"[]","input_tokens":200,"output_tokens":100,"finish_reason":null,"cost":null}}"#
                    ),
                    metadata: ClickHouseResponseMetadata {
                        read_rows: 1,
                        written_rows: 0,
                    },
                })
            });

        let conn = ClickHouseConnectionInfo::new_mock(Arc::new(mock_clickhouse_client));

        let result = conn
            .get_completed_chat_batch_inferences(
                batch_id,
                "chat_fn",
                "chat_var",
                Some(inference_id),
            )
            .await
            .unwrap();

        assert_eq!(result.len(), 1, "should return one inference");
        assert_eq!(result[0].inference_id, inference_id);
        assert_eq!(result[0].input_tokens, Some(200));
        assert!(result[0].finish_reason.is_none());
    }

    #[tokio::test]
    async fn test_get_completed_json_batch_inferences_all() {
        let batch_id = Uuid::now_v7();
        let inference_id = Uuid::now_v7();
        let episode_id = Uuid::now_v7();

        let mut mock_clickhouse_client = MockClickHouseClient::new();
        mock_clickhouse_client
            .expect_run_query_synchronous()
            .withf(move |query, parameters| {
                assert_query_contains(
                    query,
                    "WITH batch_inferences AS (
                        SELECT inference_id
                        FROM BatchModelInference
                        WHERE batch_id = {batch_id:UUID}
                    )",
                );
                assert_query_contains(query, "FROM JsonInference ji");
                assert_query_contains(query, "LEFT JOIN ModelInference mi ON ji.id = mi.inference_id");
                assert_query_contains(
                    query,
                    "WHERE ji.id IN (SELECT inference_id FROM batch_inferences)",
                );
                assert_query_contains(query, "AND ji.function_name = {function_name:String}");
                assert_query_contains(query, "AND ji.variant_name = {variant_name:String}");
                assert_eq!(parameters.get("function_name"), Some(&"json_function"));
                assert_eq!(parameters.get("variant_name"), Some(&"json_variant"));
                true
            })
            .returning(move |_, _| {
                Ok(ClickHouseResponse {
                    response: format!(
                        r#"{{"inference_id":"{inference_id}","episode_id":"{episode_id}","variant_name":"json_variant","output":"{{}}","input_tokens":150,"output_tokens":75,"finish_reason":"stop","cost":null}}"#
                    ),
                    metadata: ClickHouseResponseMetadata {
                        read_rows: 1,
                        written_rows: 0,
                    },
                })
            });

        let conn = ClickHouseConnectionInfo::new_mock(Arc::new(mock_clickhouse_client));

        let result = conn
            .get_completed_json_batch_inferences(batch_id, "json_function", "json_variant", None)
            .await
            .unwrap();

        assert_eq!(result.len(), 1, "should return one inference");
        assert_eq!(result[0].inference_id, inference_id);
        assert_eq!(result[0].input_tokens, Some(150));
    }

    #[tokio::test]
    async fn test_get_completed_json_batch_inferences_single() {
        let batch_id = Uuid::now_v7();
        let inference_id = Uuid::now_v7();
        let episode_id = Uuid::now_v7();

        let mut mock_clickhouse_client = MockClickHouseClient::new();
        mock_clickhouse_client
            .expect_run_query_synchronous()
            .withf(move |query, parameters| {
                assert_query_contains(query, "WITH inf_lookup AS (");
                assert_query_contains(query, "FROM JsonInference ji");
                assert_query_contains(query, "JOIN inf_lookup ON ji.episode_id = inf_lookup.episode_id");
                assert_query_contains(query, "WHERE ji.id = {inference_id:String}");
                assert_eq!(
                    parameters.get("inference_id"),
                    Some(&inference_id.to_string().as_str())
                );
                true
            })
            .returning(move |_, _| {
                Ok(ClickHouseResponse {
                    response: format!(
                        r#"{{"inference_id":"{inference_id}","episode_id":"{episode_id}","variant_name":"v1","output":"{{}}","input_tokens":null,"output_tokens":null,"finish_reason":null,"cost":null}}"#
                    ),
                    metadata: ClickHouseResponseMetadata {
                        read_rows: 1,
                        written_rows: 0,
                    },
                })
            });

        let conn = ClickHouseConnectionInfo::new_mock(Arc::new(mock_clickhouse_client));

        let result = conn
            .get_completed_json_batch_inferences(batch_id, "fn", "v1", Some(inference_id))
            .await
            .unwrap();

        assert_eq!(result.len(), 1, "should return one inference");
        assert_eq!(result[0].inference_id, inference_id);
        assert!(
            result[0].input_tokens.is_none(),
            "should handle null tokens"
        );
    }

    #[tokio::test]
    async fn test_get_completed_batch_inferences_empty_response() {
        let batch_id = Uuid::now_v7();

        let mut mock_clickhouse_client = MockClickHouseClient::new();
        mock_clickhouse_client
            .expect_run_query_synchronous()
            .returning(|_, _| {
                Ok(ClickHouseResponse {
                    response: String::new(),
                    metadata: ClickHouseResponseMetadata {
                        read_rows: 0,
                        written_rows: 0,
                    },
                })
            });

        let conn = ClickHouseConnectionInfo::new_mock(Arc::new(mock_clickhouse_client));

        let result = conn
            .get_completed_chat_batch_inferences(batch_id, "fn", "var", None)
            .await
            .unwrap();

        assert!(result.is_empty(), "should return empty vec for no results");
    }
}

#[cfg(test)]
mod list_batch_requests_sql_tests {
    use googletest::prelude::*;
    use uuid::Uuid;

    use super::{generate_list_batch_requests_sql, generate_list_open_batch_ids_sql};
    use crate::db::batch_inference::{BatchInferenceStatusFilter, ListBatchRequestsParams};
    use crate::db::clickhouse::query_builder::test_util::{
        assert_query_contains, assert_query_does_not_contain,
    };
    use crate::db::inferences::PaginationParams;

    #[gtest]
    fn no_filters_groups_by_batch_newest_first() {
        let (sql, params) = generate_list_batch_requests_sql(&ListBatchRequestsParams {
            limit: 50,
            ..Default::default()
        });
        assert_query_contains(
            &sql,
            r"
            SELECT
                batch_id,
                function_name,
                variant_name,
                model_name,
                model_provider_name,
                argMax(status, toUInt128(id)) AS latest_status,
                formatDateTime(min(UUIDv7ToDateTime(id, 'UTC')), '%Y-%m-%dT%H:%i:%SZ', 'UTC') AS created_at,
                formatDateTime(max(UUIDv7ToDateTime(id, 'UTC')), '%Y-%m-%dT%H:%i:%SZ', 'UTC') AS last_updated_at,
                toUInt32(count() - 1) AS poll_count
            FROM BatchRequest
            GROUP BY batch_id, function_name, variant_name, model_name, model_provider_name
            ORDER BY toUInt128(batch_id) DESC
            LIMIT {limit:UInt64}
            ",
        );
        assert_query_does_not_contain(&sql, "WHERE");
        assert_query_does_not_contain(&sql, "HAVING");
        assert_query_does_not_contain(&sql, "raw_response");
        expect_that!(params.get("limit"), some(eq("50")));
        expect_that!(params.len(), eq(1));
    }

    #[gtest]
    fn filters_go_in_where() {
        let (sql, params) = generate_list_batch_requests_sql(&ListBatchRequestsParams {
            limit: 20,
            function_name: Some("my_function".to_string()),
            variant_name: Some("my_variant".to_string()),
            model_name: Some("my_model".to_string()),
            ..Default::default()
        });
        assert_query_contains(
            &sql,
            "FROM BatchRequest
            WHERE function_name = {function_name:String}
            AND variant_name = {variant_name:String}
            AND model_name = {model_name:String}
            GROUP BY",
        );
        assert_query_does_not_contain(&sql, "HAVING");
        expect_that!(params.get("function_name"), some(eq("my_function")));
        expect_that!(params.get("variant_name"), some(eq("my_variant")));
        expect_that!(params.get("model_name"), some(eq("my_model")));
    }

    #[gtest]
    fn status_filters_go_in_having() {
        let having = |status| {
            generate_list_batch_requests_sql(&ListBatchRequestsParams {
                limit: 20,
                function_name: Some("my_function".to_string()),
                status,
                ..Default::default()
            })
            .0
        };

        let sql = having(BatchInferenceStatusFilter::Active);
        assert_query_contains(
            &sql,
            "GROUP BY batch_id, function_name, variant_name, model_name, model_provider_name
            HAVING latest_status = 'collecting' OR (latest_status = 'pending' AND max(UUIDv7ToDateTime(id, 'UTC')) >= now() - INTERVAL 1 HOUR)
            ORDER BY",
        );
        let sql = having(BatchInferenceStatusFilter::Stale);
        assert_query_contains(
            &sql,
            "HAVING latest_status = 'pending' AND max(UUIDv7ToDateTime(id, 'UTC')) < now() - INTERVAL 1 HOUR
            ORDER BY",
        );
        let sql = having(BatchInferenceStatusFilter::Completed);
        assert_query_contains(&sql, "HAVING latest_status = 'completed' ORDER BY");
        let sql = having(BatchInferenceStatusFilter::Failed);
        assert_query_contains(&sql, "HAVING latest_status = 'failed' ORDER BY");
        let sql = having(BatchInferenceStatusFilter::All);
        assert_query_does_not_contain(&sql, "HAVING");
    }

    #[gtest]
    fn before_cursor_sorts_descending() {
        let cursor = Uuid::now_v7();
        let (sql, params) = generate_list_batch_requests_sql(&ListBatchRequestsParams {
            pagination: Some(PaginationParams::Before { id: cursor }),
            limit: 20,
            model_name: Some("my_model".to_string()),
            ..Default::default()
        });
        assert_query_contains(
            &sql,
            "WHERE toUInt128(batch_id) < toUInt128({cursor_id:UUID})
            AND model_name = {model_name:String}",
        );
        assert_query_contains(&sql, "ORDER BY toUInt128(batch_id) DESC");
        expect_that!(params.get("cursor_id"), some(eq(&cursor.to_string())));
    }

    #[gtest]
    fn after_cursor_sorts_ascending() {
        let cursor = Uuid::now_v7();
        let (sql, params) = generate_list_batch_requests_sql(&ListBatchRequestsParams {
            pagination: Some(PaginationParams::After { id: cursor }),
            limit: 20,
            ..Default::default()
        });
        assert_query_contains(
            &sql,
            "WHERE toUInt128(batch_id) > toUInt128({cursor_id:UUID})",
        );
        assert_query_contains(&sql, "ORDER BY toUInt128(batch_id) ASC");
        expect_that!(params.get("cursor_id"), some(eq(&cursor.to_string())));
    }

    #[gtest]
    fn list_open_batch_ids_applies_age_and_stale_collecting_cutoffs() {
        let (sql, params) = generate_list_open_batch_ids_sql(3, 1);
        assert_query_contains(
            &sql,
            "SELECT batch_id
            FROM BatchRequest
            GROUP BY batch_id
            HAVING min(UUIDv7ToDateTime(id, 'UTC')) >= now() - INTERVAL {max_age_days:UInt32} DAY
            AND (
                argMax(status, toUInt128(id)) = 'pending'
                OR (
                    argMax(status, toUInt128(id)) = 'collecting'
                    AND max(UUIDv7ToDateTime(id, 'UTC')) <= now() - INTERVAL {stale_collecting_hours:UInt32} HOUR
                )
            )
            ORDER BY toUInt128(batch_id) ASC",
        );
        expect_that!(params.get("max_age_days"), some(eq("3")));
        expect_that!(params.get("stale_collecting_hours"), some(eq("1")));
    }
}
