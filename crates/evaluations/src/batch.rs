//! Inference evaluations whose inferences run through a provider batch.
//!
//! [`start_batch_evaluation`] submits one batch with an inference for every datapoint and records
//! the run as pending in `BatchEvaluationRun`. [`score_batch_evaluation`] polls the batch; once it
//! has completed and its inferences are readable from the database, it runs each evaluator that
//! has no feedback yet on each inference, sends its feedback like a live evaluation does, and
//! records the run as completed, or as failed if any datapoint could not be scored.
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, RandomState};
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use futures::stream::{self, StreamExt};
use serde::{Deserialize, Serialize};
use tensorzero_core::cache::CacheEnabledMode;
use tensorzero_core::client::input_handling::resolved_input_to_client_input;
use tensorzero_core::client::{InferenceResponse, Input};
use tensorzero_core::db::clickhouse::batch_evaluation_runs::{
    BatchEvaluationRunRow, BatchEvaluationRunStatus,
};
use tensorzero_core::db::delegating_connection::{
    DelegatingDatabaseConnection, DelegatingDatabaseQueries,
};
use tensorzero_core::db::evaluation_queries::{
    InferenceEvaluationRunInsert, InferenceEvaluationRunSource,
};
use tensorzero_core::db::inferences::InferenceOutputSource;
use tensorzero_core::endpoints::batch_inference::{
    PollInferenceResponse, StartBatchInferenceParams, poll_batch_inference_by_id,
    start_batch_inference,
};
use tensorzero_core::endpoints::datasets::Datapoint;
use tensorzero_core::endpoints::datasets::v1::get_datapoints;
use tensorzero_core::endpoints::datasets::v1::types::GetDatapointsRequest;
use tensorzero_core::endpoints::stored_inferences::v1::get_inferences;
use tensorzero_core::endpoints::stored_inferences::v1::types::GetInferencesRequest;
use tensorzero_core::evaluations::{
    EvaluationFunctionConfig, EvaluatorConfig, get_evaluator_metric_name,
    get_function_evaluator_metric_name,
};
use tensorzero_core::function::FunctionConfigType;
use tensorzero_core::inference::types::InputExt;
use tensorzero_core::tool::BatchDynamicToolParams;
use tensorzero_core::utils::gateway::ResolvedAppStateData;
use tensorzero_inference_types::tool::DynamicToolParams;
use tracing::{error, info};
use uuid::Uuid;

use crate::evaluators::typescript_judge::TypescriptJudgeExecutor;
use crate::evaluators::{EvaluateInferenceParams, evaluate_inference};
use crate::stopping::CancellationTokens;
use crate::{
    AppStateInferenceExecutor, Clients, EvaluationsInferenceExecutor, ExecutorStorageResolver,
    build_run_metrics_metadata, datapoint_output_schema, generate_default_evaluation_name,
    load_datapoints,
};

/// How many datapoints are scored at once when a batch completes.
const SCORING_CONCURRENCY: usize = 16;

/// How many ids are looked up per query. The id lookups inline their ids into the query text,
/// which ClickHouse caps at `max_query_size` (256 KiB by default).
const ID_LOOKUP_CHUNK_SIZE: usize = 1000;

/// What a batch evaluation run is scored with, stored with the run so that scoring uses the
/// configuration the run was started with.
#[derive(Debug, Deserialize, Serialize)]
pub struct BatchEvaluationRunConfig {
    pub function_name: String,
    pub function_config: EvaluationFunctionConfig,
    pub evaluators: HashMap<String, EvaluatorConfig>,
    /// `None` for function-level evaluators (top-level metric naming).
    pub evaluation_name: Option<String>,
    pub dataset_name: String,
    pub variant_name: String,
}

pub struct StartBatchEvaluationParams {
    pub function_name: String,
    pub function_config: EvaluationFunctionConfig,
    pub evaluators: HashMap<String, EvaluatorConfig>,
    pub evaluation_name: Option<String>,
    pub dataset_name: Option<String>,
    pub datapoint_ids: Option<Vec<Uuid>>,
    pub variant_name: String,
    pub max_datapoints: Option<u32>,
}

#[derive(ts_rs::TS, Debug, Serialize)]
#[ts(export)]
pub struct StartBatchEvaluationOutput {
    pub evaluation_run_id: Uuid,
    pub batch_id: Uuid,
    pub num_datapoints: usize,
}

fn database_connection(app_state: &ResolvedAppStateData) -> DelegatingDatabaseConnection {
    DelegatingDatabaseConnection::new(
        app_state.clickhouse_connection_info.clone(),
        app_state.postgres_connection_info.clone(),
        app_state.primary_datastore,
    )
}

pub(crate) fn database(
    app_state: &ResolvedAppStateData,
) -> Arc<dyn DelegatingDatabaseQueries + Send + Sync> {
    Arc::new(database_connection(app_state))
}

/// The input of a datapoint as an inference takes it.
pub(crate) async fn datapoint_input(
    datapoint: &Datapoint,
    executor: Arc<dyn EvaluationsInferenceExecutor>,
) -> Result<Input> {
    let stored_input = datapoint
        .input()
        .clone()
        .into_stored_input_without_file_handling()?;
    let resolved_input = stored_input
        .reresolve(&ExecutorStorageResolver(executor))
        .await?;
    Ok(resolved_input_to_client_input(resolved_input)?)
}

/// The tags of a datapoint's inference, as a live evaluation sets them.
fn datapoint_tags(
    evaluation_run_id: Uuid,
    datapoint_id: Uuid,
    dataset_name: &str,
    evaluation_name: Option<&str>,
) -> HashMap<String, String> {
    let mut tags = HashMap::from([
        (
            "tensorzero::evaluation_run_id".to_string(),
            evaluation_run_id.to_string(),
        ),
        (
            "tensorzero::datapoint_id".to_string(),
            datapoint_id.to_string(),
        ),
        (
            "tensorzero::dataset_name".to_string(),
            dataset_name.to_string(),
        ),
    ]);
    if let Some(evaluation_name) = evaluation_name {
        tags.insert(
            "tensorzero::evaluation_name".to_string(),
            evaluation_name.to_string(),
        );
    }
    tags
}

/// The per-inference tool params of a batch, in the columnar shape `start_batch_inference` takes.
pub(crate) fn batch_tool_params(tool_params: Vec<DynamicToolParams>) -> BatchDynamicToolParams {
    let mut allowed_tools = Vec::with_capacity(tool_params.len());
    let mut additional_tools = Vec::with_capacity(tool_params.len());
    let mut tool_choice = Vec::with_capacity(tool_params.len());
    let mut parallel_tool_calls = Vec::with_capacity(tool_params.len());
    let mut provider_tools = Vec::with_capacity(tool_params.len());
    for params in tool_params {
        allowed_tools.push(params.allowed_tools);
        additional_tools.push(params.additional_tools);
        tool_choice.push(params.tool_choice);
        parallel_tool_calls.push(params.parallel_tool_calls);
        provider_tools.push(Some(params.provider_tools));
    }
    BatchDynamicToolParams {
        allowed_tools: Some(allowed_tools),
        additional_tools: Some(additional_tools),
        tool_choice: Some(tool_choice),
        parallel_tool_calls: Some(parallel_tool_calls),
        provider_tools: Some(provider_tools),
    }
}

/// Starts a batch evaluation run: submits one batch with an inference for every datapoint on
/// `variant_name`, then records the run and records it as pending. Nothing is recorded if the batch
/// cannot be submitted.
pub async fn start_batch_evaluation(
    app_state: ResolvedAppStateData,
    params: StartBatchEvaluationParams,
) -> Result<StartBatchEvaluationOutput> {
    let db = database(&app_state);
    let executor: Arc<dyn EvaluationsInferenceExecutor> =
        Arc::new(AppStateInferenceExecutor::new(app_state.clone()));

    let source = if params.dataset_name.is_some() {
        InferenceEvaluationRunSource::DatasetName
    } else {
        InferenceEvaluationRunSource::DatapointIds
    };
    let (datapoints, dataset_name) = load_datapoints(
        db.as_ref(),
        &params.function_name,
        params.dataset_name,
        params.datapoint_ids.unwrap_or_default(),
        params.max_datapoints,
    )
    .await?;
    if datapoints.is_empty() {
        bail!("No datapoints to evaluate in dataset `{dataset_name}`");
    }

    let evaluation_run_id = Uuid::now_v7();
    let mut inputs = Vec::with_capacity(datapoints.len());
    let mut tags = Vec::with_capacity(datapoints.len());
    let mut output_schemas = Vec::with_capacity(datapoints.len());
    let mut tool_params = Vec::with_capacity(datapoints.len());
    for datapoint in &datapoints {
        inputs.push(datapoint_input(datapoint, executor.clone()).await?);
        tags.push(Some(datapoint_tags(
            evaluation_run_id,
            datapoint.id(),
            &dataset_name,
            params.evaluation_name.as_deref(),
        )));
        output_schemas.push(datapoint_output_schema(datapoint, &params.function_config)?.cloned());
        tool_params.push(datapoint.tool_call_config().cloned().unwrap_or_default());
    }

    let batch = start_batch_inference(
        app_state.clone(),
        StartBatchInferenceParams {
            function_name: params.function_name.clone(),
            inputs,
            variant_name: Some(params.variant_name.clone()),
            tags: Some(tags),
            dynamic_tool_params: batch_tool_params(tool_params),
            output_schemas: Some(output_schemas),
            ..Default::default()
        },
        None,
    )
    .await?;

    let function_type = match &params.function_config {
        EvaluationFunctionConfig::Chat => FunctionConfigType::Chat,
        EvaluationFunctionConfig::Json { .. } => FunctionConfigType::Json,
    };
    db.insert_inference_evaluation_run(&InferenceEvaluationRunInsert {
        run_id: evaluation_run_id,
        evaluation_name: params.evaluation_name.clone().unwrap_or_else(|| {
            generate_default_evaluation_name(&params.function_name, &dataset_name)
        }),
        function_name: params.function_name.clone(),
        function_type,
        dataset_name: dataset_name.clone(),
        variant_names: vec![params.variant_name.clone()],
        metrics: build_run_metrics_metadata(
            params.evaluation_name.as_deref(),
            &params.function_name,
            &params.evaluators,
        ),
        source,
        snapshot_hash: None,
    })
    .await?;

    let run_config = BatchEvaluationRunConfig {
        function_name: params.function_name,
        function_config: params.function_config,
        evaluators: params.evaluators,
        evaluation_name: params.evaluation_name,
        dataset_name,
        variant_name: params.variant_name,
    };
    app_state
        .clickhouse_connection_info
        .write_batch_evaluation_run(&BatchEvaluationRunRow {
            evaluation_run_id,
            batch_id: batch.batch_id,
            status: BatchEvaluationRunStatus::Pending,
            message: String::new(),
            run_config: serde_json::to_string(&run_config)?,
            datapoint_ids: datapoints.iter().map(Datapoint::id).collect(),
            inference_ids: batch.inference_ids,
        })
        .await?;

    info!(
        %evaluation_run_id,
        batch_id = %batch.batch_id,
        num_datapoints = datapoints.len(),
        "Started batch evaluation run"
    );
    Ok(StartBatchEvaluationOutput {
        evaluation_run_id,
        batch_id: batch.batch_id,
        num_datapoints: datapoints.len(),
    })
}

/// Polls a pending batch evaluation run's batch and scores the run once the batch has completed.
/// Returns the run's status afterward. A run whose batch is still pending, or whose completed
/// inferences cannot be read from the database yet, is left pending. A run whose config no longer
/// loads, or whose function is no longer configured, fails.
pub async fn score_batch_evaluation(
    app_state: ResolvedAppStateData,
    run: BatchEvaluationRunRow,
) -> Result<BatchEvaluationRunStatus> {
    let run_config: BatchEvaluationRunConfig = match serde_json::from_str(&run.run_config) {
        Ok(run_config) => run_config,
        Err(e) => {
            let message = format!("The run's config can no longer be read: {e}");
            return finish_run(&app_state, run, BatchEvaluationRunStatus::Failed, message).await;
        }
    };
    if let Err(e) = app_state.config.get_function(&run_config.function_name) {
        return finish_run(
            &app_state,
            run,
            BatchEvaluationRunStatus::Failed,
            e.to_string(),
        )
        .await;
    }

    let completed = match poll_batch_inference_by_id(&app_state, run.batch_id).await? {
        PollInferenceResponse::Pending => return Ok(BatchEvaluationRunStatus::Pending),
        PollInferenceResponse::Failed => {
            let message = format!("Batch `{}` failed", run.batch_id);
            return finish_run(&app_state, run, BatchEvaluationRunStatus::Failed, message).await;
        }
        PollInferenceResponse::Completed(completed) => completed,
    };

    // The poll that completes a batch writes its inferences, possibly through the batched writer.
    // Feedback is only accepted for inferences the database returns, so score once they all are.
    let completed_ids: Vec<Uuid> = completed
        .inferences
        .iter()
        .map(InferenceResponse::inference_id)
        .collect();
    let database_connection = database_connection(&app_state);
    let mut num_readable = 0;
    for ids in completed_ids.chunks(ID_LOOKUP_CHUNK_SIZE) {
        num_readable += get_inferences(
            &app_state.config,
            &database_connection,
            GetInferencesRequest {
                ids: ids.to_vec(),
                function_name: Some(run_config.function_name.clone()),
                output_source: InferenceOutputSource::None,
            },
        )
        .await?
        .inferences
        .len();
    }
    if num_readable < completed_ids.len() {
        info!(
            evaluation_run_id = %run.evaluation_run_id,
            num_readable,
            num_completed = completed_ids.len(),
            "Batch completed but not all inferences are readable yet; scoring later"
        );
        return Ok(BatchEvaluationRunStatus::Pending);
    }

    let db = database(&app_state);
    let executor: Arc<dyn EvaluationsInferenceExecutor> =
        Arc::new(AppStateInferenceExecutor::new(app_state.clone()));
    let ts_executor = TypescriptJudgeExecutor::with_defaults()
        .await
        .map_err(|e| anyhow!("Failed to build TypeScript judge executor: {e}"))?;
    let clients = Arc::new(Clients {
        inference_executor: executor.clone(),
        db: db.clone(),
        ts_executor,
    });

    let mut datapoints: HashMap<Uuid, Arc<Datapoint>> = HashMap::new();
    for ids in run.datapoint_ids.chunks(ID_LOOKUP_CHUNK_SIZE) {
        let chunk = get_datapoints(
            db.as_ref(),
            /*dataset_name=*/ None,
            GetDatapointsRequest { ids: ids.to_vec() },
        )
        .await?;
        datapoints.extend(
            chunk
                .datapoints
                .into_iter()
                .map(|datapoint| (datapoint.id(), Arc::new(datapoint))),
        );
    }
    let mut responses: HashMap<Uuid, InferenceResponse> = completed
        .inferences
        .into_iter()
        .map(|response| (response.inference_id(), response))
        .collect();

    // Each datapoint is checked right before it is scored, so feedback already written by an
    // earlier attempt (one interrupted by a shutdown, or one whose final status write failed) or by
    // another gateway scoring the same run is not scored again.
    let metric_names: HashMap<String, String> = run_config
        .evaluators
        .keys()
        .map(|evaluator_name| {
            let metric_name = match &run_config.evaluation_name {
                Some(evaluation_name) => get_evaluator_metric_name(evaluation_name, evaluator_name),
                None => {
                    get_function_evaluator_metric_name(&run_config.function_name, evaluator_name)
                }
            };
            (evaluator_name.clone(), metric_name)
        })
        .collect();
    let all_metric_names: Vec<String> = metric_names.values().cloned().collect();
    let clickhouse = &app_state.clickhouse_connection_info;

    let evaluators = run_config.evaluators;
    let evaluation_name = run_config.evaluation_name.map(Arc::new);
    let function_name = Arc::new(run_config.function_name);
    let cancellation_tokens = CancellationTokens::default();
    let evaluation_run_id = run.evaluation_run_id;
    let mut work = Vec::with_capacity(run.datapoint_ids.len());
    let mut failures = Vec::new();
    for (datapoint_id, inference_id) in run.datapoint_ids.iter().zip(&run.inference_ids) {
        let Some(datapoint) = datapoints.get(datapoint_id) else {
            failures.push(format!("datapoint `{datapoint_id}` not found"));
            continue;
        };
        let Some(response) = responses.remove(inference_id) else {
            failures.push(format!(
                "no result for datapoint `{datapoint_id}` (inference `{inference_id}`) in the batch"
            ));
            continue;
        };
        work.push((datapoint.clone(), response));
    }
    // Each attempt scores the datapoints in its own random order, so gateways scoring the same run
    // at once collide only on the datapoints both happen to start together, not in lockstep.
    let order = RandomState::new();
    work.sort_by_cached_key(|(_, response)| order.hash_one(response.inference_id()));

    let results: Vec<Result<()>> = stream::iter(work)
        .map(|(datapoint, response)| {
            let clients = clients.clone();
            let executor = executor.clone();
            let evaluation_name = evaluation_name.clone();
            let function_name = function_name.clone();
            let cancellation_tokens = &cancellation_tokens;
            let evaluators = &evaluators;
            let metric_names = &metric_names;
            let all_metric_names = &all_metric_names;
            async move {
                let datapoint_id = datapoint.id();
                let inference_id = response.inference_id();
                let scored = clickhouse
                    .get_metric_feedback_targets(&[inference_id], all_metric_names)
                    .await
                    .map_err(|e| anyhow!("datapoint `{datapoint_id}`: {e}"))?;
                let unscored: HashMap<String, EvaluatorConfig> = evaluators
                    .iter()
                    .filter(|(evaluator_name, _)| {
                        !scored.contains(&(inference_id, metric_names[*evaluator_name].clone()))
                    })
                    .map(|(evaluator_name, config)| (evaluator_name.clone(), config.clone()))
                    .collect();
                if unscored.is_empty() {
                    return Ok(());
                }
                let evaluators = Arc::new(unscored);
                let input = Arc::new(
                    datapoint_input(&datapoint, executor)
                        .await
                        .map_err(|e| anyhow!("datapoint `{datapoint_id}`: {e}"))?,
                );
                let evaluation_result = evaluate_inference(
                    EvaluateInferenceParams {
                        inference_response: Arc::new(response),
                        datapoint,
                        input,
                        evaluators,
                        evaluation_name,
                        function_name,
                        clients,
                        evaluation_run_id,
                        inference_cache: CacheEnabledMode::On,
                        external_tags: Arc::new(HashMap::new()),
                        send_feedback: true,
                    },
                    cancellation_tokens,
                )
                .await
                .map_err(|e| anyhow!("datapoint `{datapoint_id}`: {e}"))?;
                let evaluator_errors: Vec<String> = evaluation_result
                    .into_iter()
                    .filter_map(|(evaluator_name, result)| {
                        result
                            .err()
                            .map(|e| format!("evaluator `{evaluator_name}`: {e}"))
                    })
                    .collect();
                if !evaluator_errors.is_empty() {
                    bail!(
                        "datapoint `{datapoint_id}`: {}",
                        evaluator_errors.join("; ")
                    );
                }
                Ok(())
            }
        })
        .buffer_unordered(SCORING_CONCURRENCY)
        .collect()
        .await;
    failures.extend(
        results
            .into_iter()
            .filter_map(|result| result.err().map(|e| e.to_string())),
    );

    let num_scored = run.datapoint_ids.len() - failures.len();
    let message = match failures.first() {
        None => format!("Scored {num_scored} datapoints"),
        Some(first) => format!(
            "Scored {num_scored} of {} datapoints; {} failed, first: {first}",
            run.datapoint_ids.len(),
            failures.len()
        ),
    };
    let status = if failures.is_empty() {
        BatchEvaluationRunStatus::Completed
    } else {
        BatchEvaluationRunStatus::Failed
    };
    finish_run(&app_state, run, status, message).await
}

async fn finish_run(
    app_state: &ResolvedAppStateData,
    run: BatchEvaluationRunRow,
    status: BatchEvaluationRunStatus,
    message: String,
) -> Result<BatchEvaluationRunStatus> {
    info!(
        evaluation_run_id = %run.evaluation_run_id,
        ?status,
        %message,
        "Finished batch evaluation run"
    );
    app_state
        .clickhouse_connection_info
        .write_batch_evaluation_run(&BatchEvaluationRunRow {
            status,
            message,
            ..run
        })
        .await?;
    Ok(status)
}

/// Scores every pending batch evaluation run whose batch has completed and returns the batch ids
/// polled in this call so callers can skip polling them again in the same tick. A failure on one
/// run leaves that run pending, to be tried again on the next call, with the error as its message
/// so the run shows it; the next attempt that leaves the run pending without an error clears it.
pub async fn score_pending_batch_evaluations(
    app_state: ResolvedAppStateData,
) -> Result<HashSet<Uuid>> {
    let runs = app_state
        .clickhouse_connection_info
        .list_pending_batch_evaluation_runs()
        .await?;
    let mut polled_batch_ids = HashSet::with_capacity(runs.len());
    for run in runs {
        let evaluation_run_id = run.evaluation_run_id;
        polled_batch_ids.insert(run.batch_id);
        let message = match score_batch_evaluation(app_state.clone(), run.clone()).await {
            Ok(BatchEvaluationRunStatus::Pending) if !run.message.is_empty() => String::new(),
            Ok(_) => continue,
            Err(e) => {
                error!(%evaluation_run_id, "Failed to score batch evaluation run: {e:#}");
                format!("Last attempt failed, retrying every minute: {e:#}")
            }
        };
        if let Err(e) = app_state
            .clickhouse_connection_info
            .write_batch_evaluation_run(&BatchEvaluationRunRow { message, ..run })
            .await
        {
            error!(%evaluation_run_id, "Failed to update the run's message: {e}");
        }
    }
    Ok(polled_batch_ids)
}
