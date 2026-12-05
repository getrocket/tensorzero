//! Run inferences over a dataset's datapoints for a chosen function and variant,
//! either via a single provider batch or concurrently as live inferences without scoring.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use tensorzero_core::cache::CacheEnabledMode;
use tensorzero_core::client::Input;
use tensorzero_core::endpoints::batch_inference::{
    StartBatchInferenceParams, start_batch_inference,
};
use tensorzero_core::endpoints::datasets::Datapoint;
use tensorzero_core::endpoints::validate_tags;
use tensorzero_core::error::{Error, ErrorDetails};
use tensorzero_core::utils::gateway::ResolvedAppStateData;
use tensorzero_core::utils::spawn_ignoring_shutdown;
use tensorzero_derive::TensorZeroDeserialize;
use tokio::sync::{Semaphore, mpsc};
use tokio::task::JoinSet;
use tracing::info;
use uuid::Uuid;

use crate::batch::{batch_tool_params, database, datapoint_input};
use crate::{
    AppStateInferenceExecutor, EVALUATION_CHANNEL_BUFFER_SIZE, EvaluationVariant,
    EvaluationsInferenceExecutor, InferDatapointParams, infer_datapoint, load_datapoints,
};

/// Validates user-supplied tags before internal dataset/datapoint tags are attached.
pub fn validate_user_tags(tags: &HashMap<String, String>) -> Result<(), Error> {
    validate_tags(tags, false)?;
    for key in tags.keys() {
        if key.trim().is_empty() {
            return Err(Error::new(ErrorDetails::InvalidRequest {
                message: "Tag key cannot be empty".to_string(),
            }));
        }
    }
    Ok(())
}

/// Validates user-supplied tags and attaches `tensorzero::datapoint_id` and
/// `tensorzero::dataset_name`. Datapoint tags are intentionally not copied.
pub fn build_dataset_inference_tags(
    user_tags: &HashMap<String, String>,
    datapoint_id: Uuid,
    dataset_name: &str,
) -> Result<HashMap<String, String>, Error> {
    validate_user_tags(user_tags)?;
    let mut tags = user_tags.clone();
    tags.insert(
        "tensorzero::datapoint_id".to_string(),
        datapoint_id.to_string(),
    );
    tags.insert(
        "tensorzero::dataset_name".to_string(),
        dataset_name.to_string(),
    );
    Ok(tags)
}

pub struct StartDatasetBatchInferenceParams {
    pub dataset_name: String,
    pub function_name: String,
    pub variant_name: String,
    pub max_datapoints: Option<u32>,
    pub tags: HashMap<String, String>,
}

/// Response returned when starting a batch inference over a dataset.
#[derive(ts_rs::TS, Debug, Serialize)]
#[ts(export)]
pub struct StartDatasetBatchInferenceOutput {
    pub batch_id: Uuid,
    pub inference_ids: Vec<Uuid>,
    pub num_datapoints: usize,
}

/// Submits one provider batch inference over the datapoints of `(dataset_name, function_name)`
/// using the function's current output schema. Does not create any evaluation run records.
pub async fn start_dataset_batch_inference(
    app_state: ResolvedAppStateData,
    params: StartDatasetBatchInferenceParams,
) -> Result<StartDatasetBatchInferenceOutput, Error> {
    validate_user_tags(&params.tags)?;

    let db = database(&app_state);
    let executor: Arc<dyn EvaluationsInferenceExecutor> =
        Arc::new(AppStateInferenceExecutor::new(app_state.clone()));

    let (datapoints, dataset_name) = load_datapoints(
        db.as_ref(),
        &params.function_name,
        Some(params.dataset_name),
        Vec::new(),
        params.max_datapoints,
    )
    .await
    .map_err(|e| {
        Error::new(ErrorDetails::InternalError {
            message: format!("Failed to load datapoints: {e}"),
        })
    })?;

    if datapoints.is_empty() {
        return Err(Error::new(ErrorDetails::InvalidRequest {
            message: format!(
                "No datapoints found in dataset `{dataset_name}` for function `{}`",
                params.function_name
            ),
        }));
    }

    let mut inputs = Vec::with_capacity(datapoints.len());
    let mut tags = Vec::with_capacity(datapoints.len());
    let mut tool_params = Vec::with_capacity(datapoints.len());
    for datapoint in &datapoints {
        let input = datapoint_input(datapoint, executor.clone())
            .await
            .map_err(|e| {
                Error::new(ErrorDetails::InternalError {
                    message: format!(
                        "Failed to resolve input for datapoint `{}`: {e}",
                        datapoint.id()
                    ),
                })
            })?;
        inputs.push(input);
        tags.push(Some(build_dataset_inference_tags(
            &params.tags,
            datapoint.id(),
            &dataset_name,
        )?));
        tool_params.push(datapoint.tool_call_config().cloned().unwrap_or_default());
    }

    let batch = start_batch_inference(
        app_state,
        StartBatchInferenceParams {
            function_name: params.function_name,
            inputs,
            variant_name: Some(params.variant_name),
            tags: Some(tags),
            dynamic_tool_params: batch_tool_params(tool_params),
            // Always use the function's current output schema instead of stale datapoint copies.
            output_schemas: None,
            ..Default::default()
        },
        None,
    )
    .await?;

    let num_datapoints = datapoints.len();
    info!(
        batch_id = %batch.batch_id,
        %dataset_name,
        num_datapoints,
        "Started dataset batch inference"
    );

    Ok(StartDatasetBatchInferenceOutput {
        batch_id: batch.batch_id,
        inference_ids: batch.inference_ids,
        num_datapoints,
    })
}

pub struct RunDatasetLiveInferencesParams {
    pub dataset_name: String,
    pub function_name: String,
    pub variant_name: String,
    pub max_datapoints: Option<u32>,
    pub tags: HashMap<String, String>,
    pub concurrency: usize,
    pub cache_mode: CacheEnabledMode,
}

pub enum DatasetInferenceUpdate {
    Success {
        datapoint_id: Uuid,
        inference_id: Uuid,
        processing_time_ms: f64,
    },
    Error {
        datapoint_id: Uuid,
        message: String,
    },
}

pub struct DatasetLiveInferencesStreamResult {
    pub num_datapoints: usize,
    pub receiver: mpsc::Receiver<DatasetInferenceUpdate>,
}

/// SSE event types for live dataset inference streaming.
#[derive(ts_rs::TS, Debug, Clone, Serialize, TensorZeroDeserialize)]
#[ts(export)]
#[serde(tag = "type")]
#[serde(rename_all = "snake_case")]
pub enum DatasetInferenceEvent {
    Start(DatasetInferenceStartEvent),
    Success(DatasetInferenceSuccessEvent),
    Error(DatasetInferenceErrorEvent),
    Complete(DatasetInferenceCompleteEvent),
}

#[derive(ts_rs::TS, Debug, Clone, Serialize, Deserialize)]
#[ts(export)]
pub struct DatasetInferenceStartEvent {
    pub dataset_name: String,
    pub function_name: String,
    pub variant_name: String,
    pub num_datapoints: usize,
}

#[derive(ts_rs::TS, Debug, Clone, Serialize, Deserialize)]
#[ts(export)]
pub struct DatasetInferenceSuccessEvent {
    pub datapoint_id: Uuid,
    pub inference_id: Uuid,
    pub processing_time_ms: f64,
}

#[derive(ts_rs::TS, Debug, Clone, Serialize, Deserialize)]
#[ts(export)]
pub struct DatasetInferenceErrorEvent {
    pub datapoint_id: Uuid,
    pub message: String,
}

#[derive(ts_rs::TS, Debug, Clone, Serialize, Deserialize)]
#[ts(export)]
pub struct DatasetInferenceCompleteEvent {
    pub num_datapoints: usize,
    pub success_count: u32,
    pub error_count: u32,
}

/// Runs concurrent live inferences over the datapoints of `(dataset_name, function_name)`
/// using the function's current output schema, streaming per-datapoint updates without scoring
/// or writing evaluation run records.
pub async fn run_dataset_live_inferences(
    app_state: ResolvedAppStateData,
    params: RunDatasetLiveInferencesParams,
) -> Result<DatasetLiveInferencesStreamResult, Error> {
    validate_user_tags(&params.tags)?;
    if params.concurrency == 0 {
        return Err(Error::new(ErrorDetails::InvalidRequest {
            message: "`concurrency` must be greater than 0".to_string(),
        }));
    }

    let db = database(&app_state);
    let executor: Arc<dyn EvaluationsInferenceExecutor> =
        Arc::new(AppStateInferenceExecutor::new(app_state));

    let (datapoints, dataset_name) = load_datapoints(
        db.as_ref(),
        &params.function_name,
        Some(params.dataset_name),
        Vec::new(),
        params.max_datapoints,
    )
    .await
    .map_err(|e| {
        Error::new(ErrorDetails::InternalError {
            message: format!("Failed to load datapoints: {e}"),
        })
    })?;

    if datapoints.is_empty() {
        return Err(Error::new(ErrorDetails::InvalidRequest {
            message: format!(
                "No datapoints found in dataset `{dataset_name}` for function `{}`",
                params.function_name
            ),
        }));
    }

    let mut datapoints_with_inputs: Vec<(Arc<Datapoint>, Arc<Input>)> =
        Vec::with_capacity(datapoints.len());
    for datapoint in datapoints {
        let input = datapoint_input(&datapoint, executor.clone())
            .await
            .map_err(|e| {
                Error::new(ErrorDetails::InternalError {
                    message: format!(
                        "Failed to resolve input for datapoint `{}`: {e}",
                        datapoint.id()
                    ),
                })
            })?;
        datapoints_with_inputs.push((Arc::new(datapoint), Arc::new(input)));
    }

    let num_datapoints = datapoints_with_inputs.len();
    let (sender, receiver) = mpsc::channel(EVALUATION_CHANNEL_BUFFER_SIZE);
    let semaphore = Arc::new(Semaphore::new(params.concurrency));
    let function_name = Arc::new(params.function_name);
    let variant = Arc::new(EvaluationVariant::Name(params.variant_name));
    let dataset_name = Arc::new(dataset_name);
    let external_tags = Arc::new(params.tags);
    let cache_mode = params.cache_mode;

    let mut join_set = JoinSet::new();
    let mut task_datapoint_ids = HashMap::with_capacity(num_datapoints);

    for (datapoint, input) in datapoints_with_inputs {
        let datapoint_id = datapoint.id();
        let executor = executor.clone();
        let semaphore = semaphore.clone();
        let function_name = function_name.clone();
        let variant = variant.clone();
        let dataset_name = dataset_name.clone();
        let external_tags = external_tags.clone();

        let abort_handle = join_set.spawn(async move {
            let _permit = semaphore
                .acquire()
                .await
                .map_err(|e| anyhow::anyhow!("Failed to acquire concurrency permit: {e}"))?;
            let start = Instant::now();
            let response = infer_datapoint(InferDatapointParams {
                inference_executor: executor.as_ref(),
                function_name: &function_name,
                variant: &variant,
                evaluation_run_id: None,
                dataset_name: &dataset_name,
                datapoint: &datapoint,
                input: &input,
                evaluation_name: None,
                // Always use the function's current output schema instead of stale
                // datapoint copies.
                function_config: None,
                inference_cache: cache_mode,
                external_tags: &external_tags,
            })
            .await?;
            let processing_time_ms = start.elapsed().as_secs_f64() * 1000.0;
            Ok::<_, anyhow::Error>((datapoint_id, response.inference_id(), processing_time_ms))
        });

        task_datapoint_ids.insert(abort_handle.id(), datapoint_id);
    }

    spawn_ignoring_shutdown(async move {
        while let Some(result) = join_set.join_next_with_id().await {
            let update = match result {
                Ok((_, Ok((datapoint_id, inference_id, processing_time_ms)))) => {
                    DatasetInferenceUpdate::Success {
                        datapoint_id,
                        inference_id,
                        processing_time_ms,
                    }
                }
                Ok((task_id, Err(e))) => DatasetInferenceUpdate::Error {
                    datapoint_id: task_datapoint_ids
                        .get(&task_id)
                        .copied()
                        .unwrap_or_default(),
                    message: e.to_string(),
                },
                Err(join_err) if join_err.is_cancelled() => continue,
                Err(join_err) => DatasetInferenceUpdate::Error {
                    datapoint_id: task_datapoint_ids
                        .get(&join_err.id())
                        .copied()
                        .unwrap_or_default(),
                    message: format!("Inference task panicked: {join_err}"),
                },
            };

            if sender.send(update).await.is_err() {
                join_set.abort_all();
                break;
            }
        }
    });

    Ok(DatasetLiveInferencesStreamResult {
        num_datapoints,
        receiver,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use googletest::prelude::*;
    use uuid::Uuid;

    use super::*;

    #[gtest]
    fn test_validate_user_tags_accepts_custom_tags() {
        let tags = HashMap::from([
            ("env".to_string(), "staging".to_string()),
            ("experiment".to_string(), "v2".to_string()),
        ]);
        expect_that!(validate_user_tags(&tags), ok(anything()));
    }

    #[gtest]
    fn test_validate_user_tags_rejects_reserved_prefix() {
        for reserved in [
            "tensorzero::datapoint_id",
            "tensorzero::dataset_name",
            "tensorzero::evaluation_run_id",
            "tensorzero::custom",
        ] {
            let tags = HashMap::from([(reserved.to_string(), "val".to_string())]);
            expect_that!(
                validate_user_tags(&tags),
                err(displays_as(contains_substring("tensorzero::")))
            );
        }
    }

    #[gtest]
    fn test_validate_user_tags_rejects_empty_keys() {
        for bad_key in ["", "   "] {
            let tags = HashMap::from([(bad_key.to_string(), "val".to_string())]);
            expect_that!(
                validate_user_tags(&tags),
                err(displays_as(contains_substring("empty")))
            );
        }
    }

    #[gtest]
    fn test_build_dataset_inference_tags_merges_internal_tags() {
        let datapoint_id = Uuid::now_v7();
        let user_tags = HashMap::from([("run_label".to_string(), "sweep_1".to_string())]);
        let merged = build_dataset_inference_tags(&user_tags, datapoint_id, "my_dataset")
            .expect("building tags should succeed");

        expect_that!(merged.get("run_label"), some(eq("sweep_1")));
        expect_that!(
            merged.get("tensorzero::datapoint_id"),
            some(eq(&datapoint_id.to_string()))
        );
        expect_that!(
            merged.get("tensorzero::dataset_name"),
            some(eq("my_dataset"))
        );
        expect_that!(merged.len(), eq(3));
    }

    #[gtest]
    fn test_dataset_inference_event_round_trip() {
        let datapoint_id = Uuid::now_v7();
        let inference_id = Uuid::now_v7();

        let events = [
            DatasetInferenceEvent::Start(DatasetInferenceStartEvent {
                dataset_name: "ds".to_string(),
                function_name: "fn_a".to_string(),
                variant_name: "v1".to_string(),
                num_datapoints: 10,
            }),
            DatasetInferenceEvent::Success(DatasetInferenceSuccessEvent {
                datapoint_id,
                inference_id,
                processing_time_ms: 42.5,
            }),
            DatasetInferenceEvent::Error(DatasetInferenceErrorEvent {
                datapoint_id,
                message: "provider error".to_string(),
            }),
            DatasetInferenceEvent::Complete(DatasetInferenceCompleteEvent {
                num_datapoints: 10,
                success_count: 9,
                error_count: 1,
            }),
        ];

        for (event, expected_type) in events
            .into_iter()
            .zip(["start", "success", "error", "complete"])
        {
            let json = serde_json::to_string(&event).expect("serialization should succeed");
            let value: serde_json::Value =
                serde_json::from_str(&json).expect("serialized output should be valid JSON");
            expect_that!(value["type"], eq(expected_type));
            let decoded: DatasetInferenceEvent =
                serde_json::from_str(&json).expect("deserialization should succeed");
            let reencoded: serde_json::Value =
                serde_json::to_value(&decoded).expect("re-serialization should succeed");
            expect_that!(reencoded, eq(&value));
        }
    }
}
