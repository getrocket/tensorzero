//! Dataset inference endpoint (`POST /v1/datasets/{dataset_name}/inferences`).
//!
//! Runs inferences over a dataset's datapoints for a chosen function and variant,
//! either via one provider batch (`mode: "batch"`) or concurrently as live inferences
//! streamed over SSE (`mode: "live"`). Does not create evaluation run records.

use std::collections::HashMap;
use std::convert::Infallible;

use axum::Json;
use axum::extract::{Path, State};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use evaluations::dataset_inferences::{
    DatasetInferenceCompleteEvent, DatasetInferenceErrorEvent, DatasetInferenceEvent,
    DatasetInferenceStartEvent, DatasetInferenceSuccessEvent, DatasetInferenceUpdate,
    RunDatasetLiveInferencesParams, StartDatasetBatchInferenceParams, run_dataset_live_inferences,
    start_dataset_batch_inference, validate_user_tags,
};
use futures::Stream;
use serde::{Deserialize, Serialize};
use tensorzero_core::cache::CacheEnabledMode;
use tensorzero_core::endpoints::datasets::validate_dataset_name;
use tensorzero_core::error::{Error, ErrorDetails};
use tensorzero_core::utils::gateway::{AppState, StructuredJson};
use tokio::sync::mpsc;

const DEFAULT_CONCURRENCY: u32 = 5;

#[derive(ts_rs::TS, Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[ts(export)]
#[serde(rename_all = "snake_case")]
pub enum DatasetInferenceMode {
    Batch,
    Live,
}

#[derive(ts_rs::TS, Debug, Clone, Deserialize, Serialize)]
#[ts(export, optional_fields)]
pub struct RunDatasetInferencesRequest {
    pub function_name: String,
    pub variant_name: String,
    pub mode: DatasetInferenceMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_datapoints: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tags: Option<HashMap<String, String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub concurrency: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inference_cache: Option<CacheEnabledMode>,
}

struct DatasetInferenceStreamParams {
    dataset_name: String,
    function_name: String,
    variant_name: String,
    num_datapoints: usize,
    receiver: mpsc::Receiver<DatasetInferenceUpdate>,
}

fn create_dataset_inference_stream(
    params: DatasetInferenceStreamParams,
) -> impl Stream<Item = Result<Event, Infallible>> {
    let DatasetInferenceStreamParams {
        dataset_name,
        function_name,
        variant_name,
        num_datapoints,
        mut receiver,
    } = params;

    async_stream::stream! {
        let start_event = DatasetInferenceEvent::Start(DatasetInferenceStartEvent {
            dataset_name,
            function_name,
            variant_name,
            num_datapoints,
        });
        match serde_json::to_string(&start_event) {
            Ok(data) => yield Ok(Event::default().event("event").data(data)),
            Err(e) => {
                tracing::error!("Failed to serialize dataset inference start event: {e}");
                return;
            }
        }

        let mut success_count: u32 = 0;
        let mut error_count: u32 = 0;

        while let Some(update) = receiver.recv().await {
            let event = match update {
                DatasetInferenceUpdate::Success {
                    datapoint_id,
                    inference_id,
                    processing_time_ms,
                } => {
                    success_count += 1;
                    DatasetInferenceEvent::Success(DatasetInferenceSuccessEvent {
                        datapoint_id,
                        inference_id,
                        processing_time_ms,
                    })
                }
                DatasetInferenceUpdate::Error {
                    datapoint_id,
                    message,
                } => {
                    error_count += 1;
                    DatasetInferenceEvent::Error(DatasetInferenceErrorEvent {
                        datapoint_id,
                        message,
                    })
                }
            };

            match serde_json::to_string(&event) {
                Ok(data) => yield Ok(Event::default().event("event").data(data)),
                Err(e) => {
                    tracing::error!("Failed to serialize dataset inference event: {e}");
                }
            }
        }

        let complete_event = DatasetInferenceEvent::Complete(DatasetInferenceCompleteEvent {
            num_datapoints,
            success_count,
            error_count,
        });
        match serde_json::to_string(&complete_event) {
            Ok(data) => yield Ok(Event::default().event("event").data(data)),
            Err(e) => {
                tracing::error!("Failed to serialize dataset inference complete event: {e}");
            }
        }
    }
}

/// Handler for `POST /v1/datasets/{dataset_name}/inferences`.
pub async fn run_dataset_inferences_handler(
    State(app_state): AppState,
    Path(dataset_name): Path<String>,
    StructuredJson(request): StructuredJson<RunDatasetInferencesRequest>,
) -> Result<Response, Error> {
    validate_dataset_name(&dataset_name)?;
    let tags = request.tags.unwrap_or_default();
    validate_user_tags(&tags)?;

    if request.max_datapoints == Some(0) {
        return Err(Error::new(ErrorDetails::InvalidRequest {
            message: "`max_datapoints` must be greater than 0".to_string(),
        }));
    }

    let function = app_state.config.get_function(&request.function_name)?;
    if !function.variants().contains_key(&request.variant_name) {
        return Err(Error::new(ErrorDetails::UnknownVariant {
            name: request.variant_name,
        }));
    }

    match request.mode {
        DatasetInferenceMode::Batch => {
            let output = start_dataset_batch_inference(
                app_state,
                StartDatasetBatchInferenceParams {
                    dataset_name,
                    function_name: request.function_name,
                    variant_name: request.variant_name,
                    max_datapoints: request.max_datapoints,
                    tags,
                },
            )
            .await?;
            Ok(Json(output).into_response())
        }
        DatasetInferenceMode::Live => {
            let concurrency_u32 = request.concurrency.unwrap_or(DEFAULT_CONCURRENCY);
            if concurrency_u32 == 0 {
                return Err(Error::new(ErrorDetails::InvalidRequest {
                    message: "`concurrency` must be greater than 0".to_string(),
                }));
            }
            let concurrency = usize::try_from(concurrency_u32).map_err(|_| {
                Error::new(ErrorDetails::InvalidRequest {
                    message: format!(
                        "`concurrency` {concurrency_u32} is larger than supported on this platform"
                    ),
                })
            })?;
            let cache_mode = request.inference_cache.unwrap_or(CacheEnabledMode::On);

            let stream_result = run_dataset_live_inferences(
                app_state,
                RunDatasetLiveInferencesParams {
                    dataset_name: dataset_name.clone(),
                    function_name: request.function_name.clone(),
                    variant_name: request.variant_name.clone(),
                    max_datapoints: request.max_datapoints,
                    tags,
                    concurrency,
                    cache_mode,
                },
            )
            .await?;

            let sse_stream = create_dataset_inference_stream(DatasetInferenceStreamParams {
                dataset_name,
                function_name: request.function_name,
                variant_name: request.variant_name,
                num_datapoints: stream_result.num_datapoints,
                receiver: stream_result.receiver,
            });
            Ok(Sse::new(sse_stream)
                .keep_alive(KeepAlive::new())
                .into_response())
        }
    }
}

#[cfg(test)]
mod tests {
    use googletest::prelude::*;
    use serde_json::json;

    use super::*;

    #[gtest]
    fn test_batch_request_deserialization() {
        let payload = json!({
            "function_name": "my_func",
            "variant_name": "v1",
            "mode": "batch",
            "max_datapoints": 50,
            "tags": { "env": "dev" }
        });
        let request: RunDatasetInferencesRequest =
            serde_json::from_value(payload).expect("batch request should deserialize");
        expect_that!(request.function_name, eq("my_func"));
        expect_that!(request.variant_name, eq("v1"));
        expect_that!(request.mode, eq(DatasetInferenceMode::Batch));
        expect_that!(request.max_datapoints, some(eq(50)));
        expect_that!(
            request.tags.as_ref().and_then(|t| t.get("env")),
            some(eq("dev"))
        );
        expect_that!(request.concurrency, none());
        expect_that!(request.inference_cache, none());
    }

    #[gtest]
    fn test_live_request_deserialization() {
        let payload = json!({
            "function_name": "my_func",
            "variant_name": "v1",
            "mode": "live",
            "concurrency": 8,
            "inference_cache": "write_only"
        });
        let request: RunDatasetInferencesRequest =
            serde_json::from_value(payload).expect("live request should deserialize");
        expect_that!(request.mode, eq(DatasetInferenceMode::Live));
        expect_that!(request.concurrency, some(eq(8)));
        expect_that!(
            request.inference_cache,
            some(eq(CacheEnabledMode::WriteOnly))
        );
        expect_that!(request.max_datapoints, none());
        expect_that!(request.tags, none());
    }
}
