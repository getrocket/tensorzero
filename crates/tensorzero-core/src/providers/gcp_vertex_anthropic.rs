use std::borrow::Cow;
use std::fmt::Display;
use std::io::Write;

use futures::StreamExt;
use futures::future::try_join_all;
use object_store::ObjectStoreExt;
use reqwest_sse_stream::Event;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use std::fmt::Debug;
use tensorzero_derive::TensorZeroDeserialize;
use tokio::time::Instant;

use super::helpers::{
    inject_extra_request_data, inject_extra_request_data_and_send,
    inject_extra_request_data_and_send_eventsource,
};
use crate::endpoints::inference::InferenceCredentials;
use crate::error::{DisplayOrDebugGateway, Error, ErrorDetails};
use crate::http::{TensorZeroEventSource, TensorzeroHttpClient, TensorzeroResponseWrapper};
use crate::inference::InferenceProvider;
use crate::inference::types::batch::{
    BatchRequestRow, BatchStatus, CollectBatchInferenceResponse, PollBatchInferenceResponse,
    ProviderBatchInferenceOutput, ProviderBatchInferenceResponse,
};
use crate::inference::types::chat_completion_inference_params::{
    ChatCompletionInferenceParamsV2, warn_inference_parameter_not_supported,
};
use crate::inference::types::usage::raw_usage_entries_from_value;
use crate::inference::types::{
    ApiType, ContentBlockOutput, FlattenUnknown, ModelInferenceRequest,
    PeekableProviderInferenceResponseStream, ProviderInferenceResponse,
    ProviderInferenceResponseArgs, ProviderInferenceResponseStreamInner, Thought, Unknown, Usage,
};
use crate::inference::types::{
    FunctionType, Latency, ModelInferenceRequestJsonMode,
    batch::StartBatchProviderInferenceResponse,
};
use crate::model::{ModelProviderRequestInfo, ProviderInferenceRequest};
use tensorzero_inference_types::credential_validation::{
    e2e_skip_credential_validation, skip_credential_validation,
};

use crate::model_table::ProviderType;
use crate::providers::anthropic::{
    AnthropicStreamMessage, AnthropicToolChoice, anthropic_to_tensorzero_stream_message,
    handle_anthropic_error,
};
use crate::providers::gcp_vertex_gemini::{
    BatchConfig, GCPVertexBatchParams, GCPVertexBatchResponse, GCPVertexBatchResponseOutputInfo,
    GCPVertexGeminiBatchRequest, GCPVertexGeminiBatchRequestInputConfig,
    GCPVertexGeminiBatchRequestOutputConfig, GCPVertexGeminiGCSDestination,
    GCPVertexGeminiGCSSource, GCPVertexJobState, join_cloud_paths, location_subdomain_prefix,
    make_gcp_object_store,
};
use crate::tool::ToolCall;
use uuid::Uuid;

use super::anthropic::{
    AnthropicMessage, AnthropicMessagesConfig, AnthropicOutputConfig, AnthropicOutputFormat,
    AnthropicStopReason, AnthropicSystemBlock, AnthropicTool, build_anthropic_tools,
    collect_all_provider_tools,
};
use super::gcp_vertex_gemini::{GCPVertexCredentials, ShorthandUrl, parse_shorthand_url};
use super::helpers::{JsonlBatchFileInfo, convert_stream_error, parse_jsonl_batch_file};

/// Implements a subset of the GCP Vertex Gemini API as documented [here](https://cloud.google.com/vertex-ai/docs/reference/rest/v1/projects.locations.publishers.models/generateContent) for non-streaming
/// and [here](https://cloud.google.com/vertex-ai/docs/reference/rest/v1/projects.locations.publishers.models/streamGenerateContent) for streaming
const PROVIDER_NAME: &str = "GCP Vertex Anthropic";
pub const PROVIDER_TYPE: &str = "gcp_vertex_anthropic";

#[derive(ts_rs::TS, Debug, Serialize)]
#[ts(export)]
pub struct GCPVertexAnthropicProvider {
    model_id: String,
    request_url: String,
    streaming_request_url: String,
    audience: String,
    #[serde(skip)]
    credentials: GCPVertexCredentials,
    provider_tools: Vec<serde_json::Value>,
    batch_config: Option<BatchConfig>,
}

fn handle_gcp_error(
    provider_type: ProviderType,
    e: impl Display + Debug,
) -> Result<GCPVertexCredentials, Error> {
    if skip_credential_validation() {
        if e2e_skip_credential_validation() {
            tracing::warn!(
                "Failed to get GCP SDK credentials for a model provider of type `{provider_type}`, so the associated tests will likely fail: {e}",
            );
        }
        Ok(GCPVertexCredentials::None)
    } else {
        Err(Error::new(ErrorDetails::GCPCredentials {
            message: format!(
                "Failed to create GCP Vertex credentials from SDK: {}",
                DisplayOrDebugGateway::new(e)
            ),
        }))
    }
}

pub async fn make_gcp_sdk_credentials(
    provider_type: ProviderType,
) -> Result<GCPVertexCredentials, Error> {
    let creds_result = google_cloud_auth::credentials::Builder::default().build();

    let creds = match creds_result {
        Ok(creds) => creds,
        Err(e) => {
            return handle_gcp_error(provider_type, e);
        }
    };
    // Test that the credentials are valid by getting headers
    match creds.headers(http::Extensions::default()).await {
        Ok(_) => Ok(GCPVertexCredentials::Sdk(creds)),
        Err(e) => handle_gcp_error(provider_type, e),
    }
}

impl GCPVertexAnthropicProvider {
    // Constructs a provider from a shorthand string of the form:
    // * 'projects/<project_id>/locations/<location>/publishers/anthropic/models/XXX'
    // * 'projects/<project_id>/locations/<location>/endpoints/XXX'
    /// Constructor that takes pre-resolved credentials directly.
    /// Credential resolution from `ProviderTypeDefaultCredentials` lives in
    /// `crate::model::build_gcp_vertex_anthropic_provider` so this file can
    /// stay independent of core's credential infrastructure.
    ///
    /// `project_url_path` is *not* a full url - we append ':generateContent'
    /// or ':streamGenerateContent' to the path as needed.
    pub fn new_shorthand(
        project_url_path: String,
        credentials: GCPVertexCredentials,
    ) -> Result<Self, Error> {
        // We only support model urls with the publisher 'anthropic'
        let shorthand_url = parse_shorthand_url(&project_url_path, "anthropic")?;
        let (location, model_id) = match shorthand_url {
            ShorthandUrl::Publisher { location, model_id } => (location, model_id.to_string()),
            ShorthandUrl::Endpoint {
                location,
                endpoint_id,
            } => (location, format!("endpoints/{endpoint_id}")),
        };

        let location_prefix = location_subdomain_prefix(location);

        let request_url = format!(
            "https://{location_prefix}aiplatform.googleapis.com/v1/{project_url_path}:rawPredict"
        );
        let streaming_request_url = format!(
            "https://{location_prefix}aiplatform.googleapis.com/v1/{project_url_path}:streamRawPredict"
        );
        let audience = format!("https://{location_prefix}aiplatform.googleapis.com/");

        Ok(GCPVertexAnthropicProvider {
            model_id,
            request_url,
            streaming_request_url,
            audience,
            credentials,
            provider_tools: vec![],
            batch_config: None,
        })
    }

    pub fn new(
        model_id: String,
        location: String,
        project_id: String,
        credentials: GCPVertexCredentials,
        provider_tools: Vec<serde_json::Value>,
        batch_config: Option<BatchConfig>,
    ) -> Self {
        let location_prefix = location_subdomain_prefix(&location);

        let request_url = format!(
            "https://{location_prefix}aiplatform.googleapis.com/v1/projects/{project_id}/locations/{location}/publishers/anthropic/models/{model_id}:rawPredict"
        );
        let streaming_request_url = format!(
            "https://{location_prefix}aiplatform.googleapis.com/v1/projects/{project_id}/locations/{location}/publishers/anthropic/models/{model_id}:streamRawPredict"
        );
        let audience = format!("https://{location_prefix}aiplatform.googleapis.com/");

        GCPVertexAnthropicProvider {
            model_id,
            request_url,
            streaming_request_url,
            audience,
            credentials,
            provider_tools,
            batch_config,
        }
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn provider_tools(&self) -> &[serde_json::Value] {
        &self.provider_tools
    }
}

const ANTHROPIC_API_VERSION: &str = "vertex-2023-10-16";

impl InferenceProvider for GCPVertexAnthropicProvider {
    /// Anthropic non-streaming API request
    async fn infer<'a>(
        &'a self,
        ProviderInferenceRequest {
            request,
            provider_name,
            model_name,
            model_inference_id,
        }: ProviderInferenceRequest<'a>,
        http_client: &'a TensorzeroHttpClient,
        dynamic_api_keys: &'a InferenceCredentials,
        model_provider: &'a ModelProviderRequestInfo,
    ) -> Result<ProviderInferenceResponse, Error> {
        let all_provider_tools =
            collect_all_provider_tools(&self.provider_tools, request, model_name, provider_name);
        let request_body = serde_json::to_value(
            GCPVertexAnthropicRequestBody::new(self.model_id(), request, &all_provider_tools)
                .await?,
        )
        .map_err(|e| {
            Error::new(ErrorDetails::Serialization {
                message: format!(
                    "Error serializing GCP Vertex Anthropic request: {}",
                    DisplayOrDebugGateway::new(e)
                ),
            })
        })?;
        let auth_headers = self
            .credentials
            .get_auth_headers(&self.audience, dynamic_api_keys)
            .await
            .map_err(|e| e.log())?;
        let start_time = Instant::now();
        let builder = http_client.post(&self.request_url).headers(auth_headers);

        let (res, raw_request) = inject_extra_request_data_and_send(
            PROVIDER_TYPE,
            ApiType::ChatCompletions,
            &request.extra_body,
            &request.extra_headers,
            model_provider,
            model_name,
            request_body,
            builder,
        )
        .await?;
        let latency = Latency::NonStreaming {
            response_time: start_time.elapsed(),
        };

        let response_status = res.status();

        let raw_response = res.text().await.map_err(|e| {
            Error::new(ErrorDetails::InferenceServer {
                message: format!(
                    "Error parsing text response: {}",
                    DisplayOrDebugGateway::new(e)
                ),
                provider_type: PROVIDER_TYPE.to_string(),
                api_type: ApiType::ChatCompletions,
                raw_request: Some(raw_request.clone()),
                raw_response: None,
            })
        })?;

        if response_status.is_success() {
            let response = serde_json::from_str(&raw_response).map_err(|e| {
                Error::new(ErrorDetails::InferenceServer {
                    message: format!("Error parsing JSON response: {e}: {raw_response}"),
                    provider_type: PROVIDER_TYPE.to_string(),
                    api_type: ApiType::ChatCompletions,
                    raw_request: Some(raw_request.clone()),
                    raw_response: Some(raw_response.clone()),
                })
            })?;

            let response_with_latency = GCPVertexAnthropicResponseWithMetadata {
                response,
                raw_response,
                latency,
                raw_request,
                generic_request: request,
                model_name,
                provider_name,
                model_inference_id,
            };

            Ok(response_with_latency.try_into()?)
        } else {
            handle_anthropic_error(
                response_status,
                raw_request,
                raw_response,
                ApiType::ChatCompletions,
            )
        }
    }

    /// Anthropic streaming API request
    async fn infer_stream<'a>(
        &'a self,
        ProviderInferenceRequest {
            request,
            provider_name,
            model_name,
            model_inference_id,
        }: ProviderInferenceRequest<'a>,
        http_client: &'a TensorzeroHttpClient,
        dynamic_api_keys: &'a InferenceCredentials,
        model_provider: &'a ModelProviderRequestInfo,
    ) -> Result<(PeekableProviderInferenceResponseStream, String), Error> {
        let all_provider_tools =
            collect_all_provider_tools(&self.provider_tools, request, model_name, provider_name);
        let request_body = serde_json::to_value(
            GCPVertexAnthropicRequestBody::new(self.model_id(), request, &all_provider_tools)
                .await?,
        )
        .map_err(|e| {
            Error::new(ErrorDetails::Serialization {
                message: format!(
                    "Error serializing GCP Vertex Anthropic request: {}",
                    DisplayOrDebugGateway::new(e)
                ),
            })
        })?;
        let auth_headers = self
            .credentials
            .get_auth_headers(&self.audience, dynamic_api_keys)
            .await
            .map_err(|e| e.log())?;
        let start_time = Instant::now();
        let builder = http_client
            .post(&self.streaming_request_url)
            .headers(auth_headers);

        let (event_source, raw_request) = inject_extra_request_data_and_send_eventsource(
            PROVIDER_TYPE,
            ApiType::ChatCompletions,
            &request.extra_body,
            &request.extra_headers,
            model_provider,
            model_name,
            request_body,
            builder,
        )
        .await?;
        let stream = stream_anthropic(
            event_source,
            start_time,
            model_provider,
            model_name,
            provider_name,
            &raw_request,
            model_inference_id,
        )
        .peekable();
        Ok((stream, raw_request))
    }

    async fn start_batch_inference<'a>(
        &'a self,
        requests: &'a [ModelInferenceRequest<'_>],
        http_client: &'a TensorzeroHttpClient,
        dynamic_api_keys: &'a InferenceCredentials,
        model_provider: &'a ModelProviderRequestInfo,
        model_name: &'a str,
    ) -> Result<StartBatchProviderInferenceResponse, Error> {
        let Some(batch_config) = &self.batch_config else {
            return Err(ErrorDetails::Config {
                message: "Missing config section: `[provider_types.gcp_vertex_anthropic.batch]`"
                    .to_string(),
            }
            .into());
        };

        let auth_headers = self
            .credentials
            .get_auth_headers(&self.audience, dynamic_api_keys)
            .await
            .map_err(|e| e.log())?;

        let mut raw_requests = Vec::with_capacity(requests.len());
        let mut jsonl_data = Vec::new();
        for request in requests {
            let mut body =
                GCPVertexAnthropicRequestBody::new(self.model_id(), request, &self.provider_tools)
                    .await?;
            body.stream = None;
            let mut body = serde_json::to_value(body).map_err(|e| {
                Error::new(ErrorDetails::Serialization {
                    message: format!(
                        "Error serializing GCP Vertex Anthropic request: {}",
                        DisplayOrDebugGateway::new(e)
                    ),
                })
            })?;
            let extra_headers = inject_extra_request_data(
                &request.extra_body,
                &request.extra_headers,
                model_provider,
                model_name,
                &mut body,
            )?;
            if !extra_headers.is_empty() {
                return Err(ErrorDetails::InvalidRequest {
                    message: "`extra_headers` are not supported for GCP Vertex Anthropic batch inference: rows are sent in a file".to_string(),
                }
                .into());
            }
            let line = serde_json::to_string(&GCPVertexAnthropicBatchLine {
                custom_id: request.inference_id,
                request: body,
            })
            .map_err(|e| {
                Error::new(ErrorDetails::Serialization {
                    message: format!(
                        "Error serializing request: {}",
                        DisplayOrDebugGateway::new(e)
                    ),
                })
            })?;
            writeln!(jsonl_data, "{line}").map_err(|e| {
                Error::new(ErrorDetails::Serialization {
                    message: format!("Error writing to JSONL: {}", DisplayOrDebugGateway::new(e)),
                })
            })?;
            raw_requests.push(line);
        }

        let batch_id = Uuid::now_v7();
        let input_source_url = join_cloud_paths(
            &batch_config.input_uri_prefix,
            &format!("tensorzero-batch-input-{batch_id}.jsonl"),
        );

        // The same credentials write to Google Cloud Storage and call the Vertex API.
        let store_and_path =
            make_gcp_object_store(&input_source_url, &self.credentials, dynamic_api_keys).await?;
        store_and_path
            .store
            .put(&store_and_path.path, jsonl_data.into())
            .await
            .map_err(|e| {
                Error::new(ErrorDetails::Serialization {
                    message: format!(
                        "Error uploading JSONL to object store: {}",
                        DisplayOrDebugGateway::new(e)
                    ),
                })
            })?;

        let request_body = GCPVertexGeminiBatchRequest {
            display_name: format!("tensorzero-batch-{batch_id}"),
            model: format!("publishers/anthropic/models/{}", self.model_id),
            input_config: GCPVertexGeminiBatchRequestInputConfig::Jsonl {
                gcs_source: GCPVertexGeminiGCSSource {
                    uris: input_source_url,
                },
            },
            output_config: GCPVertexGeminiBatchRequestOutputConfig::Jsonl {
                gcs_destination: GCPVertexGeminiGCSDestination {
                    output_uri_prefix: join_cloud_paths(
                        &batch_config.output_uri_prefix,
                        &format!("tensorzero-batch-output-{batch_id}"),
                    ),
                },
            },
        };
        let raw_request = serde_json::to_string(&request_body).map_err(|e| {
            Error::new(ErrorDetails::Serialization {
                message: format!(
                    "Error serializing request: {}",
                    DisplayOrDebugGateway::new(e)
                ),
            })
        })?;

        let res = http_client
            .post(batch_config.batch_request_url.clone())
            .headers(auth_headers)
            .body(raw_request.clone())
            .header(http::header::CONTENT_TYPE, "application/json")
            .send()
            .await
            .map_err(|e| {
                Error::new(ErrorDetails::InferenceClient {
                    status_code: e.status(),
                    message: format!("Error sending request: {}", DisplayOrDebugGateway::new(e)),
                    provider_type: PROVIDER_TYPE.to_string(),
                    api_type: ApiType::ChatCompletions,
                    raw_request: Some(raw_request.clone()),
                    raw_response: None,
                })
            })?;
        let raw_response = read_batch_job_response(res, &raw_request).await?;
        let response = parse_batch_job_response(&raw_request, &raw_response)?;

        let batch_params = GCPVertexBatchParams {
            job_url_suffix: response.name,
        };
        Ok(StartBatchProviderInferenceResponse {
            batch_id,
            batch_params: serde_json::to_value(batch_params).map_err(|e| {
                Error::new(ErrorDetails::Serialization {
                    message: format!(
                        "Error serializing batch params: {}",
                        DisplayOrDebugGateway::new(e)
                    ),
                })
            })?,
            raw_requests,
            raw_request,
            raw_response,
            status: BatchStatus::Pending,
            errors: Vec::new(),
        })
    }

    async fn poll_batch_inference<'a>(
        &'a self,
        batch_request: &'a BatchRequestRow<'a>,
        http_client: &'a TensorzeroHttpClient,
        dynamic_api_keys: &'a InferenceCredentials,
    ) -> Result<PollBatchInferenceResponse, Error> {
        let Some(batch_config) = &self.batch_config else {
            return Err(ErrorDetails::Config {
                message: "Missing config section: `[provider_types.gcp_vertex_anthropic.batch]`"
                    .to_string(),
            }
            .into());
        };

        let auth_headers = self
            .credentials
            .get_auth_headers(&self.audience, dynamic_api_keys)
            .await
            .map_err(|e| e.log())?;

        let batch_params: GCPVertexBatchParams = serde_json::from_value(
            batch_request.batch_params.clone().into_owned(),
        )
        .map_err(|e| {
            Error::new(ErrorDetails::Serialization {
                message: format!(
                    "Error deserializing batch params: {}",
                    DisplayOrDebugGateway::new(e)
                ),
            })
        })?;
        let raw_request = batch_config.job_url(&batch_params.job_url_suffix);

        let res = http_client
            .get(raw_request.clone())
            .headers(auth_headers)
            .send()
            .await
            .map_err(|e| {
                Error::new(ErrorDetails::InferenceClient {
                    status_code: e.status(),
                    message: format!("Error sending request: {}", DisplayOrDebugGateway::new(e)),
                    provider_type: PROVIDER_TYPE.to_string(),
                    api_type: ApiType::ChatCompletions,
                    raw_request: Some(raw_request.clone()),
                    raw_response: None,
                })
            })?;
        let raw_response = read_batch_job_response(res, &raw_request).await?;
        let response = parse_batch_job_response(&raw_request, &raw_response)?;

        match response.state {
            GCPVertexJobState::Pending
            | GCPVertexJobState::Running
            | GCPVertexJobState::Queued
            | GCPVertexJobState::Paused
            | GCPVertexJobState::Updating
            | GCPVertexJobState::Unspecified => Ok(PollBatchInferenceResponse::Pending {
                raw_request,
                raw_response,
            }),
            GCPVertexJobState::Succeeded | GCPVertexJobState::PartiallySucceeded => {
                if response.output_info.is_none() {
                    return Err(missing_output_info_error(
                        &response,
                        raw_request,
                        raw_response,
                    ));
                }
                Ok(PollBatchInferenceResponse::Ready {
                    raw_request,
                    raw_response,
                })
            }
            GCPVertexJobState::Failed
            | GCPVertexJobState::Cancelling
            | GCPVertexJobState::Expired
            | GCPVertexJobState::Cancelled
            | GCPVertexJobState::Unknown => Ok(PollBatchInferenceResponse::Failed {
                raw_request,
                raw_response,
            }),
        }
    }

    async fn collect_batch_inference<'a>(
        &'a self,
        batch_request: &'a BatchRequestRow<'a>,
        raw_request: String,
        raw_response: String,
        _http_client: &'a TensorzeroHttpClient,
        dynamic_api_keys: &'a InferenceCredentials,
    ) -> Result<CollectBatchInferenceResponse, Error> {
        let response = parse_batch_job_response(&raw_request, &raw_response)?;
        let Some(GCPVertexBatchResponseOutputInfo::Gcs {
            gcs_output_directory,
        }) = response.output_info
        else {
            return Err(missing_output_info_error(
                &response,
                raw_request,
                raw_response,
            ));
        };
        // Vertex writes the results to `predictions.jsonl` in the job's output directory.
        let store_and_path = make_gcp_object_store(
            &join_cloud_paths(&gcs_output_directory, "predictions.jsonl"),
            &self.credentials,
            dynamic_api_keys,
        )
        .await?;
        let data = store_and_path
            .store
            .get(&store_and_path.path)
            .await
            .map_err(|e| {
                Error::new(ErrorDetails::InternalError {
                    message: format!("Failed to get GCS object: {e}"),
                })
            })?
            .bytes()
            .await;
        if let Ok(bytes) = &data
            && let Some(reason) = no_successful_row_reason(bytes)
        {
            // Constructing the error logs it; the batch itself is stored as failed.
            let _ = Error::new(ErrorDetails::InferenceServer {
                message: format!(
                    "GCP Vertex Anthropic batch has no successful rows in {}: {reason}",
                    store_and_path.path
                ),
                raw_request: Some(raw_request.clone()),
                raw_response: Some(raw_response.clone()),
                provider_type: PROVIDER_TYPE.to_string(),
                api_type: ApiType::ChatCompletions,
            });
            return Ok(CollectBatchInferenceResponse::Failed {
                raw_request,
                raw_response,
            });
        }
        let batch_response: ProviderBatchInferenceResponse =
            parse_jsonl_batch_file::<GCPVertexAnthropicBatchResponseLine, _>(
                data,
                JsonlBatchFileInfo {
                    provider_type: PROVIDER_TYPE.to_string(),
                    raw_request,
                    raw_response,
                    file_id: store_and_path.path.to_string(),
                },
                ApiType::ChatCompletions,
                |line| {
                    make_provider_batch_inference_output(
                        line,
                        &batch_request.model_name,
                        &batch_request.model_provider_name,
                    )
                },
            )
            .await?;
        Ok(CollectBatchInferenceResponse::Completed(batch_response))
    }
}

fn missing_output_info_error(
    response: &GCPVertexBatchResponse,
    raw_request: String,
    raw_response: String,
) -> Error {
    Error::new(ErrorDetails::InferenceServer {
        message: format!(
            "GCP Vertex Anthropic batch job has no output info in state {:?}",
            response.state
        ),
        raw_request: Some(raw_request),
        raw_response: Some(raw_response),
        provider_type: PROVIDER_TYPE.to_string(),
        api_type: ApiType::ChatCompletions,
    })
}

/// One line of the JSONL input file for a Vertex Anthropic batch prediction job.
#[derive(Serialize)]
struct GCPVertexAnthropicBatchLine {
    custom_id: Uuid,
    request: serde_json::Value,
}

/// One line of the JSONL output file. A failed row has a non-empty `status` holding the error
/// and an empty `response` object.
#[derive(Deserialize)]
struct GCPVertexAnthropicBatchResponseLine {
    custom_id: String,
    #[serde(default)]
    status: String,
    response: Box<RawValue>,
}

/// Vertex reports a job as succeeded even when every row failed, so the rows decide.
/// Returns `None` when at least one row succeeded, otherwise the reason to report.
fn no_successful_row_reason(bytes: &[u8]) -> Option<String> {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return Some("results file is not valid UTF-8".to_string());
    };
    let mut first_failure = None;
    for line in text.lines() {
        let Ok(row) = serde_json::from_str::<GCPVertexAnthropicBatchResponseLine>(line) else {
            continue;
        };
        if row.status.is_empty() {
            return None;
        }
        first_failure.get_or_insert(row.status);
    }
    Some(first_failure.map_or_else(
        || "no row in the results file could be parsed".to_string(),
        |status| format!("first row status: {status}"),
    ))
}

fn make_provider_batch_inference_output(
    line: GCPVertexAnthropicBatchResponseLine,
    model_name: &str,
    provider_name: &str,
) -> Result<ProviderBatchInferenceOutput, Error> {
    let raw_response = line.response.get().to_string();
    if !line.status.is_empty() {
        return Err(Error::new(ErrorDetails::InferenceServer {
            message: format!(
                "GCP Vertex Anthropic batch row `{}` failed: {}",
                line.custom_id, line.status
            ),
            raw_request: None,
            raw_response: Some(raw_response),
            provider_type: PROVIDER_TYPE.to_string(),
            api_type: ApiType::ChatCompletions,
        }));
    }
    let id = Uuid::parse_str(&line.custom_id).map_err(|e| {
        Error::new(ErrorDetails::InternalError {
            message: format!("Invalid inference ID `{}`: {e}", line.custom_id),
        })
    })?;
    let response: GCPVertexAnthropicResponse =
        serde_json::from_str(&raw_response).map_err(|e| {
            Error::new(ErrorDetails::InferenceServer {
                message: format!("Error deserializing batch response: {e}"),
                raw_request: None,
                raw_response: Some(raw_response.clone()),
                provider_type: PROVIDER_TYPE.to_string(),
                api_type: ApiType::ChatCompletions,
            })
        })?;
    let output = response
        .content
        .into_iter()
        .map(|block| convert_to_output(model_name, provider_name, block))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ProviderBatchInferenceOutput {
        id,
        output,
        raw_response,
        usage: response.usage.into_usage(),
        finish_reason: response
            .stop_reason
            .map(AnthropicStopReason::into_finish_reason),
    })
}

async fn read_batch_job_response(
    res: TensorzeroResponseWrapper,
    raw_request: &str,
) -> Result<String, Error> {
    let status = res.status();
    let raw_response = res.text().await.map_err(|e| {
        Error::new(ErrorDetails::InferenceServer {
            message: format!(
                "Error reading batch job response: {}",
                DisplayOrDebugGateway::new(e)
            ),
            raw_request: Some(raw_request.to_string()),
            raw_response: None,
            provider_type: PROVIDER_TYPE.to_string(),
            api_type: ApiType::ChatCompletions,
        })
    })?;
    if status.is_success() {
        return Ok(raw_response);
    }
    if status.is_client_error() {
        return Err(Error::new(ErrorDetails::InferenceClient {
            message: raw_response.clone(),
            status_code: Some(status),
            raw_request: Some(raw_request.to_string()),
            raw_response: Some(raw_response),
            provider_type: PROVIDER_TYPE.to_string(),
            api_type: ApiType::ChatCompletions,
        }));
    }
    Err(Error::new(ErrorDetails::InferenceServer {
        message: raw_response.clone(),
        raw_request: Some(raw_request.to_string()),
        raw_response: Some(raw_response),
        provider_type: PROVIDER_TYPE.to_string(),
        api_type: ApiType::ChatCompletions,
    }))
}

fn parse_batch_job_response(
    raw_request: &str,
    raw_response: &str,
) -> Result<GCPVertexBatchResponse, Error> {
    serde_json::from_str(raw_response).map_err(|e| {
        Error::new(ErrorDetails::InferenceServer {
            message: format!("Error parsing JSON response: {e}: {raw_response}"),
            raw_request: Some(raw_request.to_string()),
            raw_response: Some(raw_response.to_string()),
            provider_type: PROVIDER_TYPE.to_string(),
            api_type: ApiType::ChatCompletions,
        })
    })
}

/// Maps events from Anthropic into the TensorZero format
/// Modified from the example [here](https://github.com/64bit/async-openai/blob/5c9c817b095e3bacb2b6c9804864cdf8b15c795e/async-openai/src/client.rs#L433)
/// At a high level, this function is handling low-level EventSource details and mapping the objects returned by Anthropic into our `InferenceResultChunk` type
fn stream_anthropic(
    mut event_source: TensorZeroEventSource,
    start_time: Instant,
    model_provider: &ModelProviderRequestInfo,
    model_name: &str,
    provider_name: &str,
    raw_request: &str,
    model_inference_id: Uuid,
) -> ProviderInferenceResponseStreamInner {
    let raw_request = raw_request.to_string();
    let discard_unknown_chunks = model_provider.discard_unknown_chunks;
    let model_name = model_name.to_string();
    let provider_name = provider_name.to_string();
    Box::pin(async_stream::stream! {
        // Track tool state per content block index for robust handling of interleaved blocks
        let mut tool_state: std::collections::HashMap<u32, (String, String)> = std::collections::HashMap::new();
        while let Some(ev) = event_source.next().await {
            match ev {
                Err(e) => {
                    yield Err(convert_stream_error(raw_request.clone(), PROVIDER_TYPE.to_string(), ApiType::ChatCompletions, *e, None).await);
                }
                Ok(event) => match event {
                    Event::Open => continue,
                    Event::Message(message) => {
                        let data: Result<AnthropicStreamMessage, Error> =
                            serde_json::from_str(&message.data).map_err(|e| Error::new(ErrorDetails::InferenceServer {
                                message: format!(
                                    "Error parsing message: {}, Data: {}",
                                    e, message.data
                                ),
                                provider_type: PROVIDER_TYPE.to_string(),
                                api_type: ApiType::ChatCompletions,
                                raw_request: Some(raw_request.clone()),
                                raw_response: None,
                            }));
                        // Anthropic streaming API docs specify that this is the last message
                        if let Ok(AnthropicStreamMessage::MessageStop) = data {
                            break;
                        }

                        let response = data.and_then(|data| {
                            anthropic_to_tensorzero_stream_message(
                                message.data,
                                data,
                                start_time.elapsed(),
                                &mut tool_state,
                                discard_unknown_chunks,
                                &model_name,
                                &provider_name,
                                PROVIDER_TYPE,
                                model_inference_id,
                            )
                        });

                        match response {
                            Ok(None) => {},
                            Ok(Some(stream_message)) => yield Ok(stream_message),
                            Err(e) => yield Err(e),
                        }
                    }
                },
            }
        }
    })
}

#[derive(Debug, PartialEq, Serialize)]
#[serde(untagged)]
enum GCPVertexAnthropicThinkingConfig {
    Enabled {
        r#type: &'static str,
        budget_tokens: i32,
    },
    Adaptive {
        r#type: &'static str,
    },
}

#[derive(Debug, Default, PartialEq, Serialize)]
struct GCPVertexAnthropicRequestBody<'a> {
    anthropic_version: &'static str,
    messages: Vec<AnthropicMessage<'a>>,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_config: Option<AnthropicOutputConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    // This is the system message
    system: Option<Vec<AnthropicSystemBlock<'a>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking: Option<GCPVertexAnthropicThinkingConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_sequences: Option<Cow<'a, [String]>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<AnthropicToolChoice<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<AnthropicTool<'a>>>,
}

fn apply_inference_params(
    request: &mut GCPVertexAnthropicRequestBody,
    inference_params: &ChatCompletionInferenceParamsV2,
) -> Result<(), Error> {
    let ChatCompletionInferenceParamsV2 {
        reasoning_effort,
        service_tier,
        thinking_budget_tokens,
        verbosity,
    } = inference_params;

    if reasoning_effort.is_some() && thinking_budget_tokens.is_some() {
        return Err(ErrorDetails::InvalidRequest {
            message: "Cannot specify both `reasoning_effort` and `thinking_budget_tokens` for GCP Vertex Anthropic. Use `reasoning_effort` for adaptive thinking or `thinking_budget_tokens` for manual thinking.".to_string(),
        }
        .into());
    }

    if let Some(effort) = reasoning_effort {
        request.thinking = Some(GCPVertexAnthropicThinkingConfig::Adaptive { r#type: "adaptive" });
        match &mut request.output_config {
            Some(config) => config.effort = Some(effort.clone()),
            None => {
                request.output_config = Some(AnthropicOutputConfig {
                    format: None,
                    effort: Some(effort.clone()),
                });
            }
        }
    }

    if let Some(budget_tokens) = thinking_budget_tokens {
        request.thinking = Some(GCPVertexAnthropicThinkingConfig::Enabled {
            r#type: "enabled",
            budget_tokens: *budget_tokens,
        });
    }

    if service_tier.is_some() {
        warn_inference_parameter_not_supported(PROVIDER_NAME, "service_tier", None);
    }

    if verbosity.is_some() {
        warn_inference_parameter_not_supported(PROVIDER_NAME, "verbosity", None);
    }

    Ok(())
}

impl<'a> GCPVertexAnthropicRequestBody<'a> {
    async fn new(
        model_id: &'a str,
        request: &'a ModelInferenceRequest<'_>,
        provider_tools: &'a [serde_json::Value],
    ) -> Result<GCPVertexAnthropicRequestBody<'a>, Error> {
        if request.messages.is_empty() {
            return Err(ErrorDetails::InvalidRequest {
                message: "Anthropic requires at least one message".to_string(),
            }
            .into());
        }
        let messages_config = AnthropicMessagesConfig {
            fetch_and_encode_input_files_before_inference: request
                .fetch_and_encode_input_files_before_inference,
        };
        // We use the content block form rather than string so people can use
        // extra_body for cache control.
        let system = request
            .system
            .as_deref()
            .map(|text| vec![AnthropicSystemBlock::Text { text }]);
        let messages: Vec<AnthropicMessage> =
            try_join_all(request.messages.iter().map(|m| {
                AnthropicMessage::from_request_message(m, messages_config, PROVIDER_TYPE)
            }))
            .await?
            .into_iter()
            .collect::<Vec<_>>();
        warn_gcp_vertex_anthropic_json_mode(request.json_mode, &request.function_type);

        // GCP Vertex Anthropic doesn't support strict mode for tools
        let tools = build_anthropic_tools(request.tool_config.as_ref(), provider_tools, false)?;

        // `tool_choice` should only be set if tools are set and non-empty
        let tool_choice: Option<AnthropicToolChoice> = tools
            .as_ref()
            .filter(|t| !t.is_empty())
            .and(request.tool_config.as_ref())
            .and_then(|c| c.as_ref().try_into().ok());

        let max_tokens = match request.max_tokens {
            Some(max_tokens) => Ok(max_tokens),
            None => get_default_max_tokens(model_id),
        }?;

        // NOTE: Anthropic does not support seed
        let mut gcp_vertex_anthropic_request = GCPVertexAnthropicRequestBody {
            anthropic_version: ANTHROPIC_API_VERSION,
            messages,
            max_tokens,
            stream: Some(request.stream),
            output_config: match request.json_mode {
                ModelInferenceRequestJsonMode::Strict => {
                    request.output_schema.map(|schema| AnthropicOutputConfig {
                        format: Some(AnthropicOutputFormat::JsonSchema {
                            schema: schema.clone(),
                        }),
                        effort: None,
                    })
                }
                ModelInferenceRequestJsonMode::On | ModelInferenceRequestJsonMode::Off => None,
            },
            system,
            temperature: request.temperature,
            thinking: None,
            top_p: request.top_p,
            stop_sequences: request.borrow_stop_sequences(),
            tool_choice,
            tools,
        };

        apply_inference_params(
            &mut gcp_vertex_anthropic_request,
            &request.inference_params_v2,
        )?;

        Ok(gcp_vertex_anthropic_request)
    }
}

/// Returns the default max_tokens for a given GCP Anthropic model name, or an error if unknown.
///
/// GCP Anthropic requires that the user provides `max_tokens`, but the value depends on the model.
/// We maintain a library of known maximum values, and ask the user to hardcode it if it's unknown.
fn get_default_max_tokens(model_id: &str) -> Result<u32, Error> {
    if model_id.starts_with("claude-3-haiku@") {
        // GCP docs say 8k but that causes `max_tokens: XXX > 8192, which is the maximum allowed number of output tokens for claude-3-haiku-20250219`
        Ok(4_096)
    } else if model_id.starts_with("claude-3-5-haiku@")
        || model_id.starts_with("claude-3-5-sonnet@")
        || model_id.starts_with("claude-3-5-sonnet-v2@")
    {
        Ok(8_192)
    } else if model_id.starts_with("claude-3-7-sonnet@") {
        // GCP docs say 128k but that causes `max_tokens: XXX > 64000, which is the maximum allowed number of output tokens for claude-3-7-sonnet-20250219`
        Ok(64_000)
    } else if model_id.starts_with("claude-sonnet-4@")
        || model_id.starts_with("claude-haiku-4-5@")
        || model_id.starts_with("claude-sonnet-4-5@")
        || model_id.starts_with("claude-sonnet-4-6@")
        || model_id.starts_with("claude-opus-4-5@")
    {
        Ok(64_000)
    } else if model_id.starts_with("claude-opus-4-6@") {
        Ok(128_000)
    } else if model_id.starts_with("claude-opus-4@") || model_id.starts_with("claude-opus-4-1@") {
        Ok(32_000)
    } else {
        Err(Error::new(ErrorDetails::InferenceClient {
            message: format!(
                "The TensorZero Gateway doesn't know the output token limit for `{model_id}` and GCP Vertex AI Anthropic requires you to provide a `max_tokens` value. Please set `max_tokens` in your configuration or inference request."
            ),
            status_code: None,
            provider_type: PROVIDER_TYPE.into(),
            api_type: ApiType::ChatCompletions,
            raw_request: None,
            raw_response: None,
        }))
    }
}

/// Warn if json_mode is on, since GCP Vertex Anthropic has no JSON mode. `strict` uses structured outputs.
fn warn_gcp_vertex_anthropic_json_mode(
    json_mode: ModelInferenceRequestJsonMode,
    function_type: &FunctionType,
) {
    if !matches!(function_type, FunctionType::Json) {
        return;
    }
    match json_mode {
        ModelInferenceRequestJsonMode::On => {
            tracing::warn!(
                "GCP Vertex Anthropic does not support JSON mode. \
                The model will be asked to produce JSON but output is not guaranteed to be valid JSON. \
                For guaranteed JSON output, use `json_mode = \"strict\"`."
            );
        }
        ModelInferenceRequestJsonMode::Strict | ModelInferenceRequestJsonMode::Off => {}
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, TensorZeroDeserialize)]
#[serde(rename_all = "snake_case")]
#[serde(tag = "type")]
pub enum GCPVertexAnthropicContentBlock {
    Text {
        text: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    Thinking {
        thinking: String,
        signature: String,
    },
    RedactedThinking {
        data: String,
    },
}

fn convert_to_output(
    model_name: &str,
    provider_name: &str,
    block: FlattenUnknown<'static, GCPVertexAnthropicContentBlock>,
) -> Result<ContentBlockOutput, Error> {
    match block {
        FlattenUnknown::Normal(GCPVertexAnthropicContentBlock::Text { text }) => Ok(text.into()),
        FlattenUnknown::Normal(GCPVertexAnthropicContentBlock::ToolUse { id, name, input }) => {
            Ok(ContentBlockOutput::ToolCall(ToolCall {
                id,
                name,
                arguments: serde_json::to_string(&input).map_err(|e| {
                    Error::new(ErrorDetails::Serialization {
                        message: format!(
                            "Error parsing input for tool call: {}",
                            DisplayOrDebugGateway::new(e)
                        ),
                    })
                })?,
            }))
        }
        FlattenUnknown::Normal(GCPVertexAnthropicContentBlock::Thinking {
            thinking,
            signature,
        }) => Ok(ContentBlockOutput::Thought(Thought {
            text: Some(thinking),
            signature: Some(signature),
            summary: None,
            provider_type: Some(PROVIDER_TYPE.to_string()),
            extra_data: None,
        })),
        FlattenUnknown::Normal(GCPVertexAnthropicContentBlock::RedactedThinking { data }) => {
            Ok(ContentBlockOutput::Thought(Thought {
                text: None,
                signature: Some(data),
                summary: None,
                provider_type: Some(PROVIDER_TYPE.to_string()),
                extra_data: None,
            }))
        }
        FlattenUnknown::Unknown(obj) => Ok(ContentBlockOutput::Unknown(Unknown {
            data: obj.into_owned(),
            model_name: Some(model_name.to_string()),
            provider_name: Some(provider_name.to_string()),
        })),
    }
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct GCPVertexAnthropicUsage {
    #[serde(default)]
    input_tokens: Option<u32>,
    #[serde(default)]
    output_tokens: Option<u32>,
    /// Number of input tokens used to create a new cache entry
    #[serde(default)]
    cache_creation_input_tokens: Option<u32>,
    /// Number of input tokens read from cache
    #[serde(default)]
    cache_read_input_tokens: Option<u32>,
}

impl GCPVertexAnthropicUsage {
    fn into_usage(self) -> Usage {
        // GCP Vertex Anthropic reports cache tokens separately from input_tokens.
        // We need to add them back to get the total input token count.
        let total_input_tokens = match (
            self.input_tokens,
            self.cache_creation_input_tokens,
            self.cache_read_input_tokens,
        ) {
            (None, None, None) => None,
            _ => Some(
                self.input_tokens.unwrap_or(0)
                    + self.cache_creation_input_tokens.unwrap_or(0)
                    + self.cache_read_input_tokens.unwrap_or(0),
            ),
        };

        Usage {
            input_tokens: total_input_tokens,
            output_tokens: self.output_tokens,
            provider_cache_read_input_tokens: self.cache_read_input_tokens,
            provider_cache_write_input_tokens: self.cache_creation_input_tokens,
            cost: None,
        }
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
struct GCPVertexAnthropicResponse {
    id: String,
    r#type: String, // this is always "message"
    role: String,   // this is always "assistant"
    content: Vec<FlattenUnknown<'static, GCPVertexAnthropicContentBlock>>,
    model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_reason: Option<AnthropicStopReason>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_sequence: Option<String>,
    usage: GCPVertexAnthropicUsage,
}

#[derive(Debug)]
#[cfg_attr(any(feature = "e2e_tests", test), derive(PartialEq))]
struct GCPVertexAnthropicResponseWithMetadata<'a> {
    response: GCPVertexAnthropicResponse,
    raw_response: String,
    latency: Latency,
    raw_request: String,
    generic_request: &'a ModelInferenceRequest<'a>,
    model_name: &'a str,
    provider_name: &'a str,
    model_inference_id: Uuid,
}

impl<'a> TryFrom<GCPVertexAnthropicResponseWithMetadata<'a>> for ProviderInferenceResponse {
    type Error = Error;
    fn try_from(value: GCPVertexAnthropicResponseWithMetadata<'a>) -> Result<Self, Self::Error> {
        let GCPVertexAnthropicResponseWithMetadata {
            response,
            raw_response,
            latency,
            raw_request,
            generic_request,
            model_name,
            provider_name,
            model_inference_id,
        } = value;

        let content: Vec<ContentBlockOutput> = response
            .content
            .into_iter()
            .map(|block| convert_to_output(model_name, provider_name, block))
            .collect::<Result<Vec<_>, _>>()?;

        let raw_usage = gcp_vertex_anthropic_usage_from_raw_response(&raw_response).map(|usage| {
            raw_usage_entries_from_value(
                model_inference_id,
                PROVIDER_TYPE,
                ApiType::ChatCompletions,
                usage,
            )
        });
        let usage = response.usage.into_usage();
        let system = generic_request.system.clone();
        let input_messages = generic_request.messages.clone();
        Ok(ProviderInferenceResponse::new(
            ProviderInferenceResponseArgs {
                id: model_inference_id,
                output: content,
                system,
                input_messages,
                raw_request,
                raw_response,
                usage,
                raw_usage,
                relay_raw_response: None,
                provider_latency: latency,
                finish_reason: response
                    .stop_reason
                    .map(AnthropicStopReason::into_finish_reason),
            },
        ))
    }
}

fn gcp_vertex_anthropic_usage_from_raw_response(raw_response: &str) -> Option<serde_json::Value> {
    serde_json::from_str::<serde_json::Value>(raw_response)
        .ok()
        .and_then(|value| value.get("usage").filter(|v| !v.is_null()).cloned())
}

#[cfg(test)]
mod tests {
    use crate::inference::types::FlattenUnknown;
    use std::borrow::Cow;

    use super::*;

    use serde_json::{Value, json};
    use std::time::Duration;
    use uuid::Uuid;

    use crate::inference::types::{
        ContentBlock, FunctionType, ModelInferenceRequestJsonMode, RequestMessage, Role,
    };
    use crate::providers::anthropic::{AnthropicFunctionTool, AnthropicMessageContent};
    use crate::providers::test_helpers::{WEATHER_PROVIDER_TOOL_CONFIG, WEATHER_TOOL};
    use crate::tool::ToolResult;
    use tensorzero_inference_types::FunctionToolDef;

    fn parse_usage_info(usage_info: &Value) -> GCPVertexAnthropicUsage {
        serde_json::from_value(usage_info.clone()).unwrap_or_default()
    }

    #[tokio::test]
    async fn test_from_tool() {
        let parameters = json!({
            "type": "object",
            "properties": {
                "location": {"type": "string"},
                "unit": {"type": "string"}
            },
            "required": ["location", "unit"]
        });
        let tool = FunctionToolDef {
            name: "test".to_string(),
            description: "test".to_string(),
            parameters: parameters.clone(),
            strict: false,
        };
        let anthropic_tool: AnthropicFunctionTool = AnthropicFunctionTool::new(&tool, false);
        assert_eq!(
            anthropic_tool,
            AnthropicFunctionTool {
                name: "test",
                description: Some("test"),
                input_schema: &parameters,
                strict: None,
            }
        );
    }

    #[tokio::test]
    async fn test_try_from_content_block() {
        let text_content_block = "test".to_string().into();
        let message_config = AnthropicMessagesConfig {
            fetch_and_encode_input_files_before_inference: false,
        };
        let anthropic_content_block = AnthropicMessageContent::from_content_block(
            &text_content_block,
            message_config,
            PROVIDER_TYPE,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(
            anthropic_content_block,
            FlattenUnknown::Normal(AnthropicMessageContent::Text { text: "test" })
        );

        let tool_call_content_block = ContentBlock::ToolCall(ToolCall {
            id: "test_id".to_string(),
            name: "test_name".to_string(),
            arguments: serde_json::to_string(&json!({"type": "string"})).unwrap(),
        });
        let anthropic_content_block = AnthropicMessageContent::from_content_block(
            &tool_call_content_block,
            message_config,
            PROVIDER_TYPE,
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(
            anthropic_content_block,
            FlattenUnknown::Normal(AnthropicMessageContent::ToolUse {
                id: "test_id",
                name: "test_name",
                input: json!({"type": "string"})
            })
        );
    }

    #[tokio::test]
    async fn test_initialize_anthropic_request_body() {
        // Test Case 1: Empty message list
        let inference_request = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            messages: vec![],
            system: None,
            tool_config: None,
            temperature: None,
            max_tokens: None,
            seed: None,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            stream: false,
            json_mode: ModelInferenceRequestJsonMode::Off,
            function_type: FunctionType::Chat,
            output_schema: None,
            extra_body: Default::default(),
            ..Default::default()
        };
        let anthropic_request_body =
            GCPVertexAnthropicRequestBody::new("claude-opus-4@20250514", &inference_request, &[])
                .await;
        let error = anthropic_request_body.unwrap_err();
        let details = error.get_details();
        assert_eq!(
            *details,
            ErrorDetails::InvalidRequest {
                message: "Anthropic requires at least one message".to_string(),
            }
        );

        // Test Case 2: Messages with System message
        let messages = vec![
            RequestMessage {
                role: Role::User,
                content: vec!["test_user".to_string().into()],
            },
            RequestMessage {
                role: Role::Assistant,
                content: vec!["test_assistant".to_string().into()],
            },
        ];
        let inference_request = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            messages: messages.clone(),
            system: Some("test_system".to_string()),
            tool_config: None,
            temperature: None,
            max_tokens: None,
            seed: None,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            stream: false,
            json_mode: ModelInferenceRequestJsonMode::Off,
            function_type: FunctionType::Chat,
            output_schema: None,
            extra_body: Default::default(),
            ..Default::default()
        };
        let message_config = AnthropicMessagesConfig {
            fetch_and_encode_input_files_before_inference: false,
        };
        let anthropic_request_body =
            GCPVertexAnthropicRequestBody::new("claude-opus-4@20250514", &inference_request, &[])
                .await;
        assert!(anthropic_request_body.is_ok());
        assert_eq!(
            anthropic_request_body.unwrap(),
            GCPVertexAnthropicRequestBody {
                anthropic_version: ANTHROPIC_API_VERSION,
                messages: vec![
                    AnthropicMessage::from_request_message(
                        &messages[0],
                        message_config,
                        PROVIDER_TYPE
                    )
                    .await
                    .unwrap(),
                    AnthropicMessage::from_request_message(
                        &messages[1],
                        message_config,
                        PROVIDER_TYPE
                    )
                    .await
                    .unwrap(),
                ],
                max_tokens: 32_000,
                stream: Some(false),
                system: Some(vec![AnthropicSystemBlock::Text {
                    text: "test_system"
                }]),
                ..Default::default()
            }
        );

        // Test case 3: Messages with system message that require consolidation
        // also some of the optional fields are tested
        let messages = vec![
            RequestMessage {
                role: Role::User,
                content: vec!["test_user".to_string().into()],
            },
            RequestMessage {
                role: Role::User,
                content: vec!["test_user2".to_string().into()],
            },
            RequestMessage {
                role: Role::Assistant,
                content: vec!["test_assistant".to_string().into()],
            },
        ];
        let inference_request = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            messages: messages.clone(),
            system: Some("test_system".to_string()),
            tool_config: None,
            temperature: Some(0.5),
            top_p: Some(0.9),
            presence_penalty: None,
            frequency_penalty: None,
            max_tokens: Some(100),
            seed: None,
            stream: true,
            json_mode: ModelInferenceRequestJsonMode::On,
            function_type: FunctionType::Chat,
            output_schema: None,
            extra_body: Default::default(),
            ..Default::default()
        };
        let anthropic_request_body =
            GCPVertexAnthropicRequestBody::new("claude-opus-4@20250514", &inference_request, &[])
                .await;
        let message_config = AnthropicMessagesConfig {
            fetch_and_encode_input_files_before_inference: false,
        };
        assert!(anthropic_request_body.is_ok());
        assert_eq!(
            anthropic_request_body.unwrap(),
            GCPVertexAnthropicRequestBody {
                anthropic_version: ANTHROPIC_API_VERSION,
                messages: vec![
                    AnthropicMessage::from_request_message(
                        &messages[0],
                        message_config,
                        PROVIDER_TYPE
                    )
                    .await
                    .unwrap(),
                    AnthropicMessage::from_request_message(
                        &messages[1],
                        message_config,
                        PROVIDER_TYPE
                    )
                    .await
                    .unwrap(),
                    AnthropicMessage::from_request_message(
                        &messages[2],
                        message_config,
                        PROVIDER_TYPE
                    )
                    .await
                    .unwrap(),
                ],
                max_tokens: 100,
                stream: Some(true),
                system: Some(vec![AnthropicSystemBlock::Text {
                    text: "test_system"
                }]),
                temperature: Some(0.5),
                top_p: Some(0.9),
                ..Default::default()
            }
        );

        // Test case 4: Tool use & choice
        let messages = vec![
            RequestMessage {
                role: Role::User,
                content: vec!["test_user".to_string().into()],
            },
            RequestMessage {
                role: Role::Assistant,
                content: vec!["test_assistant".to_string().into()],
            },
            RequestMessage {
                role: Role::User,
                content: vec![ContentBlock::ToolResult(ToolResult {
                    id: "tool_call_id".to_string(),
                    name: "test_tool_name".to_string(),
                    result: "tool_response".to_string(),
                })],
            },
        ];

        let inference_request = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            messages: messages.clone(),
            system: Some("test_system".to_string()),
            tool_config: Some(Cow::Borrowed(&*WEATHER_PROVIDER_TOOL_CONFIG)),
            temperature: Some(0.5),
            top_p: Some(0.9),
            presence_penalty: Some(0.1),
            frequency_penalty: Some(0.2),
            max_tokens: Some(100),
            seed: None,
            stream: true,
            json_mode: ModelInferenceRequestJsonMode::On,
            function_type: FunctionType::Chat,
            output_schema: None,
            extra_body: Default::default(),
            ..Default::default()
        };

        let anthropic_request_body =
            GCPVertexAnthropicRequestBody::new("claude-opus-4@20250514", &inference_request, &[])
                .await;
        let message_config = AnthropicMessagesConfig {
            fetch_and_encode_input_files_before_inference: false,
        };
        assert!(anthropic_request_body.is_ok());
        assert_eq!(
            anthropic_request_body.unwrap(),
            GCPVertexAnthropicRequestBody {
                anthropic_version: ANTHROPIC_API_VERSION,
                messages: vec![
                    AnthropicMessage::from_request_message(
                        &messages[0],
                        message_config,
                        PROVIDER_TYPE
                    )
                    .await
                    .unwrap(),
                    AnthropicMessage::from_request_message(
                        &messages[1],
                        message_config,
                        PROVIDER_TYPE
                    )
                    .await
                    .unwrap(),
                    AnthropicMessage::from_request_message(
                        &messages[2],
                        message_config,
                        PROVIDER_TYPE
                    )
                    .await
                    .unwrap(),
                ],
                max_tokens: 100,
                stream: Some(true),
                system: Some(vec![AnthropicSystemBlock::Text {
                    text: "test_system"
                }]),
                temperature: Some(0.5),
                top_p: Some(0.9),
                tool_choice: Some(AnthropicToolChoice::Tool {
                    name: "get_temperature",
                    disable_parallel_tool_use: Some(false),
                }),
                tools: Some(vec![AnthropicTool::Function(AnthropicFunctionTool {
                    name: WEATHER_TOOL.name(),
                    description: Some(WEATHER_TOOL.description()),
                    input_schema: WEATHER_TOOL.parameters(),
                    strict: None,
                })]),
                ..Default::default()
            }
        );
    }

    #[tokio::test]
    async fn test_get_default_max_tokens_in_new_gcp_anthropic_request_body() {
        let messages = vec![RequestMessage {
            role: Role::User,
            content: vec!["Hello".to_string().into()],
        }];

        let request = ModelInferenceRequest {
            messages: messages.clone(),
            ..Default::default()
        };

        let request_with_max_tokens = ModelInferenceRequest {
            messages,
            max_tokens: Some(100),
            ..Default::default()
        };

        let model = "claude-opus-4-1@20250805".to_string();
        let body = GCPVertexAnthropicRequestBody::new(&model, &request, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 32_000);
        let body = GCPVertexAnthropicRequestBody::new(&model, &request_with_max_tokens, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 100);

        let model = "claude-opus-4@20250514".to_string();
        let body = GCPVertexAnthropicRequestBody::new(&model, &request, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 32_000);
        let body = GCPVertexAnthropicRequestBody::new(&model, &request_with_max_tokens, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 100);

        let model = "claude-sonnet-4@20250514".to_string();
        let body = GCPVertexAnthropicRequestBody::new(&model, &request, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 64_000);
        let body = GCPVertexAnthropicRequestBody::new(&model, &request_with_max_tokens, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 100);

        let model = "claude-3-7-sonnet@20250219".to_string();
        let body = GCPVertexAnthropicRequestBody::new(&model, &request, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 64_000);
        let body = GCPVertexAnthropicRequestBody::new(&model, &request_with_max_tokens, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 100);

        let model = "claude-3-5-sonnet-v2@20240222".to_string();
        let body = GCPVertexAnthropicRequestBody::new(&model, &request, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 8_192);
        let body = GCPVertexAnthropicRequestBody::new(&model, &request_with_max_tokens, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 100);

        let model = "claude-3-5-sonnet@20240229".to_string();
        let body = GCPVertexAnthropicRequestBody::new(&model, &request, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 8_192);
        let body = GCPVertexAnthropicRequestBody::new(&model, &request_with_max_tokens, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 100);

        let model = "claude-3-5-haiku@20240307".to_string();
        let body = GCPVertexAnthropicRequestBody::new(&model, &request, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 8_192);
        let body = GCPVertexAnthropicRequestBody::new(&model, &request_with_max_tokens, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 100);

        let model = "claude-3-haiku@20240307".to_string();
        let body = GCPVertexAnthropicRequestBody::new(&model, &request, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 4_096);
        let body = GCPVertexAnthropicRequestBody::new(&model, &request_with_max_tokens, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 100);

        let model = "claude-haiku-4-5@20251001".to_string();
        let body = GCPVertexAnthropicRequestBody::new(&model, &request, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 64_000);
        let body = GCPVertexAnthropicRequestBody::new(&model, &request_with_max_tokens, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 100);

        let model = "claude-sonnet-4-5@20250929".to_string();
        let body = GCPVertexAnthropicRequestBody::new(&model, &request, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 64_000);
        let body = GCPVertexAnthropicRequestBody::new(&model, &request_with_max_tokens, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 100);

        let model = "claude-opus-4-6@20260101".to_string();
        let body = GCPVertexAnthropicRequestBody::new(&model, &request, &[]).await;
        assert_eq!(
            body.unwrap().max_tokens,
            128_000,
            "expected claude-opus-4-6@* model ids to default to 128k max tokens"
        );
        let body = GCPVertexAnthropicRequestBody::new(&model, &request_with_max_tokens, &[]).await;
        assert_eq!(
            body.unwrap().max_tokens,
            100,
            "expected explicit max_tokens to override claude-opus-4-6@* defaults"
        );

        let model = "claude-sonnet-4".to_string(); // fake model
        let body = GCPVertexAnthropicRequestBody::new(&model, &request, &[]).await;
        assert!(body.is_err());
        let body = GCPVertexAnthropicRequestBody::new(&model, &request_with_max_tokens, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 100);

        let model = "claude-4-5-ballad@20260101".to_string(); // fake model
        let body = GCPVertexAnthropicRequestBody::new(&model, &request, &[]).await;
        assert!(body.is_err());
        let body = GCPVertexAnthropicRequestBody::new(&model, &request_with_max_tokens, &[]).await;
        assert_eq!(body.unwrap().max_tokens, 100);
    }

    #[test]
    fn test_anthropic_usage_to_usage() {
        let anthropic_usage = GCPVertexAnthropicUsage {
            input_tokens: Some(100),
            output_tokens: Some(50),
            ..Default::default()
        };

        let usage: Usage = anthropic_usage.into_usage();

        assert_eq!(usage.input_tokens, Some(100), "input_tokens should match");
        assert_eq!(usage.output_tokens, Some(50), "output_tokens should match");

        // Test with None values
        let anthropic_usage = GCPVertexAnthropicUsage {
            input_tokens: None,
            output_tokens: Some(100),
            ..Default::default()
        };

        let usage: Usage = anthropic_usage.into_usage();

        assert_eq!(
            usage.input_tokens, None,
            "input_tokens should be None when not provided"
        );
        assert_eq!(usage.output_tokens, Some(100), "output_tokens should match");

        // Test with cache tokens
        let anthropic_usage = GCPVertexAnthropicUsage {
            input_tokens: Some(10),
            output_tokens: Some(50),
            cache_creation_input_tokens: Some(100),
            cache_read_input_tokens: Some(200),
        };

        let usage: Usage = anthropic_usage.into_usage();

        assert_eq!(
            usage.input_tokens,
            Some(310),
            "input_tokens should include cache tokens (10 + 100 + 200)"
        );
        assert_eq!(usage.output_tokens, Some(50), "output_tokens should match");
    }

    #[test]
    fn test_anthropic_response_conversion() {
        // Test case 1: Text response and unknown content
        let anthropic_response_body = GCPVertexAnthropicResponse {
            id: "1".to_string(),
            r#type: "message".to_string(),
            role: "assistant".to_string(),
            content: vec![
                FlattenUnknown::Normal(GCPVertexAnthropicContentBlock::Text {
                    text: "Response text".to_string(),
                }),
                FlattenUnknown::Unknown(Cow::Owned(json!({"my_custom": "content"}))),
            ],
            model: "model-name".into(),
            stop_reason: Some(AnthropicStopReason::EndTurn),
            stop_sequence: Some("stop sequence".to_string()),
            usage: GCPVertexAnthropicUsage {
                input_tokens: Some(100),
                output_tokens: Some(50),
                ..Default::default()
            },
        };
        let latency = Latency::NonStreaming {
            response_time: Duration::from_millis(100),
        };
        let generic_request = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            system: Some("system".to_string()),
            messages: vec![RequestMessage {
                role: Role::User,
                content: vec!["Hello".to_string().into()],
            }],
            tool_config: None,
            temperature: None,
            max_tokens: None,
            seed: None,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            stream: false,
            json_mode: ModelInferenceRequestJsonMode::Off,
            function_type: FunctionType::Chat,
            output_schema: None,
            extra_body: Default::default(),
            ..Default::default()
        };
        let request_body = GCPVertexAnthropicRequestBody {
            anthropic_version: "1.0",
            messages: vec![],
            stream: Some(false),
            max_tokens: 1000,
            ..Default::default()
        };
        let raw_request = serde_json::to_string(&request_body).unwrap();
        let raw_response = "test response".to_string();
        let body_with_latency = GCPVertexAnthropicResponseWithMetadata {
            response: anthropic_response_body.clone(),
            raw_response: raw_response.clone(),
            latency: latency.clone(),
            raw_request: raw_request.clone(),
            generic_request: &generic_request,
            model_name: "my-model",
            provider_name: "my-provider",
            model_inference_id: Uuid::now_v7(),
        };

        let inference_response = ProviderInferenceResponse::try_from(body_with_latency).unwrap();
        assert_eq!(
            inference_response.output,
            vec![
                "Response text".to_string().into(),
                ContentBlockOutput::Unknown(Unknown {
                    data: serde_json::json!({"my_custom": "content"}),
                    model_name: Some("my-model".to_string()),
                    provider_name: Some("my-provider".to_string()),
                })
            ]
        );

        assert_eq!(raw_response, inference_response.raw_response);
        assert_eq!(inference_response.usage.input_tokens, Some(100));
        assert_eq!(inference_response.usage.output_tokens, Some(50));
        assert_eq!(inference_response.provider_latency, latency);
        assert_eq!(inference_response.raw_request, raw_request);
        assert_eq!(inference_response.system, Some("system".to_string()));
        assert_eq!(
            inference_response.input_messages,
            vec![RequestMessage {
                role: Role::User,
                content: vec!["Hello".to_string().into(),],
            }]
        );
        // Test case 2: Tool call response
        let anthropic_response_body = GCPVertexAnthropicResponse {
            id: "2".to_string(),
            r#type: "message".to_string(),
            role: "assistant".to_string(),
            content: vec![FlattenUnknown::Normal(
                GCPVertexAnthropicContentBlock::ToolUse {
                    id: "tool_call_1".to_string(),
                    name: "get_temperature".to_string(),
                    input: json!({"location": "New York"}),
                },
            )],
            model: "model-name".into(),
            stop_reason: Some(AnthropicStopReason::ToolUse),
            stop_sequence: None,
            usage: GCPVertexAnthropicUsage {
                input_tokens: Some(100),
                output_tokens: Some(50),
                ..Default::default()
            },
        };
        let generic_request = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            system: None,
            messages: vec![RequestMessage {
                role: Role::Assistant,
                content: vec!["Hello2".to_string().into()],
            }],
            tool_config: None,
            temperature: None,
            max_tokens: None,
            seed: None,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            stream: false,
            json_mode: ModelInferenceRequestJsonMode::Off,
            function_type: FunctionType::Chat,
            output_schema: None,
            extra_body: Default::default(),
            ..Default::default()
        };
        let request_body = GCPVertexAnthropicRequestBody {
            anthropic_version: "1.0",
            messages: vec![],
            max_tokens: 1000,
            ..Default::default()
        };
        let raw_request = serde_json::to_string(&request_body).unwrap();
        let body_with_latency = GCPVertexAnthropicResponseWithMetadata {
            response: anthropic_response_body.clone(),
            raw_response: raw_response.clone(),
            latency: latency.clone(),
            raw_request: raw_request.clone(),
            generic_request: &generic_request,
            model_name: "model-name",
            provider_name: "provider-name",
            model_inference_id: Uuid::now_v7(),
        };

        let inference_response: ProviderInferenceResponse = body_with_latency.try_into().unwrap();
        assert!(inference_response.output.len() == 1);
        assert_eq!(
            inference_response.output[0],
            ContentBlockOutput::ToolCall(ToolCall {
                id: "tool_call_1".to_string(),
                name: "get_temperature".to_string(),
                arguments: r#"{"location":"New York"}"#.to_string(),
            })
        );

        assert_eq!(raw_response, inference_response.raw_response);
        assert_eq!(inference_response.usage.input_tokens, Some(100));
        assert_eq!(inference_response.usage.output_tokens, Some(50));
        assert_eq!(inference_response.provider_latency, latency);
        assert_eq!(inference_response.raw_request, raw_request);
        assert_eq!(inference_response.system, None);
        assert_eq!(
            inference_response.input_messages,
            vec![RequestMessage {
                role: Role::Assistant,
                content: vec!["Hello2".to_string().into()],
            }]
        );
        // Test case 3: Mixed response (text and tool call)
        let anthropic_response_body = GCPVertexAnthropicResponse {
            id: "3".to_string(),
            r#type: "message".to_string(),
            role: "assistant".to_string(),
            content: vec![
                FlattenUnknown::Normal(GCPVertexAnthropicContentBlock::Text {
                    text: "Here's the weather:".to_string(),
                }),
                FlattenUnknown::Normal(GCPVertexAnthropicContentBlock::ToolUse {
                    id: "tool_call_2".to_string(),
                    name: "get_temperature".to_string(),
                    input: json!({"location": "London"}),
                }),
            ],
            model: "model-name".into(),
            stop_reason: None,
            stop_sequence: None,
            usage: GCPVertexAnthropicUsage {
                input_tokens: Some(100),
                output_tokens: Some(50),
                ..Default::default()
            },
        };
        let generic_request = ModelInferenceRequest {
            inference_id: Uuid::now_v7(),
            system: None,
            messages: vec![RequestMessage {
                role: Role::Assistant,
                content: vec!["Hello3".to_string().into()],
            }],
            tool_config: None,
            temperature: None,
            max_tokens: None,
            seed: None,
            top_p: None,
            presence_penalty: None,
            frequency_penalty: None,
            stream: false,
            json_mode: ModelInferenceRequestJsonMode::Off,
            function_type: FunctionType::Chat,
            output_schema: None,
            extra_body: Default::default(),
            ..Default::default()
        };
        let request_body = GCPVertexAnthropicRequestBody {
            anthropic_version: "1.0",
            messages: vec![],
            max_tokens: 1000,
            ..Default::default()
        };
        let raw_request = serde_json::to_string(&request_body).unwrap();
        let body_with_latency = GCPVertexAnthropicResponseWithMetadata {
            response: anthropic_response_body.clone(),
            raw_response: raw_response.clone(),
            latency: latency.clone(),
            raw_request: raw_request.clone(),
            generic_request: &generic_request,
            model_name: "model-name",
            provider_name: "provider-name",
            model_inference_id: Uuid::now_v7(),
        };
        let inference_response = ProviderInferenceResponse::try_from(body_with_latency).unwrap();
        assert_eq!(
            inference_response.output[0],
            "Here's the weather:".to_string().into()
        );
        assert!(inference_response.output.len() == 2);
        assert_eq!(
            inference_response.output[1],
            ContentBlockOutput::ToolCall(ToolCall {
                id: "tool_call_2".to_string(),
                name: "get_temperature".to_string(),
                arguments: r#"{"location":"London"}"#.to_string(),
            })
        );

        assert_eq!(raw_response, inference_response.raw_response);

        assert_eq!(inference_response.usage.input_tokens, Some(100));
        assert_eq!(inference_response.usage.output_tokens, Some(50));
        assert_eq!(inference_response.provider_latency, latency);
        assert_eq!(inference_response.raw_request, raw_request);
        assert_eq!(inference_response.system, None);
        assert_eq!(
            inference_response.input_messages,
            vec![RequestMessage {
                role: Role::Assistant,
                content: vec!["Hello3".to_string().into()],
            }]
        );
    }

    #[test]
    fn test_parse_usage_info() {
        // Test with valid input
        let usage_info = json!({
            "input_tokens": 100,
            "output_tokens": 200
        });
        let result = parse_usage_info(&usage_info);
        assert_eq!(
            result,
            GCPVertexAnthropicUsage {
                input_tokens: Some(100),
                output_tokens: Some(200),
                ..Default::default()
            },
            "both fields should be Some when present"
        );

        // Test with missing output_tokens
        let usage_info = json!({
            "input_tokens": 50
        });
        let result = parse_usage_info(&usage_info);
        assert_eq!(
            result,
            GCPVertexAnthropicUsage {
                input_tokens: Some(50),
                output_tokens: None,
                ..Default::default()
            },
            "output_tokens should be None when missing"
        );

        // Test with missing input_tokens (like Anthropic's message_delta)
        let usage_info = json!({
            "output_tokens": 100
        });
        let result = parse_usage_info(&usage_info);
        assert_eq!(
            result,
            GCPVertexAnthropicUsage {
                input_tokens: None,
                output_tokens: Some(100),
                ..Default::default()
            },
            "input_tokens should be None when missing"
        );

        // Test with empty object
        let usage_info = json!({});
        let result = parse_usage_info(&usage_info);
        assert_eq!(
            result,
            GCPVertexAnthropicUsage {
                input_tokens: None,
                output_tokens: None,
                ..Default::default()
            },
            "both fields should be None for empty object"
        );

        // Test with non-numeric values (falls back to default)
        let usage_info = json!({
            "input_tokens": "not a number",
            "output_tokens": true
        });
        let result = parse_usage_info(&usage_info);
        assert_eq!(
            result,
            GCPVertexAnthropicUsage::default(),
            "non-numeric values should fall back to default"
        );
    }

    #[test]
    fn test_gcp_vertex_anthropic_apply_inference_params_thinking_budget_tokens() {
        let logs_contain = crate::utils::testing::capture_logs();
        let inference_params = ChatCompletionInferenceParamsV2 {
            reasoning_effort: None,
            service_tier: None,
            thinking_budget_tokens: Some(1024),
            verbosity: Some("low".to_string()),
        };
        let mut request = GCPVertexAnthropicRequestBody::default();

        apply_inference_params(&mut request, &inference_params).unwrap();

        // Test that thinking_budget_tokens is applied correctly
        assert_eq!(
            request.thinking,
            Some(GCPVertexAnthropicThinkingConfig::Enabled {
                r#type: "enabled",
                budget_tokens: 1024,
            }),
            "thinking_budget_tokens should set enabled thinking mode"
        );

        // Test that verbosity warns
        assert!(
            logs_contain(
                "GCP Vertex Anthropic does not support the inference parameter `verbosity`, so it will be ignored."
            ),
            "verbosity should produce a warning"
        );
    }

    #[test]
    fn test_gcp_vertex_anthropic_apply_inference_params_reasoning_effort() {
        let inference_params = ChatCompletionInferenceParamsV2 {
            reasoning_effort: Some("low".to_string()),
            service_tier: None,
            thinking_budget_tokens: None,
            verbosity: None,
        };
        let mut request = GCPVertexAnthropicRequestBody::default();

        apply_inference_params(&mut request, &inference_params).unwrap();

        // Test that reasoning_effort sets adaptive thinking
        assert_eq!(
            request.thinking,
            Some(GCPVertexAnthropicThinkingConfig::Adaptive { r#type: "adaptive" }),
            "reasoning_effort should set adaptive thinking mode"
        );

        // Test that output_config has the effort value
        assert_eq!(
            request.output_config,
            Some(AnthropicOutputConfig {
                format: None,
                effort: Some("low".to_string()),
            }),
            "reasoning_effort should set effort in output_config"
        );
    }

    #[test]
    fn test_gcp_vertex_anthropic_apply_inference_params_keeps_output_format() {
        let inference_params = ChatCompletionInferenceParamsV2 {
            reasoning_effort: Some("high".to_string()),
            service_tier: None,
            thinking_budget_tokens: None,
            verbosity: None,
        };
        let schema = json!({"type": "object"});
        let mut request = GCPVertexAnthropicRequestBody {
            output_config: Some(AnthropicOutputConfig {
                format: Some(AnthropicOutputFormat::JsonSchema {
                    schema: schema.clone(),
                }),
                effort: None,
            }),
            ..Default::default()
        };

        apply_inference_params(&mut request, &inference_params).unwrap();

        assert_eq!(
            request.output_config,
            Some(AnthropicOutputConfig {
                format: Some(AnthropicOutputFormat::JsonSchema { schema }),
                effort: Some("high".to_string()),
            }),
            "reasoning_effort should merge effort into an output_config that has a format"
        );
    }

    #[test]
    fn test_gcp_vertex_anthropic_apply_inference_params_mutual_exclusivity() {
        let inference_params = ChatCompletionInferenceParamsV2 {
            reasoning_effort: Some("high".to_string()),
            service_tier: None,
            thinking_budget_tokens: Some(1024),
            verbosity: None,
        };
        let mut request = GCPVertexAnthropicRequestBody::default();

        let result = apply_inference_params(&mut request, &inference_params);
        assert!(
            result.is_err(),
            "should error when both reasoning_effort and thinking_budget_tokens are provided"
        );
        let err = result.unwrap_err();
        assert!(
            err.to_string()
                .contains("Cannot specify both `reasoning_effort` and `thinking_budget_tokens`"),
            "error message should mention mutual exclusivity"
        );
    }
}

#[cfg(test)]
mod batch_tests {
    use super::*;
    use crate::inference::types::FinishReason;
    use googletest::prelude::*;
    use googletest_matchers::matches_json_literal;

    const INFERENCE_ID: &str = "0196c6a2-4f0c-7c43-9d1b-6b2c1a0e8f11";

    #[gtest]
    fn test_batch_line_has_custom_id_and_no_stream() {
        let request = GCPVertexAnthropicRequestBody {
            anthropic_version: ANTHROPIC_API_VERSION,
            max_tokens: 100,
            stream: None,
            ..Default::default()
        };
        let line = GCPVertexAnthropicBatchLine {
            custom_id: Uuid::parse_str(INFERENCE_ID).expect("valid uuid"),
            request: serde_json::to_value(request).expect("request body should serialize"),
        };
        let value = serde_json::to_value(&line).expect("batch line should serialize");
        expect_that!(
            value,
            matches_json_literal!({
                "custom_id": INFERENCE_ID,
                "request": {
                    "anthropic_version": "vertex-2023-10-16",
                    "messages": [],
                    "max_tokens": 100
                }
            }),
            "batch line should carry the inference id and omit `stream`"
        );
    }

    #[gtest]
    fn test_batch_output_success_line() {
        let raw = format!(
            r#"{{"custom_id":"{INFERENCE_ID}","status":"","processed_time":"2026-11-30T17:39:42.566+00:00","response":{{"id":"msg_1","type":"message","role":"assistant","model":"claude","content":[{{"type":"text","text":"hello"}}],"stop_reason":"end_turn","usage":{{"input_tokens":10,"output_tokens":3,"cache_read_input_tokens":4}}}}}}"#
        );
        let line: GCPVertexAnthropicBatchResponseLine =
            serde_json::from_str(&raw).expect("output line should parse");
        let output = make_provider_batch_inference_output(line, "model", "provider")
            .expect("successful row should convert");
        expect_that!(
            output.id,
            eq(Uuid::parse_str(INFERENCE_ID).expect("valid uuid"))
        );
        expect_that!(
            output.output,
            elements_are![eq(&ContentBlockOutput::from("hello".to_string()))]
        );
        expect_that!(output.usage.input_tokens, some(eq(14)));
        expect_that!(output.usage.output_tokens, some(eq(3)));
        expect_that!(output.finish_reason, some(eq(FinishReason::Stop)));
    }

    #[gtest]
    fn test_batch_output_failed_line_is_an_error() {
        let raw = format!(
            r#"{{"custom_id":"{INFERENCE_ID}","status":"Non-retriable Http error occurred. PERMISSION_DENIED","processed_time":"2026-11-30T17:39:42.566+00:00","response":{{}}}}"#
        );
        let line: GCPVertexAnthropicBatchResponseLine =
            serde_json::from_str(&raw).expect("output line should parse");
        let result = make_provider_batch_inference_output(line, "model", "provider");
        expect_that!(
            result
                .expect_err("failed row should not convert")
                .to_string(),
            contains_substring("PERMISSION_DENIED")
        );
    }

    #[gtest]
    fn test_no_successful_row_reason() {
        let failed = format!(
            r#"{{"custom_id":"{INFERENCE_ID}","status":"PERMISSION_DENIED","response":{{}}}}"#
        );
        let succeeded =
            format!(r#"{{"custom_id":"{INFERENCE_ID}","status":"","response":{{"id":"m"}}}}"#);
        expect_that!(
            no_successful_row_reason(failed.as_bytes()),
            some(contains_substring("PERMISSION_DENIED")),
            "a file of failed rows reports the first row's status"
        );
        expect_that!(
            no_successful_row_reason(format!("{failed}\n{succeeded}").as_bytes()),
            none(),
            "one successful row is enough"
        );
        expect_that!(
            no_successful_row_reason(b"not json"),
            some(contains_substring("could be parsed")),
            "unparseable rows are reported"
        );
    }

    #[gtest]
    fn test_batch_job_url() {
        let config = BatchConfig::new(
            "my-project",
            "us-east5",
            "gs://bucket/in/".to_string(),
            "gs://bucket/out/".to_string(),
        );
        expect_that!(
            config.job_url("projects/my-project/locations/us-east5/batchPredictionJobs/123"),
            eq(
                "https://us-east5-aiplatform.googleapis.com/v1/projects/my-project/locations/us-east5/batchPredictionJobs/123"
            )
        );
    }
}
