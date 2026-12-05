use std::cmp::Reverse;
use std::collections::HashSet;
use std::time::Duration;

use axum::Json;
use axum::extract::{Path, State};
use itertools::Itertools;
use tracing::instrument;
use uuid::Uuid;

use crate::config::Config;
use crate::db::clickhouse::inference_id_query::format_ids_for_error;
use crate::db::datasets::DatasetQueries;
use crate::db::inferences::{InferenceOutputSource, InferenceQueries, ListInferencesParams};
use crate::endpoints::datasets::validate_dataset_name;
use crate::error::{Error, ErrorDetails};
use crate::stored_inference::{StoredInference, StoredInferenceDatabase};
use crate::utils::gateway::{AppState, StructuredJson};

use super::types::{
    CreateDatapointsFromInferenceRequest, CreateDatapointsFromInferenceRequestParams,
    CreateDatapointsResponse,
};

/// ClickHouse `max_execution_time` for queries sent with the `clickhouse_query` request type.
pub(super) const CLICKHOUSE_QUERY_MAX_EXECUTION_TIME: Duration = Duration::from_secs(60);

/// Handler for the POST `/v1/datasets/{dataset_id}/from_inferences` endpoint.
/// Creates datapoints from inferences based on specific inference IDs, an inference query, or a ClickHouse query.
#[instrument(name = "datasets.v1.create_from_inferences", skip(app_state, request))]
pub async fn create_from_inferences_handler(
    State(app_state): AppState,
    Path(dataset_name): Path<String>,
    StructuredJson(request): StructuredJson<CreateDatapointsFromInferenceRequest>,
) -> Result<Json<CreateDatapointsResponse>, Error> {
    let database = app_state.get_delegating_database();
    let response =
        create_from_inferences(&app_state.config, &database, dataset_name, request).await?;

    Ok(Json(response))
}

/// How many inference ids are loaded per `list_inferences` call. ClickHouse inlines the ids into
/// the query text, which it caps at `max_query_size` (256 KiB by default).
const INFERENCE_ID_CHUNK_SIZE: usize = 1000;

/// Loads the inferences with the given ids, newest first, reading the ids in chunks.
/// Each distinct inference is returned once even if its id repeats.
async fn list_inferences_by_ids(
    config: &Config,
    database: &impl InferenceQueries,
    inference_ids: &[Uuid],
    output_source: InferenceOutputSource,
) -> Result<Vec<StoredInferenceDatabase>, Error> {
    // For None output_source, we query with Inference to avoid join, then drop output
    let query_output_source = match output_source {
        InferenceOutputSource::None => InferenceOutputSource::Inference,
        other => other,
    };
    let distinct_ids: Vec<Uuid> = inference_ids.iter().copied().unique().collect();
    let mut inferences = Vec::with_capacity(distinct_ids.len());
    for chunk in distinct_ids.chunks(INFERENCE_ID_CHUNK_SIZE) {
        let params = ListInferencesParams {
            ids: Some(chunk),
            output_source: query_output_source,
            limit: chunk.len() as u32,
            ..Default::default()
        };
        inferences.extend(database.list_inferences(config, &params).await?);
    }
    // Match the `list_inferences` default order across chunks.
    inferences.sort_unstable_by_key(|inference| Reverse(inference.id()));
    Ok(inferences)
}

/// Creates datapoints from inferences based on specific inference IDs, an inference query, or a ClickHouse query.
/// This happens in 2 steps:
/// 1. We query inferences table based on the request parameters (which uses list_inferences).
///    A ClickHouse query first yields inference IDs, which are then loaded like specific inference IDs.
/// 2. We convert the inferences into datapoint_inserts, and inserts them together in up to 2 queries (one for Chat, one for Json).
pub async fn create_from_inferences(
    config: &Config,
    database: &(impl InferenceQueries + DatasetQueries),
    dataset_name: String,
    request: CreateDatapointsFromInferenceRequest,
) -> Result<CreateDatapointsResponse, Error> {
    validate_dataset_name(&dataset_name)?;

    // The IDs a ClickHouse query returns.
    let clickhouse_query_ids = match &request.params {
        CreateDatapointsFromInferenceRequestParams::ClickhouseQuery {
            function_name,
            query,
            ..
        } => {
            config.get_function(function_name)?;
            let ids = database
                .run_inference_id_query(query, CLICKHOUSE_QUERY_MAX_EXECUTION_TIME)
                .await?;
            if ids.is_empty() {
                return Err(Error::new(ErrorDetails::InvalidRequest {
                    message: "The ClickHouse query returned no inference IDs.".to_string(),
                }));
            }
            ids
        }
        CreateDatapointsFromInferenceRequestParams::InferenceIds { .. }
        | CreateDatapointsFromInferenceRequestParams::InferenceQuery { .. } => Vec::new(),
    };

    // Step 1: Query inferences.
    // `requested_ids` are the IDs that must all be found; `required_function_name` is the function they must all belong to.
    let (stored_inferences, datapoint_output_source, requested_ids, required_function_name) =
        match &request.params {
            CreateDatapointsFromInferenceRequestParams::InferenceIds {
                inference_ids,
                output_source,
            } => {
                // Default to Inference if not specified
                let output_source = output_source.unwrap_or(InferenceOutputSource::Inference);
                let stored_inferences =
                    list_inferences_by_ids(config, database, inference_ids, output_source).await?;
                (
                    stored_inferences,
                    output_source,
                    Some(inference_ids.as_slice()),
                    None,
                )
            }
            CreateDatapointsFromInferenceRequestParams::ClickhouseQuery {
                function_name,
                output_source,
                ..
            } => {
                // Default to Inference if not specified
                let output_source = output_source.unwrap_or(InferenceOutputSource::Inference);
                let stored_inferences =
                    list_inferences_by_ids(config, database, &clickhouse_query_ids, output_source)
                        .await?;
                (
                    stored_inferences,
                    output_source,
                    Some(clickhouse_query_ids.as_slice()),
                    Some(function_name.as_str()),
                )
            }
            CreateDatapointsFromInferenceRequestParams::InferenceQuery { query } => {
                let mut params = query.as_list_inferences_params()?;
                // If the user didn't specify a limit, default to fetching all matching inferences
                // (the standard list_inferences API defaults to 20, but for dataset creation we want all)
                if query.limit.is_none() {
                    params.limit = u32::MAX;
                }
                let output_source = params.output_source;
                let stored_inferences = database.list_inferences(config, &params).await?;
                (stored_inferences, output_source, None, None)
            }
        };

    let inferences: Vec<StoredInference> = stored_inferences
        .into_iter()
        .map(StoredInferenceDatabase::into_stored_inference)
        .collect::<Result<Vec<_>, _>>()?;

    if let Some(request_inference_ids) = requested_ids {
        // Check if all inferences are found. If not, we fail early without creating any datapoints for a pseudo-transactional behavior.
        let found_inference_ids = inferences
            .iter()
            .map(StoredInference::id)
            .collect::<HashSet<_>>();
        for inference_id in request_inference_ids {
            if !found_inference_ids.contains(inference_id) {
                return Err(Error::new(ErrorDetails::InvalidRequest {
                    message: format!("Inference {inference_id} not found"),
                }));
            }
        }
    }

    if let Some(required_function_name) = required_function_name {
        check_inferences_belong_to_function(&inferences, required_function_name)?;
    }

    // Convert inferences to datapoints
    let mut ids = Vec::new();
    let mut datapoints_to_insert = Vec::new();

    for inference in inferences {
        let datapoint_insert =
            inference.into_datapoint_insert(&dataset_name, &datapoint_output_source, config)?;
        ids.push(datapoint_insert.id());
        datapoints_to_insert.push(datapoint_insert);
    }

    // Batch insert all datapoints
    if !datapoints_to_insert.is_empty() {
        database.insert_datapoints(&datapoints_to_insert).await?;
    }

    Ok(CreateDatapointsResponse { ids })
}

/// Refuses the request if any inference belongs to a function other than `function_name`, naming those inferences.
fn check_inferences_belong_to_function(
    inferences: &[StoredInference],
    function_name: &str,
) -> Result<(), Error> {
    let other_function_ids: Vec<Uuid> = inferences
        .iter()
        .filter(|inference| inference_function_name(inference) != function_name)
        .map(StoredInference::id)
        .collect();
    if other_function_ids.is_empty() {
        return Ok(());
    }
    Err(Error::new(ErrorDetails::InvalidRequest {
        message: format!(
            "{} of the {} inferences returned by the ClickHouse query belong to a function other than `{function_name}`: {}",
            other_function_ids.len(),
            inferences.len(),
            format_ids_for_error(&other_function_ids)
        ),
    }))
}

fn inference_function_name(inference: &StoredInference) -> &str {
    match inference {
        StoredInference::Chat(inference) => &inference.function_name,
        StoredInference::Json(inference) => &inference.function_name,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, SchemaData};
    use crate::db::clickhouse::MockClickHouseConnectionInfo;
    use crate::db::clickhouse::query_builder::{InferenceFilter, TagComparisonOperator, TagFilter};
    use crate::db::stored_datapoint::StoredDatapoint;
    use crate::endpoints::stored_inferences::v1::types::ListInferencesRequest;
    use crate::experimentation::ExperimentationConfigWithNamespaces;
    use crate::function::{FunctionConfig, FunctionConfigChat, FunctionConfigJson};
    use crate::inference::types::{ContentBlockChatOutput, Text};
    use crate::jsonschema_util::JSONSchema;
    use crate::stored_inference::{StoredChatInferenceDatabase, StoredInferenceDatabase};
    use crate::tool::{ToolCallConfig, ToolCallConfigDatabaseInsert, ToolChoice};
    use googletest::prelude::*;
    use std::collections::HashMap;
    use std::sync::Arc;
    use uuid::Uuid;

    /// Helper to create a test config with the functions registered
    fn create_test_config() -> Config {
        let mut config = Config::default();

        // Add the test_function (Chat function)
        config.functions.insert(
            "test_function".to_string(),
            Arc::new(FunctionConfig::Chat(FunctionConfigChat {
                variants: Default::default(),
                schemas: SchemaData::default(),
                tools: vec![],
                tool_choice: ToolChoice::Auto,
                parallel_tool_calls: None,
                description: None,
                experimentation: ExperimentationConfigWithNamespaces::default(),
                all_explicit_templates_names: Default::default(),
                evaluators: HashMap::new(),
            })),
        );

        // Add the json_function (Json function)
        config.functions.insert(
            "json_function".to_string(),
            Arc::new(FunctionConfig::Json(FunctionConfigJson {
                variants: Default::default(),
                schemas: SchemaData::default(),
                output_schema: JSONSchema::default(),
                json_mode_tool_call_config: ToolCallConfig::default(),
                description: None,
                experimentation: ExperimentationConfigWithNamespaces::default(),
                all_explicit_template_names: Default::default(),
                evaluators: HashMap::new(),
            })),
        );

        config
    }

    /// Helper to create a test inference (storage type for database)
    fn create_test_inference(id: Uuid) -> StoredInferenceDatabase {
        StoredInferenceDatabase::Chat(StoredChatInferenceDatabase {
            function_name: "test_function".to_string(),
            variant_name: "test_variant".to_string(),
            input: Some(crate::inference::types::StoredInput {
                system: None,
                messages: vec![],
            }),
            output: Some(vec![ContentBlockChatOutput::Text(Text {
                text: "test output".to_string(),
            })]),
            dispreferred_outputs: vec![],
            timestamp: chrono::Utc::now(),
            episode_id: Uuid::now_v7(),
            inference_id: id,
            tool_params: Some(ToolCallConfigDatabaseInsert::default()),
            tags: HashMap::new(),
            extra_body: Some(Default::default()),
            inference_params: Some(Default::default()),
            processing_time_ms: None,
            ttft_ms: None,
            snapshot_hash: None,
        })
    }

    #[tokio::test]
    async fn test_create_from_query_params_success() {
        let config = create_test_config();
        let function_name = "test_function";
        let variant_name = "test_variant";

        let id1 = Uuid::now_v7();
        let id2 = Uuid::now_v7();
        let inference1 = create_test_inference(id1);
        let inference2 = create_test_inference(id2);

        let mut mock_clickhouse = MockClickHouseConnectionInfo::new();
        mock_clickhouse
            .inference_queries
            .expect_list_inferences()
            .withf(move |_, params| {
                assert_eq!(params.function_name, Some(function_name));
                assert_eq!(params.variant_name, Some(variant_name));
                assert_eq!(params.output_source, InferenceOutputSource::Inference);
                true
            })
            .times(1)
            .returning(move |_, _| {
                let inf1 = inference1.clone();
                let inf2 = inference2.clone();
                Box::pin(async move { Ok(vec![inf1, inf2]) })
            });
        mock_clickhouse
            .dataset_queries
            .expect_insert_datapoints()
            .withf(move |datapoints| {
                assert_eq!(datapoints.len(), 2, "Should insert 2 datapoints");

                true
            })
            .times(1)
            .returning(|_| Box::pin(async move { Ok(2) }));

        let request = CreateDatapointsFromInferenceRequest {
            params: CreateDatapointsFromInferenceRequestParams::InferenceQuery {
                query: Box::new(ListInferencesRequest {
                    function_name: Some(function_name.to_string()),
                    variant_name: Some(variant_name.to_string()),
                    output_source: InferenceOutputSource::Inference,
                    ..Default::default()
                }),
            },
        };

        let result = create_from_inferences(
            &config,
            &mock_clickhouse,
            "test_dataset".to_string(),
            request,
        )
        .await
        .unwrap();

        assert_eq!(result.ids.len(), 2);
    }

    #[tokio::test]
    async fn test_create_from_query_params_returns_empty_if_no_inferences_found() {
        let config = create_test_config();
        let function_name = "test_function";
        let variant_name = "test_variant";

        let mut mock_clickhouse = MockClickHouseConnectionInfo::new();
        mock_clickhouse
            .inference_queries
            .expect_list_inferences()
            .withf(move |_, params| {
                assert_eq!(params.function_name, Some(function_name));
                assert_eq!(params.variant_name, Some(variant_name));
                assert_eq!(params.output_source, InferenceOutputSource::Inference);
                true
            })
            .times(1)
            .returning(move |_, _| Box::pin(async move { Ok(vec![]) }));

        // If we didn't find any inferences, we shouldn't attempt to insert any datapoints.
        mock_clickhouse
            .dataset_queries
            .expect_insert_datapoints()
            .times(0);

        let request = CreateDatapointsFromInferenceRequest {
            params: CreateDatapointsFromInferenceRequestParams::InferenceQuery {
                query: Box::new(ListInferencesRequest {
                    function_name: Some(function_name.to_string()),
                    variant_name: Some(variant_name.to_string()),
                    output_source: InferenceOutputSource::Inference,
                    ..Default::default()
                }),
            },
        };

        let result = create_from_inferences(
            &config,
            &mock_clickhouse,
            "test_dataset".to_string(),
            request,
        )
        .await
        .unwrap();

        assert!(result.ids.is_empty(), "Expected no datapoints returned");
    }

    #[tokio::test]
    async fn test_create_from_query_params_queries_for_demonstration_output() {
        let config = create_test_config();
        let function_name = "test_function";
        let variant_name = "test_variant";

        let mut mock_clickhouse = MockClickHouseConnectionInfo::new();
        mock_clickhouse
            .inference_queries
            .expect_list_inferences()
            .withf(move |_, params| {
                assert_eq!(params.output_source, InferenceOutputSource::Demonstration);
                true
            })
            .times(1)
            .returning(move |_, _| Box::pin(async move { Ok(vec![]) }));
        mock_clickhouse
            .dataset_queries
            .expect_insert_datapoints()
            .times(0);

        let request = CreateDatapointsFromInferenceRequest {
            params: CreateDatapointsFromInferenceRequestParams::InferenceQuery {
                query: Box::new(ListInferencesRequest {
                    function_name: Some(function_name.to_string()),
                    variant_name: Some(variant_name.to_string()),
                    output_source: InferenceOutputSource::Demonstration,
                    ..Default::default()
                }),
            },
        };

        create_from_inferences(
            &config,
            &mock_clickhouse,
            "test_dataset".to_string(),
            request,
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn test_create_from_inference_ids_success() {
        let config = create_test_config();
        let id1 = Uuid::now_v7();
        let id2 = Uuid::now_v7();

        let inference1 = create_test_inference(id1);
        let inference2 = create_test_inference(id2);

        let mut mock_clickhouse = MockClickHouseConnectionInfo::new();
        mock_clickhouse
            .inference_queries
            .expect_list_inferences()
            .withf(move |_, params| {
                let requested_ids = params.ids.unwrap();
                requested_ids.contains(&id1) && requested_ids.contains(&id2)
            })
            .times(1)
            .returning(move |_, _| {
                let inf1 = inference1.clone();
                let inf2 = inference2.clone();
                Box::pin(async move { Ok(vec![inf1, inf2]) })
            });
        mock_clickhouse
            .dataset_queries
            .expect_insert_datapoints()
            .withf(move |datapoints| {
                assert_eq!(datapoints.len(), 2, "Should insert 2 datapoints");

                true
            })
            .times(1)
            .returning(|_| Box::pin(async move { Ok(2) }));

        let request = CreateDatapointsFromInferenceRequest {
            params: CreateDatapointsFromInferenceRequestParams::InferenceIds {
                inference_ids: vec![id1, id2],
                output_source: Some(InferenceOutputSource::Inference),
            },
        };

        let result = create_from_inferences(
            &config,
            &mock_clickhouse,
            "test_dataset".to_string(),
            request,
        )
        .await
        .unwrap();

        assert_eq!(result.ids.len(), 2);
    }

    #[tokio::test]
    async fn test_create_from_inference_ids_missing_inference_fails() {
        let config = create_test_config();
        let existing_id = Uuid::now_v7();
        let missing_id = Uuid::now_v7();

        let inference = create_test_inference(existing_id);

        let mut mock_clickhouse = MockClickHouseConnectionInfo::new();
        mock_clickhouse
            .inference_queries
            .expect_list_inferences()
            .times(1)
            .returning(move |_, _| {
                let inf = inference.clone();
                Box::pin(async move { Ok(vec![inf]) })
            });
        mock_clickhouse
            .dataset_queries
            .expect_insert_datapoints()
            .times(0);

        let request = CreateDatapointsFromInferenceRequest {
            params: CreateDatapointsFromInferenceRequestParams::InferenceIds {
                inference_ids: vec![existing_id, missing_id],
                output_source: Some(InferenceOutputSource::Inference),
            },
        };

        let result = create_from_inferences(
            &config,
            &mock_clickhouse,
            "test_dataset".to_string(),
            request,
        )
        .await;

        assert!(result.is_err());
        let error = result.unwrap_err();
        assert!(
            error.to_string().contains("not found"),
            "Expected 'not found' error, got: {error}"
        );
    }

    #[tokio::test]
    async fn test_invalid_dataset_name_fails_without_querying() {
        let config = create_test_config();

        // We shouldn't query inferences or insert datapoints if the dataset name is invalid.
        let mut mock_clickhouse = MockClickHouseConnectionInfo::new();
        mock_clickhouse
            .inference_queries
            .expect_list_inferences()
            .times(0);
        mock_clickhouse
            .dataset_queries
            .expect_insert_datapoints()
            .times(0);

        let request = CreateDatapointsFromInferenceRequest {
            params: CreateDatapointsFromInferenceRequestParams::InferenceIds {
                inference_ids: vec![Uuid::now_v7()],
                output_source: Some(InferenceOutputSource::Inference),
            },
        };

        // Dataset name "builder" is reserved
        let result =
            create_from_inferences(&config, &mock_clickhouse, "builder".to_string(), request).await;

        assert!(result.is_err());
        let error = result.unwrap_err();
        assert!(
            error.to_string().contains("Invalid") || error.to_string().contains("dataset"),
            "Expected dataset validation error, got: {error}"
        );
    }

    #[tokio::test]
    async fn test_output_source_none_drops_output() {
        let config = create_test_config();
        let id = Uuid::now_v7();

        let inference = create_test_inference(id);

        let mut mock_clickhouse = MockClickHouseConnectionInfo::new();
        mock_clickhouse
            .inference_queries
            .expect_list_inferences()
            .times(1)
            .returning(move |_, _| {
                let inf = inference.clone();
                Box::pin(async move { Ok(vec![inf]) })
            });
        mock_clickhouse
            .dataset_queries
            .expect_insert_datapoints()
            .times(1)
            .withf(|datapoints| {
                // Verify that the datapoint has no output when output_source is None
                let Some(StoredDatapoint::Chat(dp)) = datapoints.first() else {
                    panic!("Expected a chat datapoint")
                };
                assert!(dp.output.is_none(), "Datapoint output should be dropped");
                true
            })
            .returning(|_| Box::pin(async move { Ok(1) }));

        let request = CreateDatapointsFromInferenceRequest {
            params: CreateDatapointsFromInferenceRequestParams::InferenceIds {
                inference_ids: vec![id],
                output_source: Some(InferenceOutputSource::None),
            },
        };

        let result = create_from_inferences(
            &config,
            &mock_clickhouse,
            "test_dataset".to_string(),
            request,
        )
        .await
        .unwrap();

        assert_eq!(result.ids.len(), 1);
    }

    #[tokio::test]
    async fn test_output_source_inference_preserves_output() {
        let config = create_test_config();
        let id = Uuid::now_v7();

        let inference = create_test_inference(id);

        let mut mock_clickhouse = MockClickHouseConnectionInfo::new();
        mock_clickhouse
            .inference_queries
            .expect_list_inferences()
            .times(1)
            .returning(move |_, _| {
                let inf = inference.clone();
                Box::pin(async move { Ok(vec![inf]) })
            });
        mock_clickhouse
            .dataset_queries
            .expect_insert_datapoints()
            .times(1)
            .withf(|datapoints| {
                // Verify that the datapoint has the output when output_source is Inference
                let Some(StoredDatapoint::Chat(dp)) = datapoints.first() else {
                    panic!("Expected a chat datapoint")
                };
                assert_eq!(
                    dp.output.as_ref().unwrap(),
                    &vec![ContentBlockChatOutput::Text(Text {
                        text: "test output".to_string(),
                    })],
                    "Datapoint output should be preserved"
                );
                true
            })
            .returning(|_| Box::pin(async move { Ok(1) }));

        let request = CreateDatapointsFromInferenceRequest {
            params: CreateDatapointsFromInferenceRequestParams::InferenceIds {
                inference_ids: vec![id],
                output_source: Some(InferenceOutputSource::Inference),
            },
        };

        let result = create_from_inferences(
            &config,
            &mock_clickhouse,
            "test_dataset".to_string(),
            request,
        )
        .await
        .unwrap();

        assert_eq!(result.ids.len(), 1);
    }

    #[tokio::test]
    async fn test_filters_passed_to_list_inferences() {
        let config = create_test_config();
        let function_name = "test_function";
        let tag_key = "environment";
        let tag_value = "production";

        let id = Uuid::now_v7();
        let inference = create_test_inference(id);

        // Create a filter to test
        let test_filter = InferenceFilter::Tag(TagFilter {
            key: tag_key.to_string(),
            value: tag_value.to_string(),
            comparison_operator: TagComparisonOperator::Equal,
        });

        let mut mock_clickhouse = MockClickHouseConnectionInfo::new();
        mock_clickhouse
            .inference_queries
            .expect_list_inferences()
            .withf(move |_, params| {
                // Verify function_name is passed correctly
                assert_eq!(params.function_name, Some(function_name));

                // Verify filters are passed correctly
                assert!(params.filters.is_some(), "Filters should be passed through");

                if let Some(filter) = params.filters {
                    // Verify the filter structure
                    if let InferenceFilter::Tag(tag_filter) = filter {
                        assert_eq!(tag_filter.key, tag_key);
                        assert_eq!(tag_filter.value, tag_value);
                        assert_eq!(tag_filter.comparison_operator, TagComparisonOperator::Equal);
                    } else {
                        panic!("Expected TagFilter");
                    }
                }

                true
            })
            .times(1)
            .returning(move |_, _| {
                let inf = inference.clone();
                Box::pin(async move { Ok(vec![inf]) })
            });

        mock_clickhouse
            .dataset_queries
            .expect_insert_datapoints()
            .withf(|datapoints| datapoints.len() == 1)
            .times(1)
            .returning(|_| Box::pin(async move { Ok(1) }));

        let request = CreateDatapointsFromInferenceRequest {
            params: CreateDatapointsFromInferenceRequestParams::InferenceQuery {
                query: Box::new(ListInferencesRequest {
                    function_name: Some(function_name.to_string()),
                    variant_name: None,
                    filters: Some(test_filter),
                    output_source: InferenceOutputSource::Inference,
                    ..Default::default()
                }),
            },
        };

        let result = create_from_inferences(
            &config,
            &mock_clickhouse,
            "test_dataset".to_string(),
            request,
        )
        .await
        .unwrap();

        assert_eq!(result.ids.len(), 1);
    }

    fn clickhouse_query_request(
        function_name: &str,
        output_source: Option<InferenceOutputSource>,
    ) -> CreateDatapointsFromInferenceRequest {
        CreateDatapointsFromInferenceRequest {
            params: CreateDatapointsFromInferenceRequestParams::ClickhouseQuery {
                function_name: function_name.to_string(),
                query: "SELECT id FROM ChatInference LIMIT 2".to_string(),
                output_source,
            },
        }
    }

    #[gtest]
    #[tokio::test]
    async fn test_create_from_clickhouse_query_success() {
        let config = create_test_config();
        let id1 = Uuid::now_v7();
        let id2 = Uuid::now_v7();
        let inference1 = create_test_inference(id1);
        let inference2 = create_test_inference(id2);

        let mut mock_clickhouse = MockClickHouseConnectionInfo::new();
        mock_clickhouse
            .inference_queries
            .expect_run_inference_id_query()
            .withf(|query, max_execution_time| {
                query == "SELECT id FROM ChatInference LIMIT 2"
                    && *max_execution_time == CLICKHOUSE_QUERY_MAX_EXECUTION_TIME
            })
            .times(1)
            .returning(move |_, _| Box::pin(async move { Ok(vec![id1, id2]) }));
        mock_clickhouse
            .inference_queries
            .expect_list_inferences()
            .withf(move |_, params| {
                params.ids == Some([id1, id2].as_slice())
                    && params.function_name.is_none()
                    && params.output_source == InferenceOutputSource::Demonstration
                    && params.limit == 2
            })
            .times(1)
            .returning(move |_, _| {
                let inf1 = inference1.clone();
                let inf2 = inference2.clone();
                Box::pin(async move { Ok(vec![inf1, inf2]) })
            });
        mock_clickhouse
            .dataset_queries
            .expect_insert_datapoints()
            .withf(|datapoints| datapoints.len() == 2)
            .times(1)
            .returning(|_| Box::pin(async move { Ok(2) }));

        let result = create_from_inferences(
            &config,
            &mock_clickhouse,
            "test_dataset".to_string(),
            clickhouse_query_request("test_function", Some(InferenceOutputSource::Demonstration)),
        )
        .await
        .expect("creating datapoints from a ClickHouse query should succeed");

        expect_that!(result.ids.len(), eq(2));
    }

    #[gtest]
    #[tokio::test]
    async fn test_create_from_clickhouse_query_refuses_other_function() {
        let config = create_test_config();
        let id1 = Uuid::now_v7();
        let id2 = Uuid::now_v7();
        // Both inferences belong to `test_function`.
        let inference1 = create_test_inference(id1);
        let inference2 = create_test_inference(id2);

        let mut mock_clickhouse = MockClickHouseConnectionInfo::new();
        mock_clickhouse
            .inference_queries
            .expect_run_inference_id_query()
            .times(1)
            .returning(move |_, _| Box::pin(async move { Ok(vec![id1, id2]) }));
        mock_clickhouse
            .inference_queries
            .expect_list_inferences()
            .times(1)
            .returning(move |_, _| {
                let inf1 = inference1.clone();
                let inf2 = inference2.clone();
                Box::pin(async move { Ok(vec![inf1, inf2]) })
            });
        mock_clickhouse
            .dataset_queries
            .expect_insert_datapoints()
            .times(0);

        let error = create_from_inferences(
            &config,
            &mock_clickhouse,
            "test_dataset".to_string(),
            clickhouse_query_request("json_function", None),
        )
        .await
        .expect_err("inferences from another function should be refused");

        let message = error.to_string();
        expect_that!(
            message.as_str(),
            starts_with(
                "2 of the 2 inferences returned by the ClickHouse query belong to a function other than `json_function`: "
            )
        );
        expect_that!(message.as_str(), contains_substring(id1.to_string()));
        expect_that!(message.as_str(), contains_substring(id2.to_string()));
        expect_that!(error.status_code(), eq(http::StatusCode::BAD_REQUEST));
    }

    #[gtest]
    #[tokio::test]
    async fn test_create_from_clickhouse_query_unknown_function_fails_without_querying() {
        let config = create_test_config();
        let mut mock_clickhouse = MockClickHouseConnectionInfo::new();
        mock_clickhouse
            .inference_queries
            .expect_run_inference_id_query()
            .times(0);
        mock_clickhouse
            .inference_queries
            .expect_list_inferences()
            .times(0);
        mock_clickhouse
            .dataset_queries
            .expect_insert_datapoints()
            .times(0);

        let result = create_from_inferences(
            &config,
            &mock_clickhouse,
            "test_dataset".to_string(),
            clickhouse_query_request("missing_function", None),
        )
        .await;

        expect_that!(result.is_err(), eq(true));
    }

    #[gtest]
    #[tokio::test]
    async fn test_create_from_clickhouse_query_with_no_ids_fails() {
        let config = create_test_config();
        let mut mock_clickhouse = MockClickHouseConnectionInfo::new();
        mock_clickhouse
            .inference_queries
            .expect_run_inference_id_query()
            .times(1)
            .returning(|_, _| Box::pin(async move { Ok(vec![]) }));
        mock_clickhouse
            .inference_queries
            .expect_list_inferences()
            .times(0);
        mock_clickhouse
            .dataset_queries
            .expect_insert_datapoints()
            .times(0);

        let error = create_from_inferences(
            &config,
            &mock_clickhouse,
            "test_dataset".to_string(),
            clickhouse_query_request("test_function", None),
        )
        .await
        .expect_err("a query returning no ids should fail");

        let message = error.to_string();
        expect_that!(
            message.as_str(),
            eq("The ClickHouse query returned no inference IDs.")
        );
    }

    #[gtest]
    #[tokio::test]
    async fn test_create_from_clickhouse_query_missing_inference_fails() {
        let config = create_test_config();
        let existing_id = Uuid::now_v7();
        let missing_id = Uuid::now_v7();
        let inference = create_test_inference(existing_id);

        let mut mock_clickhouse = MockClickHouseConnectionInfo::new();
        mock_clickhouse
            .inference_queries
            .expect_run_inference_id_query()
            .times(1)
            .returning(move |_, _| Box::pin(async move { Ok(vec![existing_id, missing_id]) }));
        mock_clickhouse
            .inference_queries
            .expect_list_inferences()
            .times(1)
            .returning(move |_, _| {
                let inf = inference.clone();
                Box::pin(async move { Ok(vec![inf]) })
            });
        mock_clickhouse
            .dataset_queries
            .expect_insert_datapoints()
            .times(0);

        let error = create_from_inferences(
            &config,
            &mock_clickhouse,
            "test_dataset".to_string(),
            clickhouse_query_request("test_function", None),
        )
        .await
        .expect_err("an id without an inference should fail");

        let expected = format!("Inference {missing_id} not found");
        let message = error.to_string();
        expect_that!(message.as_str(), eq(expected.as_str()));
    }

    #[gtest]
    #[tokio::test]
    async fn test_create_from_inference_ids_loads_in_chunks() {
        let config = create_test_config();
        let inference_ids: Vec<Uuid> = (0..2500).map(|_| Uuid::now_v7()).collect();

        let mut mock_clickhouse = MockClickHouseConnectionInfo::new();
        mock_clickhouse
            .inference_queries
            .expect_list_inferences()
            .withf(|_, params| {
                let chunk_len = params.ids.map_or(0, <[Uuid]>::len);
                chunk_len <= INFERENCE_ID_CHUNK_SIZE && params.limit as usize == chunk_len
            })
            .times(3)
            .returning(|_, params| {
                let inferences: Vec<StoredInferenceDatabase> = params
                    .ids
                    .unwrap_or_default()
                    .iter()
                    .map(|id| create_test_inference(*id))
                    .collect();
                Box::pin(async move { Ok(inferences) })
            });
        mock_clickhouse
            .dataset_queries
            .expect_insert_datapoints()
            .withf(|datapoints| datapoints.len() == 2500)
            .times(1)
            .returning(|_| Box::pin(async move { Ok(2500) }));

        let request = CreateDatapointsFromInferenceRequest {
            params: CreateDatapointsFromInferenceRequestParams::InferenceIds {
                inference_ids,
                output_source: Some(InferenceOutputSource::Inference),
            },
        };

        let result = create_from_inferences(
            &config,
            &mock_clickhouse,
            "test_dataset".to_string(),
            request,
        )
        .await
        .expect("2,500 inference ids should load in chunks");

        expect_that!(result.ids.len(), eq(2500));
    }
}
