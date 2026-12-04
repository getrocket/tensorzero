use std::collections::HashSet;

use googletest::prelude::*;
use reqwest::{Client, StatusCode};
use serde_json::{Value, json};
use uuid::Uuid;

use tensorzero::{GetDatapointParams, StoredDatapoint};
use tensorzero_core::db::clickhouse::query_builder::{
    InferenceFilter, TagComparisonOperator, TagFilter,
};
use tensorzero_core::db::clickhouse::test_helpers::get_clickhouse;
use tensorzero_core::db::datasets::DatasetQueries;
use tensorzero_core::db::delegating_connection::{DelegatingDatabaseConnection, PrimaryDatastore};
use tensorzero_core::db::inferences::InferenceOutputSource;
use tensorzero_core::endpoints::datasets::v1::types::{
    CreateDatapointsFromInferenceRequest, CreateDatapointsFromInferenceRequestParams,
    CreateDatapointsResponse, PreviewClickhouseQueryResponse,
};
use tensorzero_core::endpoints::stored_inferences::v1::types::ListInferencesRequest;

use crate::common::get_gateway_endpoint;
use crate::utils::skip_for_postgres;

#[tokio::test(flavor = "multi_thread")]
async fn test_create_from_inference_ids_success() {
    let client = Client::new();

    // Use hardcoded inference IDs known to have input and output data
    let inference_id1 =
        Uuid::parse_str("0196c682-72e0-7c83-a92b-9d1a3c7630f2").expect("Valid UUID");
    let inference_id2 =
        Uuid::parse_str("01963691-b040-7441-8069-44c9b2814f57").expect("Valid UUID");

    // Create datapoints from these inferences
    let request = CreateDatapointsFromInferenceRequest {
        params: CreateDatapointsFromInferenceRequestParams::InferenceIds {
            inference_ids: vec![inference_id1, inference_id2],
            output_source: Some(InferenceOutputSource::Inference),
        },
    };

    let response = client
        .post(get_gateway_endpoint(
            "/v1/datasets/test_dataset/from_inferences",
        ))
        .json(&request)
        .send()
        .await
        .unwrap();

    assert_eq!(response.status(), 200);
    let result: CreateDatapointsResponse = response.json().await.unwrap();

    assert_eq!(result.ids.len(), 2);
}

#[tokio::test]
async fn test_create_from_inference_query_success() {
    let client = Client::new();

    // Create datapoints using a query
    let request = CreateDatapointsFromInferenceRequest {
        params: CreateDatapointsFromInferenceRequestParams::InferenceQuery {
            query: Box::new(ListInferencesRequest {
                function_name: Some("write_haiku".to_string()),
                variant_name: Some("better_prompt_haiku_4_5".to_string()),
                output_source: InferenceOutputSource::Inference,
                ..Default::default()
            }),
        },
    };

    let response = client
        .post(get_gateway_endpoint(
            "/v1/datasets/test_dataset_query/from_inferences",
        ))
        .json(&request)
        .send()
        .await
        .unwrap();

    assert_eq!(response.status(), 200);
    let result: CreateDatapointsResponse = response.json().await.unwrap();

    // Should have created datapoints from existing inferences
    assert!(!result.ids.is_empty(), "Expected at least one datapoint");
}

#[tokio::test(flavor = "multi_thread")]
async fn test_create_from_same_inference_multiple_times_succeeds() {
    let client = Client::new();

    // Use a hardcoded inference ID known to have input and output data
    let inference_id = Uuid::parse_str("0196c682-72e0-7c83-a92b-9d1a3c7630f2").expect("Valid UUID");

    // Create datapoint from this inference
    let request = CreateDatapointsFromInferenceRequest {
        params: CreateDatapointsFromInferenceRequestParams::InferenceIds {
            inference_ids: vec![inference_id],
            output_source: Some(InferenceOutputSource::Inference),
        },
    };

    let response1 = client
        .post(get_gateway_endpoint(
            "/v1/datasets/test_dataset_dup/from_inferences",
        ))
        .json(&request)
        .send()
        .await
        .unwrap();
    assert_eq!(response1.status(), 200);
    let result1: CreateDatapointsResponse = response1.json().await.unwrap();
    assert_eq!(result1.ids.len(), 1);

    // Try to create datapoint from the same inference again - should succeed and create another datapoint
    let response2 = client
        .post(get_gateway_endpoint(
            "/v1/datasets/test_dataset_dup/from_inferences",
        ))
        .json(&request)
        .send()
        .await
        .unwrap();
    assert_eq!(response2.status(), 200);
    let result2: CreateDatapointsResponse = response2.json().await.unwrap();
    assert_eq!(result2.ids.len(), 1);

    // The datapoint IDs should be different
    assert_ne!(result1.ids[0], result2.ids[0]);
}

#[tokio::test(flavor = "multi_thread")]
async fn test_create_from_inference_missing_ids_error() {
    let client = Client::new();

    // Use a hardcoded inference ID known to have input and output data
    let real_inference_id =
        Uuid::parse_str("0196c682-72e0-7c83-a92b-9d1a3c7630f2").expect("Valid UUID");

    // Generate a fake inference ID that doesn't exist
    let fake_inference_id = Uuid::now_v7();

    // Try to create datapoints from both IDs
    let request = CreateDatapointsFromInferenceRequest {
        params: CreateDatapointsFromInferenceRequestParams::InferenceIds {
            inference_ids: vec![real_inference_id, fake_inference_id],
            output_source: Some(InferenceOutputSource::Inference),
        },
    };

    let response = client
        .post(get_gateway_endpoint(
            "/v1/datasets/test_dataset_missing/from_inferences",
        ))
        .json(&request)
        .send()
        .await
        .unwrap();

    // Should get an error because one of the inferences doesn't exist
    assert_eq!(response.status(), 400);
    let error: serde_json::Value = response.json().await.unwrap();
    let error_message = error["error"].as_str().unwrap();
    assert!(
        error_message.contains("not found"),
        "Expected 'not found' error, got: {error_message}"
    );
}

#[tokio::test]
async fn test_create_from_inference_with_filters() {
    let client = Client::new();

    // Create datapoints using a tag filter that exists in the test data
    let filter = InferenceFilter::Tag(TagFilter {
        key: "tensorzero::evaluation_name".to_string(),
        value: "haiku".to_string(),
        comparison_operator: TagComparisonOperator::Equal,
    });

    let request = CreateDatapointsFromInferenceRequest {
        params: CreateDatapointsFromInferenceRequestParams::InferenceQuery {
            query: Box::new(ListInferencesRequest {
                function_name: Some("write_haiku".to_string()),
                variant_name: Some("better_prompt_haiku_4_5".to_string()),
                filters: Some(filter),
                output_source: InferenceOutputSource::Inference,
                ..Default::default()
            }),
        },
    };

    let response = client
        .post(get_gateway_endpoint(
            "/v1/datasets/test_dataset_filtered/from_inferences",
        ))
        .json(&request)
        .send()
        .await
        .unwrap();

    assert_eq!(response.status(), 200);
    let result: CreateDatapointsResponse = response.json().await.unwrap();

    // Should have created datapoints from filtered inferences
    assert!(!result.ids.is_empty(), "Expected at least one datapoint");
}

/// Picks the three newest `write_haiku` inferences of one variant, one per episode.
const WRITE_HAIKU_ID_QUERY: &str = "WITH newest AS (\
    SELECT id, episode_id FROM ChatInference \
    WHERE function_name = 'write_haiku' AND variant_name = 'better_prompt_haiku_4_5' \
    ORDER BY id DESC LIMIT 1 BY episode_id\
) SELECT id FROM newest ORDER BY id DESC LIMIT 3";

/// A `write_haiku` inference from the fixtures.
const WRITE_HAIKU_INFERENCE_ID: &str = "0196c682-72e0-7c83-a92b-9d1a3c7630f2";

async fn post_clickhouse_query(
    dataset_name: &str,
    function_name: &str,
    query: &str,
) -> (StatusCode, Value) {
    let response = Client::new()
        .post(get_gateway_endpoint(&format!(
            "/v1/datasets/{dataset_name}/from_inferences"
        )))
        .json(&json!({
            "type": "clickhouse_query",
            "function_name": function_name,
            "query": query,
            "output_source": "inference",
        }))
        .send()
        .await
        .expect("request to the gateway should succeed");
    let status = response.status();
    let body = response
        .json::<Value>()
        .await
        .expect("response should be JSON");
    (status, body)
}

async fn post_clickhouse_query_preview(query: &str) -> (StatusCode, Value) {
    let response = Client::new()
        .post(get_gateway_endpoint(
            "/v1/datasets/preview_clickhouse_query",
        ))
        .json(&json!({ "query": query }))
        .send()
        .await
        .expect("request to the gateway should succeed");
    let status = response.status();
    let body = response
        .json::<Value>()
        .await
        .expect("response should be JSON");
    (status, body)
}

fn error_message(body: &Value) -> String {
    body["error"]
        .as_str()
        .expect("error response should have an `error` string")
        .to_string()
}

#[gtest]
#[tokio::test(flavor = "multi_thread")]
async fn test_create_from_clickhouse_query_creates_matching_datapoints() {
    skip_for_postgres!();

    let clickhouse = get_clickhouse().await;
    let expected_response = clickhouse
        .run_query_synchronous_no_params(format!("{WRITE_HAIKU_ID_QUERY} FORMAT JSONEachRow"))
        .await
        .expect("the fixture query should run");
    let expected_ids: HashSet<Uuid> = expected_response
        .response
        .lines()
        .map(|line| {
            let row: Value = serde_json::from_str(line).expect("row should be JSON");
            Uuid::parse_str(row["id"].as_str().expect("row should have an `id` string"))
                .expect("`id` should be a UUID")
        })
        .collect();
    assert_that!(
        expected_ids.len(),
        eq(3),
        "fixtures should have three matching inferences"
    );

    let (preview_status, preview_body) = post_clickhouse_query_preview(WRITE_HAIKU_ID_QUERY).await;
    assert_that!(
        preview_status,
        eq(StatusCode::OK),
        "preview failed: {preview_body}"
    );
    let preview: PreviewClickhouseQueryResponse =
        serde_json::from_value(preview_body).expect("preview response should deserialize");
    expect_that!(preview.count, eq(3));

    let dataset_name = format!("test_clickhouse_query_{}", Uuid::now_v7());
    let (status, body) =
        post_clickhouse_query(&dataset_name, "write_haiku", WRITE_HAIKU_ID_QUERY).await;
    assert_that!(status, eq(StatusCode::OK), "create failed: {body}");
    let result: CreateDatapointsResponse =
        serde_json::from_value(body).expect("create response should deserialize");
    assert_that!(result.ids.len(), eq(3));

    let database = DelegatingDatabaseConnection::new_for_e2e_test().await;
    let mut source_inference_ids = HashSet::new();
    for datapoint_id in result.ids {
        let datapoint = database
            .get_datapoint(&GetDatapointParams {
                dataset_name: dataset_name.clone(),
                datapoint_id,
                allow_stale: None,
            })
            .await
            .expect("created datapoint should exist");
        let StoredDatapoint::Chat(datapoint) = datapoint else {
            panic!("`write_haiku` datapoints should be chat datapoints");
        };
        expect_that!(datapoint.function_name.as_str(), eq("write_haiku"));
        source_inference_ids.insert(
            datapoint
                .source_inference_id
                .expect("datapoint should have a source inference id"),
        );
    }
    expect_that!(&source_inference_ids, eq(&expected_ids));
}

#[gtest]
#[tokio::test(flavor = "multi_thread")]
async fn test_create_from_clickhouse_query_refuses_ids_from_another_function() {
    skip_for_postgres!();

    let query = format!("SELECT toUUID('{WRITE_HAIKU_INFERENCE_ID}') AS id");
    let dataset_name = format!("test_clickhouse_query_{}", Uuid::now_v7());
    let (status, body) = post_clickhouse_query(&dataset_name, "extract_entities", &query).await;

    expect_that!(status, eq(StatusCode::BAD_REQUEST));
    let message = error_message(&body);
    let expected = format!(
        "1 of the 1 inferences returned by the ClickHouse query belong to a function other than `extract_entities`: {WRITE_HAIKU_INFERENCE_ID}"
    );
    expect_that!(message.as_str(), eq(expected.as_str()));
}

#[gtest]
#[tokio::test(flavor = "multi_thread")]
async fn test_create_from_clickhouse_query_rejects_wrong_column() {
    skip_for_postgres!();

    let query = format!("SELECT toUUID('{WRITE_HAIKU_INFERENCE_ID}') AS inference_id");
    let dataset_name = format!("test_clickhouse_query_{}", Uuid::now_v7());
    let (status, body) = post_clickhouse_query(&dataset_name, "write_haiku", &query).await;

    expect_that!(status, eq(StatusCode::BAD_REQUEST));
    let message = error_message(&body);
    expect_that!(
        message.as_str(),
        eq(
            "The ClickHouse query must return a single column named `id`, but it returned the columns `inference_id`."
        )
    );

    let (preview_status, preview_body) = post_clickhouse_query_preview(&query).await;
    expect_that!(preview_status, eq(StatusCode::BAD_REQUEST));
    let preview_message = error_message(&preview_body);
    expect_that!(preview_message.as_str(), eq(message.as_str()));
}

#[gtest]
#[tokio::test(flavor = "multi_thread")]
async fn test_create_from_clickhouse_query_rejects_wrong_type() {
    skip_for_postgres!();

    let query = format!("SELECT '{WRITE_HAIKU_INFERENCE_ID}' AS id");
    let dataset_name = format!("test_clickhouse_query_{}", Uuid::now_v7());
    let (status, body) = post_clickhouse_query(&dataset_name, "write_haiku", &query).await;

    expect_that!(status, eq(StatusCode::BAD_REQUEST));
    let message = error_message(&body);
    expect_that!(
        message.as_str(),
        eq(
            "The `id` column of the ClickHouse query must have type `UUID`, but it has type `String`."
        )
    );
}

#[gtest]
#[tokio::test(flavor = "multi_thread")]
async fn test_create_from_clickhouse_query_rejects_write_statements() {
    skip_for_postgres!();

    let table_name = format!("clickhouse_query_write_test_{}", Uuid::now_v7().simple());
    let write_queries = [
        "INSERT INTO FUNCTION null('x UInt8') VALUES (1)".to_string(),
        format!("CREATE TABLE {table_name} (id UUID) ENGINE = Memory"),
    ];
    for query in write_queries {
        let dataset_name = format!("test_clickhouse_query_{}", Uuid::now_v7());
        let (status, body) = post_clickhouse_query(&dataset_name, "write_haiku", &query).await;

        expect_that!(status, eq(StatusCode::BAD_REQUEST), "query: {query}");
        let message = error_message(&body);
        expect_that!(
            message.as_str(),
            starts_with("The ClickHouse query failed: "),
            "query: {query}"
        );
        expect_that!(
            message.as_str(),
            contains_substring("readonly mode"),
            "query: {query}"
        );
    }
}

#[gtest]
#[tokio::test(flavor = "multi_thread")]
async fn test_clickhouse_query_is_only_available_on_clickhouse() {
    if PrimaryDatastore::from_test_env() != PrimaryDatastore::Postgres {
        return;
    }

    let query = format!("SELECT toUUID('{WRITE_HAIKU_INFERENCE_ID}') AS id");
    let expected = "ClickHouse queries are only available on ClickHouse. This gateway uses Postgres as its primary datastore.";

    let dataset_name = format!("test_clickhouse_query_{}", Uuid::now_v7());
    let (status, body) = post_clickhouse_query(&dataset_name, "write_haiku", &query).await;
    expect_that!(status, eq(StatusCode::BAD_REQUEST));
    let message = error_message(&body);
    expect_that!(message.as_str(), eq(expected));

    let (preview_status, preview_body) = post_clickhouse_query_preview(&query).await;
    expect_that!(preview_status, eq(StatusCode::BAD_REQUEST));
    let preview_message = error_message(&preview_body);
    expect_that!(preview_message.as_str(), eq(expected));
}
