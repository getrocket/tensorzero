//! E2E tests for the batch inference list and detail endpoints.

use std::collections::HashSet;
use std::time::Duration;

use googletest::prelude::*;
use reqwest::{Client, StatusCode};
use serde_json::{Value, json};
use tensorzero_core::endpoints::internal::batch_inferences::{
    BatchInferenceDisplayStatus, GetBatchInferenceResponse, ListBatchInferencesResponse,
};
use tokio::time::sleep;
use uuid::Uuid;

use crate::common::get_gateway_endpoint;

/// Starts a two-inference batch on the dummy `basic_test` variant and returns its batch id and
/// inference ids.
async fn start_dummy_batch(http_client: &Client) -> (Uuid, Vec<Uuid>) {
    let payload = json!({
        "function_name": "basic_test",
        "variant_name": "test",
        "inputs": [
            {
                "system": {"assistant_name": "AskJeeves"},
                "messages": [{"role": "user", "content": "Hello, world!"}]
            },
            {
                "system": {"assistant_name": "AskJeeves"},
                "messages": [{"role": "user", "content": "Goodbye, world!"}]
            }
        ],
        "tags": [{"test_id": Uuid::now_v7().to_string()}, {"test_id": Uuid::now_v7().to_string()}],
    });
    let response = http_client
        .post(get_gateway_endpoint("/batch_inference"))
        .json(&payload)
        .send()
        .await
        .expect("batch inference request should be sent");
    assert_that!(response.status(), eq(StatusCode::OK));
    let response_json: Value = response
        .json()
        .await
        .expect("batch inference response should be JSON");

    let batch_id = response_json
        .get("batch_id")
        .and_then(Value::as_str)
        .and_then(|id| Uuid::parse_str(id).ok())
        .expect("response should have a batch_id");
    let inference_ids = response_json
        .get("inference_ids")
        .and_then(Value::as_array)
        .expect("response should have inference_ids")
        .iter()
        .map(|id| {
            id.as_str()
                .and_then(|id| Uuid::parse_str(id).ok())
                .expect("inference id should be a UUID")
        })
        .collect();

    // Allow ClickHouse async inserts to become visible.
    sleep(Duration::from_secs(1)).await;

    (batch_id, inference_ids)
}

#[gtest]
#[tokio::test(flavor = "multi_thread")]
async fn test_get_batch_inference_detail() {
    let http_client = Client::new();
    let (batch_id, inference_ids) = start_dummy_batch(&http_client).await;

    let url = get_gateway_endpoint(&format!("/internal/batch_inferences/{batch_id}"));
    let resp = http_client
        .get(url)
        .send()
        .await
        .expect("detail request should be sent");
    assert_that!(
        resp.status(),
        eq(StatusCode::OK),
        "get_batch_inference request failed"
    );
    let response: GetBatchInferenceResponse = resp
        .json()
        .await
        .expect("detail response should deserialize");

    let summary = &response.batch_inference;
    expect_that!(summary.batch_id, eq(batch_id));
    expect_that!(
        summary.status,
        eq(BatchInferenceDisplayStatus::Pending),
        "a just-started batch is pending"
    );
    expect_that!(summary.function_name, eq("basic_test"));
    expect_that!(summary.variant_name, eq("test"));
    expect_that!(summary.model_name, eq("test"));
    expect_that!(summary.model_provider_name, not(eq("")));
    expect_that!(summary.inference_count, eq(2));
    expect_that!(summary.poll_count, eq(0));
    expect_that!(summary.evaluation_run_id, none());
    expect_that!(summary.created_at, eq(summary.last_updated_at));

    assert_that!(response.status_history.len(), eq(1));
    let entry = &response.status_history[0];
    expect_that!(entry.status, eq(BatchInferenceDisplayStatus::Pending));
    expect_that!(entry.raw_request, some(anything()));
    expect_that!(entry.raw_response, some(anything()));

    let expected_ids: HashSet<Uuid> = inference_ids.iter().copied().collect();
    let returned_ids: HashSet<Uuid> = response
        .inferences
        .iter()
        .map(|inference| inference.inference_id)
        .collect();
    expect_that!(returned_ids, eq(&expected_ids));
    for inference in &response.inferences {
        expect_that!(
            inference.written,
            eq(false),
            "inferences of a batch that has not completed are not written"
        );
    }
}

#[gtest]
#[tokio::test(flavor = "multi_thread")]
async fn test_get_batch_inference_detail_paginates_inferences() {
    let http_client = Client::new();
    let (batch_id, _) = start_dummy_batch(&http_client).await;

    let first_page: GetBatchInferenceResponse = http_client
        .get(get_gateway_endpoint(&format!(
            "/internal/batch_inferences/{batch_id}?limit=1&offset=0"
        )))
        .send()
        .await
        .expect("detail request should be sent")
        .json()
        .await
        .expect("detail response should deserialize");
    let second_page: GetBatchInferenceResponse = http_client
        .get(get_gateway_endpoint(&format!(
            "/internal/batch_inferences/{batch_id}?limit=1&offset=1"
        )))
        .send()
        .await
        .expect("detail request should be sent")
        .json()
        .await
        .expect("detail response should deserialize");

    assert_that!(first_page.inferences.len(), eq(1));
    assert_that!(second_page.inferences.len(), eq(1));
    expect_that!(
        first_page.inferences[0].inference_id,
        not(eq(second_page.inferences[0].inference_id))
    );
    expect_that!(first_page.batch_inference.inference_count, eq(2));
}

#[gtest]
#[tokio::test(flavor = "multi_thread")]
async fn test_get_batch_inference_detail_not_found() {
    let http_client = Client::new();
    let batch_id = Uuid::now_v7();
    let resp = http_client
        .get(get_gateway_endpoint(&format!(
            "/internal/batch_inferences/{batch_id}"
        )))
        .send()
        .await
        .expect("detail request should be sent");
    expect_that!(resp.status(), eq(StatusCode::NOT_FOUND));
}

#[gtest]
#[tokio::test(flavor = "multi_thread")]
async fn test_list_batch_inferences_with_filters() {
    let http_client = Client::new();
    let cursor = Uuid::now_v7();
    let (batch_id, _) = start_dummy_batch(&http_client).await;

    let list = |query: String| {
        let http_client = http_client.clone();
        async move {
            let resp = http_client
                .get(get_gateway_endpoint(&format!(
                    "/internal/batch_inferences?{query}"
                )))
                .send()
                .await
                .expect("list request should be sent");
            assert_that!(
                resp.status(),
                eq(StatusCode::OK),
                "list_batch_inferences request failed for `{query}`"
            );
            resp.json::<ListBatchInferencesResponse>()
                .await
                .expect("list response should deserialize")
        }
    };

    let response = list(format!(
        "after={cursor}&limit=100&function_name=basic_test&variant_name=test&model_name=test&status=active"
    ))
    .await;
    let listed = response
        .batch_inferences
        .iter()
        .find(|batch| batch.batch_id == batch_id);
    expect_that!(
        listed.map(|batch| batch.inference_count),
        some(eq(2)),
        "the new batch should be listed as active"
    );
    for batch in &response.batch_inferences {
        expect_that!(batch.batch_id, gt(cursor));
        expect_that!(batch.function_name, eq("basic_test"));
        expect_that!(batch.variant_name, eq("test"));
        expect_that!(batch.model_name, eq("test"));
        expect_that!(
            batch.status,
            any![
                eq(BatchInferenceDisplayStatus::Pending),
                eq(BatchInferenceDisplayStatus::Collecting)
            ]
        );
    }
    let ids: Vec<Uuid> = response
        .batch_inferences
        .iter()
        .map(|batch| batch.batch_id)
        .collect();
    let mut sorted_ids = ids.clone();
    sorted_ids.sort_by(|a, b| b.cmp(a));
    expect_that!(ids, eq(&sorted_ids), "batches should be newest first");

    for status in ["completed", "failed", "stale"] {
        let response = list(format!(
            "after={cursor}&limit=100&function_name=basic_test&status={status}"
        ))
        .await;
        expect_that!(
            response
                .batch_inferences
                .iter()
                .any(|batch| batch.batch_id == batch_id),
            eq(false),
            "the new batch should not be listed as `{status}`"
        );
    }

    let response = list(format!("before={batch_id}&limit=5")).await;
    for batch in &response.batch_inferences {
        expect_that!(batch.batch_id, lt(batch_id));
    }
}

#[gtest]
#[tokio::test(flavor = "multi_thread")]
async fn test_list_batch_inferences_before_and_after_mutually_exclusive() {
    let http_client = Client::new();
    let id = Uuid::now_v7();
    let resp = http_client
        .get(get_gateway_endpoint(&format!(
            "/internal/batch_inferences?before={id}&after={id}"
        )))
        .send()
        .await
        .expect("list request should be sent");
    expect_that!(resp.status(), eq(StatusCode::BAD_REQUEST));
}
