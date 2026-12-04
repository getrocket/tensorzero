//! Runs a caller-supplied ClickHouse query that selects inference ids.

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use itertools::Itertools;
use uuid::Uuid;

use crate::db::clickhouse::ClickHouseConnectionInfo;
use crate::db::clickhouse::clickhouse_client::SettingsQueryResponse;
use crate::db::inferences::MAX_INFERENCE_ID_QUERY_ROWS;
use crate::error::{DelayedError, Error, ErrorDetails};

/// The response format requested through the `default_format` setting.
/// Its first two lines are the column names and the column types.
const INFERENCE_ID_QUERY_FORMAT: &str = "JSONCompactEachRowWithNamesAndTypes";

/// The most ids listed in an error message.
const MAX_IDS_IN_ERROR_MESSAGE: usize = 10;

/// The largest response read from ClickHouse. A valid response of the maximum
/// number of rows is about 410 KiB.
const MAX_RESPONSE_BYTES: usize = 1024 * 1024;

/// Sends `query` unmodified as the whole request body. Every setting is an HTTP query parameter:
/// - `readonly=1` refuses writes and setting changes inside the query.
/// - `limit` caps the rows of the outermost `SELECT` one above the maximum,
///   so an oversized result is detected without reading it in full.
/// - `max_result_bytes` is checked between result blocks, so a single oversized block passes it;
///   the response body is therefore also capped while it is read.
/// - `wait_end_of_query=1` makes ClickHouse report errors (including timeouts) as an HTTP error status.
pub(super) async fn run_inference_id_query(
    clickhouse: &ClickHouseConnectionInfo,
    query: &str,
    max_execution_time: Duration,
) -> Result<Vec<Uuid>, Error> {
    let max_execution_time = max_execution_time.as_secs().to_string();
    let row_limit = (MAX_INFERENCE_ID_QUERY_ROWS + 1).to_string();
    let max_result_bytes = MAX_RESPONSE_BYTES.to_string();
    let settings = HashMap::from([
        ("readonly", "1"),
        ("max_execution_time", max_execution_time.as_str()),
        ("timeout_overflow_mode", "throw"),
        ("limit", row_limit.as_str()),
        ("max_result_bytes", max_result_bytes.as_str()),
        ("result_overflow_mode", "throw"),
        ("wait_end_of_query", "1"),
        ("http_write_exception_in_output_format", "0"),
        ("default_format", INFERENCE_ID_QUERY_FORMAT),
    ]);
    let response = clickhouse
        .inner
        .run_query_with_settings(query.to_string(), &settings, MAX_RESPONSE_BYTES)
        .await
        .map_err(DelayedError::log)?;
    match response {
        SettingsQueryResponse::Success { body, format } => {
            if format.as_deref() != Some(INFERENCE_ID_QUERY_FORMAT) {
                return Err(Error::new(ErrorDetails::InvalidRequest {
                    message: "The ClickHouse query must not set its own output format. Remove any `FORMAT` clause from the query.".to_string(),
                }));
            }
            parse_inference_id_query_response(&body)
        }
        // ClickHouse's own failures of the query: syntax errors, readonly violations, timeouts.
        SettingsQueryResponse::QueryException { message } => {
            Err(Error::new(ErrorDetails::InvalidRequest {
                message: format!("The ClickHouse query failed: {}", message.trim()),
            }))
        }
        SettingsQueryResponse::ResponseTooLarge => Err(Error::new(ErrorDetails::InvalidRequest {
            message: format!(
                "The ClickHouse query response is larger than {MAX_RESPONSE_BYTES} bytes. It must return a single `id` column of at most {MAX_INFERENCE_ID_QUERY_ROWS} rows."
            ),
        })),
    }
}

/// Parses a `JSONCompactEachRowWithNamesAndTypes` response that must hold a single `id` column of type `UUID`.
fn parse_inference_id_query_response(response: &str) -> Result<Vec<Uuid>, Error> {
    let mut lines = response.lines();
    let names = parse_header_line(lines.next(), "column names")?;
    let types = parse_header_line(lines.next(), "column types")?;

    if names != ["id"] {
        let columns = if names.is_empty() {
            "no columns".to_string()
        } else {
            format!(
                "the columns {}",
                names.iter().map(|name| format!("`{name}`")).join(", ")
            )
        };
        return Err(Error::new(ErrorDetails::InvalidRequest {
            message: format!(
                "The ClickHouse query must return a single column named `id`, but it returned {columns}."
            ),
        }));
    }
    if types != ["UUID"] {
        return Err(Error::new(ErrorDetails::InvalidRequest {
            message: format!(
                "The `id` column of the ClickHouse query must have type `UUID`, but it has type `{}`.",
                types.join(", ")
            ),
        }));
    }

    let mut ids = Vec::new();
    for (index, line) in lines.enumerate() {
        // The row's content is left out of the error so query results are never echoed to the caller.
        let [id]: [Uuid; 1] = serde_json::from_str(line).map_err(|_| {
            Error::new(ErrorDetails::InvalidRequest {
                message: format!(
                    "Row {} of the ClickHouse query result is not a single UUID.",
                    index + 1
                ),
            })
        })?;
        ids.push(id);
    }

    if ids.len() > MAX_INFERENCE_ID_QUERY_ROWS {
        return Err(Error::new(ErrorDetails::InvalidRequest {
            message: format!(
                "The ClickHouse query returned more than {MAX_INFERENCE_ID_QUERY_ROWS} rows. It must return at most {MAX_INFERENCE_ID_QUERY_ROWS}."
            ),
        }));
    }

    let mut seen = HashSet::with_capacity(ids.len());
    let duplicates: Vec<Uuid> = ids
        .iter()
        .filter(|id| !seen.insert(**id))
        .copied()
        .unique()
        .collect();
    if !duplicates.is_empty() {
        return Err(Error::new(ErrorDetails::InvalidRequest {
            message: format!(
                "The ClickHouse query returned {} duplicate ids. Each id must appear once. Duplicates: {}",
                duplicates.len(),
                format_ids_for_error(&duplicates)
            ),
        }));
    }

    Ok(ids)
}

fn parse_header_line(line: Option<&str>, description: &str) -> Result<Vec<String>, Error> {
    let Some(line) = line else {
        return Err(Error::new(ErrorDetails::InvalidRequest {
            message: format!(
                "The ClickHouse query response is missing the {description}. Remove any `FORMAT` clause from the query."
            ),
        }));
    };
    serde_json::from_str(line).map_err(|_| {
        Error::new(ErrorDetails::InvalidRequest {
            message: format!(
                "Failed to parse the {description} of the ClickHouse query response. Remove any `FORMAT` clause from the query."
            ),
        })
    })
}

/// Lists up to `MAX_IDS_IN_ERROR_MESSAGE` ids, then the number left out.
pub(crate) fn format_ids_for_error(ids: &[Uuid]) -> String {
    let listed = ids.iter().take(MAX_IDS_IN_ERROR_MESSAGE).join(", ");
    if ids.len() > MAX_IDS_IN_ERROR_MESSAGE {
        format!(
            "{listed}, and {} more",
            ids.len() - MAX_IDS_IN_ERROR_MESSAGE
        )
    } else {
        listed
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use googletest::prelude::*;

    use super::*;
    use crate::db::clickhouse::clickhouse_client::MockClickHouseClient;

    fn response_body(rows: &[&str]) -> String {
        let mut body = "[\"id\"]\n[\"UUID\"]\n".to_string();
        for row in rows {
            body.push_str(&format!("[\"{row}\"]\n"));
        }
        body
    }

    fn ok_response(body: String) -> SettingsQueryResponse {
        SettingsQueryResponse::Success {
            body,
            format: Some(INFERENCE_ID_QUERY_FORMAT.to_string()),
        }
    }

    fn invalid_request_message(error: &Error) -> String {
        let ErrorDetails::InvalidRequest { message } = error.get_details() else {
            panic!("Expected an `InvalidRequest` error, got: {error:?}");
        };
        message.clone()
    }

    #[gtest]
    fn parses_ids() {
        let first = Uuid::now_v7();
        let second = Uuid::now_v7();
        let body = response_body(&[&first.to_string(), &second.to_string()]);
        let ids = parse_inference_id_query_response(&body).expect("valid response should parse");
        expect_that!(&ids, elements_are![eq(&first), eq(&second)]);
    }

    #[gtest]
    fn parses_empty_result() {
        let ids = parse_inference_id_query_response("[\"id\"]\n[\"UUID\"]\n")
            .expect("a header without rows should parse");
        expect_that!(&ids, is_empty());
    }

    #[gtest]
    fn rejects_wrong_column_name() {
        let body = format!("[\"inference_id\"]\n[\"UUID\"]\n[\"{}\"]\n", Uuid::now_v7());
        let error = parse_inference_id_query_response(&body)
            .expect_err("a column not named `id` should be rejected");
        let message = invalid_request_message(&error);
        expect_that!(
            message.as_str(),
            eq(
                "The ClickHouse query must return a single column named `id`, but it returned the columns `inference_id`."
            )
        );
    }

    #[gtest]
    fn rejects_extra_columns() {
        let body = format!(
            "[\"id\",\"bucket\"]\n[\"UUID\",\"String\"]\n[\"{}\",\"a\"]\n",
            Uuid::now_v7()
        );
        let error = parse_inference_id_query_response(&body)
            .expect_err("more than one column should be rejected");
        let message = invalid_request_message(&error);
        expect_that!(
            message.as_str(),
            eq(
                "The ClickHouse query must return a single column named `id`, but it returned the columns `id`, `bucket`."
            )
        );
    }

    #[gtest]
    fn rejects_non_uuid_type() {
        let body = format!("[\"id\"]\n[\"String\"]\n[\"{}\"]\n", Uuid::now_v7());
        let error = parse_inference_id_query_response(&body)
            .expect_err("a `String` column should be rejected");
        let message = invalid_request_message(&error);
        expect_that!(
            message.as_str(),
            eq(
                "The `id` column of the ClickHouse query must have type `UUID`, but it has type `String`."
            )
        );
    }

    #[gtest]
    fn rejects_nullable_uuid_type() {
        let body = format!("[\"id\"]\n[\"Nullable(UUID)\"]\n[\"{}\"]\n", Uuid::now_v7());
        let error = parse_inference_id_query_response(&body)
            .expect_err("a `Nullable(UUID)` column should be rejected");
        let message = invalid_request_message(&error);
        expect_that!(message.as_str(), contains_substring("Nullable(UUID)"));
    }

    #[gtest]
    fn rejects_missing_header() {
        let error = parse_inference_id_query_response("")
            .expect_err("an empty response should be rejected");
        let message = invalid_request_message(&error);
        expect_that!(
            message.as_str(),
            contains_substring("missing the column names")
        );
    }

    #[gtest]
    fn rejects_response_in_another_format() {
        let body = format!("{}\n", Uuid::now_v7());
        let error = parse_inference_id_query_response(&body)
            .expect_err("a response in another format should be rejected");
        let message = invalid_request_message(&error);
        expect_that!(
            message.as_str(),
            contains_substring("Remove any `FORMAT` clause")
        );
    }

    #[gtest]
    fn rejects_too_many_rows() {
        let ids: Vec<String> = (0..=MAX_INFERENCE_ID_QUERY_ROWS)
            .map(|_| Uuid::now_v7().to_string())
            .collect();
        let rows: Vec<&str> = ids.iter().map(String::as_str).collect();
        let error = parse_inference_id_query_response(&response_body(&rows))
            .expect_err("more than the maximum number of rows should be rejected");
        let message = invalid_request_message(&error);
        expect_that!(
            message.as_str(),
            eq("The ClickHouse query returned more than 10000 rows. It must return at most 10000.")
        );
    }

    #[gtest]
    fn accepts_maximum_rows() {
        let ids: Vec<String> = (0..MAX_INFERENCE_ID_QUERY_ROWS)
            .map(|_| Uuid::now_v7().to_string())
            .collect();
        let rows: Vec<&str> = ids.iter().map(String::as_str).collect();
        let parsed = parse_inference_id_query_response(&response_body(&rows))
            .expect("exactly the maximum number of rows should be accepted");
        expect_that!(parsed.len(), eq(MAX_INFERENCE_ID_QUERY_ROWS));
    }

    #[gtest]
    fn rejects_duplicate_ids() {
        let id = Uuid::now_v7();
        let other = Uuid::now_v7();
        let id_text = id.to_string();
        let other_text = other.to_string();
        let body = response_body(&[&id_text, &other_text, &id_text, &id_text]);
        let error =
            parse_inference_id_query_response(&body).expect_err("duplicate ids should be rejected");
        let expected = format!(
            "The ClickHouse query returned 1 duplicate ids. Each id must appear once. Duplicates: {id}"
        );
        let message = invalid_request_message(&error);
        expect_that!(message.as_str(), eq(expected.as_str()));
    }

    #[gtest]
    fn rejects_unparseable_row() {
        let body = format!(
            "[\"id\"]\n[\"UUID\"]\n[\"{}\"]\n[\"not-a-uuid\"]\n",
            Uuid::now_v7()
        );
        let error = parse_inference_id_query_response(&body)
            .expect_err("a row that is not a UUID should be rejected");
        let message = invalid_request_message(&error);
        expect_that!(
            message.as_str(),
            eq("Row 2 of the ClickHouse query result is not a single UUID.")
        );
    }

    #[gtest]
    fn formats_ids_for_error_with_overflow() {
        let ids: Vec<Uuid> = (0..12).map(|_| Uuid::now_v7()).collect();
        let formatted = format_ids_for_error(&ids);
        expect_that!(formatted.as_str(), ends_with(", and 2 more"));
        expect_that!(formatted.as_str(), contains_substring(ids[9].to_string()));
        expect_that!(
            formatted.as_str(),
            not(contains_substring(ids[10].to_string()))
        );
    }

    #[gtest]
    #[tokio::test]
    async fn sends_query_unmodified_with_readonly_settings() {
        let query = "WITH picked AS (SELECT id FROM ChatInference LIMIT 1 BY episode_id) \
                     SELECT id FROM picked";
        let id = Uuid::now_v7();
        let mut mock = MockClickHouseClient::new();
        mock.expect_run_query_with_settings()
            .withf(move |sent_query, settings, max_response_bytes| {
                sent_query == query
                    && *max_response_bytes == 1_048_576
                    && settings.len() == 9
                    && settings.get("readonly") == Some(&"1")
                    && settings.get("max_execution_time") == Some(&"60")
                    && settings.get("timeout_overflow_mode") == Some(&"throw")
                    && settings.get("limit") == Some(&"10001")
                    && settings.get("max_result_bytes") == Some(&"1048576")
                    && settings.get("result_overflow_mode") == Some(&"throw")
                    && settings.get("wait_end_of_query") == Some(&"1")
                    && settings.get("http_write_exception_in_output_format") == Some(&"0")
                    && settings.get("default_format")
                        == Some(&"JSONCompactEachRowWithNamesAndTypes")
            })
            .times(1)
            .returning(move |_, _, _| Ok(ok_response(response_body(&[&id.to_string()]))));
        let clickhouse = ClickHouseConnectionInfo::new_mock(Arc::new(mock));

        let ids = run_inference_id_query(&clickhouse, query, Duration::from_secs(60))
            .await
            .expect("query should succeed");
        expect_that!(&ids, elements_are![eq(&id)]);
    }

    #[gtest]
    #[tokio::test]
    async fn rejects_response_with_format_override() {
        let mut mock = MockClickHouseClient::new();
        mock.expect_run_query_with_settings().returning(|_, _, _| {
            Ok(SettingsQueryResponse::Success {
                body: "0195d3a4-0000-7000-8000-000000000000\n".to_string(),
                format: Some("TSV".to_string()),
            })
        });
        let clickhouse = ClickHouseConnectionInfo::new_mock(Arc::new(mock));

        let error = run_inference_id_query(
            &clickhouse,
            "SELECT id FROM ChatInference LIMIT 1 FORMAT TSV",
            Duration::from_secs(60),
        )
        .await
        .expect_err("a response in another format should be rejected");
        let message = invalid_request_message(&error);
        expect_that!(
            message.as_str(),
            eq(
                "The ClickHouse query must not set its own output format. Remove any `FORMAT` clause from the query."
            )
        );
    }

    #[gtest]
    #[tokio::test]
    async fn maps_query_exceptions_to_invalid_request() {
        let mut mock = MockClickHouseClient::new();
        mock.expect_run_query_with_settings().returning(|_, _, _| {
            Ok(SettingsQueryResponse::QueryException {
                message:
                    "Code: 164. DB::Exception: Cannot execute query in readonly mode. (READONLY)\n"
                        .to_string(),
            })
        });
        let clickhouse = ClickHouseConnectionInfo::new_mock(Arc::new(mock));

        let error = run_inference_id_query(
            &clickhouse,
            "INSERT INTO FUNCTION null('x UInt8') VALUES (1)",
            Duration::from_secs(60),
        )
        .await
        .expect_err("a ClickHouse query exception should fail");
        expect_that!(error.status_code(), eq(http::StatusCode::BAD_REQUEST));
        let message = invalid_request_message(&error);
        expect_that!(
            message.as_str(),
            eq(
                "The ClickHouse query failed: Code: 164. DB::Exception: Cannot execute query in readonly mode. (READONLY)"
            )
        );
    }

    #[gtest]
    #[tokio::test]
    async fn rejects_oversized_response() {
        let mut mock = MockClickHouseClient::new();
        mock.expect_run_query_with_settings()
            .returning(|_, _, _| Ok(SettingsQueryResponse::ResponseTooLarge));
        let clickhouse = ClickHouseConnectionInfo::new_mock(Arc::new(mock));

        let error = run_inference_id_query(&clickhouse, "SELECT 1", Duration::from_secs(60))
            .await
            .expect_err("an oversized response should fail");
        expect_that!(error.status_code(), eq(http::StatusCode::BAD_REQUEST));
        let message = invalid_request_message(&error);
        expect_that!(
            message.as_str(),
            eq(
                "The ClickHouse query response is larger than 1048576 bytes. It must return a single `id` column of at most 10000 rows."
            )
        );
    }

    #[gtest]
    #[tokio::test]
    async fn keeps_request_failures_as_server_errors() {
        let mut mock = MockClickHouseClient::new();
        mock.expect_run_query_with_settings().returning(|_, _, _| {
            Err(DelayedError::new(ErrorDetails::ClickHouseQuery {
                message: "ClickHouse request failed with status 502 Bad Gateway: <html></html>"
                    .to_string(),
            }))
        });
        let clickhouse = ClickHouseConnectionInfo::new_mock(Arc::new(mock));

        let error = run_inference_id_query(&clickhouse, "SELECT 1", Duration::from_secs(60))
            .await
            .expect_err("a failed request should fail");
        let is_query_error = matches!(error.get_details(), ErrorDetails::ClickHouseQuery { .. });
        expect_that!(is_query_error, eq(true));
        expect_that!(
            error.status_code(),
            eq(http::StatusCode::INTERNAL_SERVER_ERROR)
        );
    }

    #[gtest]
    #[tokio::test]
    async fn passes_through_connection_errors() {
        let mut mock = MockClickHouseClient::new();
        mock.expect_run_query_with_settings().returning(|_, _, _| {
            Err(DelayedError::new(ErrorDetails::ClickHouseConnection {
                message: "ClickHouse is disabled, so the query cannot run.".to_string(),
            }))
        });
        let clickhouse = ClickHouseConnectionInfo::new_mock(Arc::new(mock));

        let error = run_inference_id_query(&clickhouse, "SELECT 1", Duration::from_secs(60))
            .await
            .expect_err("a connection error should fail");
        let is_connection_error = matches!(
            error.get_details(),
            ErrorDetails::ClickHouseConnection { .. }
        );
        expect_that!(is_connection_error, eq(true));
    }
}
