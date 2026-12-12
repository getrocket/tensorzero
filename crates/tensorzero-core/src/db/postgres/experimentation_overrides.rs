use std::collections::BTreeMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sqlx::{FromRow, PgPool, types::Json};

use crate::error::{Error, ErrorDetails};

/// Stored per-function static experimentation weight override in Postgres.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExperimentationWeightOverride {
    pub function_name: String,
    pub candidate_variants: BTreeMap<String, f64>,
    pub fallback_variants: Vec<String>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, FromRow)]
struct ExperimentationWeightOverrideRow {
    function_name: String,
    candidate_variants: Json<BTreeMap<String, f64>>,
    fallback_variants: Vec<String>,
    updated_at: DateTime<Utc>,
}

impl From<ExperimentationWeightOverrideRow> for ExperimentationWeightOverride {
    fn from(row: ExperimentationWeightOverrideRow) -> Self {
        Self {
            function_name: row.function_name,
            candidate_variants: row.candidate_variants.0,
            fallback_variants: row.fallback_variants,
            updated_at: row.updated_at,
        }
    }
}

/// Lists all stored per-function experimentation weight overrides ordered by `function_name`.
pub async fn list_experimentation_weight_overrides(
    pool: &PgPool,
) -> Result<Vec<ExperimentationWeightOverride>, Error> {
    let rows: Vec<ExperimentationWeightOverrideRow> = sqlx::query_as(
        r"
        SELECT function_name, candidate_variants, fallback_variants, updated_at
        FROM tensorzero.experimentation_weight_overrides
        ORDER BY function_name ASC
        ",
    )
    .fetch_all(pool)
    .await
    .map_err(|e| {
        Error::new(ErrorDetails::PostgresQuery {
            message: format!("Failed to list experimentation weight overrides: {e}"),
        })
    })?;

    Ok(rows.into_iter().map(Into::into).collect())
}

/// Gets the stored experimentation weight override for a single function, if one exists.
pub async fn get_experimentation_weight_override(
    pool: &PgPool,
    function_name: &str,
) -> Result<Option<ExperimentationWeightOverride>, Error> {
    let row: Option<ExperimentationWeightOverrideRow> = sqlx::query_as(
        r"
        SELECT function_name, candidate_variants, fallback_variants, updated_at
        FROM tensorzero.experimentation_weight_overrides
        WHERE function_name = $1
        ",
    )
    .bind(function_name)
    .fetch_optional(pool)
    .await
    .map_err(|e| {
        Error::new(ErrorDetails::PostgresQuery {
            message: format!(
                "Failed to fetch experimentation weight override for `{function_name}`: {e}"
            ),
        })
    })?;

    Ok(row.map(Into::into))
}

/// Inserts or updates a per-function experimentation weight override.
pub async fn upsert_experimentation_weight_override(
    pool: &PgPool,
    function_name: &str,
    candidate_variants: &BTreeMap<String, f64>,
    fallback_variants: &[String],
) -> Result<ExperimentationWeightOverride, Error> {
    let row: ExperimentationWeightOverrideRow = sqlx::query_as(
        r"
        INSERT INTO tensorzero.experimentation_weight_overrides (
            function_name,
            candidate_variants,
            fallback_variants,
            updated_at
        )
        VALUES ($1, $2, $3, NOW())
        ON CONFLICT (function_name) DO UPDATE
        SET candidate_variants = EXCLUDED.candidate_variants,
            fallback_variants = EXCLUDED.fallback_variants,
            updated_at = NOW()
        RETURNING function_name, candidate_variants, fallback_variants, updated_at
        ",
    )
    .bind(function_name)
    .bind(Json(candidate_variants))
    .bind(fallback_variants)
    .fetch_one(pool)
    .await
    .map_err(|e| {
        Error::new(ErrorDetails::PostgresQuery {
            message: format!(
                "Failed to upsert experimentation weight override for `{function_name}`: {e}"
            ),
        })
    })?;

    Ok(row.into())
}

/// Deletes a per-function experimentation weight override.
pub async fn delete_experimentation_weight_override(
    pool: &PgPool,
    function_name: &str,
) -> Result<(), Error> {
    sqlx::query(
        r"
        DELETE FROM tensorzero.experimentation_weight_overrides
        WHERE function_name = $1
        ",
    )
    .bind(function_name)
    .execute(pool)
    .await
    .map_err(|e| {
        Error::new(ErrorDetails::PostgresQuery {
            message: format!(
                "Failed to delete experimentation weight override for `{function_name}`: {e}"
            ),
        })
    })?;

    Ok(())
}
