//! Internal endpoints for reading, updating, and clearing per-function static
//! experimentation weight overrides backed by Postgres (`ROC-585`).

use std::collections::BTreeMap;

use axum::Json;
use axum::extract::{Path, State};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tracing::instrument;

use crate::db::postgres::experimentation_overrides::{
    ExperimentationWeightOverride, delete_experimentation_weight_override,
    get_experimentation_weight_override, upsert_experimentation_weight_override,
};
use crate::error::{Error, ErrorDetails};
use crate::function::{DEFAULT_FUNCTION_NAME, FunctionConfig};
#[expect(
    clippy::disallowed_types,
    reason = "experimentation weight override handlers need SwappableAppStateData to read base_config and hot-swap live weights"
)]
use crate::utils::gateway::{StructuredJson, SwappableAppStateData};

/// Static experimentation weights shape (`candidate_variants` + `fallback_variants`).
#[derive(ts_rs::TS, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[ts(export)]
pub struct ExperimentationWeightsConfig {
    pub candidate_variants: BTreeMap<String, f64>,
    pub fallback_variants: Vec<String>,
}

/// Response for `GET` / `PUT` / `DELETE /internal/functions/{function_name}/experimentation_weights`.
#[derive(ts_rs::TS, Clone, Debug, Serialize, Deserialize)]
#[ts(export, optional_fields)]
pub struct GetExperimentationWeightsResponse {
    pub function_name: String,
    /// Whether live weight overrides can be saved for this function.
    pub can_override: bool,
    /// Human-readable explanation when `can_override` is `false`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub override_disabled_reason: Option<String>,
    /// Whether a Postgres override is currently active over the git TOML weights.
    pub is_overridden: bool,
    /// Sorted list of all variant names defined in git TOML for this function.
    pub available_variants: Vec<String>,
    /// Weights defined in git TOML (`base_config`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub base_weights: Option<ExperimentationWeightsConfig>,
    /// Currently active weights (Postgres override if active, otherwise `base_weights`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effective_weights: Option<ExperimentationWeightsConfig>,
    /// Timestamp when the active override was last updated, if overridden.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<DateTime<Utc>>,
}

/// Request payload for `PUT /internal/functions/{function_name}/experimentation_weights`.
#[derive(ts_rs::TS, Clone, Debug, Deserialize, Serialize)]
#[ts(export)]
pub struct UpdateExperimentationWeightsRequest {
    pub candidate_variants: BTreeMap<String, f64>,
    #[serde(default)]
    pub fallback_variants: Vec<String>,
}

fn build_response(
    function_name: String,
    base_func: &FunctionConfig,
    postgres_enabled: bool,
    stored_override: Option<&ExperimentationWeightOverride>,
) -> GetExperimentationWeightsResponse {
    let mut available_variants: Vec<String> = base_func.variants().keys().cloned().collect();
    available_variants.sort();

    let base_static = base_func.static_experimentation_weights();
    let base_weights = base_static
        .as_ref()
        .map(
            |(candidate_variants, fallback_variants)| ExperimentationWeightsConfig {
                candidate_variants: candidate_variants.clone(),
                fallback_variants: fallback_variants.clone(),
            },
        );

    let (can_override, override_disabled_reason) = if !postgres_enabled {
        (
            false,
            Some("Postgres is not configured on the gateway.".to_string()),
        )
    } else if base_weights.is_none() {
        (
            false,
            Some(
                "Weight overrides are only supported for static experimentation configs."
                    .to_string(),
            ),
        )
    } else if available_variants.is_empty() {
        (
            false,
            Some("Function has no configured variants.".to_string()),
        )
    } else {
        (true, None)
    };

    match stored_override {
        Some(ov) => GetExperimentationWeightsResponse {
            function_name,
            can_override,
            override_disabled_reason,
            is_overridden: true,
            available_variants,
            base_weights,
            effective_weights: Some(ExperimentationWeightsConfig {
                candidate_variants: ov.candidate_variants.clone(),
                fallback_variants: ov.fallback_variants.clone(),
            }),
            updated_at: Some(ov.updated_at),
        },
        None => GetExperimentationWeightsResponse {
            function_name,
            can_override,
            override_disabled_reason,
            is_overridden: false,
            available_variants,
            effective_weights: base_weights.clone(),
            base_weights,
            updated_at: None,
        },
    }
}

/// Handler for `GET /internal/functions/{function_name}/experimentation_weights`.
#[expect(
    clippy::disallowed_types,
    reason = "handler needs SwappableAppStateData to inspect base_config and active Postgres overrides"
)]
#[instrument(name = "experimentation_weights.get", skip_all, fields(function_name = %function_name))]
pub async fn get_experimentation_weights_handler(
    State(swap_state): State<SwappableAppStateData>,
    Path(function_name): Path<String>,
) -> Result<Json<GetExperimentationWeightsResponse>, Error> {
    if function_name == DEFAULT_FUNCTION_NAME {
        return Err(Error::new(ErrorDetails::InvalidRequest {
            message: format!(
                "Experimentation weight overrides are not supported for `{DEFAULT_FUNCTION_NAME}`."
            ),
        }));
    }

    let base_config = swap_state.base_config();
    let base_func = base_config.get_function(&function_name)?.into_owned();
    let postgres = swap_state.postgres_connection_info();
    let pool = postgres.get_pool();

    let stored_override = if let Some(pool) = pool {
        get_experimentation_weight_override(pool, &function_name).await?
    } else {
        None
    };

    Ok(Json(build_response(
        function_name,
        base_func.as_ref(),
        pool.is_some(),
        stored_override.as_ref(),
    )))
}

/// Handler for `PUT /internal/functions/{function_name}/experimentation_weights`.
#[expect(
    clippy::disallowed_types,
    reason = "handler needs SwappableAppStateData to validate against base_config and hot-swap live weights"
)]
#[instrument(name = "experimentation_weights.update", skip_all, fields(function_name = %function_name))]
pub async fn update_experimentation_weights_handler(
    State(swap_state): State<SwappableAppStateData>,
    Path(function_name): Path<String>,
    StructuredJson(request): StructuredJson<UpdateExperimentationWeightsRequest>,
) -> Result<Json<GetExperimentationWeightsResponse>, Error> {
    if function_name == DEFAULT_FUNCTION_NAME {
        return Err(Error::new(ErrorDetails::InvalidRequest {
            message: format!(
                "Experimentation weight overrides are not supported for `{DEFAULT_FUNCTION_NAME}`."
            ),
        }));
    }

    let postgres = swap_state.postgres_connection_info();
    let Some(pool) = postgres.get_pool() else {
        return Err(Error::new(ErrorDetails::InvalidRequest {
            message:
                "Experimentation weight overrides require Postgres (`TENSORZERO_POSTGRES_URL`)."
                    .to_string(),
        }));
    };

    let base_config = swap_state.base_config();
    let base_func = base_config.get_function(&function_name)?.into_owned();

    // Validate before writing so invalid weights or unknown variants are rejected cleanly.
    let _ = base_func.with_static_experimentation_override(
        &request.candidate_variants,
        &request.fallback_variants,
    )?;

    let saved = upsert_experimentation_weight_override(
        pool,
        &function_name,
        &request.candidate_variants,
        &request.fallback_variants,
    )
    .await?;

    swap_state
        .sync_experimentation_overrides_from_postgres()
        .await?;

    Ok(Json(build_response(
        function_name,
        base_func.as_ref(),
        true,
        Some(&saved),
    )))
}

/// Handler for `DELETE /internal/functions/{function_name}/experimentation_weights`.
#[expect(
    clippy::disallowed_types,
    reason = "handler needs SwappableAppStateData to revert live weights to base_config"
)]
#[instrument(name = "experimentation_weights.clear", skip_all, fields(function_name = %function_name))]
pub async fn clear_experimentation_weights_handler(
    State(swap_state): State<SwappableAppStateData>,
    Path(function_name): Path<String>,
) -> Result<Json<GetExperimentationWeightsResponse>, Error> {
    if function_name == DEFAULT_FUNCTION_NAME {
        return Err(Error::new(ErrorDetails::InvalidRequest {
            message: format!(
                "Experimentation weight overrides are not supported for `{DEFAULT_FUNCTION_NAME}`."
            ),
        }));
    }

    let postgres = swap_state.postgres_connection_info();
    let Some(pool) = postgres.get_pool() else {
        return Err(Error::new(ErrorDetails::InvalidRequest {
            message:
                "Experimentation weight overrides require Postgres (`TENSORZERO_POSTGRES_URL`)."
                    .to_string(),
        }));
    };

    let base_config = swap_state.base_config();
    let base_func = base_config.get_function(&function_name)?.into_owned();

    delete_experimentation_weight_override(pool, &function_name).await?;
    swap_state
        .sync_experimentation_overrides_from_postgres()
        .await?;

    Ok(Json(build_response(
        function_name,
        base_func.as_ref(),
        true,
        None,
    )))
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};
    use std::sync::Arc;

    use chrono::Utc;
    use googletest::prelude::*;

    use super::*;
    use crate::experimentation::{
        ExperimentationConfig, ExperimentationConfigWithNamespaces, StaticExperimentationConfig,
        WeightedVariants,
    };
    use crate::function::FunctionConfigChat;
    use crate::variant::{ChatCompletionConfig, VariantConfig, VariantInfo};

    fn make_chat_function(
        variant_names: &[&str],
        experimentation: ExperimentationConfig,
    ) -> FunctionConfig {
        let variants = variant_names
            .iter()
            .map(|name| {
                (
                    (*name).to_string(),
                    Arc::new(VariantInfo {
                        inner: VariantConfig::ChatCompletion(ChatCompletionConfig::default()),
                        timeouts: Default::default(),
                        namespace: None,
                    }),
                )
            })
            .collect::<HashMap<_, _>>();

        FunctionConfig::Chat(FunctionConfigChat {
            variants,
            schemas: Default::default(),
            tools: vec![],
            tool_choice: Default::default(),
            parallel_tool_calls: None,
            description: None,
            experimentation: ExperimentationConfigWithNamespaces {
                base: experimentation,
                namespaces: HashMap::new(),
            },
            evaluators: HashMap::new(),
            all_explicit_templates_names: Default::default(),
        })
    }

    #[gtest]
    fn test_override_validation_and_build_response() {
        let base_weights = BTreeMap::from([
            ("variant_a".to_string(), 0.7),
            ("variant_b".to_string(), 0.3),
        ]);
        let func = make_chat_function(
            &["variant_a", "variant_b", "variant_c"],
            ExperimentationConfig::Static(StaticExperimentationConfig {
                candidate_variants: WeightedVariants::from_map(base_weights.clone()),
                fallback_variants: vec!["variant_c".to_string()],
            }),
        );

        let override_weights = BTreeMap::from([
            ("variant_a".to_string(), 0.2),
            ("variant_b".to_string(), 0.8),
        ]);
        let updated = func
            .with_static_experimentation_override(&override_weights, &["variant_c".to_string()])
            .expect("valid override should succeed");
        expect_that!(
            updated.static_experimentation_weights(),
            some(eq((
                override_weights.clone(),
                vec!["variant_c".to_string()]
            )))
        );

        let stored = ExperimentationWeightOverride {
            function_name: "test_fn".to_string(),
            candidate_variants: override_weights.clone(),
            fallback_variants: vec!["variant_c".to_string()],
            updated_at: Utc::now(),
        };
        let resp = build_response("test_fn".to_string(), &func, true, Some(&stored));
        expect_that!(resp.can_override, eq(true));
        expect_that!(resp.is_overridden, eq(true));
        expect_that!(
            resp.effective_weights,
            some(eq(ExperimentationWeightsConfig {
                candidate_variants: override_weights,
                fallback_variants: vec!["variant_c".to_string()],
            }))
        );
        expect_that!(
            resp.base_weights,
            some(eq(ExperimentationWeightsConfig {
                candidate_variants: base_weights,
                fallback_variants: vec!["variant_c".to_string()],
            }))
        );
    }

    #[gtest]
    fn test_override_rejects_unknown_and_invalid_weights() {
        let base_weights = BTreeMap::from([
            ("variant_a".to_string(), 0.5),
            ("variant_b".to_string(), 0.5),
        ]);
        let func = make_chat_function(
            &["variant_a", "variant_b"],
            ExperimentationConfig::Static(StaticExperimentationConfig {
                candidate_variants: WeightedVariants::from_map(base_weights),
                fallback_variants: vec![],
            }),
        );

        let unknown = BTreeMap::from([("does_not_exist".to_string(), 1.0)]);
        expect_that!(
            func.with_static_experimentation_override(&unknown, &[]),
            err(anything())
        );

        let negative = BTreeMap::from([("variant_a".to_string(), -0.5)]);
        expect_that!(
            func.with_static_experimentation_override(&negative, &[]),
            err(anything())
        );

        let all_zero_no_fallback = BTreeMap::from([("variant_a".to_string(), 0.0)]);
        expect_that!(
            func.with_static_experimentation_override(&all_zero_no_fallback, &[]),
            err(anything())
        );
    }

    #[gtest]
    fn test_default_experimentation_is_not_overridable() {
        let func = make_chat_function(&["variant_a", "variant_b"], ExperimentationConfig::Default);
        let resp = build_response("test_fn".to_string(), &func, true, None);
        expect_that!(resp.can_override, eq(false));
        expect_that!(resp.base_weights, none());

        let weights = BTreeMap::from([("variant_a".to_string(), 1.0)]);
        expect_that!(
            func.with_static_experimentation_override(&weights, &[]),
            err(anything())
        );
    }
}
