/**
 * Re-export `@tensorzero/tensorzero-node` types through a local module so UI
 * code can import them without forcing Vite/Storybook to bundle the native
 * client.
 *
 * Because this file only uses `export type`, the generated JavaScript tree
 * contains no runtime import of `@tensorzero/tensorzero-node`.
 *
 * When importing Rust binding types in browser components, prefer this module.
 *
 * BAD: `import type { StoredInput } from "@tensorzero/tensorzero-node";`
 * GOOD: `import type { StoredInput } from "~/types/tensorzero";`
 */
export type * from "@tensorzero/tensorzero-node";

/**
 * Response for the autopilot status endpoint.
 * Indicates whether autopilot is configured on the gateway.
 */
export interface AutopilotStatusResponse {
  enabled: boolean;
}

export interface ExperimentationWeightsConfig {
  candidate_variants: Record<string, number>;
  fallback_variants: string[];
}

export interface GetExperimentationWeightsResponse {
  function_name: string;
  can_override: boolean;
  override_disabled_reason?: string;
  is_overridden: boolean;
  available_variants: string[];
  base_weights?: ExperimentationWeightsConfig;
  effective_weights?: ExperimentationWeightsConfig;
  updated_at?: string;
}

export interface UpdateExperimentationWeightsRequest {
  candidate_variants: Record<string, number>;
  fallback_variants: string[];
}
