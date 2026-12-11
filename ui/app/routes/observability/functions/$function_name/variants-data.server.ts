import { getTensorZeroClient } from "~/utils/tensorzero.server";
import type {
  FunctionConfig,
  GetVariantSamplingProbabilitiesResponse,
  InferenceCountByVariant,
} from "~/types/tensorzero";
import { DEFAULT_FUNCTION } from "~/utils/constants";

export type VariantCountWithMetadata = Omit<
  InferenceCountByVariant,
  "inference_count"
> & {
  inference_count: number;
  type: string;
  weight: number | null;
  is_active: boolean;
};

export interface VariantsSectionData {
  variant_counts: VariantCountWithMetadata[];
  has_active_filter: boolean;
}

export async function fetchVariantsSectionData(params: {
  function_name: string;
  function_config: FunctionConfig;
  variantSamplingProbabilitiesPromise: Promise<
    GetVariantSamplingProbabilitiesResponse["probabilities"]
  > | null;
}): Promise<VariantsSectionData> {
  const {
    function_name,
    function_config,
    variantSamplingProbabilitiesPromise,
  } = params;

  const client = getTensorZeroClient();
  const [variant_counts, samplingProbabilities] = await Promise.all([
    client.getInferenceCount(function_name, {
      groupBy: "variant",
    }),
    variantSamplingProbabilitiesPromise ?? Promise.resolve(null),
  ]);

  const hasActiveFilter = samplingProbabilities !== null;
  const isVariantActive = (variantName: string): boolean =>
    hasActiveFilter && (samplingProbabilities[variantName] ?? 0) > 0;

  const observedVariants = new Set<string>();
  const variant_counts_with_metadata = (
    variant_counts.count_by_variant ?? []
  ).map((variant_count) => {
    observedVariants.add(variant_count.variant_name);
    const variant_config = function_config.variants[variant_count.variant_name];
    return {
      ...variant_count,
      inference_count: Number(variant_count.inference_count),
      type:
        function_name === DEFAULT_FUNCTION
          ? "chat_completion"
          : (variant_config?.inner.type ?? "unknown"),
      weight:
        function_name === DEFAULT_FUNCTION
          ? null
          : (variant_config?.inner.weight ?? null),
      is_active: isVariantActive(variant_count.variant_name),
    };
  });

  // Add configured variants that have no inferences yet
  if (function_name !== DEFAULT_FUNCTION) {
    for (const [variant_name, variant_config] of Object.entries(
      function_config.variants,
    )) {
      if (!observedVariants.has(variant_name)) {
        variant_counts_with_metadata.push({
          variant_name,
          inference_count: 0,
          last_used_at: "",
          type: variant_config.inner.type,
          weight: variant_config.inner.weight,
          is_active: isVariantActive(variant_name),
        });
      }
    }
  }

  return {
    variant_counts: variant_counts_with_metadata,
    has_active_filter: hasActiveFilter,
  };
}
