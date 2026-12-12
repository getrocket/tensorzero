import { getTensorZeroClient } from "~/utils/tensorzero.server";
import type {
  FunctionConfig,
  GetExperimentationWeightsResponse,
  GetVariantSamplingProbabilitiesResponse,
  TimeWindow,
} from "~/types/tensorzero";

export type ExperimentationSectionData = {
  feedback_timeseries:
    | Awaited<
        ReturnType<
          ReturnType<
            typeof getTensorZeroClient
          >["getCumulativeFeedbackTimeseries"]
        >
      >
    | undefined;
  variant_sampling_probabilities: GetVariantSamplingProbabilitiesResponse["probabilities"];
  experimentation_weights: GetExperimentationWeightsResponse;
};

export async function fetchExperimentationSectionData(params: {
  function_name: string;
  function_config: FunctionConfig;
  time_granularity: TimeWindow;
  variantSamplingProbabilitiesPromise: Promise<
    GetVariantSamplingProbabilitiesResponse["probabilities"]
  >;
}): Promise<ExperimentationSectionData> {
  const {
    function_name,
    function_config,
    time_granularity,
    variantSamplingProbabilitiesPromise,
  } = params;

  const client = getTensorZeroClient();

  const feedbackParams =
    function_config.experimentation.base.type === "adaptive"
      ? {
          metric_name: function_config.experimentation.base.metric,
          variant_names:
            function_config.experimentation.base.candidate_variants,
        }
      : null;

  const [
    feedback_timeseries,
    variant_sampling_probabilities,
    experimentation_weights,
  ] = await Promise.all([
    feedbackParams
      ? client.getCumulativeFeedbackTimeseries({
          function_name,
          ...feedbackParams,
          time_window: time_granularity,
          max_periods: 10,
        })
      : Promise.resolve(undefined),
    variantSamplingProbabilitiesPromise,
    client.getExperimentationWeights(function_name),
  ]);

  return {
    feedback_timeseries,
    variant_sampling_probabilities,
    experimentation_weights,
  };
}
