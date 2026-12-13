import { getTensorZeroClient } from "~/utils/tensorzero.server";
import type { GetVariantSamplingProbabilitiesResponse } from "~/types/tensorzero";
import type { getConfig } from "~/utils/config/index.server";
import {
  computePerformanceWindowBounds,
  resolvePerformancePeriod,
  type PerformancePeriod,
  type PerformanceWindow,
} from "~/components/function/variant/variant-performance-utils";

export type MetricsSectionData = {
  metricsWithFeedback: Awaited<
    ReturnType<
      ReturnType<typeof getTensorZeroClient>["getFunctionMetricsWithFeedback"]
    >
  >;
  variant_performances:
    | Awaited<
        ReturnType<
          ReturnType<typeof getTensorZeroClient>["getVariantPerformances"]
        >
      >["performances"]
    | undefined;
  summary_performances:
    | Awaited<
        ReturnType<
          ReturnType<typeof getTensorZeroClient>["getVariantPerformances"]
        >
      >["performances"]
    | undefined;
  activeVariantNames: string[] | undefined;
  nowIso: string;
};

export async function fetchMetricsSectionData(params: {
  function_name: string;
  metric_name: string | undefined;
  performance_window: PerformanceWindow;
  time_granularity: PerformancePeriod;
  variantSamplingProbabilitiesPromise: Promise<
    GetVariantSamplingProbabilitiesResponse["probabilities"]
  > | null;
  config: Awaited<ReturnType<typeof getConfig>>;
}): Promise<MetricsSectionData> {
  const {
    function_name,
    metric_name,
    performance_window,
    time_granularity,
    variantSamplingProbabilitiesPromise,
    config,
  } = params;

  const client = getTensorZeroClient();
  const effectivePeriod = resolvePerformancePeriod(
    performance_window,
    time_granularity,
  );
  const nowMs = Date.now();
  const { startTimeIso } = computePerformanceWindowBounds(
    performance_window,
    effectivePeriod,
    nowMs,
  );
  const hasMetric = Boolean(metric_name && config.metrics[metric_name]);

  const [
    metricsWithFeedback,
    variant_performances,
    summary_performances,
    probabilities,
  ] = await Promise.all([
    client.getFunctionMetricsWithFeedback(function_name),
    hasMetric && metric_name
      ? client
          .getVariantPerformances(
            function_name,
            metric_name,
            effectivePeriod,
            undefined,
            startTimeIso,
          )
          .then((response) => response.performances)
      : Promise.resolve(undefined),
    hasMetric && metric_name
      ? client
          .getVariantPerformances(
            function_name,
            metric_name,
            "cumulative",
            undefined,
            startTimeIso,
          )
          .then((response) => response.performances)
      : Promise.resolve(undefined),
    variantSamplingProbabilitiesPromise ?? Promise.resolve(undefined),
  ]);

  const activeVariantNames = probabilities
    ? Object.entries(probabilities)
        .filter(([, prob]) => prob !== undefined && prob > 0)
        .map(([name]) => name)
    : undefined;

  return {
    metricsWithFeedback,
    variant_performances,
    summary_performances,
    activeVariantNames,
    nowIso: new Date(nowMs).toISOString(),
  };
}
