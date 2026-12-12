import type {
  CumulativeFeedbackTimeSeriesPoint,
  FunctionConfig,
  GetExperimentationWeightsResponse,
} from "~/types/tensorzero";
import {
  ExperimentationPieChart,
  type VariantWeight,
} from "~/components/experimentation/PieChart";
import { DEFAULT_FUNCTION } from "~/utils/constants";
import { memo, useCallback, useState } from "react";
import {
  ActiveVariantsToggle,
  type VariantScope,
} from "~/components/function/variant/ActiveVariantsToggle";
import { FeedbackCountsTimeseries } from "~/components/function/variant/FeedbackCountsTimeseries";
import { FeedbackMeansTimeseries } from "~/components/function/variant/FeedbackMeansTimeseries";
import { useSnapshotHash } from "~/hooks/use-snapshot-hash";
import { useTimeGranularityParam } from "~/hooks/use-time-granularity-param";
import { transformFeedbackTimeseries } from "~/components/function/variant/FeedbackSamplesTimeseries";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "~/components/ui/tabs";
import { CHART_COLORS } from "~/utils/chart";
import {
  ExperimentationWeightsControls,
  ExperimentationWeightsEditor,
} from "./ExperimentationWeightsEditor";

interface FunctionExperimentationProps {
  functionConfig: FunctionConfig;
  functionName: string;
  feedbackTimeseries?: CumulativeFeedbackTimeSeriesPoint[];
  variantSamplingProbabilities: { [key in string]?: number };
  experimentationWeights?: GetExperimentationWeightsResponse;
}

export const FunctionExperimentation = memo(function FunctionExperimentation({
  functionConfig,
  functionName,
  feedbackTimeseries,
  variantSamplingProbabilities,
  experimentationWeights,
}: FunctionExperimentationProps) {
  const snapshotHash = useSnapshotHash();
  const [isEditingWeights, setIsEditingWeights] = useState(false);
  const handleCloseEditor = useCallback(() => setIsEditingWeights(false), []);
  const handleToggleEditor = useCallback(
    () => setIsEditingWeights((prev) => !prev),
    [],
  );
  const [timeGranularity, onTimeGranularityChange] = useTimeGranularityParam(
    "cumulative_feedback_time_granularity",
    "week",
  );

  // Convert the probabilities from the loader to VariantWeight format
  const variantWeights: VariantWeight[] = Object.entries(
    variantSamplingProbabilities,
  )
    .filter(
      ([_variant_name, weight]) =>
        // Technically unnecessary, but ts-rs annotates maps with values as potentially undefined types,
        // so this makes the type cast below obviously safe.
        weight !== undefined,
    )
    .map(([variant_name, weight]) => ({
      variant_name,
      weight: weight as number,
    }))
    .sort((a, b) => a.variant_name.localeCompare(b.variant_name));

  const activeVariantWeights = variantWeights.filter((v) => v.weight > 0);
  const [weightsScope, setWeightsScope] = useState<VariantScope>(() =>
    activeVariantWeights.length > 0 ? "active" : "all",
  );

  // Don't render experimentation section for the default function
  if (functionName === DEFAULT_FUNCTION) {
    return null;
  }

  // Don't render if there are no variant weights
  if (variantWeights.length === 0) {
    return null;
  }

  const displayedVariantWeights =
    weightsScope === "active" ? activeVariantWeights : variantWeights;

  // Transform feedback timeseries data once for both charts
  const shouldShowTimeseries =
    functionConfig.experimentation.base.type === "adaptive" &&
    feedbackTimeseries &&
    feedbackTimeseries.length > 0;

  const { countsData, meansData, variantNames } = shouldShowTimeseries
    ? transformFeedbackTimeseries(feedbackTimeseries!, timeGranularity)
    : { countsData: [], meansData: [], variantNames: [] };

  // Extract metric name for adaptive experimentation
  const metricName =
    functionConfig.experimentation.base.type === "adaptive"
      ? functionConfig.experimentation.base.metric
      : "";

  // Create a centralized chart config to ensure consistent colors across all panels
  // Use union of displayed weights and active feedback timeseries variants
  const allVariantNames = new Set([
    ...displayedVariantWeights.map((v) => v.variant_name),
    ...variantNames,
  ]);
  const sortedVariantNames = Array.from(allVariantNames).sort((a, b) =>
    a.localeCompare(b),
  );

  const chartConfig: Record<string, { label: string; color: string }> =
    sortedVariantNames.reduce(
      (config, variantName, index) => ({
        ...config,
        [variantName]: {
          label: variantName,
          color: CHART_COLORS[index % CHART_COLORS.length],
        },
      }),
      {},
    );

  return (
    <Tabs defaultValue="weights" className="w-full">
      {shouldShowTimeseries && (
        <TabsList>
          <TabsTrigger value="weights">Variant Weights</TabsTrigger>
          <TabsTrigger value="means">Estimated Performance</TabsTrigger>
          <TabsTrigger value="counts">Feedback Count</TabsTrigger>
        </TabsList>
      )}
      <TabsContent value="weights">
        <ExperimentationPieChart
          variantWeights={displayedVariantWeights}
          chartConfig={chartConfig}
          description={
            experimentationWeights?.is_overridden && !snapshotHash
              ? "Current sampling probabilities — overridden from filesystem config."
              : undefined
          }
          headerAction={
            <div className="flex flex-wrap items-center gap-2">
              {experimentationWeights && !snapshotHash && (
                <ExperimentationWeightsControls
                  weights={experimentationWeights}
                  isEditing={isEditingWeights}
                  onToggleEditor={handleToggleEditor}
                />
              )}
              <ActiveVariantsToggle
                value={weightsScope}
                onValueChange={setWeightsScope}
                activeCount={activeVariantWeights.length}
                totalCount={variantWeights.length}
              />
            </div>
          }
          footer={
            isEditingWeights && experimentationWeights && !snapshotHash ? (
              <ExperimentationWeightsEditor
                weights={experimentationWeights}
                scope={weightsScope}
                onScopeChange={setWeightsScope}
                onClose={handleCloseEditor}
              />
            ) : undefined
          }
        />
      </TabsContent>
      {shouldShowTimeseries && (
        <>
          <TabsContent value="means">
            <FeedbackMeansTimeseries
              meansData={meansData}
              countsData={countsData}
              variantNames={variantNames}
              timeGranularity={timeGranularity}
              metricName={metricName}
              time_granularity={timeGranularity}
              onTimeGranularityChange={onTimeGranularityChange}
              chartConfig={chartConfig}
            />
          </TabsContent>
          <TabsContent value="counts">
            <FeedbackCountsTimeseries
              countsData={countsData}
              variantNames={variantNames}
              timeGranularity={timeGranularity}
              metricName={metricName}
              time_granularity={timeGranularity}
              onTimeGranularityChange={onTimeGranularityChange}
              chartConfig={chartConfig}
            />
          </TabsContent>
        </>
      )}
    </Tabs>
  );
});
