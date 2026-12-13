import { Suspense, useMemo, useState } from "react";
import { Await, useNavigate, useSearchParams } from "react-router";
import { Skeleton } from "~/components/ui/skeleton";
import { SectionHeader, SectionLayout } from "~/components/layout/PageLayout";
import { SectionAsyncErrorState } from "~/components/ui/error/ErrorContentPrimitives";
import { MetricSelector } from "~/components/function/variant/MetricSelector";
import { VariantPerformance } from "~/components/function/variant/VariantPerformance";
import type { VariantScope } from "~/components/function/variant/ActiveVariantsToggle";
import type { MetricsSectionData } from "./metrics-data.server";

interface MetricsSectionProps {
  metricsData: Promise<MetricsSectionData>;
  functionName: string;
  locationKey: string;
}

export function MetricsSection({
  metricsData,
  functionName,
  locationKey,
}: MetricsSectionProps) {
  const [scope, setScope] = useState<VariantScope>("active");

  return (
    <SectionLayout>
      <SectionHeader heading="Metrics" />
      <Suspense key={`metrics-${locationKey}`} fallback={<MetricsSkeleton />}>
        <Await
          resolve={metricsData}
          errorElement={
            <SectionAsyncErrorState defaultMessage="Failed to load metrics data" />
          }
        >
          {(data) => (
            <MetricsContent
              data={data}
              functionName={functionName}
              scope={scope}
              onScopeChange={setScope}
            />
          )}
        </Await>
      </Suspense>
    </SectionLayout>
  );
}

function MetricsContent({
  data,
  functionName,
  scope,
  onScopeChange,
}: {
  data: MetricsSectionData;
  functionName: string;
  scope: VariantScope;
  onScopeChange: (scope: VariantScope) => void;
}) {
  const {
    metricsWithFeedback,
    variant_performances,
    summary_performances,
    activeVariantNames,
    nowIso,
  } = data;
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();

  const metric_name = searchParams.get("metric_name") || "";

  const handleMetricChange = (metric: string) => {
    const newSearchParams = new URLSearchParams(window.location.search);
    newSearchParams.set("metric_name", metric);
    navigate(`?${newSearchParams.toString()}`, { preventScrollReset: true });
  };

  const metricsExcludingDemonstrations = useMemo(
    () => ({
      metrics: metricsWithFeedback.metrics.filter(
        ({ metric_type }) => metric_type !== "demonstration",
      ),
    }),
    [metricsWithFeedback],
  );

  return (
    <>
      <MetricSelector
        metricsWithFeedback={metricsExcludingDemonstrations}
        selectedMetric={metric_name || ""}
        onMetricChange={handleMetricChange}
      />
      {variant_performances !== undefined &&
        summary_performances !== undefined && (
          <VariantPerformance
            variant_performances={variant_performances}
            summary_performances={summary_performances}
            metric_name={metric_name}
            function_name={functionName}
            activeVariantNames={activeVariantNames}
            scope={scope}
            onScopeChange={onScopeChange}
            nowIso={nowIso}
          />
        )}
    </>
  );
}

function MetricsSkeleton() {
  return (
    <>
      <Skeleton className="mb-4 h-10 w-64" />
      <Skeleton className="h-64 w-full" />
    </>
  );
}
