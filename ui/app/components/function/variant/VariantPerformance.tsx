import {
  useMemo,
  useState,
  type Key,
  type ReactElement,
  type ReactNode,
} from "react";
import { useNavigate, useSearchParams } from "react-router";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  ErrorBar,
  Line,
  ReferenceLine,
  XAxis,
  YAxis,
} from "recharts";
import type { VariantPerformanceRow } from "~/types/tensorzero";
import { useConfig } from "~/context/config";
import { cn } from "~/utils/common";
import { CHART_COLORS } from "~/utils/chart";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "~/components/ui/card";
import { ChartContainer, ChartTooltip } from "~/components/ui/chart";
import { Button } from "~/components/ui/button";
import {
  ActiveVariantsToggle,
  type VariantScope,
} from "./ActiveVariantsToggle";
import {
  ALL_PERFORMANCE_PERIODS,
  ALLOWED_PERIODS_BY_WINDOW,
  LOW_SAMPLE_THRESHOLD,
  PERFORMANCE_PERIOD_LABELS,
  PERFORMANCE_WINDOW_OPTIONS,
  buildPerformanceSeriesData,
  computeConfidenceInterval,
  computeNiceScale,
  computePerformanceWindowBounds,
  computeVariantCoverageLabels,
  formatConfidenceIntervalRange,
  formatMetricAxisTick,
  formatMetricValue,
  formatShortVariantName,
  formatUtcAxisDate,
  formatUtcRangeLabel,
  formatUtcShortDate,
  generateBucketTicks,
  parsePerformancePeriod,
  parsePerformanceWindow,
  parseUtcTimestampMs,
  resolvePerformancePeriod,
  type ConfidenceInterval,
  type PerformancePeriod,
  type PerformanceWindow,
} from "./variant-performance-utils";

const ACTIVE_SERIES_PALETTE = [
  ...CHART_COLORS,
  "hsl(245 58% 58%)",
  "hsl(330 65% 55%)",
  "hsl(145 50% 42%)",
] as const;

const INACTIVE_SERIES_COLOR = "hsl(var(--muted-foreground) / 0.55)";

interface VariantPerformanceProps {
  variant_performances: VariantPerformanceRow[];
  summary_performances: VariantPerformanceRow[];
  metric_name: string;
  function_name?: string;
  activeVariantNames?: string[];
  scope?: VariantScope;
  onScopeChange?: (scope: VariantScope) => void;
  nowIso: string;
  singleVariantMode?: boolean;
}

interface SummaryIntervalRow {
  variantName: string;
  count: number;
  avgMetric: number;
  ci: ConfidenceInterval | null;
  coverageLabel?: string;
  isActive: boolean;
}

export function VariantPerformance({
  variant_performances,
  summary_performances,
  metric_name,
  function_name,
  activeVariantNames,
  scope = "active",
  onScopeChange,
  nowIso,
  singleVariantMode = false,
}: VariantPerformanceProps) {
  const config = useConfig();
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();

  const metricConfig = metric_name ? config.metrics[metric_name] : undefined;
  const isBooleanMetric = metricConfig?.type === "boolean";
  const optimizeLower =
    metricConfig && "optimize" in metricConfig
      ? metricConfig.optimize === "min"
      : false;

  const selectedWindow = parsePerformanceWindow(
    searchParams.get("perf_window"),
  );
  const effectivePeriod = resolvePerformancePeriod(
    selectedWindow,
    parsePerformancePeriod(searchParams.get("time_granularity")),
  );
  const allowedPeriods = ALLOWED_PERIODS_BY_WINDOW[selectedWindow];

  const nowMs = useMemo(() => parseUtcTimestampMs(nowIso), [nowIso]);
  const windowBounds = useMemo(
    () =>
      computePerformanceWindowBounds(selectedWindow, effectivePeriod, nowMs),
    [selectedWindow, effectivePeriod, nowMs],
  );

  const [hoveredVariant, setHoveredVariant] = useState<string | null>(null);
  const [hiddenVariants, setHiddenVariants] = useState<Set<string>>(
    () => new Set(),
  );

  const sortedActiveNames = useMemo(
    () =>
      activeVariantNames
        ? [...activeVariantNames].sort((a, b) => a.localeCompare(b))
        : [],
    [activeVariantNames],
  );
  const activeSet = useMemo(
    () => (activeVariantNames ? new Set(sortedActiveNames) : null),
    [activeVariantNames, sortedActiveNames],
  );

  const allVariantNames = useMemo(() => {
    const names = new Set<string>();
    for (const row of variant_performances) names.add(row.variant_name);
    for (const row of summary_performances) names.add(row.variant_name);
    return Array.from(names).sort((a, b) => a.localeCompare(b));
  }, [variant_performances, summary_performances]);

  const activePresentVariants = useMemo(
    () =>
      activeSet
        ? allVariantNames.filter((name) => activeSet.has(name))
        : allVariantNames,
    [allVariantNames, activeSet],
  );

  const hasScopeFilter =
    !singleVariantMode &&
    activeSet !== null &&
    onScopeChange !== undefined &&
    allVariantNames.length > activePresentVariants.length;

  const effectiveScope: VariantScope =
    hasScopeFilter && activePresentVariants.length > 0 ? scope : "all";

  const scopedVariants = useMemo(
    () =>
      effectiveScope === "active" ? activePresentVariants : allVariantNames,
    [effectiveScope, activePresentVariants, allVariantNames],
  );

  const scopedBucketRows = useMemo(() => {
    const scopedSet = new Set(scopedVariants);
    return variant_performances.filter((row) =>
      scopedSet.has(row.variant_name),
    );
  }, [variant_performances, scopedVariants]);

  const visibleVariants = useMemo(
    () => scopedVariants.filter((name) => !hiddenVariants.has(name)),
    [scopedVariants, hiddenVariants],
  );

  // One stable color rule: active variants index into sortedActiveNames, inactive are always gray.
  const colorByVariant = useMemo(() => {
    const map: Record<string, string> = {};
    if (singleVariantMode) {
      for (const name of allVariantNames) {
        map[name] = ACTIVE_SERIES_PALETTE[0];
      }
      return map;
    }

    const activeIndexByName = new Map<string, number>();
    sortedActiveNames.forEach((name, idx) => activeIndexByName.set(name, idx));

    for (const name of allVariantNames) {
      if (activeSet === null) {
        const idx = allVariantNames.indexOf(name);
        map[name] = ACTIVE_SERIES_PALETTE[idx % ACTIVE_SERIES_PALETTE.length];
      } else {
        const activeIdx = activeIndexByName.get(name);
        map[name] =
          activeIdx !== undefined
            ? ACTIVE_SERIES_PALETTE[activeIdx % ACTIVE_SERIES_PALETTE.length]
            : INACTIVE_SERIES_COLOR;
      }
    }
    return map;
  }, [allVariantNames, activeSet, sortedActiveNames, singleVariantMode]);

  const chartConfig = useMemo(
    () =>
      scopedVariants.reduce<Record<string, { label: string; color: string }>>(
        (acc, name) => ({
          ...acc,
          [name]: {
            label: formatShortVariantName(name, function_name),
            color: colorByVariant[name],
          },
        }),
        {},
      ),
    [scopedVariants, function_name, colorByVariant],
  );

  // X-axis domain matches the selected window for bounded windows, and the scoped variants'
  // history for `All` so retired variants don't stretch `Show active` into empty space.
  const { xDomain, xTicks, rangeStartMs, spansMultipleYears } = useMemo(() => {
    const earliestScopedMs =
      scopedBucketRows.length > 0
        ? Math.min(
            ...scopedBucketRows.map((r) => parseUtcTimestampMs(r.period_start)),
          )
        : windowBounds.endBucketMs;
    const startBucketMs = windowBounds.startBucketMs ?? earliestScopedMs;
    const endBucketMs = Math.max(windowBounds.endBucketMs, startBucketMs);

    const ticks = generateBucketTicks(
      startBucketMs,
      endBucketMs,
      effectivePeriod,
    );

    const domain: [number, number] =
      startBucketMs === endBucketMs
        ? [startBucketMs - 12 * 3600 * 1000, endBucketMs + 12 * 3600 * 1000]
        : [startBucketMs, endBucketMs];

    const multiYear =
      new Date(startBucketMs).getUTCFullYear() !==
      new Date(nowMs).getUTCFullYear();

    return {
      xDomain: domain,
      xTicks: ticks,
      rangeStartMs: startBucketMs,
      spansMultipleYears: multiYear,
    };
  }, [scopedBucketRows, windowBounds, effectivePeriod, nowMs]);

  const coverageByVariant = useMemo(
    () =>
      computeVariantCoverageLabels(
        scopedBucketRows,
        rangeStartMs,
        windowBounds.endBucketMs,
      ),
    [scopedBucketRows, rangeStartMs, windowBounds.endBucketMs],
  );

  const summaryRows: SummaryIntervalRow[] = useMemo(() => {
    const scopedSet = new Set(scopedVariants);
    return summary_performances
      .filter((row) => scopedSet.has(row.variant_name))
      .map((row) => ({
        variantName: row.variant_name,
        count: row.count,
        avgMetric: row.avg_metric,
        ci: computeConfidenceInterval({
          avgMetric: row.avg_metric,
          count: row.count,
          ciError: row.ci_error,
          isBooleanMetric,
        }),
        coverageLabel: coverageByVariant.get(row.variant_name),
        isActive: activeSet === null || activeSet.has(row.variant_name),
      }))
      .sort((a, b) =>
        optimizeLower ? a.avgMetric - b.avgMetric : b.avgMetric - a.avgMetric,
      );
  }, [
    summary_performances,
    scopedVariants,
    isBooleanMetric,
    coverageByVariant,
    activeSet,
    optimizeLower,
  ]);

  const { mainSummaryRows, lowSampleSummaryRows, lowSampleVariantSet } =
    useMemo(() => {
      const aboveThreshold = summaryRows.filter(
        (r) => r.count >= LOW_SAMPLE_THRESHOLD,
      );
      const belowThreshold = summaryRows.filter(
        (r) => r.count < LOW_SAMPLE_THRESHOLD,
      );
      // If every variant is below the threshold (e.g. brand-new function or short window),
      // keep them all in the main section so the chart isn't empty.
      if (aboveThreshold.length === 0) {
        return {
          mainSummaryRows: summaryRows,
          lowSampleSummaryRows: [],
          lowSampleVariantSet: new Set<string>(),
        };
      }
      return {
        mainSummaryRows: aboveThreshold,
        lowSampleSummaryRows: belowThreshold,
        lowSampleVariantSet: new Set(belowThreshold.map((r) => r.variantName)),
      };
    }, [summaryRows]);

  const plottedVariants = useMemo(
    () =>
      singleVariantMode
        ? visibleVariants
        : visibleVariants.filter((name) => !lowSampleVariantSet.has(name)),
    [singleVariantMode, visibleVariants, lowSampleVariantSet],
  );

  const { points, singlePointVariants, yAxisScale, spansZero } = useMemo(
    () =>
      buildPerformanceSeriesData({
        bucketedRows: scopedBucketRows,
        visibleVariants: plottedVariants,
        period: effectivePeriod,
        nowMs,
        isBooleanMetric,
        includeCiInYAxis: singleVariantMode,
      }),
    [
      scopedBucketRows,
      plottedVariants,
      effectivePeriod,
      nowMs,
      isBooleanMetric,
      singleVariantMode,
    ],
  );

  const updateQueryParams = (
    nextWindow: PerformanceWindow,
    nextPeriod: PerformancePeriod,
  ) => {
    const resolved = resolvePerformancePeriod(nextWindow, nextPeriod);
    const next = new URLSearchParams(window.location.search);
    next.set("perf_window", nextWindow);
    next.set("time_granularity", resolved);
    navigate(`?${next.toString()}`, { preventScrollReset: true });
  };

  const handleWindowChange = (nextWindow: PerformanceWindow) => {
    updateQueryParams(nextWindow, effectivePeriod);
  };

  const handlePeriodChange = (nextPeriod: PerformancePeriod) => {
    updateQueryParams(selectedWindow, nextPeriod);
  };

  const handleScopeChange = (nextScope: VariantScope) => {
    setHiddenVariants(new Set());
    onScopeChange?.(nextScope);
  };

  const handleToggleVariant = (variantName: string) => {
    setHiddenVariants((prev) => {
      const next = new Set(prev);
      if (next.has(variantName)) {
        next.delete(variantName);
      } else if (plottedVariants.length > 1) {
        next.add(variantName);
      }
      return next;
    });
  };

  const handleResetHidden = () => {
    setHiddenVariants(new Set());
  };

  const hiddenInScopeCount =
    mainSummaryRows.length -
    mainSummaryRows.filter((r) => !hiddenVariants.has(r.variantName)).length;

  const rangeLabel = formatUtcRangeLabel(rangeStartMs, nowMs, effectivePeriod);
  const metricMetaParts: string[] = [];
  if (metricConfig?.type) {
    metricMetaParts.push(metricConfig.type);
  }
  if (metricConfig && "optimize" in metricConfig) {
    metricMetaParts.push(
      metricConfig.optimize === "min" ? "lower is better" : "higher is better",
    );
  }
  metricMetaParts.push(rangeLabel);

  const singleSummary = singleVariantMode ? summaryRows[0] : undefined;
  const hasAnyData =
    variant_performances.length > 0 || summary_performances.length > 0;

  return (
    <div className="space-y-8">
      <Card>
        <CardHeader className="space-y-3">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <CardTitle>
                {singleVariantMode
                  ? "Performance Over Time"
                  : "Variant Performance"}
              </CardTitle>
              <CardDescription className="mt-1 flex flex-wrap items-center gap-1.5">
                <code className="text-fg-primary font-mono text-xs">
                  {metric_name}
                </code>
                <span>· {metricMetaParts.join(" · ")}</span>
              </CardDescription>
            </div>

            {hasScopeFilter && (
              <ActiveVariantsToggle
                value={effectiveScope}
                onValueChange={handleScopeChange}
                activeCount={activePresentVariants.length}
                totalCount={allVariantNames.length}
              />
            )}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <div
                role="group"
                aria-label="Lookback window"
                className="border-border bg-bg-tertiary inline-flex h-8 shrink-0 items-center rounded-md border p-0.5"
              >
                {PERFORMANCE_WINDOW_OPTIONS.map((opt) => (
                  <button
                    key={opt.value}
                    type="button"
                    aria-pressed={selectedWindow === opt.value}
                    onClick={() => handleWindowChange(opt.value)}
                    className={cn(
                      "cursor-pointer rounded-sm px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-colors",
                      selectedWindow === opt.value
                        ? "bg-bg-primary text-fg-primary shadow-xs"
                        : "text-fg-tertiary hover:text-fg-secondary",
                    )}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>

              <div
                role="group"
                aria-label="Aggregation period"
                className="border-border bg-bg-tertiary inline-flex h-8 shrink-0 items-center rounded-md border p-0.5"
              >
                {ALL_PERFORMANCE_PERIODS.map((period) => {
                  const isAllowed = allowedPeriods.includes(period);
                  return (
                    <button
                      key={period}
                      type="button"
                      disabled={!isAllowed}
                      aria-pressed={effectivePeriod === period}
                      onClick={() => handlePeriodChange(period)}
                      className={cn(
                        "rounded-sm px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-colors",
                        !isAllowed
                          ? "text-fg-muted/45 cursor-not-allowed"
                          : effectivePeriod === period
                            ? "bg-bg-primary text-fg-primary cursor-pointer shadow-xs"
                            : "text-fg-tertiary hover:text-fg-secondary cursor-pointer",
                      )}
                    >
                      {PERFORMANCE_PERIOD_LABELS[period]}
                    </button>
                  );
                })}
              </div>
            </div>

            {singleSummary && (
              <div className="flex flex-wrap items-baseline gap-2.5 font-mono text-xs tabular-nums">
                <span className="text-fg-primary font-semibold">
                  {formatMetricValue(singleSummary.avgMetric, isBooleanMetric)}
                </span>
                <span className="text-fg-muted">
                  95% CI{" "}
                  {formatConfidenceIntervalRange(
                    singleSummary.ci,
                    isBooleanMetric,
                  )}
                </span>
                <span className="text-fg-tertiary">
                  n={singleSummary.count.toLocaleString()}
                </span>
              </div>
            )}
          </div>
        </CardHeader>

        <CardContent>
          {!hasAnyData ? (
            <div className="border-border flex flex-col items-center justify-center gap-2 rounded-md border border-dashed py-12 text-center">
              <p className="text-fg-muted text-sm">
                No feedback data for <code>{metric_name}</code> in{" "}
                {selectedWindow === "all"
                  ? "any period"
                  : `the last ${selectedWindow}`}
                .
              </p>
              {selectedWindow !== "all" && (
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={() => handleWindowChange("all")}
                >
                  Switch to All time
                </Button>
              )}
            </div>
          ) : (
            <div className="space-y-5">
              {points.length > 0 && (
                <PerformanceTrendChart
                  points={points}
                  variants={plottedVariants}
                  singlePointVariants={singlePointVariants}
                  chartConfig={chartConfig}
                  colorByVariant={colorByVariant}
                  period={effectivePeriod}
                  xDomain={xDomain}
                  xTicks={xTicks}
                  yDomain={yAxisScale?.domain}
                  yTicks={yAxisScale?.ticks}
                  spansZero={spansZero}
                  spansMultipleYears={spansMultipleYears}
                  functionName={function_name}
                  isBooleanMetric={isBooleanMetric}
                  optimizeLower={optimizeLower}
                  showConfidenceBand={singleVariantMode}
                  hoveredVariant={hoveredVariant}
                />
              )}

              {!singleVariantMode && summaryRows.length > 0 && (
                <SummaryIntervalLegend
                  mainRows={mainSummaryRows}
                  lowSampleRows={lowSampleSummaryRows}
                  colorByVariant={colorByVariant}
                  functionName={function_name}
                  isBooleanMetric={isBooleanMetric}
                  hoveredVariant={hoveredVariant}
                  hiddenVariants={hiddenVariants}
                  hiddenInScopeCount={hiddenInScopeCount}
                  totalScopedCount={mainSummaryRows.length}
                  onHoverVariant={setHoveredVariant}
                  onToggleVariant={handleToggleVariant}
                  onResetHidden={handleResetHidden}
                />
              )}
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}

interface CustomDotProps {
  dotKey?: Key;
  cx?: number;
  cy?: number;
  payload?: Record<string, number | boolean | [number, number] | undefined>;
  color: string;
  variantName: string;
  isDimmed: boolean;
  isHighlighted: boolean;
  showRegularDots: boolean;
  isBooleanMetric: boolean;
  isTailLine: boolean;
}

function renderSeriesDot(props: CustomDotProps): ReactElement<SVGElement> {
  const {
    dotKey,
    cx,
    cy,
    payload,
    color,
    variantName,
    isDimmed,
    isHighlighted,
    showRegularDots,
    isBooleanMetric,
    isTailLine,
  } = props;

  if (typeof cx !== "number" || typeof cy !== "number" || !payload) {
    return <g key={dotKey} />;
  }

  const isInProgress = Boolean(payload.isInProgress);
  const isIsolated = Boolean(payload[`${variantName}__isolated`]);
  const count = payload[`${variantName}__count`];
  const isSmallFloat =
    !isBooleanMetric && typeof count === "number" && count < 2;

  // On the dashed tail line, only draw the final in-progress dot (the start point
  // already has its solid dot on the main line).
  if (isTailLine && !isInProgress) {
    return <g key={dotKey} />;
  }

  const opacity = isDimmed ? 0.15 : 1;

  if (isInProgress || isSmallFloat) {
    return (
      <circle
        key={dotKey}
        cx={cx}
        cy={cy}
        r={isHighlighted ? 4.5 : 3.5}
        fill="hsl(var(--background-primary))"
        stroke={color}
        strokeWidth={2}
        strokeOpacity={opacity}
      />
    );
  }

  if (!showRegularDots && !isIsolated) {
    return <g key={dotKey} />;
  }

  return (
    <circle
      key={dotKey}
      cx={cx}
      cy={cy}
      r={isHighlighted ? 4 : 3}
      fill={color}
      fillOpacity={opacity}
      strokeWidth={0}
    />
  );
}

function PerformanceTrendChart({
  points,
  variants,
  singlePointVariants,
  chartConfig,
  colorByVariant,
  period,
  xDomain,
  xTicks,
  yDomain,
  yTicks,
  spansZero,
  spansMultipleYears,
  functionName,
  isBooleanMetric,
  optimizeLower,
  showConfidenceBand,
  hoveredVariant,
}: {
  points: Array<
    Record<string, number | boolean | [number, number] | undefined>
  >;
  variants: string[];
  singlePointVariants: Set<string>;
  chartConfig: Record<string, { label: string; color: string }>;
  colorByVariant: Record<string, string>;
  period: PerformancePeriod;
  xDomain: [number, number];
  xTicks: number[];
  yDomain: [number, number] | undefined;
  yTicks: number[] | undefined;
  spansZero: boolean;
  spansMultipleYears: boolean;
  functionName?: string;
  isBooleanMetric: boolean;
  optimizeLower: boolean;
  showConfidenceBand: boolean;
  hoveredVariant: string | null;
}) {
  const showRegularDots = points.length <= 14;

  return (
    <ChartContainer config={chartConfig} className="max-h-[300px] w-full">
      <ComposedChart accessibilityLayer data={points}>
        <CartesianGrid vertical={false} strokeDasharray="3 3" opacity={0.5} />
        <XAxis
          dataKey="timestamp"
          type="number"
          scale="time"
          domain={xDomain}
          ticks={xTicks}
          padding={{ left: 16, right: 16 }}
          tickLine={false}
          tickMargin={10}
          axisLine={true}
          tickFormatter={(value) =>
            formatUtcAxisDate(Number(value), period, spansMultipleYears)
          }
        />
        <YAxis
          tickLine={false}
          tickMargin={10}
          axisLine={false}
          domain={yDomain}
          ticks={yTicks}
          tickFormatter={(value) =>
            formatMetricAxisTick(Number(value), isBooleanMetric)
          }
        />
        {spansZero && (
          <ReferenceLine
            y={0}
            stroke="hsl(var(--border))"
            strokeDasharray="3 3"
          />
        )}
        <ChartTooltip
          content={({ active, payload }) => {
            if (!active || !payload?.length) return null;
            const point = payload[0]?.payload as
              | Record<string, number | boolean | [number, number] | undefined>
              | undefined;
            if (!point || typeof point.timestamp !== "number") return null;

            const entries = variants
              .map((name) => {
                const value = point[`${name}__value`];
                if (typeof value !== "number" || !Number.isFinite(value)) {
                  return null;
                }
                const ciRange = point[`${name}__ci_range`];
                const count = point[`${name}__count`];
                return {
                  name,
                  value,
                  ci: Array.isArray(ciRange)
                    ? { lower: ciRange[0], upper: ciRange[1] }
                    : null,
                  count: typeof count === "number" ? count : 0,
                };
              })
              .filter(
                (entry): entry is NonNullable<typeof entry> => entry !== null,
              )
              .sort((a, b) =>
                optimizeLower ? a.value - b.value : b.value - a.value,
              );

            if (entries.length === 0) return null;

            return (
              <div className="border-border/50 bg-background grid min-w-[16rem] gap-1.5 rounded-lg border px-3 py-2 text-xs shadow-xl">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-fg-primary font-medium">
                    {formatUtcShortDate(point.timestamp, true)}
                  </span>
                  {Boolean(point.isInProgress) && (
                    <span className="text-fg-muted text-[10px]">
                      in progress
                    </span>
                  )}
                </div>
                <div className="grid gap-1.5">
                  {entries.map((entry) => (
                    <div
                      key={entry.name}
                      className="flex items-center justify-between gap-4"
                    >
                      <div className="flex min-w-0 items-center gap-2">
                        <span
                          className="h-2.5 w-2.5 shrink-0 rounded-[2px]"
                          style={{
                            backgroundColor: colorByVariant[entry.name],
                          }}
                        />
                        <span className="text-muted-foreground max-w-[240px] truncate font-mono">
                          {formatShortVariantName(entry.name, functionName)}
                        </span>
                      </div>
                      <div className="flex shrink-0 items-baseline gap-2 font-mono tabular-nums">
                        <span className="text-foreground font-medium">
                          {formatMetricValue(entry.value, isBooleanMetric)}
                        </span>
                        <span className="text-muted-foreground text-[11px]">
                          {formatConfidenceIntervalRange(
                            entry.ci,
                            isBooleanMetric,
                          )}
                        </span>
                        <span className="text-muted-foreground w-14 text-right text-[10px]">
                          n={entry.count.toLocaleString()}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            );
          }}
        />
        {variants.flatMap((variantName) => {
          const color = colorByVariant[variantName];
          const isDimmed =
            hoveredVariant !== null && hoveredVariant !== variantName;
          const isHighlighted = hoveredVariant === variantName;
          const isSinglePoint = singlePointVariants.has(variantName);
          const elements: ReactNode[] = [];

          if (showConfidenceBand && !isSinglePoint) {
            elements.push(
              <Area
                key={`${variantName}-ci-band`}
                type="monotone"
                dataKey={`${variantName}__ci_range`}
                stroke="none"
                fill={color}
                fillOpacity={0.18}
                activeDot={false}
                isAnimationActive={false}
                connectNulls={false}
                legendType="none"
              />,
            );
          }

          elements.push(
            <Line
              key={variantName}
              type="monotone"
              dataKey={variantName}
              name={variantName}
              stroke={color}
              strokeWidth={isHighlighted ? 2.75 : 2}
              strokeOpacity={isDimmed ? 0.15 : 1}
              dot={(dotProps) =>
                renderSeriesDot({
                  dotKey: dotProps.key,
                  cx: dotProps.cx,
                  cy: dotProps.cy,
                  payload: dotProps.payload as Record<
                    string,
                    number | boolean | [number, number] | undefined
                  >,
                  color,
                  variantName,
                  isDimmed,
                  isHighlighted,
                  showRegularDots: showRegularDots || isSinglePoint,
                  isBooleanMetric,
                  isTailLine: false,
                })
              }
              activeDot={{ r: 4.5, fill: color, strokeWidth: 0 }}
              isAnimationActive={false}
              connectNulls={false}
            >
              {isSinglePoint && (
                <ErrorBar
                  dataKey={`${variantName}__err_y`}
                  width={6}
                  strokeWidth={1.5}
                  stroke={color}
                  strokeOpacity={isDimmed ? 0.15 : 0.7}
                />
              )}
            </Line>,
          );

          if (!isSinglePoint) {
            elements.push(
              <Line
                key={`${variantName}-tail`}
                type="monotone"
                dataKey={`${variantName}__tail`}
                name={variantName}
                stroke={color}
                strokeWidth={isHighlighted ? 2.75 : 2}
                strokeDasharray="4 4"
                strokeOpacity={isDimmed ? 0.15 : 0.9}
                dot={(dotProps) =>
                  renderSeriesDot({
                    dotKey: dotProps.key,
                    cx: dotProps.cx,
                    cy: dotProps.cy,
                    payload: dotProps.payload as Record<
                      string,
                      number | boolean | [number, number] | undefined
                    >,
                    color,
                    variantName,
                    isDimmed,
                    isHighlighted,
                    showRegularDots: false,
                    isBooleanMetric,
                    isTailLine: true,
                  })
                }
                activeDot={{ r: 4.5, fill: color, strokeWidth: 0 }}
                isAnimationActive={false}
                connectNulls={false}
                legendType="none"
              />,
            );
          }

          return elements;
        })}
      </ComposedChart>
    </ChartContainer>
  );
}

function SummaryIntervalLegend({
  mainRows,
  lowSampleRows,
  colorByVariant,
  functionName,
  isBooleanMetric,
  hoveredVariant,
  hiddenVariants,
  hiddenInScopeCount,
  totalScopedCount,
  onHoverVariant,
  onToggleVariant,
  onResetHidden,
}: {
  mainRows: SummaryIntervalRow[];
  lowSampleRows: SummaryIntervalRow[];
  colorByVariant: Record<string, string>;
  functionName?: string;
  isBooleanMetric: boolean;
  hoveredVariant: string | null;
  hiddenVariants: Set<string>;
  hiddenInScopeCount: number;
  totalScopedCount: number;
  onHoverVariant: (variant: string | null) => void;
  onToggleVariant: (variant: string) => void;
  onResetHidden: () => void;
}) {
  let minVal = Number.POSITIVE_INFINITY;
  let maxVal = Number.NEGATIVE_INFINITY;

  for (const row of mainRows) {
    if (row.ci) {
      minVal = Math.min(minVal, row.ci.lower);
      maxVal = Math.max(maxVal, row.ci.upper);
    } else {
      minVal = Math.min(minVal, row.avgMetric);
      maxVal = Math.max(maxVal, row.avgMetric);
    }
  }

  const scale = computeNiceScale(minVal, maxVal, isBooleanMetric);

  const [scaleMin, scaleMax] = scale?.domain ?? [0, 1];
  const scaleRange = Math.max(scaleMax - scaleMin, 1e-9);
  const ticks = scale?.ticks ?? [scaleMin, scaleMax];

  const toPct = (v: number) =>
    Math.max(0, Math.min(100, ((v - scaleMin) / scaleRange) * 100));

  return (
    <div className="border-border border-t pt-4">
      <div className="mb-1.5 flex items-center justify-between px-2">
        <span className="text-fg-muted text-[11px] font-medium">
          Window summary (hover to focus, click to toggle)
        </span>
        {hiddenInScopeCount > 0 && (
          <button
            type="button"
            onClick={onResetHidden}
            className="text-fg-tertiary hover:text-fg-primary cursor-pointer text-xs underline underline-offset-2"
          >
            Show all ({totalScopedCount})
          </button>
        )}
      </div>

      <div className="divide-border/60 divide-y">
        {mainRows.map((row) => {
          const color = colorByVariant[row.variantName];
          const isHidden = hiddenVariants.has(row.variantName);
          const isDimmed =
            !isHidden &&
            hoveredVariant !== null &&
            hoveredVariant !== row.variantName;
          const isSmallFloat = !isBooleanMetric && row.count < 2;
          const meanPct = toPct(row.avgMetric);
          const leftPct = row.ci ? toPct(row.ci.lower) : meanPct;
          const rightPct = row.ci ? toPct(row.ci.upper) : meanPct;

          return (
            <button
              key={row.variantName}
              type="button"
              onClick={() => onToggleVariant(row.variantName)}
              onMouseEnter={() => !isHidden && onHoverVariant(row.variantName)}
              onMouseLeave={() => onHoverVariant(null)}
              className={cn(
                "grid w-full cursor-pointer grid-cols-[minmax(200px,340px)_1fr_auto] items-center gap-4 rounded-sm px-2 py-2 text-left transition-opacity",
                isHidden
                  ? "opacity-45 hover:opacity-70"
                  : isDimmed
                    ? "opacity-35"
                    : "hover:bg-bg-tertiary/50",
              )}
            >
              <div
                className="flex min-w-0 items-center gap-2"
                title={row.variantName}
              >
                <span
                  className="h-2.5 w-2.5 shrink-0 rounded-full"
                  style={{
                    backgroundColor: isHidden ? "transparent" : color,
                    border: isHidden ? `1.5px solid ${color}` : undefined,
                  }}
                />
                <span
                  className={cn(
                    "truncate font-mono text-xs",
                    isHidden && "line-through",
                    !row.isActive && "text-fg-muted",
                  )}
                >
                  {formatShortVariantName(row.variantName, functionName)}
                </span>
                {row.coverageLabel && (
                  <span className="text-fg-muted shrink-0 text-[10px]">
                    {row.coverageLabel}
                  </span>
                )}
              </div>

              <div className="relative h-5">
                {ticks.map((tick) => (
                  <span
                    key={tick}
                    className="bg-border/60 pointer-events-none absolute top-0 bottom-0 w-px"
                    style={{ left: `${toPct(tick)}%` }}
                  />
                ))}
                {row.ci && (
                  <>
                    <span
                      className="absolute top-1/2 h-0.5 -translate-y-1/2 rounded-full"
                      style={{
                        left: `${leftPct}%`,
                        width: `${Math.max(rightPct - leftPct, 0.5)}%`,
                        backgroundColor: color,
                        opacity: 0.75,
                      }}
                    />
                    <span
                      className="absolute top-1/2 h-2.5 w-0.5 -translate-x-1/2 -translate-y-1/2"
                      style={{
                        left: `${leftPct}%`,
                        backgroundColor: color,
                        opacity: 0.75,
                      }}
                    />
                    <span
                      className="absolute top-1/2 h-2.5 w-0.5 -translate-x-1/2 -translate-y-1/2"
                      style={{
                        left: `${rightPct}%`,
                        backgroundColor: color,
                        opacity: 0.75,
                      }}
                    />
                  </>
                )}
                <span
                  className="ring-background absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2"
                  style={{
                    left: `${meanPct}%`,
                    backgroundColor: isSmallFloat
                      ? "hsl(var(--background-primary))"
                      : color,
                    border: isSmallFloat ? `2px solid ${color}` : undefined,
                  }}
                />
              </div>

              <div className="flex shrink-0 items-baseline justify-end gap-2.5 font-mono text-xs tabular-nums">
                <span className="text-fg-primary w-14 text-right font-medium">
                  {formatMetricValue(row.avgMetric, isBooleanMetric)}
                </span>
                <span className="text-fg-muted w-24 text-right text-[11px]">
                  {formatConfidenceIntervalRange(row.ci, isBooleanMetric)}
                </span>
                <span className="text-fg-tertiary w-16 text-right text-[11px]">
                  n={row.count.toLocaleString()}
                </span>
              </div>
            </button>
          );
        })}
      </div>

      <div className="grid grid-cols-[minmax(200px,340px)_1fr_auto] items-center gap-4 px-2 pt-1.5">
        <div />
        <div className="text-fg-muted relative h-4 font-mono text-[10px]">
          {ticks.map((tick, idx) => {
            const pct = toPct(tick);
            return (
              <span
                key={tick}
                className={cn(
                  "absolute",
                  idx === 0
                    ? "left-0"
                    : idx === ticks.length - 1
                      ? "right-0"
                      : "-translate-x-1/2",
                )}
                style={
                  idx > 0 && idx < ticks.length - 1
                    ? { left: `${pct}%` }
                    : undefined
                }
              >
                {formatMetricAxisTick(tick, isBooleanMetric)}
              </span>
            );
          })}
        </div>
        <div className="text-fg-muted w-[228px] text-right text-[10px]">
          mean · 95% CI · samples
        </div>
      </div>

      {lowSampleRows.length > 0 && (
        <div className="border-border/60 mt-3 border-t pt-2.5">
          <p className="text-fg-muted mb-1 px-2 text-[11px]">
            Low sample size (n &lt; {LOW_SAMPLE_THRESHOLD}, excluded from chart
            and scale)
          </p>
          <div className="divide-border/40 divide-y">
            {lowSampleRows.map((row) => {
              const color = colorByVariant[row.variantName];
              return (
                <div
                  key={row.variantName}
                  className="text-fg-muted flex w-full items-center justify-between gap-4 rounded-sm px-2 py-1.5 text-left text-xs"
                >
                  <div
                    className="flex min-w-0 items-center gap-2"
                    title={row.variantName}
                  >
                    <span
                      className="h-2 w-2 shrink-0 rounded-full"
                      style={{ backgroundColor: color }}
                    />
                    <span className="truncate font-mono">
                      {formatShortVariantName(row.variantName, functionName)}
                    </span>
                    {row.coverageLabel && (
                      <span className="shrink-0 text-[10px]">
                        {row.coverageLabel}
                      </span>
                    )}
                  </div>
                  <div className="flex shrink-0 items-baseline gap-2.5 font-mono tabular-nums">
                    <span className="w-14 text-right">
                      {formatMetricValue(row.avgMetric, isBooleanMetric)}
                    </span>
                    <span className="w-24 text-right text-[11px]">
                      {formatConfidenceIntervalRange(row.ci, isBooleanMetric)}
                    </span>
                    <span className="w-16 text-right text-[11px]">
                      n={row.count.toLocaleString()}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
