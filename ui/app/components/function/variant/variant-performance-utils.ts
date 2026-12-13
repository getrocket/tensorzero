import type { VariantPerformanceRow } from "~/types/tensorzero";

export type PerformanceWindow = "7d" | "30d" | "90d" | "all";
export type PerformancePeriod = "day" | "week" | "month";

export const PERFORMANCE_WINDOW_OPTIONS: Array<{
  value: PerformanceWindow;
  label: string;
  days: number | null;
}> = [
  { value: "7d", label: "7d", days: 7 },
  { value: "30d", label: "30d", days: 30 },
  { value: "90d", label: "90d", days: 90 },
  { value: "all", label: "All", days: null },
];

export const ALL_PERFORMANCE_PERIODS: PerformancePeriod[] = [
  "day",
  "week",
  "month",
];

export const PERFORMANCE_PERIOD_LABELS: Record<PerformancePeriod, string> = {
  day: "Day",
  week: "Week",
  month: "Month",
};

export const ALLOWED_PERIODS_BY_WINDOW: Record<
  PerformanceWindow,
  PerformancePeriod[]
> = {
  "7d": ["day"],
  "30d": ["day", "week"],
  "90d": ["week", "month"],
  all: ["week", "month"],
};

export const DEFAULT_PERIOD_BY_WINDOW: Record<
  PerformanceWindow,
  PerformancePeriod
> = {
  "7d": "day",
  "30d": "week",
  "90d": "week",
  all: "month",
};

export const LOW_SAMPLE_THRESHOLD = 30;

const MS_PER_DAY = 24 * 60 * 60 * 1000;
const Z_95 = 1.96;
const TARGET_TICK_COUNT = 4;
const MAX_BUCKET_TICKS = 8;

const UTC_SHORT_MONTHS = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "May",
  "Jun",
  "Jul",
  "Aug",
  "Sep",
  "Oct",
  "Nov",
  "Dec",
] as const;

export function parsePerformanceWindow(
  raw: string | null | undefined,
): PerformanceWindow {
  const value = raw ?? "";
  switch (value) {
    case "7d":
    case "30d":
    case "90d":
    case "all":
      return value;
    default:
      return "30d";
  }
}

export function parsePerformancePeriod(
  raw: string | null | undefined,
): PerformancePeriod {
  const value = raw ?? "";
  switch (value) {
    case "day":
    case "week":
    case "month":
      return value;
    default:
      return "week";
  }
}

export function resolvePerformancePeriod(
  window: PerformanceWindow,
  period: PerformancePeriod,
): PerformancePeriod {
  const allowed = ALLOWED_PERIODS_BY_WINDOW[window];
  return allowed.includes(period) ? period : DEFAULT_PERIOD_BY_WINDOW[window];
}

export function parseUtcTimestampMs(iso: string): number {
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) {
    throw new Error(`Invalid UTC timestamp: "${iso}"`);
  }
  return ts;
}

/**
 * Truncates a UTC epoch timestamp to the start of its day, ISO week (Monday), or month,
 * matching ClickHouse `dateTrunc` and Postgres `date_trunc` in UTC.
 */
export function truncateToUtcBucketStart(
  timestampMs: number,
  period: PerformancePeriod,
): number {
  const d = new Date(timestampMs);
  const year = d.getUTCFullYear();
  const month = d.getUTCMonth();
  const day = d.getUTCDate();

  switch (period) {
    case "day":
      return Date.UTC(year, month, day);
    case "week": {
      const dow = d.getUTCDay(); // 0=Sun..6=Sat
      const daysSinceMonday = (dow + 6) % 7;
      return Date.UTC(year, month, day - daysSinceMonday);
    }
    case "month":
      return Date.UTC(year, month, 1);
  }
}

export function advanceUtcBucket(
  bucketStartMs: number,
  period: PerformancePeriod,
  steps: number,
): number {
  const d = new Date(bucketStartMs);
  switch (period) {
    case "day":
      return Date.UTC(
        d.getUTCFullYear(),
        d.getUTCMonth(),
        d.getUTCDate() + steps,
      );
    case "week":
      return Date.UTC(
        d.getUTCFullYear(),
        d.getUTCMonth(),
        d.getUTCDate() + steps * 7,
      );
    case "month":
      return Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + steps, 1);
  }
}

export function isBucketInProgress(
  bucketStartMs: number,
  period: PerformancePeriod,
  nowMs: number,
): boolean {
  return advanceUtcBucket(bucketStartMs, period, 1) > nowMs;
}

export interface PerformanceWindowBounds {
  startTimeIso: string | undefined;
  startBucketMs: number | undefined;
  endBucketMs: number;
}

/**
 * Computes exact whole-bucket UTC bounds for the selected window + period so
 * the time-series query, summary query, X-axis domain, and subtitle range all
 * describe the same population.
 */
export function computePerformanceWindowBounds(
  window: PerformanceWindow,
  period: PerformancePeriod,
  nowMs: number,
): PerformanceWindowBounds {
  const endBucketMs = truncateToUtcBucketStart(nowMs, period);
  const days =
    PERFORMANCE_WINDOW_OPTIONS.find((opt) => opt.value === window)?.days ??
    null;

  if (days === null) {
    return {
      startTimeIso: undefined,
      startBucketMs: undefined,
      endBucketMs,
    };
  }

  const todayStartMs = truncateToUtcBucketStart(nowMs, "day");
  const rawStartMs = todayStartMs - (days - 1) * MS_PER_DAY;
  const startBucketMs = truncateToUtcBucketStart(rawStartMs, period);

  return {
    startTimeIso: new Date(startBucketMs).toISOString(),
    startBucketMs,
    endBucketMs,
  };
}

export interface ConfidenceInterval {
  lower: number;
  upper: number;
}

/**
 * Computes a 95% confidence interval:
 * - Boolean metrics: Wilson score interval from `count` and `avg_metric` (always in [0, 1]).
 * - Float metrics: Wald interval from gateway `ci_error` when `count >= 2` (unclipped).
 */
export function computeConfidenceInterval(params: {
  avgMetric: number;
  count: number;
  ciError?: number;
  isBooleanMetric: boolean;
}): ConfidenceInterval | null {
  const { avgMetric, count, ciError, isBooleanMetric } = params;
  if (!Number.isFinite(avgMetric) || count <= 0) {
    return null;
  }

  if (isBooleanMetric) {
    const p = Math.max(0, Math.min(1, avgMetric));
    const z2 = Z_95 * Z_95;
    const denom = 1 + z2 / count;
    const center = (p + z2 / (2 * count)) / denom;
    const half =
      (Z_95 * Math.sqrt((p * (1 - p) + z2 / (4 * count)) / count)) / denom;
    return {
      lower: Math.max(0, center - half),
      upper: Math.min(1, center + half),
    };
  }

  if (count < 2 || ciError === undefined || !Number.isFinite(ciError)) {
    return null;
  }

  return {
    lower: avgMetric - ciError,
    upper: avgMetric + ciError,
  };
}

export interface NiceScale {
  domain: [number, number];
  ticks: number[];
}

export function computeNiceScale(
  minVal: number,
  maxVal: number,
  isBooleanMetric: boolean,
): NiceScale | null {
  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) {
    return null;
  }

  const span = maxVal - minVal;
  const pad = span > 0 ? span * 0.1 : Math.max(Math.abs(maxVal) * 0.15, 0.01);
  let lo = minVal - pad;
  let hi = maxVal + pad;

  if (isBooleanMetric) {
    lo = Math.max(0, lo);
    hi = Math.min(1, hi);
  }

  const rawRange = Math.max(hi - lo, 1e-6);
  const roughStep = rawRange / TARGET_TICK_COUNT;
  const magnitude = 10 ** Math.floor(Math.log10(roughStep));
  const normalized = roughStep / magnitude;
  const niceFactor =
    normalized <= 1 ? 1 : normalized <= 2 ? 2 : normalized <= 5 ? 5 : 10;
  const step = niceFactor * magnitude;

  let domainMin = Math.floor(lo / step) * step;
  let domainMax = Math.ceil(hi / step) * step;

  if (isBooleanMetric) {
    domainMin = Math.max(0, domainMin);
    domainMax = Math.min(1, domainMax);
  }

  if (domainMax <= domainMin) {
    domainMax = domainMin + step;
  }

  const ticks: number[] = [];
  const maxSteps = 20;
  for (
    let i = 0;
    i <= maxSteps && domainMin + i * step <= domainMax + step * 1e-6;
    i++
  ) {
    ticks.push(Number((domainMin + i * step).toFixed(8)));
  }

  return {
    domain: [Number(domainMin.toFixed(8)), Number(domainMax.toFixed(8))],
    ticks,
  };
}

export function generateBucketTicks(
  startBucketMs: number,
  endBucketMs: number,
  period: PerformancePeriod,
): number[] {
  if (endBucketMs < startBucketMs) {
    return [startBucketMs];
  }
  const allBuckets: number[] = [];
  let cursor = startBucketMs;
  let guard = 0;
  while (cursor <= endBucketMs && guard < 2000) {
    allBuckets.push(cursor);
    cursor = advanceUtcBucket(cursor, period, 1);
    guard += 1;
  }

  if (allBuckets.length <= MAX_BUCKET_TICKS) {
    return allBuckets;
  }

  const stride = Math.ceil((allBuckets.length - 1) / (MAX_BUCKET_TICKS - 1));
  const sampled: number[] = [];
  for (let i = 0; i < allBuckets.length; i += stride) {
    sampled.push(allBuckets[i]);
  }
  const last = allBuckets[allBuckets.length - 1];
  if (sampled[sampled.length - 1] !== last) {
    sampled.push(last);
  }
  return sampled;
}

export function formatUtcShortDate(
  timestampMs: number,
  includeYear = false,
): string {
  const d = new Date(timestampMs);
  const month = UTC_SHORT_MONTHS[d.getUTCMonth()];
  const day = d.getUTCDate();
  return includeYear
    ? `${month} ${day}, ${d.getUTCFullYear()}`
    : `${month} ${day}`;
}

export function formatUtcAxisDate(
  timestampMs: number,
  period: PerformancePeriod,
  spansMultipleYears: boolean,
): string {
  const d = new Date(timestampMs);
  const month = UTC_SHORT_MONTHS[d.getUTCMonth()];
  const year = d.getUTCFullYear();
  if (period === "month") {
    return spansMultipleYears ? `${month} ${String(year).slice(-2)}` : month;
  }
  return formatUtcShortDate(timestampMs, spansMultipleYears);
}

export function formatUtcRangeLabel(
  startMs: number,
  endMs: number,
  period: PerformancePeriod,
): string {
  const startDate = new Date(startMs);
  const endDate = new Date(endMs);
  const sameYear = startDate.getUTCFullYear() === endDate.getUTCFullYear();

  if (period === "month" && !sameYear) {
    return `${UTC_SHORT_MONTHS[startDate.getUTCMonth()]} ${startDate.getUTCFullYear()} – ${UTC_SHORT_MONTHS[endDate.getUTCMonth()]} ${endDate.getUTCFullYear()}`;
  }

  return `${formatUtcShortDate(startMs, !sameYear)} – ${formatUtcShortDate(endMs, !sameYear)}`;
}

export function formatMetricValue(
  value: number,
  isBooleanMetric: boolean,
): string {
  if (!Number.isFinite(value)) return "—";
  if (isBooleanMetric) {
    const pct = value * 100;
    if (pct === 0) return "0%";
    if (Math.abs(pct) < 10) return `${pct.toFixed(2)}%`;
    return `${pct.toFixed(1)}%`;
  }
  if (Math.abs(value) >= 100) return value.toFixed(1);
  if (Math.abs(value) >= 1) return value.toFixed(2);
  return value.toFixed(3);
}

export function formatConfidenceIntervalRange(
  ci: ConfidenceInterval | null,
  isBooleanMetric: boolean,
): string {
  if (!ci) return "—";
  if (isBooleanMetric) {
    const lo = ci.lower * 100;
    const hi = ci.upper * 100;
    const decimals = Math.max(Math.abs(lo), Math.abs(hi)) < 10 ? 2 : 1;
    return `${lo.toFixed(decimals)}–${hi.toFixed(decimals)}%`;
  }
  return `[${formatMetricValue(ci.lower, false)}, ${formatMetricValue(ci.upper, false)}]`;
}

export function formatMetricAxisTick(
  value: number,
  isBooleanMetric: boolean,
): string {
  if (!Number.isFinite(value)) return "";
  if (isBooleanMetric) {
    const pct = value * 100;
    if (pct === 0) return "0%";
    if (Math.abs(pct) < 10 && Math.abs(pct - Math.round(pct)) > 1e-6) {
      return `${pct.toFixed(1)}%`;
    }
    return `${Math.round(pct)}%`;
  }
  if (Math.abs(value) >= 100) return value.toFixed(0);
  if (Math.abs(value) >= 1) return value.toFixed(2).replace(/\.?0+$/, "");
  return value.toFixed(3).replace(/\.?0+$/, "");
}

export function formatShortVariantName(
  variantName: string,
  functionName?: string,
): string {
  if (functionName && variantName.startsWith(`${functionName}-`)) {
    const trimmed = variantName.slice(functionName.length + 1);
    if (trimmed.length > 0) {
      return trimmed;
    }
  }
  return variantName;
}

export function computeVariantCoverageLabels(
  bucketedRows: VariantPerformanceRow[],
  expectedStartBucketMs: number,
  expectedEndBucketMs: number,
): Map<string, string> {
  const boundsByVariant = new Map<string, { minMs: number; maxMs: number }>();

  for (const row of bucketedRows) {
    const ts = parseUtcTimestampMs(row.period_start);
    const existing = boundsByVariant.get(row.variant_name);
    if (!existing) {
      boundsByVariant.set(row.variant_name, { minMs: ts, maxMs: ts });
    } else {
      existing.minMs = Math.min(existing.minMs, ts);
      existing.maxMs = Math.max(existing.maxMs, ts);
    }
  }

  const labels = new Map<string, string>();
  const endYear = new Date(expectedEndBucketMs).getUTCFullYear();

  for (const [variant, { minMs, maxMs }] of boundsByVariant.entries()) {
    const startsLate = minMs > expectedStartBucketMs;
    const endsEarly = maxMs < expectedEndBucketMs;
    if (!startsLate && !endsEarly) continue;

    const minYearDiff = new Date(minMs).getUTCFullYear() !== endYear;
    const maxYearDiff = new Date(maxMs).getUTCFullYear() !== endYear;

    if (minMs === maxMs) {
      labels.set(variant, `only ${formatUtcShortDate(minMs, minYearDiff)}`);
    } else if (startsLate && !endsEarly) {
      labels.set(variant, `since ${formatUtcShortDate(minMs, minYearDiff)}`);
    } else if (!startsLate && endsEarly) {
      labels.set(variant, `until ${formatUtcShortDate(maxMs, maxYearDiff)}`);
    } else {
      labels.set(
        variant,
        `${formatUtcShortDate(minMs, minYearDiff)}–${formatUtcShortDate(maxMs, maxYearDiff)}`,
      );
    }
  }

  return labels;
}

export interface TimeSeriesChartPoint {
  timestamp: number;
  isInProgress: boolean;
  [key: string]: number | boolean | [number, number] | undefined;
}

export interface BuiltPerformanceSeries {
  points: TimeSeriesChartPoint[];
  singlePointVariants: Set<string>;
  yAxisScale: NiceScale | null;
  spansZero: boolean;
}

/**
 * Builds time-scaled chart points with:
 * - No zero-padding for absent (period, variant) cells.
 * - Split main/tail keys so an in-progress final bucket draws with a dashed tail
 *   and hollow dot.
 * - Per-point `__isolated` flags so sparse/isolated points still render dots
 *   even when regular dots are hidden (>14 points).
 * - Asymmetric CI whisker arrays `[minus, plus]` for single-point variants and
 *   `[lower, upper]` range tuples for `singleVariantMode` CI bands.
 */
export function buildPerformanceSeriesData(params: {
  bucketedRows: VariantPerformanceRow[];
  visibleVariants: string[];
  period: PerformancePeriod;
  nowMs: number;
  isBooleanMetric: boolean;
  includeCiInYAxis: boolean;
}): BuiltPerformanceSeries {
  const {
    bucketedRows,
    visibleVariants,
    period,
    nowMs,
    isBooleanMetric,
    includeCiInYAxis,
  } = params;

  const allowedSet = new Set(visibleVariants);
  const byTs = new Map<number, Map<string, VariantPerformanceRow>>();
  const timestampsByVariant = new Map<string, number[]>();

  for (const row of bucketedRows) {
    if (!allowedSet.has(row.variant_name)) continue;
    const ts = parseUtcTimestampMs(row.period_start);
    let bucketMap = byTs.get(ts);
    if (!bucketMap) {
      bucketMap = new Map();
      byTs.set(ts, bucketMap);
    }
    bucketMap.set(row.variant_name, row);
  }

  const sortedTimestamps = Array.from(byTs.keys()).sort((a, b) => a - b);

  for (const ts of sortedTimestamps) {
    const bucketMap = byTs.get(ts)!;
    for (const variant of visibleVariants) {
      if (bucketMap.has(variant)) {
        const list = timestampsByVariant.get(variant);
        if (list) {
          list.push(ts);
        } else {
          timestampsByVariant.set(variant, [ts]);
        }
      }
    }
  }

  const singlePointVariants = new Set<string>();
  const tailStartByVariant = new Map<string, number>();
  const tailEndByVariant = new Map<string, number>();

  for (const [variant, list] of timestampsByVariant.entries()) {
    if (list.length === 1) {
      singlePointVariants.add(variant);
    } else if (list.length >= 2) {
      const lastTs = list[list.length - 1];
      if (isBucketInProgress(lastTs, period, nowMs)) {
        tailStartByVariant.set(variant, list[list.length - 2]);
        tailEndByVariant.set(variant, lastTs);
      }
    }
  }

  let yMin = Number.POSITIVE_INFINITY;
  let yMax = Number.NEGATIVE_INFINITY;

  const points: TimeSeriesChartPoint[] = sortedTimestamps.map((ts, index) => {
    const inProgress = isBucketInProgress(ts, period, nowMs);
    const point: TimeSeriesChartPoint = {
      timestamp: ts,
      isInProgress: inProgress,
    };
    const bucketMap = byTs.get(ts)!;
    const prevBucket = index > 0 ? byTs.get(sortedTimestamps[index - 1]) : null;
    const nextBucket =
      index + 1 < sortedTimestamps.length
        ? byTs.get(sortedTimestamps[index + 1])
        : null;

    for (const variant of visibleVariants) {
      const row = bucketMap.get(variant);
      if (!row) continue;

      const mean = row.avg_metric;
      const ci = computeConfidenceInterval({
        avgMetric: mean,
        count: row.count,
        ciError: row.ci_error,
        isBooleanMetric,
      });

      point[`${variant}__value`] = mean;
      point[`${variant}__count`] = row.count;

      const hasLeftNeighbor = prevBucket?.has(variant) ?? false;
      const hasRightNeighbor = nextBucket?.has(variant) ?? false;
      if (!hasLeftNeighbor && !hasRightNeighbor) {
        point[`${variant}__isolated`] = true;
      }

      const tailStart = tailStartByVariant.get(variant);
      const tailEnd = tailEndByVariant.get(variant);

      if (tailEnd === ts) {
        // Final in-progress point belongs exclusively to the dashed tail line
        point[`${variant}__tail`] = mean;
      } else {
        point[variant] = mean;
        if (tailStart === ts) {
          point[`${variant}__tail`] = mean;
        }
      }

      if (ci) {
        point[`${variant}__ci_range`] = [ci.lower, ci.upper];
        point[`${variant}__err_y`] = [
          Math.max(0, mean - ci.lower),
          Math.max(0, ci.upper - mean),
        ];
      }

      const includePointCi =
        ci !== null && (includeCiInYAxis || singlePointVariants.has(variant));
      if (includePointCi) {
        yMin = Math.min(yMin, ci.lower);
        yMax = Math.max(yMax, ci.upper);
      } else {
        yMin = Math.min(yMin, mean);
        yMax = Math.max(yMax, mean);
      }
    }

    return point;
  });

  const yAxisScale = computeNiceScale(yMin, yMax, isBooleanMetric);
  const spansZero =
    !isBooleanMetric &&
    yAxisScale !== null &&
    yAxisScale.domain[0] < 0 &&
    yAxisScale.domain[1] > 0;

  return {
    points,
    singlePointVariants,
    yAxisScale,
    spansZero,
  };
}
