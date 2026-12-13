import { describe, expect, test } from "vitest";
import type { VariantPerformanceRow } from "~/types/tensorzero";
import {
  buildPerformanceSeriesData,
  computeConfidenceInterval,
  computeNiceScale,
  computePerformanceWindowBounds,
  computeVariantCoverageLabels,
  formatConfidenceIntervalRange,
  formatUtcAxisDate,
  formatUtcRangeLabel,
  generateBucketTicks,
  parseUtcTimestampMs,
  resolvePerformancePeriod,
  truncateToUtcBucketStart,
} from "./variant-performance-utils";

describe("variant-performance-utils", () => {
  test("resolvePerformancePeriod snaps invalid pairings to window defaults", () => {
    expect(resolvePerformancePeriod("7d", "month")).toBe("day");
    expect(resolvePerformancePeriod("30d", "month")).toBe("week");
    expect(resolvePerformancePeriod("30d", "day")).toBe("day");
    expect(resolvePerformancePeriod("90d", "day")).toBe("week");
    expect(resolvePerformancePeriod("all", "day")).toBe("month");
    expect(resolvePerformancePeriod("all", "week")).toBe("week");
  });

  test("computePerformanceWindowBounds snaps start_time to whole UTC bucket boundaries", () => {
    // Saturday 2026-12-12 18:30:00Z
    const nowMs = Date.UTC(2026, 11, 12, 18, 30, 0);

    // 7d + day -> Dec 6 00:00Z .. Dec 12 00:00Z
    const b7d = computePerformanceWindowBounds("7d", "day", nowMs);
    expect(b7d.startTimeIso).toBe("2026-12-06T00:00:00.000Z");
    expect(b7d.endBucketMs).toBe(Date.UTC(2026, 11, 12));

    // 30d + week -> raw start Nov 13 -> snapped to ISO Monday Nov 9 00:00Z
    const b30w = computePerformanceWindowBounds("30d", "week", nowMs);
    expect(b30w.startTimeIso).toBe("2026-11-09T00:00:00.000Z");
    expect(b30w.endBucketMs).toBe(Date.UTC(2026, 11, 7));

    // All -> no start_time
    const bAll = computePerformanceWindowBounds("all", "month", nowMs);
    expect(bAll.startTimeIso).toBeUndefined();
    expect(bAll.endBucketMs).toBe(Date.UTC(2026, 11, 1));
  });

  test("computeConfidenceInterval uses Wilson 95% CI for booleans and Wald for floats", () => {
    // opus-5-5 live data check: 2/257 -> Wilson [0.21%, 2.79%]
    const opusCi = computeConfidenceInterval({
      avgMetric: 2 / 257,
      count: 257,
      isBooleanMetric: true,
    });
    expect(opusCi).not.toBeNull();
    expect(opusCi!.lower).toBeCloseTo(0.002137, 4);
    expect(opusCi!.upper).toBeCloseTo(0.027925, 4);
    expect(formatConfidenceIntervalRange(opusCi, true)).toBe("0.21–2.79%");

    // Small-n high rate stays strictly <= 1.0 (never 109.6%)
    const highCi = computeConfidenceInterval({
      avgMetric: 0.9,
      count: 10,
      isBooleanMetric: true,
    });
    expect(highCi!.upper).toBeLessThanOrEqual(1);
    expect(highCi!.lower).toBeGreaterThan(0.5);

    // Float metric: unclipped Wald, null when n < 2
    expect(
      computeConfidenceInterval({
        avgMetric: -1.5,
        count: 1,
        ciError: undefined,
        isBooleanMetric: false,
      }),
    ).toBeNull();

    const floatCi = computeConfidenceInterval({
      avgMetric: -1.5,
      count: 20,
      ciError: 0.4,
      isBooleanMetric: false,
    });
    expect(floatCi).toEqual({ lower: -1.9, upper: -1.1 });
  });

  test("computeVariantCoverageLabels flags only partial-coverage variants in UTC", () => {
    const startMs = Date.UTC(2026, 10, 9);
    const endMs = Date.UTC(2026, 11, 7);
    const rows: VariantPerformanceRow[] = [
      {
        period_start: "2026-11-09T00:00:00Z",
        variant_name: "full",
        count: 100,
        avg_metric: 0.03,
      },
      {
        period_start: "2026-12-07T00:00:00Z",
        variant_name: "full",
        count: 100,
        avg_metric: 0.03,
      },
      {
        period_start: "2026-12-07T00:00:00Z",
        variant_name: "new_only",
        count: 50,
        avg_metric: 0.01,
      },
      {
        period_start: "2026-11-23T00:00:00Z",
        variant_name: "recent",
        count: 80,
        avg_metric: 0.02,
      },
      {
        period_start: "2026-12-07T00:00:00Z",
        variant_name: "recent",
        count: 80,
        avg_metric: 0.02,
      },
      {
        period_start: "2026-11-09T00:00:00Z",
        variant_name: "retired",
        count: 90,
        avg_metric: 0.04,
      },
      {
        period_start: "2026-11-16T00:00:00Z",
        variant_name: "retired",
        count: 90,
        avg_metric: 0.04,
      },
    ];

    const labels = computeVariantCoverageLabels(rows, startMs, endMs);
    expect(labels.has("full")).toBe(false);
    expect(labels.get("new_only")).toBe("only Dec 7");
    expect(labels.get("recent")).toBe("since Nov 23");
    expect(labels.get("retired")).toBe("until Nov 16");
  });

  test("buildPerformanceSeriesData splits dashed in-progress tail and tracks single-point variants", () => {
    const nowMs = Date.UTC(2026, 11, 12, 12, 0, 0);
    const rows: VariantPerformanceRow[] = [
      {
        period_start: "2026-11-30T00:00:00Z",
        variant_name: "luna",
        count: 9000,
        avg_metric: 0.028,
      },
      {
        period_start: "2026-12-07T00:00:00Z",
        variant_name: "luna",
        count: 7000,
        avg_metric: 0.022,
      },
      {
        period_start: "2026-12-07T00:00:00Z",
        variant_name: "opus",
        count: 257,
        avg_metric: 0.0078,
      },
    ];

    const built = buildPerformanceSeriesData({
      bucketedRows: rows,
      visibleVariants: ["luna", "opus"],
      period: "week",
      nowMs,
      isBooleanMetric: true,
      includeCiInYAxis: false,
    });

    expect(built.singlePointVariants.has("opus")).toBe(true);
    expect(built.singlePointVariants.has("luna")).toBe(false);
    expect(built.points).toHaveLength(2);

    // Nov 30 is complete: luna has main + tail anchor, opus is undefined (no zero padding)
    expect(built.points[0].isInProgress).toBe(false);
    expect(built.points[0].luna).toBe(0.028);
    expect(built.points[0].luna__tail).toBe(0.028);
    expect(built.points[0].opus).toBeUndefined();

    // Dec 7 is in-progress: luna main is undefined, tail holds final point; opus has main + asymmetric whisker
    expect(built.points[1].isInProgress).toBe(true);
    expect(built.points[1].luna).toBeUndefined();
    expect(built.points[1].luna__tail).toBe(0.022);
    expect(built.points[1].opus).toBe(0.0078);
    expect(Array.isArray(built.points[1].opus__err_y)).toBe(true);
  });

  test("UTC formatting, bucket ticks, and nice scale stay timezone-independent", () => {
    const monMs = truncateToUtcBucketStart(Date.UTC(2026, 11, 12), "week");
    expect(new Date(monMs).toISOString()).toBe("2026-12-07T00:00:00.000Z");
    expect(formatUtcAxisDate(monMs, "week", false)).toBe("Dec 7");
    expect(
      formatUtcRangeLabel(
        Date.UTC(2026, 10, 9),
        Date.UTC(2026, 11, 12),
        "week",
      ),
    ).toBe("Nov 9 – Dec 12");

    const ticks = generateBucketTicks(
      Date.UTC(2026, 10, 9),
      Date.UTC(2026, 11, 7),
      "week",
    );
    expect(ticks).toHaveLength(5);

    const scale = computeNiceScale(0.002, 0.042, true);
    expect(scale).not.toBeNull();
    expect(scale!.domain[0]).toBe(0);
    expect(scale!.domain[1]).toBeGreaterThanOrEqual(0.045);
    expect(scale!.ticks.length).toBeGreaterThanOrEqual(4);
  });

  test("buildPerformanceSeriesData flags isolated points on sparse multi-point variants and stores ci_range tuple", () => {
    const nowMs = Date.UTC(2026, 11, 12, 12, 0, 0);
    const rows: VariantPerformanceRow[] = [
      {
        period_start: "2026-10-05T00:00:00Z",
        variant_name: "sparse",
        count: 50,
        avg_metric: 1.4,
        ci_error: 0.2,
      },
      {
        period_start: "2026-10-12T00:00:00Z",
        variant_name: "dense",
        count: 100,
        avg_metric: 1.5,
        ci_error: 0.1,
      },
      {
        period_start: "2026-10-19T00:00:00Z",
        variant_name: "sparse",
        count: 60,
        avg_metric: 1.6,
        ci_error: 0.15,
      },
    ];

    const built = buildPerformanceSeriesData({
      bucketedRows: rows,
      visibleVariants: ["sparse", "dense"],
      period: "week",
      nowMs,
      isBooleanMetric: false,
      includeCiInYAxis: true,
    });

    expect(built.singlePointVariants.has("sparse")).toBe(false);
    expect(built.points[0].sparse__isolated).toBe(true);
    expect(built.points[2].sparse__isolated).toBe(true);
    const ciRange = built.points[0].sparse__ci_range as [number, number];
    expect(ciRange[0]).toBeCloseTo(1.2, 6);
    expect(ciRange[1]).toBeCloseTo(1.6, 6);
    expect(() => parseUtcTimestampMs("not-a-date")).toThrow();
  });
});
