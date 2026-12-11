import { expect, test, describe } from "vitest";
import type { CumulativeFeedbackTimeSeriesPoint } from "~/types/tensorzero";
import { transformFeedbackTimeseries } from "./FeedbackSamplesTimeseries";

function makeFeedbackPoint(
  overrides: Partial<CumulativeFeedbackTimeSeriesPoint> &
    Pick<CumulativeFeedbackTimeSeriesPoint, "period_end" | "variant_name">,
): CumulativeFeedbackTimeSeriesPoint {
  return {
    mean: 0.5,
    variance: 0.1,
    count: 10n,
    alpha: 0.05,
    cs_lower: 0.4,
    cs_upper: 0.6,
    ...overrides,
  };
}

describe("transformFeedbackTimeseries", () => {
  test("returns empty results for empty input", () => {
    expect(transformFeedbackTimeseries([], "day")).toEqual({
      countsData: [],
      meansData: [],
      variantNames: [],
    });
  });

  test("excludes variants only present outside the 10 most recent periods", () => {
    const input: CumulativeFeedbackTimeSeriesPoint[] = [
      // Synthetic baseline / older period dropped by slice(-10)
      makeFeedbackPoint({
        period_end: "2024-10-31T00:00:00.000Z",
        variant_name: "retired_variant",
        count: 500n,
        mean: 0.72,
      }),
      // 10 most recent daily periods with active_variant
      ...Array.from({ length: 10 }, (_, i) =>
        makeFeedbackPoint({
          period_end: `2024-11-${String(i + 1).padStart(2, "0")}T00:00:00.000Z`,
          variant_name: "active_variant",
          count: BigInt((i + 1) * 10),
          mean: 0.8,
        }),
      ),
      // Zero-count entry inside visible window
      makeFeedbackPoint({
        period_end: "2024-11-10T00:00:00.000Z",
        variant_name: "zero_count_variant",
        count: 0n,
        mean: 0,
      }),
    ];

    const { countsData, meansData, variantNames } = transformFeedbackTimeseries(
      input,
      "day",
    );

    expect(countsData).toHaveLength(10);
    expect(meansData).toHaveLength(10);
    expect(variantNames).toEqual(["active_variant"]);
    for (const row of countsData) {
      expect(row).not.toHaveProperty("retired_variant");
      expect(row).not.toHaveProperty("zero_count_variant");
    }
    for (const row of meansData) {
      expect(row).not.toHaveProperty("retired_variant");
      expect(row).not.toHaveProperty("zero_count_variant");
    }
  });
});
