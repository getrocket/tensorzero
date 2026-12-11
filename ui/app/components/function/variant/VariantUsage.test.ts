import { expect, test, describe } from "vitest";
import type { VariantUsageTimePoint } from "~/types/tensorzero";
import {
  transformVariantUsageData,
  type VariantUsageMetric,
} from "./VariantUsage";

function makeUsagePoint(
  overrides: Partial<VariantUsageTimePoint> &
    Pick<VariantUsageTimePoint, "period_start" | "variant_name">,
): VariantUsageTimePoint {
  return {
    count: 10n,
    input_tokens: 100n,
    output_tokens: 50n,
    cost: 0.05,
    count_with_cost: 10n,
    processing_time_ms_quantiles: [],
    ttft_ms_quantiles: [],
    ...overrides,
  };
}

describe("transformVariantUsageData", () => {
  test.each<VariantUsageMetric>([
    "inferences",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "cost",
  ])(
    "excludes historical variants outside the 10 most recent periods for %s",
    (metric) => {
      const input: VariantUsageTimePoint[] = [
        makeUsagePoint({
          period_start: "2024-10-01T00:00:00Z",
          variant_name: "retired_variant",
          count: 100n,
          cost: 1.5,
        }),
        ...Array.from({ length: 10 }, (_, i) =>
          makeUsagePoint({
            period_start: `2024-11-${String(i + 1).padStart(2, "0")}T00:00:00Z`,
            variant_name: "active_variant",
            count: BigInt(i + 1),
            cost: 0.1 * (i + 1),
          }),
        ),
      ];

      const { data, variantNames, visiblePeriods } = transformVariantUsageData(
        input,
        metric,
      );

      expect(data).toHaveLength(10);
      expect(visiblePeriods.size).toBe(10);
      expect(visiblePeriods.has("2024-10-01T00:00:00Z")).toBe(false);
      expect(variantNames).toEqual(["active_variant"]);
      for (const row of data) {
        expect(row).not.toHaveProperty("retired_variant");
        expect(row).not.toHaveProperty("retired_variant_count");
      }
    },
  );

  test("for cost metric, also excludes visible variants with null cost", () => {
    const input: VariantUsageTimePoint[] = [
      makeUsagePoint({
        period_start: "2024-11-01T00:00:00Z",
        variant_name: "with_cost",
        cost: 0.25,
      }),
      makeUsagePoint({
        period_start: "2024-11-01T00:00:00Z",
        variant_name: "without_cost",
        cost: null,
        count_with_cost: 0n,
      }),
    ];

    const inferencesResult = transformVariantUsageData(input, "inferences");
    expect(inferencesResult.variantNames).toEqual([
      "with_cost",
      "without_cost",
    ]);

    const costResult = transformVariantUsageData(input, "cost");
    expect(costResult.variantNames).toEqual(["with_cost"]);
    expect(costResult.data[0]).not.toHaveProperty("without_cost");
  });
});
