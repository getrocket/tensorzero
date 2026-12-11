import { expect, test, describe } from "vitest";
import type { VariantThroughput } from "~/types/tensorzero";
import { transformVariantThroughput } from "./VariantThroughput";

describe("transformVariantThroughput", () => {
  test("excludes variants only active outside the 10 most recent periods", () => {
    const input: VariantThroughput[] = [
      {
        period_start: "2024-10-01T00:00:00.000Z",
        variant_name: "retired_variant",
        count: 120,
      },
      {
        period_start: "2024-10-08T00:00:00.000Z",
        variant_name: "retired_variant",
        count: 85,
      },
      ...Array.from({ length: 10 }, (_, i) => ({
        period_start: `2024-11-${String(i + 1).padStart(2, "0")}T00:00:00.000Z`,
        variant_name: "active_variant",
        count: 10 + i,
      })),
    ];

    const { data, variantNames } = transformVariantThroughput(input);
    expect(data).toHaveLength(10);
    expect(variantNames).toEqual(["active_variant"]);
    for (const row of data) {
      expect(row).not.toHaveProperty("retired_variant");
    }
  });

  test("includes all variants active in at least one visible period and zero-fills gaps", () => {
    const input: VariantThroughput[] = [
      {
        period_start: "2024-11-01T00:00:00.000Z",
        variant_name: "variant_b",
        count: 5,
      },
      {
        period_start: "2024-11-02T00:00:00.000Z",
        variant_name: "variant_a",
        count: 12,
      },
    ];

    const { data, variantNames } = transformVariantThroughput(input);
    expect(variantNames).toEqual(["variant_a", "variant_b"]);
    expect(data).toEqual([
      {
        date: "2024-11-01T00:00:00.000Z",
        variant_a: 0,
        variant_b: 5,
      },
      {
        date: "2024-11-02T00:00:00.000Z",
        variant_a: 12,
        variant_b: 0,
      },
    ]);
  });
});
