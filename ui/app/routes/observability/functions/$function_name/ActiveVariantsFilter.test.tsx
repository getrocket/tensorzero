import { describe, expect, test } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { MemoryRouter } from "react-router";
import type { FunctionConfig } from "~/types/tensorzero";
import { GlobalToastProvider } from "~/providers/global-toast-provider";
import { ExperimentationPieChart } from "~/components/experimentation/PieChart";
import { FunctionExperimentation } from "./FunctionExperimentation";
import FunctionVariantTable from "./FunctionVariantTable";
import type { VariantCountWithMetadata } from "./variants-data.server";

function makeVariantRow(
  overrides: Partial<VariantCountWithMetadata> &
    Pick<VariantCountWithMetadata, "variant_name">,
): VariantCountWithMetadata {
  return {
    inference_count: 10,
    last_used_at: "2026-12-10T00:00:00.000Z",
    type: "chat_completion",
    weight: null,
    is_active: false,
    ...overrides,
  };
}

const staticFunctionConfig: FunctionConfig = {
  type: "chat",
  variants: {},
  schemas: {},
  tools: [],
  tool_choice: "none",
  parallel_tool_calls: null,
  description: null,
  experimentation: {
    base: {
      type: "static",
      candidate_variants: { active_a: 0.7, active_b: 0.3 },
      fallback_variants: [],
    },
    namespaces: {},
  },
};

describe("FunctionVariantTable active/all filter", () => {
  test("defaults to active variants when active filter is enabled and active variants exist", () => {
    const html = renderToStaticMarkup(
      <MemoryRouter>
        <GlobalToastProvider>
          <FunctionVariantTable
            function_name="outreach-sequence-gen"
            has_active_filter={true}
            variant_counts={[
              makeVariantRow({
                variant_name: "active_variant",
                is_active: true,
                inference_count: 50,
              }),
              makeVariantRow({
                variant_name: "retired_variant",
                is_active: false,
                inference_count: 5000,
              }),
            ]}
          />
        </GlobalToastProvider>
      </MemoryRouter>,
    );

    expect(html).toContain("Show active (1)");
    expect(html).toContain("Show all (2)");
    expect(html).toContain("active_variant");
    expect(html).not.toContain("retired_variant");
  });

  test("falls back to showing all variants when active count is zero", () => {
    const html = renderToStaticMarkup(
      <MemoryRouter>
        <GlobalToastProvider>
          <FunctionVariantTable
            function_name="outreach-sequence-gen"
            has_active_filter={true}
            variant_counts={[
              makeVariantRow({ variant_name: "retired_a", is_active: false }),
              makeVariantRow({ variant_name: "retired_b", is_active: false }),
            ]}
          />
        </GlobalToastProvider>
      </MemoryRouter>,
    );

    expect(html).toContain("Show active (0)");
    expect(html).toContain("Show all (2)");
    expect(html).toContain("retired_a");
    expect(html).toContain("retired_b");
  });

  test("omits toggle and shows all variants when active filter is disabled", () => {
    const html = renderToStaticMarkup(
      <MemoryRouter>
        <GlobalToastProvider>
          <FunctionVariantTable
            function_name="tensorzero::default"
            has_active_filter={false}
            variant_counts={[
              makeVariantRow({
                variant_name: "openai::gpt-4o",
                is_active: false,
              }),
            ]}
          />
        </GlobalToastProvider>
      </MemoryRouter>,
    );

    expect(html).not.toContain("Show active");
    expect(html).not.toContain("Show all");
    expect(html).toContain("openai::gpt-4o");
  });
});

describe("FunctionExperimentation Variant Weights active/all filter", () => {
  test("defaults to active (non-zero weight) variants and renders toggle counts", () => {
    const html = renderToStaticMarkup(
      <MemoryRouter>
        <FunctionExperimentation
          functionConfig={staticFunctionConfig}
          functionName="outreach-sequence-gen"
          variantSamplingProbabilities={{
            active_a: 0.7,
            active_b: 0.3,
            retired_1: 0,
            retired_2: 0,
          }}
        />
      </MemoryRouter>,
    );

    expect(html).toContain("Show active (2)");
    expect(html).toContain("Show all (4)");
    expect(html).toContain("active_a");
    expect(html).toContain("active_b");
    expect(html).not.toContain("retired_1");
    expect(html).not.toContain("retired_2");
  });

  test("falls back to all variants without NaN when all weights are zero", () => {
    const html = renderToStaticMarkup(
      <MemoryRouter>
        <FunctionExperimentation
          functionConfig={staticFunctionConfig}
          functionName="outreach-sequence-gen"
          variantSamplingProbabilities={{
            retired_1: 0,
            retired_2: 0,
          }}
        />
      </MemoryRouter>,
    );

    expect(html).toContain("Show active (0)");
    expect(html).toContain("Show all (2)");
    expect(html).toContain("retired_1");
    expect(html).toContain("retired_2");
    expect(html).not.toContain("NaN");
  });

  test("ExperimentationPieChart renders empty state when given no variants", () => {
    const html = renderToStaticMarkup(
      <ExperimentationPieChart variantWeights={[]} chartConfig={{}} />,
    );

    expect(html).toContain("No active variants");
  });
});
