import { describe, expect, test } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { createRoutesStub } from "react-router";
import { ReadOnlyProvider } from "~/context/read-only";
import type {
  FunctionConfig,
  GetExperimentationWeightsResponse,
} from "~/types/tensorzero";
import {
  buildWeightDraft,
  filterDraftRowsByScope,
  getFilesystemConfigWeightRows,
  isRowDiffFromFilesystem,
  validateAndBuildWeightPayload,
} from "./ExperimentationWeightsEditor";
import { FunctionExperimentation } from "./FunctionExperimentation";

const baseWeightsResponse: GetExperimentationWeightsResponse = {
  function_name: "profile-fit-v3",
  can_override: true,
  is_overridden: true,
  available_variants: ["variant_a", "variant_b", "variant_fallback"],
  base_weights: {
    candidate_variants: { variant_a: 0.7, variant_b: 0.3 },
    fallback_variants: ["variant_fallback"],
  },
  effective_weights: {
    candidate_variants: { variant_a: 0.2, variant_b: 0.8 },
    fallback_variants: ["variant_fallback"],
  },
  updated_at: "2026-12-12T10:00:00Z",
};

const staticFunctionConfig: FunctionConfig = {
  type: "json",
  variants: {},
  schemas: {},
  output_schema: { value: {} },
  json_mode_tool_call_config: {
    static_tools_available: [],
    dynamic_tools_available: [],
    provider_tools: [],
    openai_custom_tools: [],
    tool_choice: "none",
    parallel_tool_calls: null,
    allowed_tools: { tools: [], choice: "function_default" },
  },
  description: null,
  experimentation: {
    base: {
      type: "static",
      candidate_variants: { variant_a: 0.2, variant_b: 0.8 },
      fallback_variants: ["variant_fallback"],
    },
    namespaces: {},
  },
};

function renderWithDataRouter(
  initialEntry: string,
  weights: GetExperimentationWeightsResponse,
  readOnly = false,
) {
  const Stub = createRoutesStub([
    {
      path: "/observability/functions/:function_name",
      Component: () => (
        <ReadOnlyProvider value={readOnly}>
          <FunctionExperimentation
            functionConfig={staticFunctionConfig}
            functionName="profile-fit-v3"
            variantSamplingProbabilities={{
              variant_a: 0.2,
              variant_b: 0.8,
              variant_fallback: 0,
            }}
            experimentationWeights={weights}
          />
        </ReadOnlyProvider>
      ),
    },
  ]);

  return renderToStaticMarkup(<Stub initialEntries={[initialEntry]} />);
}

describe("ExperimentationWeightsEditor helpers", () => {
  test("buildWeightDraft maps effective, base, and fallback variants", () => {
    const draft = buildWeightDraft(baseWeightsResponse);
    expect(draft).toEqual([
      {
        variantName: "variant_a",
        enabled: true,
        initiallyActive: true,
        weightInput: "0.2",
        lastPositiveWeight: "0.2",
        baseWeight: 0.7,
        isFallback: false,
      },
      {
        variantName: "variant_b",
        enabled: true,
        initiallyActive: true,
        weightInput: "0.8",
        lastPositiveWeight: "0.8",
        baseWeight: 0.3,
        isFallback: false,
      },
      {
        variantName: "variant_fallback",
        enabled: false,
        initiallyActive: false,
        weightInput: "0",
        lastPositiveWeight: "1",
        baseWeight: 0,
        isFallback: true,
      },
    ]);
  });

  test("filterDraftRowsByScope filters inactive variants in active scope while keeping all in all scope", () => {
    const draft = buildWeightDraft(baseWeightsResponse);
    expect(
      filterDraftRowsByScope(draft, "active").map((r) => r.variantName),
    ).toEqual(["variant_a", "variant_b"]);
    expect(
      filterDraftRowsByScope(draft, "all").map((r) => r.variantName),
    ).toEqual(["variant_a", "variant_b", "variant_fallback"]);

    // Toggling off an initially-active variant keeps it visible in active scope during the edit
    const toggledOff = draft.map((r) =>
      r.variantName === "variant_a"
        ? { ...r, enabled: false, weightInput: "0" }
        : r,
    );
    expect(
      filterDraftRowsByScope(toggledOff, "active").map((r) => r.variantName),
    ).toEqual(["variant_a", "variant_b"]);
  });

  test("isRowDiffFromFilesystem detects per-variant overrides vs filesystem defaults", () => {
    const draft = buildWeightDraft(baseWeightsResponse);
    expect(isRowDiffFromFilesystem(draft[0])).toBe(true);
    expect(isRowDiffFromFilesystem(draft[1])).toBe(true);
    expect(isRowDiffFromFilesystem(draft[2])).toBe(false);
  });

  test("validateAndBuildWeightPayload removes promoted fallback from fallback_variants", () => {
    const draft = buildWeightDraft(baseWeightsResponse).map((row) =>
      row.variantName === "variant_fallback"
        ? { ...row, enabled: true, weightInput: "0.5" }
        : row,
    );
    const result = validateAndBuildWeightPayload(draft, ["variant_fallback"]);
    expect(result.error).toBeUndefined();
    expect(result.payload).toEqual({
      candidate_variants: {
        variant_a: 0.2,
        variant_b: 0.8,
        variant_fallback: 0.5,
      },
      fallback_variants: [],
    });
  });

  test("buildWeightDraft marks fallback variants initially active when no candidate has positive weight", () => {
    const fallbackOnlyDraft = buildWeightDraft({
      ...baseWeightsResponse,
      effective_weights: {
        candidate_variants: {},
        fallback_variants: ["variant_fallback"],
      },
    });
    expect(
      filterDraftRowsByScope(fallbackOnlyDraft, "active").map(
        (r) => r.variantName,
      ),
    ).toEqual(["variant_fallback"]);
  });

  test("validateAndBuildWeightPayload rejects blank, negative, and empty active sets without fallbacks", () => {
    const blank = buildWeightDraft(baseWeightsResponse).map((row) =>
      row.variantName === "variant_a" ? { ...row, weightInput: "   " } : row,
    );
    expect(validateAndBuildWeightPayload(blank, []).error).toContain(
      "non-negative",
    );

    const negative = buildWeightDraft(baseWeightsResponse).map((row) =>
      row.variantName === "variant_a" ? { ...row, weightInput: "-1" } : row,
    );
    expect(validateAndBuildWeightPayload(negative, []).error).toContain(
      "non-negative",
    );

    const allDisabled = buildWeightDraft(baseWeightsResponse).map((row) => ({
      ...row,
      enabled: false,
      weightInput: "0",
    }));
    expect(validateAndBuildWeightPayload(allDisabled, []).error).toContain(
      "at least one variant",
    );

    // Valid if a fallback variant still exists
    const allDisabledWithFallback = validateAndBuildWeightPayload(allDisabled, [
      "variant_fallback",
    ]);
    expect(allDisabledWithFallback.error).toBeUndefined();
    expect(allDisabledWithFallback.payload).toEqual({
      candidate_variants: {},
      fallback_variants: ["variant_fallback"],
    });
  });

  test("getFilesystemConfigWeightRows returns normalized percentages and fallbacks for reset modal", () => {
    expect(
      getFilesystemConfigWeightRows(baseWeightsResponse.base_weights),
    ).toEqual([
      {
        variantName: "variant_a",
        weight: 0.7,
        percentage: "70.0%",
        isFallback: false,
      },
      {
        variantName: "variant_b",
        weight: 0.3,
        percentage: "30.0%",
        isFallback: false,
      },
      {
        variantName: "variant_fallback",
        weight: 0,
        percentage: "0.0%",
        isFallback: true,
      },
    ]);
  });
});

describe("FunctionExperimentation filesystem override controls", () => {
  test("renders Overridden tag inside Edit weights button with joined revert button and no warning banner", () => {
    const html = renderWithDataRouter(
      "/observability/functions/profile-fit-v3",
      baseWeightsResponse,
    );

    expect(html).toContain("Edit weights");
    expect(html).toContain("Overridden");
    expect(html).toContain("overridden from filesystem config");
    expect(html).toContain('aria-label="Reset to filesystem config"');
    expect(html).not.toContain(
      "Experimentation weights are overridden from filesystem config",
    );
  });

  test("hides Overridden tag and revert button when using filesystem defaults", () => {
    const html = renderWithDataRouter(
      "/observability/functions/profile-fit-v3",
      {
        ...baseWeightsResponse,
        is_overridden: false,
        effective_weights: baseWeightsResponse.base_weights,
        updated_at: undefined,
      },
    );

    expect(html).toContain("Edit weights");
    expect(html).not.toContain("Overridden");
    expect(html).not.toContain('aria-label="Reset to filesystem config"');
  });

  test("hides override controls on snapshot URLs", () => {
    const html = renderWithDataRouter(
      "/observability/functions/profile-fit-v3?snapshot_hash=abc123",
      baseWeightsResponse,
    );

    expect(html).not.toContain("Overridden");
    expect(html).not.toContain('aria-label="Reset to filesystem config"');
    expect(html).not.toContain("Edit weights");
  });

  test("disables edit button and hides revert button in read-only mode", () => {
    const html = renderWithDataRouter(
      "/observability/functions/profile-fit-v3",
      baseWeightsResponse,
      true,
    );

    expect(html).toContain("Overridden");
    expect(html).toContain("disabled");
    expect(html).toContain("This feature is not available in read-only mode.");
    expect(html).not.toContain('aria-label="Reset to filesystem config"');
  });
});
