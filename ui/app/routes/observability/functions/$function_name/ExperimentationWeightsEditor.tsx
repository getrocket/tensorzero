import { useEffect, useState } from "react";
import { useFetcher } from "react-router";
import { RotateCcw, SlidersHorizontal } from "lucide-react";
import {
  AlertDialog,
  AlertDialogBody,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from "~/components/ui/alert-dialog";
import { Badge } from "~/components/ui/badge";
import { Button } from "~/components/ui/button";
import { Input } from "~/components/ui/input";
import { Switch } from "~/components/ui/switch";
import {
  Tooltip,
  TooltipContent,
  TooltipProvider,
  TooltipTrigger,
} from "~/components/ui/tooltip";
import { useReadOnly } from "~/context/read-only";
import type { VariantScope } from "~/components/function/variant/ActiveVariantsToggle";
import type {
  ExperimentationWeightsConfig,
  GetExperimentationWeightsResponse,
  UpdateExperimentationWeightsRequest,
} from "~/types/tensorzero";

export interface ExperimentationWeightsActionData {
  ok: boolean;
  error?: string;
}

export interface VariantDraftRow {
  variantName: string;
  enabled: boolean;
  initiallyActive: boolean;
  weightInput: string;
  lastPositiveWeight: string;
  baseWeight: number;
  isFallback: boolean;
}

export interface FilesystemConfigWeightRow {
  variantName: string;
  weight: number;
  percentage: string;
  isFallback: boolean;
}

export function buildWeightDraft(
  weights: GetExperimentationWeightsResponse,
): VariantDraftRow[] {
  const effectiveCandidates =
    weights.effective_weights?.candidate_variants ?? {};
  const baseCandidates = weights.base_weights?.candidate_variants ?? {};
  const fallbackSet = new Set(
    weights.effective_weights?.fallback_variants ?? [],
  );
  const hasPositiveCandidate = Object.values(effectiveCandidates).some(
    (w) => w > 0,
  );

  return weights.available_variants.map((variantName) => {
    const effectiveWeight = effectiveCandidates[variantName] ?? 0;
    const baseWeight = baseCandidates[variantName] ?? 0;
    const enabled = effectiveWeight > 0;
    const isFallback = fallbackSet.has(variantName);
    const fallbackPositive = baseWeight > 0 ? String(baseWeight) : "1";

    return {
      variantName,
      enabled,
      initiallyActive: enabled || (!hasPositiveCandidate && isFallback),
      weightInput: enabled ? String(effectiveWeight) : "0",
      lastPositiveWeight: enabled ? String(effectiveWeight) : fallbackPositive,
      baseWeight,
      isFallback,
    };
  });
}

export function filterDraftRowsByScope(
  rows: VariantDraftRow[],
  scope: VariantScope,
): VariantDraftRow[] {
  if (scope === "all") {
    return rows;
  }
  return rows.filter((row) => row.initiallyActive || row.enabled);
}

export function getFilesystemConfigWeightRows(
  baseWeights: ExperimentationWeightsConfig | undefined,
): FilesystemConfigWeightRow[] {
  if (!baseWeights) {
    return [];
  }

  const candidateEntries = Object.entries(baseWeights.candidate_variants)
    .filter(([, w]) => w > 0)
    .sort(([a], [b]) => a.localeCompare(b));
  const total = candidateEntries.reduce((sum, [, w]) => sum + w, 0);

  const rows: FilesystemConfigWeightRow[] = candidateEntries.map(
    ([variantName, weight]) => ({
      variantName,
      weight,
      percentage:
        total > 0 ? `${((weight / total) * 100).toFixed(1)}%` : "0.0%",
      isFallback: false,
    }),
  );

  for (const fallbackName of baseWeights.fallback_variants) {
    rows.push({
      variantName: fallbackName,
      weight: 0,
      percentage: "0.0%",
      isFallback: true,
    });
  }

  return rows;
}

export function validateAndBuildWeightPayload(
  rows: VariantDraftRow[],
  fallbackVariants: string[],
): { payload?: UpdateExperimentationWeightsRequest; error?: string } {
  const candidateVariants: Record<string, number> = {};
  let totalWeight = 0;

  for (const row of rows) {
    if (!row.enabled) {
      continue;
    }
    const trimmed = row.weightInput.trim();
    const parsed = trimmed === "" ? Number.NaN : Number(trimmed);
    if (!Number.isFinite(parsed) || parsed < 0) {
      return {
        error: `Weight for "${row.variantName}" must be a non-negative number.`,
      };
    }
    if (parsed > 0) {
      candidateVariants[row.variantName] = parsed;
      totalWeight += parsed;
    }
  }

  // Keep fallback variants that aren't promoted into active candidates so validation
  // never rejects duplicate candidate/fallback membership.
  const nextFallbacks = fallbackVariants.filter(
    (name) => !(name in candidateVariants),
  );

  if (totalWeight <= 0 && nextFallbacks.length === 0) {
    return {
      error: "Enable at least one variant with a positive weight.",
    };
  }

  return {
    payload: {
      candidate_variants: candidateVariants,
      fallback_variants: nextFallbacks,
    },
  };
}

export function isRowDiffFromFilesystem(row: VariantDraftRow): boolean {
  const trimmed = row.weightInput.trim();
  const currentWeight = row.enabled
    ? trimmed === ""
      ? Number.NaN
      : Number(trimmed)
    : 0;
  if (!Number.isFinite(currentWeight)) {
    return true;
  }
  return Math.abs(currentWeight - row.baseWeight) > 1e-9;
}

interface ExperimentationWeightsControlsProps {
  weights: GetExperimentationWeightsResponse;
  isEditing: boolean;
  onToggleEditor: () => void;
}

export function ExperimentationWeightsControls({
  weights,
  isEditing,
  onToggleEditor,
}: ExperimentationWeightsControlsProps) {
  const fetcher = useFetcher<ExperimentationWeightsActionData>();
  const isReadOnly = useReadOnly();
  const [resetOpen, setResetOpen] = useState(false);

  const canEdit = weights.can_override && !isReadOnly;
  const disabledReason = isReadOnly
    ? "This feature is not available in read-only mode."
    : weights.override_disabled_reason;
  const isResetting = fetcher.state !== "idle";
  const resetError = fetcher.data?.ok === false ? fetcher.data.error : null;

  useEffect(() => {
    if (fetcher.state === "idle" && fetcher.data?.ok) {
      setResetOpen(false);
    }
  }, [fetcher.state, fetcher.data]);

  if (!weights.is_overridden) {
    return (
      <Button
        type="button"
        variant={isEditing ? "secondary" : "outline"}
        size="sm"
        onClick={onToggleEditor}
        disabled={!canEdit}
        title={disabledReason}
        className="h-8 text-xs"
      >
        <SlidersHorizontal className="mr-1.5 h-3.5 w-3.5" />
        {isEditing ? "Hide editor" : "Edit weights"}
      </Button>
    );
  }

  const fsRows = getFilesystemConfigWeightRows(weights.base_weights);
  const overrideTooltip = weights.updated_at
    ? `Overriding filesystem config since ${new Date(weights.updated_at).toLocaleString()}`
    : "Overriding filesystem config";

  const handleConfirmReset = () => {
    const formData = new FormData();
    formData.set("intent", "reset_experimentation_weights");
    void fetcher.submit(formData, { method: "post" });
  };

  return (
    <AlertDialog open={resetOpen} onOpenChange={setResetOpen}>
      <div className="inline-flex h-8 shrink-0 items-center overflow-hidden rounded-md border border-amber-500/40 bg-amber-500/10">
        <button
          type="button"
          onClick={onToggleEditor}
          disabled={!canEdit}
          title={disabledReason ?? overrideTooltip}
          className="inline-flex h-full cursor-pointer items-center gap-1.5 px-2.5 text-xs font-medium whitespace-nowrap text-amber-800 transition-colors hover:bg-amber-500/15 disabled:cursor-not-allowed disabled:opacity-50 dark:text-amber-200"
        >
          <SlidersHorizontal className="h-3.5 w-3.5 shrink-0" />
          <span>{isEditing ? "Hide editor" : "Edit weights"}</span>
          <span className="rounded-sm bg-amber-500/20 px-1.5 py-0.5 text-[10px] leading-none font-medium text-amber-800 dark:text-amber-200">
            Overridden
          </span>
        </button>

        {!isReadOnly && (
          <>
            <span
              className="h-4 w-px shrink-0 bg-amber-500/30"
              aria-hidden="true"
            />
            <TooltipProvider delayDuration={200}>
              <Tooltip>
                <TooltipTrigger asChild>
                  <button
                    type="button"
                    aria-label="Reset to filesystem config"
                    onClick={() => setResetOpen(true)}
                    className="inline-flex h-full w-8 cursor-pointer items-center justify-center text-amber-700 transition-colors hover:bg-amber-500/20 hover:text-amber-900 focus:outline-none focus-visible:ring-1 focus-visible:ring-amber-500 dark:text-amber-300 dark:hover:text-amber-100"
                  >
                    <RotateCcw className="h-3.5 w-3.5" />
                  </button>
                </TooltipTrigger>
                <TooltipContent side="top">
                  Reset to filesystem config
                </TooltipContent>
              </Tooltip>
            </TooltipProvider>
          </>
        )}
      </div>

      <AlertDialogContent>
        <AlertDialogHeader>
          <AlertDialogTitle>
            Reset weights to filesystem config?
          </AlertDialogTitle>
          <AlertDialogDescription>
            This removes the live override for{" "}
            <span className="font-mono">{weights.function_name}</span> and
            restores the weights defined in the filesystem config:
          </AlertDialogDescription>
        </AlertDialogHeader>
        <AlertDialogBody>
          {fsRows.length === 0 ? (
            <p className="text-fg-muted text-sm">
              No active candidate weights defined in filesystem config.
            </p>
          ) : (
            <div className="border-border divide-border divide-y rounded-md border">
              {fsRows.map((row) => (
                <div
                  key={row.variantName}
                  className="flex items-center justify-between gap-4 px-3 py-2 text-xs"
                >
                  <div className="flex min-w-0 items-center gap-2">
                    <span
                      className="truncate font-mono"
                      title={row.variantName}
                    >
                      {row.variantName}
                    </span>
                    {row.isFallback && (
                      <Badge variant="outline" className="text-[10px]">
                        fallback
                      </Badge>
                    )}
                  </div>
                  <div className="text-fg-muted flex shrink-0 items-center gap-3 font-mono">
                    {!row.isFallback && <span>{row.weight}</span>}
                    <span className="text-foreground w-12 text-right font-medium">
                      {row.percentage}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
          {resetError && (
            <p className="mt-3 text-xs text-red-600 dark:text-red-400">
              {resetError}
            </p>
          )}
        </AlertDialogBody>
        <AlertDialogFooter>
          <AlertDialogCancel disabled={isResetting}>Cancel</AlertDialogCancel>
          <Button
            type="button"
            onClick={handleConfirmReset}
            disabled={isResetting}
          >
            {isResetting ? "Resetting..." : "Reset to filesystem config"}
          </Button>
        </AlertDialogFooter>
      </AlertDialogContent>
    </AlertDialog>
  );
}

interface ExperimentationWeightsEditorProps {
  weights: GetExperimentationWeightsResponse;
  scope: VariantScope;
  onScopeChange: (scope: VariantScope) => void;
  onClose: () => void;
}

export function ExperimentationWeightsEditor({
  weights,
  scope,
  onScopeChange,
  onClose,
}: ExperimentationWeightsEditorProps) {
  const fetcher = useFetcher<ExperimentationWeightsActionData>();
  const [rows, setRows] = useState<VariantDraftRow[]>(() =>
    buildWeightDraft(weights),
  );
  const [clientError, setClientError] = useState<string | null>(null);

  // Sync draft when server weights change (e.g. after save or reset revalidation).
  useEffect(() => {
    setRows(buildWeightDraft(weights));
  }, [weights]);

  // Close the editor automatically after a successful save.
  useEffect(() => {
    if (fetcher.state === "idle" && fetcher.data?.ok) {
      onClose();
    }
  }, [fetcher.state, fetcher.data, onClose]);

  const isSubmitting = fetcher.state !== "idle";
  const fallbackVariants = weights.effective_weights?.fallback_variants ?? [];
  const visibleRows = filterDraftRowsByScope(rows, scope);
  const hiddenInactiveCount = rows.length - visibleRows.length;

  const totalDraftWeight = rows.reduce((sum, row) => {
    if (!row.enabled) return sum;
    const parsed = Number(row.weightInput.trim());
    return Number.isFinite(parsed) && parsed > 0 ? sum + parsed : sum;
  }, 0);

  const handleToggleVariant = (variantName: string, checked: boolean) => {
    setClientError(null);
    setRows((prev) =>
      prev.map((row) => {
        if (row.variantName !== variantName) return row;
        if (checked) {
          const restored =
            Number(row.lastPositiveWeight) > 0 ? row.lastPositiveWeight : "1";
          return {
            ...row,
            enabled: true,
            weightInput: restored,
          };
        }
        return {
          ...row,
          enabled: false,
          weightInput: "0",
        };
      }),
    );
  };

  const handleWeightChange = (variantName: string, value: string) => {
    setClientError(null);
    setRows((prev) =>
      prev.map((row) => {
        if (row.variantName !== variantName) return row;
        const parsed = Number(value.trim());
        const isPositive =
          value.trim() !== "" && Number.isFinite(parsed) && parsed > 0;
        return {
          ...row,
          weightInput: value,
          lastPositiveWeight: isPositive ? value : row.lastPositiveWeight,
        };
      }),
    );
  };

  const handleSave = () => {
    const { payload, error } = validateAndBuildWeightPayload(
      rows,
      fallbackVariants,
    );
    if (error || !payload) {
      setClientError(error ?? "Invalid weights");
      return;
    }

    setClientError(null);
    const formData = new FormData();
    formData.set("intent", "update_experimentation_weights");
    formData.set("payload", JSON.stringify(payload));
    void fetcher.submit(formData, { method: "post" });
  };

  const displayError =
    clientError ?? (fetcher.data?.ok === false ? fetcher.data.error : null);

  return (
    <div className="border-border mt-4 rounded-md border p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h4 className="text-sm font-medium">
            Live Experimentation Weight Overrides
          </h4>
          <p className="text-fg-muted text-xs">
            Adjust static traffic weights without a deploy.
          </p>
        </div>
        {hiddenInactiveCount > 0 && (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={() => onScopeChange("all")}
            className="h-7 text-xs"
          >
            Show all variants (+{hiddenInactiveCount} inactive)
          </Button>
        )}
      </div>

      {!weights.can_override ? (
        <p className="text-fg-muted text-xs">
          {weights.override_disabled_reason ??
            "Weight overrides are unavailable for this function."}
        </p>
      ) : (
        <>
          <div className="divide-border divide-y">
            {visibleRows.map((row) => {
              const parsed = Number(row.weightInput.trim());
              const pct =
                row.enabled &&
                totalDraftWeight > 0 &&
                Number.isFinite(parsed) &&
                parsed > 0
                  ? `${((parsed / totalDraftWeight) * 100).toFixed(1)}%`
                  : "0.0%";
              const differsFromFilesystem = isRowDiffFromFilesystem(row);

              return (
                <div
                  key={row.variantName}
                  className="flex flex-wrap items-center justify-between gap-3 py-2"
                >
                  <div className="flex min-w-0 items-center gap-3">
                    <Switch
                      checked={row.enabled}
                      onCheckedChange={(checked) =>
                        handleToggleVariant(row.variantName, checked)
                      }
                      disabled={isSubmitting}
                      aria-label={`Toggle ${row.variantName}`}
                    />
                    <span
                      className="truncate font-mono text-xs"
                      title={row.variantName}
                    >
                      {row.variantName}
                    </span>
                    {row.isFallback && !row.enabled && (
                      <Badge variant="outline" className="text-[10px]">
                        fallback
                      </Badge>
                    )}
                    {differsFromFilesystem && (
                      <span className="font-mono text-[11px] text-amber-700 dark:text-amber-300">
                        config: {row.baseWeight > 0 ? row.baseWeight : "off"}
                      </span>
                    )}
                  </div>

                  <div className="flex items-center gap-3">
                    <Input
                      type="number"
                      min="0"
                      step="any"
                      value={row.weightInput}
                      onChange={(e) =>
                        handleWeightChange(row.variantName, e.target.value)
                      }
                      disabled={isSubmitting || !row.enabled}
                      aria-label={`Weight for ${row.variantName}`}
                      className="h-8 w-24 font-mono text-xs"
                    />
                    <span className="text-fg-muted w-14 text-right font-mono text-xs">
                      {pct}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>

          {displayError && (
            <p className="mt-3 text-xs text-red-600 dark:text-red-400">
              {displayError}
            </p>
          )}

          <div className="mt-4 flex items-center justify-end gap-2">
            <Button
              type="button"
              variant="ghost"
              size="sm"
              onClick={onClose}
              disabled={isSubmitting}
            >
              Cancel
            </Button>
            <Button
              type="button"
              size="sm"
              onClick={handleSave}
              disabled={isSubmitting}
            >
              {isSubmitting ? "Saving..." : "Save override"}
            </Button>
          </div>
        </>
      )}
    </div>
  );
}
