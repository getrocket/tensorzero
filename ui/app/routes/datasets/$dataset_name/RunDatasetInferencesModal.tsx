import { useEffect, useMemo, useRef, useState } from "react";
import { useFetcher } from "react-router";
import {
  AlertCircle,
  CheckCircle2,
  GitBranch,
  Loader2,
  Plus,
  Trash2,
} from "lucide-react";
import { Button } from "~/components/ui/button";
import { Input } from "~/components/ui/input";
import { Label } from "~/components/ui/label";
import { Switch } from "~/components/ui/switch";
import { RadioGroup, RadioGroupItem } from "~/components/ui/radio-group";
import { Progress } from "~/components/ui/progress";
import {
  Dialog,
  DialogBody,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "~/components/ui/dialog";
import { HelpTooltip, docsUrl } from "~/components/ui/HelpTooltip";
import { Combobox } from "~/components/ui/combobox";
import { Skeleton } from "~/components/ui/skeleton";
import { useAllFunctionConfigs, useFunctionConfig } from "~/context/config";
import { useDatasetCounts } from "~/hooks/use-dataset-counts";
import type {
  CacheEnabledMode,
  DatasetInferenceEvent,
} from "~/types/tensorzero";

interface RunDatasetInferencesModalProps {
  isOpen: boolean;
  onClose: () => void;
  datasetName: string;
  initialFunctionName?: string;
}

interface TagRow {
  id: number;
  key: string;
  value: string;
}

interface LiveErrorItem {
  datapoint_id: string;
  message: string;
}

interface LiveProgressState {
  status: "idle" | "running" | "complete" | "cancelled";
  total: number;
  successCount: number;
  errorCount: number;
  errors: LiveErrorItem[];
  fatalError: string | null;
}

const INITIAL_LIVE_STATE: LiveProgressState = {
  status: "idle",
  total: 0,
  successCount: 0,
  errorCount: 0,
  errors: [],
  fatalError: null,
};

function getTagRowError(row: TagRow, allRows: TagRow[]): string | null {
  const trimmedKey = row.key.trim();
  if (trimmedKey === "") {
    return "Tag key cannot be empty";
  }
  if (trimmedKey.startsWith("tensorzero::")) {
    return 'Tag key cannot start with "tensorzero::"';
  }
  const duplicateCount = allRows.filter(
    (other) => other.key.trim() === trimmedKey,
  ).length;
  if (duplicateCount > 1) {
    return "Duplicate tag key";
  }
  return null;
}

export default function RunDatasetInferencesModal({
  isOpen,
  onClose,
  datasetName,
  initialFunctionName,
}: RunDatasetInferencesModalProps) {
  const fetcher = useFetcher<{ error?: string }>();
  const functions = useAllFunctionConfigs();
  const functionNames = useMemo(
    () =>
      Object.keys(functions)
        .filter((name) => !name.startsWith("tensorzero::"))
        .sort((a, b) => a.localeCompare(b)),
    [functions],
  );

  const [selectedFunctionName, setSelectedFunctionName] = useState<
    string | null
  >(initialFunctionName ?? null);
  const [selectedVariantName, setSelectedVariantName] = useState<string | null>(
    null,
  );
  const [batchMode, setBatchMode] = useState<boolean>(true);
  const [maxDatapoints, setMaxDatapoints] = useState<string>("");
  const [concurrency, setConcurrency] = useState<string>("5");
  const [inferenceCache, setInferenceCache] = useState<CacheEnabledMode>("on");
  const [tagRows, setTagRows] = useState<TagRow[]>([]);
  const nextTagIdRef = useRef(1);
  const [liveState, setLiveState] =
    useState<LiveProgressState>(INITIAL_LIVE_STATE);
  const abortControllerRef = useRef<AbortController | null>(null);

  // Sync function prefill when opening modal with an active page filter.
  useEffect(() => {
    if (isOpen) {
      if (initialFunctionName && functionNames.includes(initialFunctionName)) {
        setSelectedFunctionName(initialFunctionName);
      }
    } else {
      abortControllerRef.current?.abort();
      abortControllerRef.current = null;
      setLiveState(INITIAL_LIVE_STATE);
    }
  }, [isOpen, initialFunctionName, functionNames]);

  // Abort any active live stream on unmount.
  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
      abortControllerRef.current = null;
    };
  }, []);

  const functionConfig = useFunctionConfig(selectedFunctionName);
  const variantNames = useMemo(
    () => (functionConfig ? Object.keys(functionConfig.variants).sort() : []),
    [functionConfig],
  );

  const { data: datasets = [], isLoading: datasetsLoading } = useDatasetCounts(
    selectedFunctionName ?? undefined,
  );
  const datapointCountForFunction = useMemo(() => {
    if (!selectedFunctionName || datasetsLoading) {
      return null;
    }
    const match = datasets.find((d) => d.name === datasetName);
    return match?.count ?? 0;
  }, [selectedFunctionName, datasets, datasetsLoading, datasetName]);

  useEffect(() => {
    if (
      selectedVariantName &&
      functionConfig &&
      !Object.keys(functionConfig.variants).includes(selectedVariantName)
    ) {
      setSelectedVariantName(null);
    }
  }, [selectedVariantName, functionConfig]);

  const isMaxDatapointsValid =
    maxDatapoints === "" ||
    (Number.isInteger(Number(maxDatapoints)) &&
      Number(maxDatapoints) > 0 &&
      !maxDatapoints.includes("."));

  const parsedMaxDatapoints =
    maxDatapoints !== "" && isMaxDatapointsValid
      ? Number.parseInt(maxDatapoints, 10)
      : undefined;

  const datapointsToSend =
    datapointCountForFunction !== null
      ? parsedMaxDatapoints !== undefined
        ? Math.min(datapointCountForFunction, parsedMaxDatapoints)
        : datapointCountForFunction
      : null;

  const isConcurrencyValid =
    concurrency !== "" &&
    Number.isInteger(Number(concurrency)) &&
    Number(concurrency) > 0 &&
    !concurrency.includes(".");

  const tagRowErrors = useMemo(
    () => tagRows.map((row) => getTagRowError(row, tagRows)),
    [tagRows],
  );
  const areTagsValid = tagRowErrors.every((err) => err === null);

  const tagsObject = useMemo(() => {
    const result: Record<string, string> = {};
    for (const row of tagRows) {
      const key = row.key.trim();
      if (key) {
        result[key] = row.value;
      }
    }
    return result;
  }, [tagRows]);

  const isBatchSubmitting = fetcher.state !== "idle";
  const isLiveRunning = liveState.status === "running";
  const isBusy = isBatchSubmitting || isLiveRunning;

  const isFormValid =
    selectedFunctionName !== null &&
    selectedVariantName !== null &&
    datapointCountForFunction !== null &&
    datapointCountForFunction > 0 &&
    isMaxDatapointsValid &&
    areTagsValid &&
    (batchMode || isConcurrencyValid);

  const handleAddTag = () => {
    const id = nextTagIdRef.current++;
    setTagRows((prev) => [...prev, { id, key: "", value: "" }]);
  };

  const handleTagChange = (
    id: number,
    field: "key" | "value",
    newValue: string,
  ) => {
    setTagRows((prev) =>
      prev.map((row) => (row.id === id ? { ...row, [field]: newValue } : row)),
    );
  };

  const handleRemoveTag = (id: number) => {
    setTagRows((prev) => prev.filter((row) => row.id !== id));
  };

  const handleCancelLive = () => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setLiveState((prev) => ({
      ...prev,
      status: "cancelled",
    }));
  };

  const runLiveInferences = async () => {
    if (!selectedFunctionName || !selectedVariantName) {
      return;
    }
    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setLiveState({
      status: "running",
      total: datapointsToSend ?? 0,
      successCount: 0,
      errorCount: 0,
      errors: [],
      fatalError: null,
    });

    const handleSseEvent = (event: DatasetInferenceEvent) => {
      switch (event.type) {
        case "start":
          setLiveState((prev) => ({
            ...prev,
            total: event.num_datapoints,
          }));
          break;
        case "success":
          setLiveState((prev) => ({
            ...prev,
            successCount: prev.successCount + 1,
          }));
          break;
        case "error":
          setLiveState((prev) => ({
            ...prev,
            errorCount: prev.errorCount + 1,
            errors: [
              { datapoint_id: event.datapoint_id, message: event.message },
              ...prev.errors,
            ],
          }));
          break;
        case "complete":
          setLiveState((prev) => ({
            ...prev,
            status: "complete",
            total: event.num_datapoints,
            successCount: event.success_count,
            errorCount: event.error_count,
          }));
          break;
      }
    };

    try {
      const response = await fetch(
        `/api/datasets/${encodeURIComponent(datasetName)}/inferences`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Accept: "text/event-stream",
          },
          body: JSON.stringify({
            function_name: selectedFunctionName,
            variant_name: selectedVariantName,
            max_datapoints: parsedMaxDatapoints,
            tags: Object.keys(tagsObject).length > 0 ? tagsObject : undefined,
            concurrency: Number.parseInt(concurrency, 10),
            inference_cache: inferenceCache,
          }),
          signal: controller.signal,
        },
      );

      if (!response.ok) {
        let errorMessage = `Request failed (${response.status})`;
        try {
          const body = (await response.json()) as { error?: string };
          if (typeof body.error === "string" && body.error.length > 0) {
            errorMessage = body.error;
          }
        } catch {
          const text = await response.text();
          if (text) {
            errorMessage = text;
          }
        }
        setLiveState((prev) => ({
          ...prev,
          status: "idle",
          fatalError: errorMessage,
        }));
        return;
      }

      if (!response.body) {
        setLiveState((prev) => ({
          ...prev,
          status: "idle",
          fatalError: "Streaming response had an empty body",
        }));
        return;
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) {
            break;
          }
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() ?? "";
          for (const line of lines) {
            if (line.startsWith("data:")) {
              const payload = line.slice(5).trim();
              if (payload) {
                const event = JSON.parse(payload) as DatasetInferenceEvent;
                handleSseEvent(event);
              }
            }
          }
        }

        if (buffer.startsWith("data:")) {
          const payload = buffer.slice(5).trim();
          if (payload) {
            const event = JSON.parse(payload) as DatasetInferenceEvent;
            handleSseEvent(event);
          }
        }
      } finally {
        reader.releaseLock();
      }

      setLiveState((prev) =>
        prev.status === "running" ? { ...prev, status: "complete" } : prev,
      );
    } catch (error) {
      if (error instanceof Error && error.name === "AbortError") {
        return;
      }
      const message =
        error instanceof Error ? error.message : "Failed to run inferences";
      setLiveState((prev) => ({
        ...prev,
        status: "idle",
        fatalError: message,
      }));
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
      }
    }
  };

  const handleSubmit = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (
      !isFormValid ||
      isBusy ||
      !selectedFunctionName ||
      !selectedVariantName
    ) {
      return;
    }

    if (batchMode) {
      const formData = new FormData();
      formData.append("action", "run_batch_inference");
      formData.append("function_name", selectedFunctionName);
      formData.append("variant_name", selectedVariantName);
      if (parsedMaxDatapoints !== undefined) {
        formData.append("max_datapoints", String(parsedMaxDatapoints));
      }
      if (Object.keys(tagsObject).length > 0) {
        formData.append("tags", JSON.stringify(tagsObject));
      }
      fetcher.submit(formData, { method: "post" });
      return;
    }

    void runLiveInferences();
  };

  const completedCount = liveState.successCount + liveState.errorCount;
  const progressPercent =
    liveState.total > 0
      ? Math.min(100, Math.round((completedCount / liveState.total) * 100))
      : 0;
  const gatewayError = batchMode
    ? (fetcher.data?.error ?? null)
    : liveState.fatalError;

  return (
    <Dialog
      open={isOpen}
      onOpenChange={(open) => {
        if (!open) {
          onClose();
        }
      }}
    >
      <DialogContent className="max-h-[90vh]">
        <DialogHeader>
          <DialogTitle>Run Dataset Inferences</DialogTitle>
          <DialogDescription>
            Run a variant over datapoints in{" "}
            <code className="font-mono">{datasetName}</code> without scoring.
          </DialogDescription>
        </DialogHeader>
        <DialogBody>
          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label
                htmlFor="dataset_inference_function_name"
                className="mb-1 block text-sm font-medium"
              >
                Function
              </label>
              <Combobox
                name="function_name"
                selected={selectedFunctionName}
                onSelect={(value) => {
                  setSelectedFunctionName(value);
                  setSelectedVariantName(null);
                }}
                items={functionNames}
                placeholder="Select function"
                emptyMessage="No functions found"
                disabled={isBusy}
                ariaLabel="Select function"
              />
              <div className="text-muted-foreground mt-2 text-xs">
                Datapoints to send:{" "}
                {selectedFunctionName === null ? (
                  <span>Select a function</span>
                ) : datasetsLoading ? (
                  <Skeleton className="inline-block h-3 w-16 align-middle" />
                ) : datapointCountForFunction === 0 ? (
                  <span className="font-medium text-red-500">
                    0 datapoints for this function in {datasetName}
                  </span>
                ) : (
                  <span className="font-medium">
                    {datapointsToSend}
                    {parsedMaxDatapoints !== undefined &&
                    datapointCountForFunction !== null &&
                    parsedMaxDatapoints < datapointCountForFunction
                      ? ` of ${datapointCountForFunction}`
                      : ""}
                  </span>
                )}
              </div>
            </div>

            <div>
              <label
                htmlFor="dataset_inference_variant_name"
                className="mb-1 block text-sm font-medium"
              >
                Variant
              </label>
              <Combobox
                name="variant_name"
                selected={selectedVariantName}
                onSelect={setSelectedVariantName}
                items={variantNames}
                getPrefix={() => <GitBranch className="h-4 w-4 shrink-0" />}
                placeholder="Select variant"
                emptyMessage="No variants found"
                disabled={!selectedFunctionName || isBusy}
                ariaLabel="Select variant"
              />
            </div>

            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5">
                <label
                  htmlFor="dataset_inference_batch_mode"
                  className="text-sm font-medium"
                >
                  Batch Inference
                </label>
                <HelpTooltip>
                  Run every inference through the model provider&apos;s batch
                  API. The gateway collects results automatically once the batch
                  completes.
                </HelpTooltip>
              </div>
              <Switch
                id="dataset_inference_batch_mode"
                checked={batchMode}
                onCheckedChange={setBatchMode}
                disabled={isBusy}
              />
            </div>

            {!batchMode && (
              <>
                <div>
                  <div className="mb-1 flex items-center gap-1.5">
                    <label
                      htmlFor="dataset_inference_concurrency"
                      className="text-sm font-medium"
                    >
                      Concurrency
                    </label>
                    <HelpTooltip>
                      The number of datapoints to infer in parallel.
                    </HelpTooltip>
                  </div>
                  <input
                    type="number"
                    id="dataset_inference_concurrency"
                    min="1"
                    value={concurrency}
                    onChange={(e) => setConcurrency(e.target.value)}
                    disabled={isBusy}
                    className="border-input bg-background w-full rounded-md border px-3 py-2 text-sm"
                    required
                  />
                  {!isConcurrencyValid && (
                    <p className="mt-1 text-xs text-red-500">
                      Must be a positive integer
                    </p>
                  )}
                </div>

                <div>
                  <div className="flex items-center gap-1.5">
                    <Label>Inference Cache</Label>
                    <HelpTooltip
                      link={{
                        href: docsUrl("gateway/guides/inference-caching"),
                      }}
                    >
                      Reuse previous inference results for identical inputs, or
                      always run fresh inferences.
                    </HelpTooltip>
                  </div>
                  <RadioGroup
                    value={inferenceCache}
                    onValueChange={(value) =>
                      setInferenceCache(value as CacheEnabledMode)
                    }
                    disabled={isBusy}
                    className="mt-2 flex gap-4"
                  >
                    <div className="flex items-center space-x-2">
                      <RadioGroupItem value="on" id="ds_cache_on" />
                      <Label htmlFor="ds_cache_on">On</Label>
                    </div>
                    <div className="flex items-center space-x-2">
                      <RadioGroupItem value="off" id="ds_cache_off" />
                      <Label htmlFor="ds_cache_off">Off</Label>
                    </div>
                    <div className="flex items-center space-x-2">
                      <RadioGroupItem
                        value="read_only"
                        id="ds_cache_read_only"
                      />
                      <Label htmlFor="ds_cache_read_only">Read Only</Label>
                    </div>
                    <div className="flex items-center space-x-2">
                      <RadioGroupItem
                        value="write_only"
                        id="ds_cache_write_only"
                      />
                      <Label htmlFor="ds_cache_write_only">Write Only</Label>
                    </div>
                  </RadioGroup>
                </div>
              </>
            )}

            <div>
              <div className="mb-1 flex items-center gap-1.5">
                <label
                  htmlFor="dataset_inference_max_datapoints"
                  className="text-sm font-medium"
                >
                  Max Datapoints
                </label>
                <HelpTooltip>
                  Leave empty to run on all datapoints for this function in the
                  dataset.
                </HelpTooltip>
              </div>
              <Input
                type="text"
                id="dataset_inference_max_datapoints"
                value={maxDatapoints}
                onChange={(e) => setMaxDatapoints(e.target.value)}
                placeholder="No limit"
                disabled={isBusy}
                className={
                  !isMaxDatapointsValid && maxDatapoints !== ""
                    ? "border-red-500 focus:ring-red-500"
                    : ""
                }
              />
              {!isMaxDatapointsValid && maxDatapoints !== "" && (
                <p className="mt-1 text-xs text-red-500">
                  Must be a positive integer
                </p>
              )}
            </div>

            <div>
              <div className="mb-2 flex items-center justify-between">
                <div className="flex items-center gap-1.5">
                  <span className="text-sm font-medium">Tags</span>
                  <HelpTooltip>
                    Optional custom tags added to every inference alongside
                    tensorzero::datapoint_id and tensorzero::dataset_name. Keys
                    cannot start with tensorzero::.
                  </HelpTooltip>
                </div>
                <Button
                  type="button"
                  variant="outline"
                  size="xs"
                  onClick={handleAddTag}
                  disabled={isBusy}
                >
                  <Plus className="h-3 w-3" />
                  Add Tag
                </Button>
              </div>

              {tagRows.length > 0 && (
                <div className="space-y-2">
                  {tagRows.map((row, index) => {
                    const rowError = tagRowErrors[index];
                    return (
                      <div key={row.id} className="space-y-1">
                        <div className="flex items-center gap-2">
                          <Input
                            type="text"
                            placeholder="Key"
                            aria-label="Tag key"
                            value={row.key}
                            onChange={(e) =>
                              handleTagChange(row.id, "key", e.target.value)
                            }
                            disabled={isBusy}
                            className={
                              rowError
                                ? "border-red-500 focus:ring-red-500"
                                : ""
                            }
                          />
                          <Input
                            type="text"
                            placeholder="Value"
                            aria-label="Tag value"
                            value={row.value}
                            onChange={(e) =>
                              handleTagChange(row.id, "value", e.target.value)
                            }
                            disabled={isBusy}
                          />
                          <Button
                            type="button"
                            variant="ghost"
                            size="iconSm"
                            onClick={() => handleRemoveTag(row.id)}
                            disabled={isBusy}
                            aria-label="Remove tag"
                          >
                            <Trash2 className="h-4 w-4" />
                          </Button>
                        </div>
                        {rowError && (
                          <p className="text-xs text-red-500">{rowError}</p>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {gatewayError && (
              <div
                role="alert"
                className="flex items-start gap-2 rounded-md border border-red-300 bg-red-50 p-3 text-sm text-red-700"
              >
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                <span className="break-words">{gatewayError}</span>
              </div>
            )}

            {!batchMode && liveState.status !== "idle" && (
              <div className="space-y-2 rounded-md border p-3">
                <div className="flex items-center justify-between text-sm">
                  <div className="flex items-center gap-2 font-medium">
                    {liveState.status === "running" && (
                      <>
                        <Loader2 className="h-4 w-4 animate-spin" />
                        <span>Running inferences...</span>
                      </>
                    )}
                    {liveState.status === "complete" && (
                      <>
                        <CheckCircle2 className="h-4 w-4 text-green-600" />
                        <span>Completed</span>
                      </>
                    )}
                    {liveState.status === "cancelled" && <span>Cancelled</span>}
                  </div>
                  <span className="text-muted-foreground text-xs">
                    {completedCount} / {liveState.total}
                  </span>
                </div>
                <Progress value={progressPercent} />
                <div className="text-muted-foreground flex gap-4 text-xs">
                  <span>Succeeded: {liveState.successCount}</span>
                  <span>Failed: {liveState.errorCount}</span>
                </div>
                {liveState.errors.length > 0 && (
                  <div className="max-h-32 space-y-1 overflow-y-auto rounded bg-red-50 p-2 text-xs text-red-700">
                    {liveState.errors.map((err, idx) => (
                      <div
                        key={`${err.datapoint_id}-${idx}`}
                        className="break-words"
                      >
                        <code className="font-mono">{err.datapoint_id}</code>:{" "}
                        {err.message}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            <DialogFooter className="gap-2">
              {isLiveRunning ? (
                <Button
                  type="button"
                  variant="destructiveOutline"
                  onClick={handleCancelLive}
                >
                  Cancel Run
                </Button>
              ) : (
                <Button type="submit" disabled={!isFormValid || isBusy}>
                  {isBatchSubmitting && (
                    <Loader2 className="h-4 w-4 animate-spin" />
                  )}
                  {batchMode ? "Start Batch Inference" : "Run Inferences"}
                </Button>
              )}
            </DialogFooter>
          </form>
        </DialogBody>
      </DialogContent>
    </Dialog>
  );
}
