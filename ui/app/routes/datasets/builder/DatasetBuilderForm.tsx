import { useForm, useWatch } from "react-hook-form";
import { Form, FormLabel } from "~/components/ui/form";
import {
  DatasetBuilderFormValuesResolver,
  type DatasetBuilderFormValues,
} from "./types";
import { FunctionFormField } from "~/components/function/FunctionFormField";
import { DatasetFormField } from "~/components/dataset/DatasetFormField";
import { useFunctionConfig } from "~/context/config";
import { useFetcher } from "react-router";
import { useEffect, useState } from "react";
import { Button } from "~/components/ui/button";
import { Input } from "~/components/ui/input";
import { Textarea } from "~/components/ui/textarea";
import { Tabs, TabsList, TabsTrigger } from "~/components/ui/tabs";
import { Badge } from "~/components/ui/badge";
import { VariantSelector } from "~/components/function/variant/VariantSelector";
import OutputSourceSelector from "./OutputSourceSelector";
import { logger } from "~/utils/logger";
import InferenceFilterBuilder from "~/components/querybuilder/InferenceFilterBuilder";
import type {
  InferenceFilter,
  InferenceOutputSource,
} from "~/types/tensorzero";
import { useInferenceCountFetcher } from "~/routes/api/inferences/count.route";
import { useClickhouseQueryPreviewFetcher } from "~/routes/api/datasets/clickhouse_query_preview.route";

const CLICKHOUSE_QUERY_HELP_TEXT =
  "The query must return a single `id` column of type `UUID` with at most 10,000 rows, all from the selected function. It runs read-only.";

export function DatasetBuilderForm() {
  const [submissionPhase, setSubmissionPhase] = useState<
    "idle" | "submitting" | "complete"
  >("idle");

  // Local state for InferenceFilter (managed outside react-hook-form)
  const [inferenceFilter, setInferenceFilter] = useState<
    InferenceFilter | undefined
  >(undefined);

  const form = useForm<DatasetBuilderFormValues>({
    defaultValues: {
      dataset: "",
      type: "chat",
      function: undefined,
      variant_name: undefined,
      episode_id: undefined,
      search_query: undefined,
      filters: undefined,
      output_source: "none",
      mode: "filters",
      clickhouse_query: undefined,
    },
    resolver: DatasetBuilderFormValuesResolver,
    mode: "onChange",
  });

  const { handleSubmit } = form;

  const formFetcher = useFetcher();

  const watchedFields = useWatch({
    control: form.control,
    name: [
      "function",
      "dataset",
      "variant_name",
      "episode_id",
      "search_query",
      "output_source",
      "mode",
      "clickhouse_query",
    ] as const,
  });

  const [
    functionName,
    selectedDataset,
    variantName,
    episodeId,
    searchQuery,
    outputSource,
    mode,
    clickhouseQuery,
  ] = watchedFields;
  const isQueryMode = mode === "clickhouse_query";
  const functionConfig = useFunctionConfig(functionName ?? "");

  // Fetch inference count based on current form values
  // Only fetch when form has no validation errors
  const hasValidationErrors = Object.keys(form.formState.errors).length > 0;
  const {
    count: inferenceCount,
    error: countError,
    isLoading: isCountLoading,
  } = useInferenceCountFetcher({
    functionName: functionName ?? undefined,
    variantName: variantName ?? undefined,
    episodeId: episodeId ?? undefined,
    outputSource: (outputSource as InferenceOutputSource) ?? "inference",
    filters: inferenceFilter,
    searchQuery: searchQuery ?? undefined,
    enabled: !hasValidationErrors && !isQueryMode,
  });

  // Preview the ClickHouse query on demand; a result only counts for the query it ran
  const {
    preview: previewClickhouseQuery,
    data: previewData,
    isLoading: isPreviewLoading,
  } = useClickhouseQueryPreviewFetcher();
  const trimmedClickhouseQuery = clickhouseQuery?.trim() ?? "";
  const currentPreview =
    previewData && previewData.query === trimmedClickhouseQuery
      ? previewData
      : undefined;
  const previewCount = currentPreview?.count ?? 0;
  const previewError = currentPreview?.error;
  const hasUsablePreview =
    !!currentPreview && !previewError && previewCount > 0;

  const showInferenceCount =
    functionName && !isQueryMode && !hasValidationErrors && !countError;

  function getPreviewStatus() {
    if (isPreviewLoading) {
      return "Loading...";
    }
    if (currentPreview && !previewError) {
      return `${previewCount.toLocaleString()} matching inferences`;
    }
    return "Preview the query to see how many inferences it returns";
  }
  const previewStatus = getPreviewStatus();

  const handlePreviewClick = () => {
    previewClickhouseQuery(trimmedClickhouseQuery);
  };

  // Update form type when function changes
  useEffect(() => {
    const functionType = functionConfig?.type;
    if (functionType) {
      form.setValue("type", functionType);
    }
  }, [functionName, functionConfig, form]);

  // Sync inferenceFilter state with form
  useEffect(() => {
    form.setValue("filters", inferenceFilter);
  }, [inferenceFilter, form]);

  // Handle form submission response
  useEffect(() => {
    if (formFetcher.data) {
      if (formFetcher.data.errors) {
        logger.error("Form submission error:", formFetcher.data.errors);
        setSubmissionPhase("idle");
        form.setError("root", {
          type: "submit",
          message:
            formFetcher.data.errors.message ||
            "An error occurred while processing your request",
        });
      } else if (formFetcher.data.success) {
        setSubmissionPhase("complete");
        form.clearErrors("root");
      }
    }
  }, [formFetcher.data, form]);

  // Form submission handler
  const onSubmit = async (data: DatasetBuilderFormValues) => {
    try {
      const submitData = new FormData();
      submitData.append(
        "data",
        JSON.stringify({
          ...data,
          clickhouse_query: data.clickhouse_query?.trim(),
        }),
      );

      formFetcher.submit(submitData, { method: "POST" });
      setSubmissionPhase("submitting");
    } catch (error) {
      logger.error("Submission error:", error);
      setSubmissionPhase("idle");
    }
  };

  function getButtonText() {
    switch (submissionPhase) {
      case "submitting":
        return "Creating Dataset...";
      case "complete":
        return "Success";
      case "idle":
      default:
        return "Create Datapoints";
    }
  }

  return (
    <Form {...form}>
      <form
        onSubmit={(e) => {
          handleSubmit(onSubmit)(e);
        }}
        className="space-y-6"
      >
        <div className="space-y-6">
          <DatasetFormField
            control={form.control}
            name="dataset"
            label="Dataset"
            allowCreation
          />

          <FunctionFormField
            control={form.control}
            name="function"
            onSelect={() => {
              form.resetField("variant_name");
            }}
          />

          <Tabs
            value={mode}
            onValueChange={(value) =>
              form.setValue(
                "mode",
                value === "clickhouse_query" ? "clickhouse_query" : "filters",
                { shouldValidate: true },
              )
            }
          >
            <TabsList>
              <TabsTrigger value="filters">Filters</TabsTrigger>
              <TabsTrigger value="clickhouse_query">
                ClickHouse query
              </TabsTrigger>
            </TabsList>
          </Tabs>

          {isQueryMode ? (
            <div className="border-border bg-muted/30 rounded-lg border p-4">
              <div className="mb-4 flex items-center gap-2">
                <h3 className="text-muted-foreground text-sm font-semibold">
                  ClickHouse query
                </h3>
              </div>
              <div className="space-y-4">
                <div>
                  <FormLabel>Query</FormLabel>
                  <p className="text-muted-foreground mt-1 text-sm">
                    {CLICKHOUSE_QUERY_HELP_TEXT}
                  </p>
                  <div className="mt-2">
                    <Textarea
                      value={clickhouseQuery ?? ""}
                      onChange={(e) =>
                        form.setValue(
                          "clickhouse_query",
                          e.target.value || undefined,
                          { shouldValidate: true },
                        )
                      }
                      placeholder="SELECT id FROM ChatInference WHERE function_name = '...' LIMIT 100"
                      className="min-h-32 font-mono text-sm"
                      spellCheck={false}
                    />
                  </div>
                </div>
                <div className="flex items-center gap-4">
                  <Button
                    type="button"
                    variant="outline"
                    disabled={!trimmedClickhouseQuery || isPreviewLoading}
                    onClick={handlePreviewClick}
                  >
                    Preview
                  </Button>
                  {trimmedClickhouseQuery && (
                    <span className="text-muted-foreground text-sm">
                      {previewStatus}
                    </span>
                  )}
                </div>
                {previewError && (
                  <p className="mt-2 text-sm text-red-500">{previewError}</p>
                )}
              </div>
            </div>
          ) : (
            <div className="grid gap-x-8 md:grid-cols-2">
              <div className="border-border bg-muted/30 rounded-lg border p-4">
                <div className="mb-4 flex items-center gap-2">
                  <h3 className="text-muted-foreground text-sm font-semibold">
                    Filters
                  </h3>
                  <Badge
                    variant="outline"
                    className="text-muted-foreground text-xs"
                  >
                    Optional
                  </Badge>
                </div>
                <div className="space-y-4">
                  <div>
                    <FormLabel>Variant</FormLabel>
                    <div className="mt-2">
                      <VariantSelector
                        functionName={functionName ?? null}
                        value={form.watch("variant_name") ?? ""}
                        onChange={(value) =>
                          form.setValue(
                            "variant_name",
                            value === "__all__"
                              ? undefined
                              : value || undefined,
                            { shouldValidate: true },
                          )
                        }
                      />
                    </div>
                  </div>

                  <div>
                    <FormLabel>Episode ID</FormLabel>
                    <div className="mt-2">
                      <Input
                        value={form.watch("episode_id") ?? ""}
                        onChange={(e) =>
                          form.setValue(
                            "episode_id",
                            e.target.value || undefined,
                            {
                              shouldValidate: true,
                            },
                          )
                        }
                        placeholder="00000000-0000-0000-0000-000000000000"
                      />
                      {form.formState.errors.episode_id && (
                        <p className="mt-1 text-sm text-red-500">
                          {form.formState.errors.episode_id.message}
                        </p>
                      )}
                    </div>
                  </div>

                  <div>
                    <div className="flex items-center gap-2">
                      <FormLabel>Search Query</FormLabel>
                      <Badge variant="outline" className="text-xs">
                        Experimental
                      </Badge>
                    </div>
                    <div className="mt-2">
                      <Input
                        value={form.watch("search_query") ?? ""}
                        onChange={(e) =>
                          form.setValue(
                            "search_query",
                            e.target.value || undefined,
                            {
                              shouldValidate: true,
                            },
                          )
                        }
                        placeholder="Search in input and output"
                      />
                    </div>
                  </div>

                  <div>
                    <InferenceFilterBuilder
                      inferenceFilter={inferenceFilter}
                      setInferenceFilter={setInferenceFilter}
                      functionName={functionName}
                    />
                  </div>
                </div>
              </div>
            </div>
          )}

          <OutputSourceSelector control={form.control} />
        </div>

        <div className="flex items-center gap-4">
          <Button
            type="submit"
            disabled={
              submissionPhase !== "idle" ||
              !selectedDataset ||
              !functionName ||
              (isQueryMode
                ? isPreviewLoading || !hasUsablePreview
                : isCountLoading || !!countError || inferenceCount === 0)
            }
            onClick={() => {
              if (submissionPhase === "complete") {
                setSubmissionPhase("idle");
                form.clearErrors("root");
              }
            }}
          >
            {getButtonText()}
          </Button>
          {showInferenceCount && (
            <span className="text-muted-foreground text-sm">
              {isCountLoading
                ? "Loading..."
                : `${inferenceCount.toLocaleString()} matching inferences`}
            </span>
          )}
        </div>
        {!isQueryMode && countError && (
          <p className="mt-2 text-sm text-red-500">{countError}</p>
        )}
        {form.formState.errors.root && (
          <p className="mt-2 text-sm text-red-500">
            {form.formState.errors.root.message}
          </p>
        )}
      </form>
    </Form>
  );
}
