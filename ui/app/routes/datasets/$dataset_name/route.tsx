import type { Route } from "./+types/route";
import DatasetRowTable, { type DatasetRowsData } from "./DatasetRowTable";
import { data, redirect } from "react-router";
import DatasetRowSearchBar from "./DatasetRowSearchBar";
import {
  PageHeader,
  PageLayout,
  SectionLayout,
  Breadcrumbs,
} from "~/components/layout/PageLayout";
import { useToast } from "~/hooks/use-toast";
import { useEffect, useState } from "react";
import { useFetcher } from "react-router";
import { Play } from "lucide-react";
import { ActionBar } from "~/components/layout/ActionBar";
import { AskAutopilotButton } from "~/components/autopilot/AskAutopilotButton";
import { DeleteButton } from "~/components/utils/DeleteButton";
import { Button } from "~/components/ui/button";
import { getTensorZeroClient } from "~/utils/tensorzero.server";
import { getConfig, getFunctionConfig } from "~/utils/config/index.server";
import { isTensorZeroServerError } from "~/utils/tensorzero";
import { toBatchInferenceUrl } from "~/utils/urls";
import { useReadOnly } from "~/context/read-only";
import type { DatapointFilter } from "~/types/tensorzero";
import RunDatasetInferencesModal from "./RunDatasetInferencesModal";

export async function loader({ request, params }: Route.LoaderArgs) {
  const { dataset_name } = params;
  const url = new URL(request.url);
  const limit = Number(url.searchParams.get("limit")) || 15;
  const offset = Number(url.searchParams.get("offset")) || 0;
  const rowsAddedParam = url.searchParams.get("rowsAdded");
  const rowsAdded = rowsAddedParam !== null ? Number(rowsAddedParam) : null;
  const function_name = url.searchParams.get("function_name") || undefined;
  const search_query = url.searchParams.get("search_query") || undefined;
  const filterParam = url.searchParams.get("filter");
  let filter: DatapointFilter | undefined;
  if (filterParam) {
    try {
      filter = JSON.parse(filterParam) as DatapointFilter;
    } catch {
      // Invalid JSON, ignore
    }
  }

  if (limit > 100) {
    throw data("Limit cannot exceed 100", { status: 400 });
  }

  // Check if dataset exists first (throws 404 if not found)
  const datasetsResponse = await getTensorZeroClient().listDatasets({});
  const datasetInfo = datasetsResponse.datasets.find(
    (d) => d.dataset_name === dataset_name,
  );
  if (!datasetInfo) {
    throw data(`Dataset "${dataset_name}" not found`, { status: 404 });
  }

  // Promise for count (streams to PageHeader)
  const countPromise = Promise.resolve(datasetInfo.datapoint_count);

  // Promise for table data (streams to DatasetRowTable)
  const dataPromise: Promise<DatasetRowsData> = (async () => {
    const response = await getTensorZeroClient().listDatapoints(dataset_name, {
      limit: limit + 1, // Request one extra to check if there are more
      offset,
      function_name,
      search_query_experimental:
        search_query && search_query.length > 0 ? search_query : undefined,
      filter,
    });
    const allRows = response.datapoints;
    const hasMore = allRows.length > limit;
    const rows = hasMore ? allRows.slice(0, limit) : allRows;
    return { rows, hasMore };
  })();

  return {
    dataset_name,
    countPromise,
    dataPromise,
    limit,
    offset,
    rowsAdded,
    function_name,
    search_query,
    filter,
  };
}

export async function action({ request, params }: Route.ActionArgs) {
  const { dataset_name } = params;
  const formData = await request.formData();
  const action = formData.get("action");

  if (action === "delete") {
    if (!dataset_name) {
      throw data("Dataset name is required", { status: 400 });
    }
    const client = getTensorZeroClient();
    await client.deleteDataset(dataset_name);
    // Redirect to datasets list after successful deletion
    return redirect("/datasets");
  }

  if (action === "delete_datapoint") {
    const datapoint_id = formData.get("datapoint_id") as string;
    const function_name = formData.get("function_name");
    const function_type = formData.get("function_type");

    if (!datapoint_id || !function_name || !function_type) {
      throw data("Missing required fields for datapoint deletion", {
        status: 400,
      });
    }

    const config = await getConfig();
    const functionConfig = await getFunctionConfig(
      function_name as string,
      config,
    );
    if (!functionConfig) {
      throw data("Function configuration not found", { status: 404 });
    }

    await getTensorZeroClient().deleteDatapoints(dataset_name, [datapoint_id]);

    // Check if this was the last datapoint in the dataset
    const datasetMetadata = await getTensorZeroClient().listDatasets({});
    const count_info = datasetMetadata.datasets.find(
      (dataset) => dataset.dataset_name === dataset_name,
    );

    // If no datapoints remain, redirect to datasets list
    if (!count_info || count_info.datapoint_count === 0) {
      return redirect("/datasets");
    }

    return { success: true };
  }

  if (action === "run_batch_inference") {
    if (!dataset_name) {
      return data({ error: "Dataset name is required" }, { status: 400 });
    }
    const functionName = formData.get("function_name");
    const variantName = formData.get("variant_name");
    const maxDatapointsRaw = formData.get("max_datapoints");
    const tagsRaw = formData.get("tags");

    if (
      typeof functionName !== "string" ||
      functionName.length === 0 ||
      typeof variantName !== "string" ||
      variantName.length === 0
    ) {
      return data(
        { error: "Function name and variant name are required" },
        { status: 400 },
      );
    }

    let maxDatapoints: number | undefined;
    if (typeof maxDatapointsRaw === "string" && maxDatapointsRaw.length > 0) {
      const parsed = Number.parseInt(maxDatapointsRaw, 10);
      if (!Number.isInteger(parsed) || parsed <= 0) {
        return data(
          { error: "max_datapoints must be a positive integer" },
          { status: 400 },
        );
      }
      maxDatapoints = parsed;
    }

    let tags: Record<string, string> | undefined;
    if (typeof tagsRaw === "string" && tagsRaw.length > 0) {
      try {
        const parsed: unknown = JSON.parse(tagsRaw);
        if (
          parsed === null ||
          typeof parsed !== "object" ||
          Array.isArray(parsed)
        ) {
          return data({ error: "Invalid tags format" }, { status: 400 });
        }
        const tagMap: Record<string, string> = {};
        for (const [key, value] of Object.entries(
          parsed as Record<string, unknown>,
        )) {
          if (typeof value !== "string") {
            return data(
              { error: "Tag values must be strings" },
              { status: 400 },
            );
          }
          if (key.trim() === "") {
            return data({ error: "Tag key cannot be empty" }, { status: 400 });
          }
          if (key.startsWith("tensorzero::")) {
            return data(
              { error: `Tag name cannot start with \`tensorzero::\`: ${key}` },
              { status: 400 },
            );
          }
          tagMap[key] = value;
        }
        if (Object.keys(tagMap).length > 0) {
          tags = tagMap;
        }
      } catch {
        return data({ error: "Invalid tags JSON" }, { status: 400 });
      }
    }

    try {
      const output = await getTensorZeroClient().startDatasetBatchInference(
        dataset_name,
        {
          function_name: functionName,
          variant_name: variantName,
          max_datapoints: maxDatapoints,
          tags,
        },
      );
      return redirect(toBatchInferenceUrl(output.batch_id));
    } catch (error) {
      if (isTensorZeroServerError(error)) {
        return data({ error: error.message }, { status: error.status });
      }
      const message =
        error instanceof Error
          ? error.message
          : "Failed to start batch inference";
      return data({ error: message }, { status: 500 });
    }
  }

  return null;
}

export default function DatasetDetailPage({
  loaderData,
}: Route.ComponentProps) {
  const {
    dataset_name,
    countPromise,
    dataPromise,
    limit,
    offset,
    rowsAdded,
    function_name,
    search_query,
    filter,
  } = loaderData;
  const { toast } = useToast();
  const isReadOnly = useReadOnly();
  const fetcher = useFetcher();
  const [runInferencesModalOpen, setRunInferencesModalOpen] = useState(false);

  // Use useEffect to show toast only after component mounts
  useEffect(() => {
    if (rowsAdded !== null) {
      const { dismiss } = toast.success({
        title: "Dataset Updated",
        description: `Added ${rowsAdded} rows to the dataset.`,
      });
      return () => dismiss({ immediate: true });
    }
    return;
    // TODO: Fix and stop ignoring lint rule
  }, [rowsAdded, toast]);

  const handleDelete = () => {
    const formData = new FormData();
    formData.append("action", "delete");
    fetcher.submit(formData, { method: "post" });
  };

  return (
    <PageLayout>
      <PageHeader
        eyebrow={
          <Breadcrumbs segments={[{ label: "Datasets", href: "/datasets" }]} />
        }
        name={dataset_name}
        count={countPromise}
      >
        <ActionBar>
          <Button
            variant="outline"
            size="sm"
            onClick={() => setRunInferencesModalOpen(true)}
            disabled={isReadOnly}
          >
            <Play className="h-3.5 w-3.5" />
            Run Inferences
          </Button>
          <DeleteButton
            onClick={handleDelete}
            isLoading={fetcher.state === "submitting"}
            disabled={isReadOnly}
          />
          <AskAutopilotButton message={`Dataset: ${dataset_name}\n\n`} />
        </ActionBar>
      </PageHeader>

      <RunDatasetInferencesModal
        isOpen={runInferencesModalOpen}
        onClose={() => setRunInferencesModalOpen(false)}
        datasetName={dataset_name}
        initialFunctionName={function_name}
      />

      <SectionLayout>
        <DatasetRowSearchBar dataset_name={dataset_name} />
        <DatasetRowTable
          data={dataPromise}
          dataset_name={dataset_name}
          limit={limit}
          offset={offset}
          function_name={function_name}
          search_query={search_query}
          filter={filter}
        />
      </SectionLayout>
    </PageLayout>
  );
}
