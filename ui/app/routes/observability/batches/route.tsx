import type { Route } from "./+types/route";
import BatchInferencesTable, {
  type BatchInferencesData,
} from "./BatchInferencesTable";
import { data, useNavigate } from "react-router";
import {
  PageHeader,
  PageLayout,
  SectionLayout,
} from "~/components/layout/PageLayout";
import { ActionBar } from "~/components/layout/ActionBar";
import { Tabs, TabsList, TabsTrigger } from "~/components/ui/tabs";
import type { BatchInferenceStatusFilter } from "~/types/tensorzero";
import { getTensorZeroClient } from "~/utils/tensorzero.server";
import { applyPaginationLogic } from "~/utils/pagination";
import { RefreshButton } from "./RefreshButton";

const STATUS_FILTERS: { value: BatchInferenceStatusFilter; label: string }[] = [
  { value: "all", label: "All" },
  { value: "active", label: "Active" },
  { value: "stale", label: "Stale" },
  { value: "completed", label: "Completed" },
  { value: "failed", label: "Failed" },
];

function isStatusFilter(value: string): value is BatchInferenceStatusFilter {
  return STATUS_FILTERS.some((filter) => filter.value === value);
}

export async function loader({ request }: Route.LoaderArgs) {
  const url = new URL(request.url);
  const before = url.searchParams.get("before");
  const after = url.searchParams.get("after");
  const limit = Number(url.searchParams.get("limit")) || 20;
  if (limit > 100) {
    throw data("Limit cannot exceed 100", { status: 400 });
  }

  // Filter params
  const statusParam = url.searchParams.get("status") || "all";
  if (!isStatusFilter(statusParam)) {
    throw data(`Unknown status filter "${statusParam}"`, { status: 400 });
  }
  const status = statusParam;
  const function_name = url.searchParams.get("function_name") || undefined;
  const variant_name = url.searchParams.get("variant_name") || undefined;
  const model_name = url.searchParams.get("model_name") || undefined;

  const client = getTensorZeroClient();
  const batchInferencesDataPromise: Promise<BatchInferencesData> = client
    .listBatchInferences({
      before: before || undefined,
      after: after || undefined,
      limit: limit + 1, // Fetch one extra to determine if there's a next page
      function_name,
      variant_name,
      model_name,
      status,
    })
    .then((response) => {
      const {
        items: batchInferences,
        hasNextPage,
        hasPreviousPage,
      } = applyPaginationLogic(response.batch_inferences, limit, {
        before,
        after,
      });
      return { batchInferences, hasNextPage, hasPreviousPage };
    });

  return {
    batchInferencesData: batchInferencesDataPromise,
    limit,
    status,
    function_name,
    variant_name,
    model_name,
  };
}

function StatusFilterTabs({
  status,
  limit,
  function_name,
  variant_name,
  model_name,
}: {
  status: BatchInferenceStatusFilter;
  limit: number;
  function_name?: string;
  variant_name?: string;
  model_name?: string;
}) {
  const navigate = useNavigate();

  const handleStatusChange = (value: string) => {
    const params = new URLSearchParams();
    params.set("limit", String(limit));
    if (value !== "all") params.set("status", value);
    if (function_name) params.set("function_name", function_name);
    if (variant_name) params.set("variant_name", variant_name);
    if (model_name) params.set("model_name", model_name);
    navigate(`?${params.toString()}`, { preventScrollReset: true });
  };

  return (
    <Tabs value={status} onValueChange={handleStatusChange}>
      <TabsList>
        {STATUS_FILTERS.map((filter) => (
          <TabsTrigger key={filter.value} value={filter.value}>
            {filter.label}
          </TabsTrigger>
        ))}
      </TabsList>
    </Tabs>
  );
}

export default function BatchInferencesPage({
  loaderData,
}: Route.ComponentProps) {
  const {
    batchInferencesData,
    limit,
    status,
    function_name,
    variant_name,
    model_name,
  } = loaderData;

  return (
    <PageLayout>
      <PageHeader heading="Batch Inferences">
        <ActionBar>
          <RefreshButton />
        </ActionBar>
      </PageHeader>
      <SectionLayout>
        <StatusFilterTabs
          status={status}
          limit={limit}
          function_name={function_name}
          variant_name={variant_name}
          model_name={model_name}
        />
        <BatchInferencesTable
          data={batchInferencesData}
          limit={limit}
          status={status}
          function_name={function_name}
          variant_name={variant_name}
          model_name={model_name}
        />
      </SectionLayout>
    </PageLayout>
  );
}
