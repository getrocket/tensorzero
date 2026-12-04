import type {
  BatchInferenceStatusFilter,
  BatchInferenceSummary,
  BatchProviderRequestCounts,
} from "~/types/tensorzero";
import {
  Table,
  TableAsyncErrorState,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
  TableEmptyState,
} from "~/components/ui/table";
import {
  TableItemShortUuid,
  TableItemText,
  TableItemTime,
  TableItemFunction,
} from "~/components/ui/TableItems";
import { VariantLink } from "~/components/function/variant/VariantLink";
import {
  toBatchInferenceUrl,
  toEvaluationRunsUrl,
  toFunctionUrl,
} from "~/utils/urls";
import { Button } from "~/components/ui/button";
import { Input } from "~/components/ui/input";
import { Filter } from "lucide-react";
import { Suspense, useState, useEffect } from "react";
import { useNavigate, useLocation, Await } from "react-router";
import {
  Sheet,
  SheetContent,
  SheetFooter,
  SheetHeader,
  SheetTitle,
} from "~/components/ui/sheet";
import { FunctionSelector } from "~/components/function/FunctionSelector";
import { VariantSelector } from "~/components/function/variant/VariantSelector";
import { useAllFunctionConfigs, useFunctionConfig } from "~/context/config";
import { Skeleton } from "~/components/ui/skeleton";
import PageButtons from "~/components/utils/PageButtons";
import { BatchInferenceStatusBadge } from "./BatchInferenceStatusBadge";

export type BatchInferencesData = {
  batchInferences: BatchInferenceSummary[];
  hasNextPage: boolean;
  hasPreviousPage: boolean;
};

const COLUMN_COUNT = 12;

export function formatRequestCounts(
  requestCounts: BatchProviderRequestCounts | undefined,
): string | undefined {
  if (requestCounts === undefined) {
    return undefined;
  }
  const succeeded = `${requestCounts.succeeded}/${requestCounts.total} succeeded`;
  if (requestCounts.failed > 0) {
    return `${succeeded}, ${requestCounts.failed} failed`;
  }
  return succeeded;
}

// Skeleton rows for loading state - co-located with real rows
function SkeletonRows() {
  return (
    <>
      {Array.from({ length: 10 }).map((_, i) => (
        <TableRow key={i}>
          {Array.from({ length: COLUMN_COUNT - 1 }).map((_, j) => (
            <TableCell key={j}>
              <Skeleton className="h-5 w-20" />
            </TableCell>
          ))}
          <TableCell />
        </TableRow>
      ))}
    </>
  );
}

function BatchInferenceRow({
  batchInference,
}: {
  batchInference: BatchInferenceSummary;
}) {
  const functionConfig = useFunctionConfig(batchInference.function_name);
  const functionType = functionConfig?.type;

  return (
    <TableRow id={batchInference.batch_id}>
      <TableCell>
        <TableItemShortUuid
          id={batchInference.batch_id}
          link={toBatchInferenceUrl(batchInference.batch_id)}
        />
      </TableCell>
      <TableCell>
        <BatchInferenceStatusBadge status={batchInference.status} />
      </TableCell>
      <TableCell>
        <TableItemFunction
          functionName={batchInference.function_name}
          functionType={functionType ?? ""}
          link={toFunctionUrl(batchInference.function_name)}
        />
      </TableCell>
      <TableCell>
        <VariantLink
          variantName={batchInference.variant_name}
          functionName={batchInference.function_name}
        >
          <code className="block overflow-hidden rounded font-mono text-ellipsis whitespace-nowrap transition-colors duration-300 hover:text-gray-500">
            {batchInference.variant_name}
          </code>
        </VariantLink>
      </TableCell>
      <TableCell>
        <TableItemText
          text={`${batchInference.model_name} · ${batchInference.model_provider_name}`}
        />
      </TableCell>
      <TableCell>
        <TableItemText text={String(batchInference.inference_count)} />
      </TableCell>
      <TableCell>
        <TableItemText
          text={formatRequestCounts(
            batchInference.provider_status.request_counts,
          )}
        />
      </TableCell>
      <TableCell>
        <TableItemShortUuid
          id={batchInference.evaluation_run_id ?? null}
          link={
            batchInference.evaluation_run_id
              ? toEvaluationRunsUrl(batchInference.evaluation_run_id)
              : undefined
          }
        />
      </TableCell>
      <TableCell>
        <TableItemTime timestamp={batchInference.created_at} />
      </TableCell>
      <TableCell>
        <TableItemTime timestamp={batchInference.last_updated_at} />
      </TableCell>
      <TableCell>
        <TableItemText text={String(batchInference.poll_count)} />
      </TableCell>
      <TableCell />
    </TableRow>
  );
}

// Renders table rows from resolved data
function TableRows({ data }: { data: BatchInferencesData }) {
  const { batchInferences } = data;

  if (batchInferences.length === 0) {
    return <TableEmptyState message="No batch inferences found" />;
  }

  return (
    <>
      {batchInferences.map((batchInference) => (
        <BatchInferenceRow
          key={batchInference.batch_id}
          batchInference={batchInference}
        />
      ))}
    </>
  );
}

function PaginationButtons({
  data,
  limit,
  status,
  function_name,
  variant_name,
  model_name,
}: {
  data: BatchInferencesData;
  limit: number;
  status: BatchInferenceStatusFilter;
  function_name?: string;
  variant_name?: string;
  model_name?: string;
}) {
  const { batchInferences, hasNextPage, hasPreviousPage } = data;
  const navigate = useNavigate();

  const topBatchInference = batchInferences.at(0);
  const bottomBatchInference = batchInferences.at(batchInferences.length - 1);

  const buildSearchParams = () => {
    const params = new URLSearchParams();
    params.set("limit", String(limit));
    if (status !== "all") params.set("status", status);
    if (function_name) params.set("function_name", function_name);
    if (variant_name) params.set("variant_name", variant_name);
    if (model_name) params.set("model_name", model_name);
    return params;
  };

  const handleNextPage = () => {
    if (bottomBatchInference) {
      const params = buildSearchParams();
      params.set("before", bottomBatchInference.batch_id);
      navigate(`?${params.toString()}`, {
        preventScrollReset: true,
      });
    }
  };

  const handlePreviousPage = () => {
    if (topBatchInference) {
      const params = buildSearchParams();
      params.set("after", topBatchInference.batch_id);
      navigate(`?${params.toString()}`, {
        preventScrollReset: true,
      });
    }
  };

  return (
    <PageButtons
      onPreviousPage={handlePreviousPage}
      onNextPage={handleNextPage}
      disablePrevious={!hasPreviousPage}
      disableNext={!hasNextPage}
    />
  );
}

export default function BatchInferencesTable({
  data,
  limit,
  status,
  function_name,
  variant_name,
  model_name,
}: {
  data: Promise<BatchInferencesData>;
  limit: number;
  status: BatchInferenceStatusFilter;
  function_name?: string;
  variant_name?: string;
  model_name?: string;
}) {
  const navigate = useNavigate();
  const location = useLocation();
  const functions = useAllFunctionConfigs();

  const [filterOpen, setFilterOpen] = useState(false);

  // Local state for filter form
  const [filterFunctionName, setFilterFunctionName] = useState<string | null>(
    function_name ?? null,
  );
  const [filterVariantName, setFilterVariantName] = useState(
    variant_name ?? "",
  );
  const [filterModelName, setFilterModelName] = useState(model_name ?? "");

  // Sync local filter state with props when sheet opens
  useEffect(() => {
    if (filterOpen) {
      setFilterFunctionName(function_name ?? null);
      setFilterVariantName(variant_name ?? "");
      setFilterModelName(model_name ?? "");
    }
  }, [filterOpen, function_name, variant_name, model_name]);

  const handleFilterSubmit = () => {
    const searchParams = new URLSearchParams();

    if (status !== "all") {
      searchParams.set("status", status);
    }

    if (filterFunctionName) {
      searchParams.set("function_name", filterFunctionName);
    }

    if (filterVariantName.length > 0) {
      searchParams.set("variant_name", filterVariantName);
    }

    if (filterModelName.length > 0) {
      searchParams.set("model_name", filterModelName);
    }

    navigate(`?${searchParams.toString()}`, { preventScrollReset: true });
    setFilterOpen(false);
  };

  // A variant belongs to one function, so changing the function clears it.
  const handleSelectFunction = (functionName: string | null) => {
    setFilterFunctionName(functionName);
    setFilterVariantName("");
  };

  const handleClearFunctionFilter = () => {
    handleSelectFunction(null);
  };

  const handleClearVariantFilter = () => {
    setFilterVariantName("");
  };

  const handleClearModelFilter = () => {
    setFilterModelName("");
  };

  const hasActiveFilters = function_name || variant_name || model_name;

  return (
    <div>
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Batch ID</TableHead>
            <TableHead>Status</TableHead>
            <TableHead>Function</TableHead>
            <TableHead>Variant</TableHead>
            <TableHead>Model</TableHead>
            <TableHead>Inferences</TableHead>
            <TableHead>Provider Requests</TableHead>
            <TableHead>Evaluation Run</TableHead>
            <TableHead>Created</TableHead>
            <TableHead>Last Polled</TableHead>
            <TableHead>Polls</TableHead>
            <TableHead className="w-[50px]">
              <div className="flex justify-end">
                <Button
                  variant={hasActiveFilters ? "default" : "ghost"}
                  size="iconSm"
                  onClick={() => setFilterOpen(true)}
                >
                  <Filter className="h-4 w-4" />
                </Button>
              </div>
            </TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          <Suspense key={location.key} fallback={<SkeletonRows />}>
            <Await
              resolve={data}
              errorElement={
                <TableAsyncErrorState
                  colSpan={COLUMN_COUNT}
                  defaultMessage="Failed to load batch inferences"
                />
              }
            >
              {(resolvedData) => <TableRows data={resolvedData} />}
            </Await>
          </Suspense>
        </TableBody>
      </Table>

      <Suspense key={location.key} fallback={<PageButtons disabled />}>
        <Await resolve={data} errorElement={<PageButtons disabled />}>
          {(resolvedData) => (
            <PaginationButtons
              data={resolvedData}
              limit={limit}
              status={status}
              function_name={function_name}
              variant_name={variant_name}
              model_name={model_name}
            />
          )}
        </Await>
      </Suspense>

      <Sheet open={filterOpen} onOpenChange={setFilterOpen}>
        <SheetContent
          side="right"
          className="flex w-full flex-col md:w-5/6 xl:w-1/2"
        >
          <SheetHeader>
            <SheetTitle>Filter</SheetTitle>
          </SheetHeader>

          <div className="mt-4 flex min-h-0 flex-1 flex-col space-y-4 overflow-y-auto">
            <div>
              <label className="text-sm font-medium">Function</label>
              <div className="mt-1 flex items-center gap-2">
                <div className="flex-1">
                  <FunctionSelector
                    selected={filterFunctionName}
                    onSelect={handleSelectFunction}
                    functions={functions}
                    ariaLabel="Function filter"
                  />
                </div>
                {filterFunctionName && (
                  <Button variant="outline" onClick={handleClearFunctionFilter}>
                    Clear
                  </Button>
                )}
              </div>
            </div>

            <div>
              <label className="text-sm font-medium">Variant</label>
              <div className="mt-1 flex items-center gap-2">
                <div className="flex-1">
                  <VariantSelector
                    functionName={filterFunctionName}
                    value={filterVariantName}
                    onChange={(value) =>
                      setFilterVariantName(value === "__all__" ? "" : value)
                    }
                  />
                </div>
                {filterVariantName && (
                  <Button variant="outline" onClick={handleClearVariantFilter}>
                    Clear
                  </Button>
                )}
              </div>
            </div>

            <div>
              <label
                htmlFor="model-name-filter"
                className="text-sm font-medium"
              >
                Model
              </label>
              <div className="mt-1 flex items-center gap-2">
                <Input
                  id="model-name-filter"
                  value={filterModelName}
                  onChange={(e) => setFilterModelName(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      handleFilterSubmit();
                    }
                  }}
                  placeholder="Model name"
                />
                {filterModelName && (
                  <Button variant="outline" onClick={handleClearModelFilter}>
                    Clear
                  </Button>
                )}
              </div>
            </div>
          </div>

          <SheetFooter className="mt-4 shrink-0">
            <Button onClick={handleFilterSubmit}>Apply Filters</Button>
          </SheetFooter>
        </SheetContent>
      </Sheet>
    </div>
  );
}
