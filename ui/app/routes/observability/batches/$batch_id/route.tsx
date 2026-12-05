import { getTensorZeroClient } from "~/utils/tensorzero.server";
import { isTensorZeroServerError } from "~/utils/tensorzero";
import type { Route } from "./+types/route";
import { data, useNavigate, type RouteHandle } from "react-router";
import {
  PageHeader,
  PageLayout,
  SectionHeader,
  SectionLayout,
  SectionsGroup,
  Breadcrumbs,
} from "~/components/layout/PageLayout";
import { ActionBar } from "~/components/layout/ActionBar";
import { SectionErrorNotice } from "~/components/ui/error/ErrorContentPrimitives";
import { getPageErrorInfo } from "~/utils/tensorzero/errors";
import { AlertTriangle } from "lucide-react";
import {
  SnippetLayout,
  SnippetContent,
} from "~/components/layout/SnippetLayout";
import { CodeEditor } from "~/components/ui/code-editor";
import PageButtons from "~/components/utils/PageButtons";
import { BasicInfo } from "./BasicInfo";
import { StatusHistoryTable } from "./StatusHistoryTable";
import { BatchInferenceItemsTable } from "./BatchInferenceItemsTable";
import { BatchInferenceStatusBadge } from "../BatchInferenceStatusBadge";
import { RefreshButton } from "../RefreshButton";

export const handle: RouteHandle = {
  crumb: (match) => [{ label: match.params.batch_id!, isIdentifier: true }],
};

export async function loader({ request, params }: Route.LoaderArgs) {
  const { batch_id } = params;
  const url = new URL(request.url);
  const limit = Number(url.searchParams.get("limit")) || 20;
  const offset = Number(url.searchParams.get("offset")) || 0;
  if (limit > 100) {
    throw data("Limit cannot exceed 100", { status: 400 });
  }

  const response = await getTensorZeroClient()
    .getBatchInference(batch_id, { limit, offset })
    .catch((error: unknown) => {
      if (isTensorZeroServerError(error) && error.status === 404) {
        throw data(error.message, { status: 404 });
      }
      throw error;
    });

  return {
    batchInference: response.batch_inference,
    statusHistory: response.status_history,
    inferences: response.inferences,
    limit,
    offset,
  };
}

function formatStatusJson(rawResponse: string): string {
  try {
    return JSON.stringify(JSON.parse(rawResponse), null, 2);
  } catch {
    return rawResponse;
  }
}

function InferencePaginationButtons({
  limit,
  offset,
  inferenceCount,
}: {
  limit: number;
  offset: number;
  inferenceCount: number;
}) {
  const navigate = useNavigate();

  const handleNextPage = () => {
    const searchParams = new URLSearchParams(window.location.search);
    searchParams.set("offset", String(offset + limit));
    navigate(`?${searchParams.toString()}`, { preventScrollReset: true });
  };

  const handlePreviousPage = () => {
    const searchParams = new URLSearchParams(window.location.search);
    searchParams.set("offset", String(Math.max(0, offset - limit)));
    navigate(`?${searchParams.toString()}`, { preventScrollReset: true });
  };

  return (
    <PageButtons
      onPreviousPage={handlePreviousPage}
      onNextPage={handleNextPage}
      disablePrevious={offset <= 0}
      disableNext={offset + limit >= inferenceCount}
    />
  );
}

export default function BatchInferencePage({
  loaderData,
}: Route.ComponentProps) {
  const { batchInference, statusHistory, inferences, limit, offset } =
    loaderData;
  const latestRawResponse = statusHistory.at(0)?.raw_response;

  return (
    <PageLayout>
      <PageHeader
        eyebrow={
          <Breadcrumbs
            segments={[
              { label: "Batch Inferences", href: "/observability/batches" },
            ]}
          />
        }
        name={batchInference.batch_id}
        tag={<BatchInferenceStatusBadge status={batchInference.status} />}
      >
        <BasicInfo batchInference={batchInference} />
        <ActionBar>
          <RefreshButton />
        </ActionBar>
      </PageHeader>

      <SectionsGroup>
        <SectionLayout>
          <SectionHeader
            heading="Inferences"
            count={batchInference.inference_count}
          />
          <BatchInferenceItemsTable inferences={inferences} />
          <InferencePaginationButtons
            limit={limit}
            offset={offset}
            inferenceCount={batchInference.inference_count}
          />
        </SectionLayout>

        <SectionLayout>
          <SectionHeader
            heading="Status History"
            count={statusHistory.length}
          />
          <StatusHistoryTable statusHistory={statusHistory} />
        </SectionLayout>

        {latestRawResponse !== undefined && (
          <SectionLayout>
            <SectionHeader heading="Latest Provider Status" />
            <SnippetLayout>
              <SnippetContent>
                <CodeEditor
                  allowedLanguages={["json"]}
                  value={formatStatusJson(latestRawResponse)}
                  readOnly
                />
              </SnippetContent>
            </SnippetLayout>
          </SectionLayout>
        )}
      </SectionsGroup>
    </PageLayout>
  );
}

export function ErrorBoundary({ params, error }: Route.ErrorBoundaryProps) {
  const { title, message, status } = getPageErrorInfo(error);

  return (
    <PageLayout>
      <PageHeader
        eyebrow={
          <Breadcrumbs
            segments={[
              { label: "Batch Inferences", href: "/observability/batches" },
            ]}
          />
        }
        name={params.batch_id}
      />
      <SectionsGroup>
        <SectionErrorNotice
          icon={AlertTriangle}
          title={status ? `Error ${status}` : title}
          description={message}
        />
      </SectionsGroup>
    </PageLayout>
  );
}
