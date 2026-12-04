import { useCallback } from "react";
import { useFetcher, type ActionFunctionArgs } from "react-router";
import { getTensorZeroClient } from "~/utils/tensorzero.server";

/// Count the inference IDs a ClickHouse query returns.
/// This is used by the dataset builder to show how many datapoints a ClickHouse query will create.
export async function action({
  request,
}: ActionFunctionArgs): Promise<Response> {
  const body = await request.json();
  const query: string = body.query;

  try {
    const client = getTensorZeroClient();
    const response = await client.previewClickhouseQuery({ query });
    return Response.json({
      query,
      count: response.count,
    } as ClickhouseQueryPreviewData);
  } catch (error) {
    const message =
      error instanceof Error ? error.message : "Failed to preview the query";
    return Response.json({
      query,
      count: 0,
      error: message,
    } as ClickhouseQueryPreviewData);
  }
}

export interface ClickhouseQueryPreviewData {
  /** The query this result belongs to. */
  query: string;
  count: number;
  error?: string;
}

/**
 * A hook that previews a ClickHouse query on demand.
 *
 * @returns An object containing:
 *  - preview: Runs the given query and stores its row count
 *  - data: The result of the last preview, including the query it belongs to
 *  - isLoading: Whether a preview is running
 */
export function useClickhouseQueryPreviewFetcher(): {
  preview: (query: string) => void;
  data: ClickhouseQueryPreviewData | undefined;
  isLoading: boolean;
} {
  const previewFetcher = useFetcher<ClickhouseQueryPreviewData>();
  const { submit } = previewFetcher;

  const preview = useCallback(
    (query: string) => {
      submit(JSON.stringify({ query }), {
        method: "POST",
        action: "/api/datasets/clickhouse_query_preview",
        encType: "application/json",
      });
    },
    [submit],
  );

  return {
    preview,
    data: previewFetcher.data,
    isLoading:
      previewFetcher.state === "loading" ||
      previewFetcher.state === "submitting",
  };
}
