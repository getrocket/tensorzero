import type { ActionFunctionArgs } from "react-router";
import { z } from "zod";
import { isTensorZeroServerError } from "~/utils/tensorzero";
import { getTensorZeroClient } from "~/utils/tensorzero.server";

const liveDatasetInferencesBodySchema = z.object({
  function_name: z.string().min(1),
  variant_name: z.string().min(1),
  max_datapoints: z.number().int().positive().optional(),
  tags: z.record(z.string(), z.string()).optional(),
  concurrency: z.number().int().positive().optional(),
  inference_cache: z.enum(["on", "off", "read_only", "write_only"]).optional(),
});

/**
 * Streaming API route that proxies live dataset inference SSE events from the gateway.
 *
 * Route: POST /api/datasets/:dataset_name/inferences
 */
export async function action({ params, request }: ActionFunctionArgs) {
  const datasetName = params.dataset_name;
  if (!datasetName) {
    return Response.json(
      { error: "Dataset name is required" },
      { status: 400 },
    );
  }

  let rawBody: unknown;
  try {
    rawBody = await request.json();
  } catch {
    return Response.json({ error: "Invalid JSON body" }, { status: 400 });
  }

  const parsed = liveDatasetInferencesBodySchema.safeParse(rawBody);
  if (!parsed.success) {
    return Response.json(
      {
        error:
          parsed.error.issues[0]?.message ?? "Invalid dataset inference params",
      },
      { status: 400 },
    );
  }

  const { tags } = parsed.data;
  if (tags) {
    for (const key of Object.keys(tags)) {
      if (key.trim() === "") {
        return Response.json(
          { error: "Tag key cannot be empty" },
          { status: 400 },
        );
      }
      if (key.startsWith("tensorzero::")) {
        return Response.json(
          { error: `Tag name cannot start with \`tensorzero::\`: ${key}` },
          { status: 400 },
        );
      }
    }
  }

  try {
    const gatewayResponse =
      await getTensorZeroClient().runDatasetLiveInferencesStream(
        datasetName,
        {
          function_name: parsed.data.function_name,
          variant_name: parsed.data.variant_name,
          max_datapoints: parsed.data.max_datapoints,
          tags: tags && Object.keys(tags).length > 0 ? tags : undefined,
          concurrency: parsed.data.concurrency,
          inference_cache: parsed.data.inference_cache,
        },
        request.signal,
      );

    // Wrap the stream so client disconnects close cleanly instead of throwing.
    const wrappedStream = new ReadableStream({
      async start(controller) {
        const reader = gatewayResponse.body?.getReader();
        if (!reader) {
          controller.close();
          return;
        }
        try {
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            controller.enqueue(value);
          }
          controller.close();
        } catch {
          controller.close();
        } finally {
          reader.releaseLock();
        }
      },
    });

    return new Response(wrappedStream, {
      headers: {
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-cache",
        Connection: "keep-alive",
      },
    });
  } catch (error) {
    if (error instanceof Error && error.name === "AbortError") {
      return new Response(null, { status: 499 });
    }
    if (isTensorZeroServerError(error)) {
      return Response.json({ error: error.message }, { status: error.status });
    }
    const message =
      error instanceof Error
        ? error.message
        : "Failed to run dataset inferences";
    return Response.json({ error: message }, { status: 500 });
  }
}
