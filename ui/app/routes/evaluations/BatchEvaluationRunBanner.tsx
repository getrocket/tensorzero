import { CheckCircle2, Clock, XCircle } from "lucide-react";
import type { BatchEvaluationRunStatusResponse } from "~/types/tensorzero";

const STATUS_STYLES = {
  pending:
    "border-blue-200 bg-blue-50 text-blue-800 dark:border-blue-700 dark:bg-blue-950/30 dark:text-blue-200",
  completed:
    "border-green-200 bg-green-50 text-green-800 dark:border-green-700 dark:bg-green-950/30 dark:text-green-200",
  failed:
    "border-red-200 bg-red-50 text-red-800 dark:border-red-700 dark:bg-red-950/30 dark:text-red-200",
};

const STATUS_ICONS = {
  pending: Clock,
  completed: CheckCircle2,
  failed: XCircle,
};

function describe(run: BatchEvaluationRunStatusResponse): string {
  switch (run.status) {
    case "pending":
      return (
        run.message ||
        `Batch of ${run.num_datapoints} inferences is running at the model provider. Results appear once the batch completes and the gateway scores it; refresh to check.`
      );
    case "completed":
      return run.message;
    case "failed":
      return `Run failed: ${run.message}`;
  }
}

export function BatchEvaluationRunBanner({
  run,
}: {
  run: BatchEvaluationRunStatusResponse;
}) {
  const Icon = STATUS_ICONS[run.status];
  return (
    <div
      className={`flex items-center gap-2 rounded-md border px-4 py-2 text-sm ${STATUS_STYLES[run.status]}`}
    >
      <Icon className="h-4 w-4 flex-shrink-0" />
      <span>{describe(run)}</span>
    </div>
  );
}
