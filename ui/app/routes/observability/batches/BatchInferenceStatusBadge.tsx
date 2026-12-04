import { Badge, type BadgeProps } from "~/components/ui/badge";
import type { BatchInferenceDisplayStatus } from "~/types/tensorzero";

function getBadgeVariant(
  status: BatchInferenceDisplayStatus,
): BadgeProps["variant"] {
  switch (status) {
    case "pending":
    case "collecting":
      return "default";
    case "stale":
      return "warning";
    case "completed":
      return "secondary";
    case "failed":
      return "destructive";
  }
}

export function BatchInferenceStatusBadge({
  status,
}: {
  status: BatchInferenceDisplayStatus;
}) {
  return (
    <Badge variant={getBadgeVariant(status)} className="capitalize">
      {status}
    </Badge>
  );
}
