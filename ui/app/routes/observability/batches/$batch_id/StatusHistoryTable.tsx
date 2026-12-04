import type { BatchInferenceStatusHistoryEntry } from "~/types/tensorzero";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
  TableEmptyState,
} from "~/components/ui/table";
import { TableItemShortUuid, TableItemTime } from "~/components/ui/TableItems";
import { BatchInferenceStatusBadge } from "../BatchInferenceStatusBadge";

export function StatusHistoryTable({
  statusHistory,
}: {
  statusHistory: BatchInferenceStatusHistoryEntry[];
}) {
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>ID</TableHead>
          <TableHead>Status</TableHead>
          <TableHead>Time</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {statusHistory.length === 0 ? (
          <TableEmptyState message="No status history found" />
        ) : (
          statusHistory.map((entry) => (
            <TableRow key={entry.id} id={entry.id}>
              <TableCell>
                <TableItemShortUuid id={entry.id} />
              </TableCell>
              <TableCell>
                <BatchInferenceStatusBadge status={entry.status} />
              </TableCell>
              <TableCell>
                <TableItemTime timestamp={entry.created_at} />
              </TableCell>
            </TableRow>
          ))
        )}
      </TableBody>
    </Table>
  );
}
