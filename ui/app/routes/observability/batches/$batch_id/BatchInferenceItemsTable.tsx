import type { BatchInferenceItem } from "~/types/tensorzero";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
  TableEmptyState,
} from "~/components/ui/table";
import { TableItemShortUuid } from "~/components/ui/TableItems";
import { Badge } from "~/components/ui/badge";
import { toEpisodeUrl, toInferenceUrl } from "~/utils/urls";

// Inferences that are not written yet have no inference or episode page to
// link to.
export function BatchInferenceItemsTable({
  inferences,
}: {
  inferences: BatchInferenceItem[];
}) {
  return (
    <Table>
      <TableHeader>
        <TableRow>
          <TableHead>Inference ID</TableHead>
          <TableHead>Episode ID</TableHead>
          <TableHead>Output</TableHead>
        </TableRow>
      </TableHeader>
      <TableBody>
        {inferences.length === 0 ? (
          <TableEmptyState message="No inferences found" />
        ) : (
          inferences.map((inference) => (
            <TableRow key={inference.inference_id} id={inference.inference_id}>
              <TableCell>
                <TableItemShortUuid
                  id={inference.inference_id}
                  link={
                    inference.written
                      ? toInferenceUrl(inference.inference_id)
                      : undefined
                  }
                />
              </TableCell>
              <TableCell>
                <TableItemShortUuid
                  id={inference.episode_id}
                  link={
                    inference.written
                      ? toEpisodeUrl(inference.episode_id)
                      : undefined
                  }
                />
              </TableCell>
              <TableCell>
                {inference.written ? (
                  <Badge variant="secondary">Written</Badge>
                ) : (
                  <Badge variant="outline">Not written</Badge>
                )}
              </TableCell>
            </TableRow>
          ))
        )}
      </TableBody>
    </Table>
  );
}
