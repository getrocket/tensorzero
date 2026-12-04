import { z } from "zod";
import { zodResolver } from "@hookform/resolvers/zod";
import { InferenceFilterSchema } from "~/components/querybuilder/inference-filter-schema";
import type { InferenceFilter } from "~/types/tensorzero";

const EpisodeIdSchema = z.string().uuid("Must be a valid UUID.");

// The episode ID is validated only in filters mode, since the query mode hides it
export const DatasetBuilderFormValuesSchema = z
  .object({
    dataset: z.string().refine((val) => val !== "builder", {
      message: "Dataset name cannot be 'builder'",
    }),
    type: z.enum(["chat", "json"]),
    function: z.string(),
    variant_name: z.string().optional(),
    episode_id: z.string().optional(),
    search_query: z.string().optional(),
    filters: InferenceFilterSchema.optional(),
    output_source: z.enum(["none", "inference", "demonstration"]),
    mode: z.enum(["filters", "clickhouse_query"]),
    clickhouse_query: z.string().optional(),
  })
  .superRefine((values, ctx) => {
    if (values.mode !== "filters" || !values.episode_id) {
      return;
    }
    const result = EpisodeIdSchema.safeParse(values.episode_id);
    if (!result.success) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        message: result.error.issues[0].message,
        path: ["episode_id"],
      });
    }
  });

export type DatasetBuilderFormValues = z.infer<
  typeof DatasetBuilderFormValuesSchema
> & {
  // Override the filters type to be more specific since InferenceFilterSchema is z.ZodTypeAny
  filters?: InferenceFilter;
};

export const DatasetBuilderFormValuesResolver = zodResolver(
  DatasetBuilderFormValuesSchema,
);
