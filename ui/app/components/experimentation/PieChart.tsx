import { Pie, PieChart, Cell } from "recharts";
import { memo, type ReactNode } from "react";

import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "~/components/ui/card";
import {
  ChartContainer,
  ChartLegend,
  ChartTooltip,
} from "~/components/ui/chart";

export type VariantWeight = {
  variant_name: string;
  weight: number;
};

interface TooltipPayload {
  value: number;
  name: string;
  payload: {
    variant_name: string;
  };
}

interface TooltipProps {
  active?: boolean;
  payload?: TooltipPayload[];
}

function CustomTooltipContent({ active, payload }: TooltipProps) {
  if (!active || !payload || !payload.length) return null;

  const entry = payload[0];

  return (
    <div className="border-border/50 bg-background rounded-lg border px-2.5 py-1.5 text-xs shadow-xl">
      <span className="text-foreground font-mono text-xs">
        {entry.payload.variant_name}
      </span>
    </div>
  );
}

export const ExperimentationPieChart = memo(function ExperimentationPieChart({
  variantWeights,
  chartConfig,
  headerAction,
  description,
  footer,
}: {
  variantWeights: VariantWeight[];
  chartConfig: Record<string, { label: string; color: string }>;
  headerAction?: ReactNode;
  description?: string;
  footer?: ReactNode;
}) {
  // Calculate total weight for percentage calculation
  const totalWeight = variantWeights.reduce(
    (sum, variant) => sum + variant.weight,
    0,
  );

  // Only plot positive-weight slices in the pie so Recharts doesn't draw
  // dangling label connector lines for zero-weight variants in "Show all" mode
  const pieData = variantWeights
    .filter((variant) => variant.weight > 0)
    .map((variant) => ({
      variant_name: variant.variant_name,
      weight: variant.weight,
      percentage: `${((variant.weight / totalWeight) * 100).toFixed(1)}%`,
    }));

  return (
    <Card>
      <CardHeader className="flex flex-row items-start justify-between gap-4">
        <div>
          <CardTitle>Variant Weights</CardTitle>
          <CardDescription>
            {description ??
              "This chart displays the current sampling probabilities for each variant."}
          </CardDescription>
        </div>
        {headerAction}
      </CardHeader>
      <CardContent>
        {variantWeights.length === 0 ? (
          <div className="text-fg-muted py-8 text-center text-sm">
            No active variants
          </div>
        ) : (
          <>
            <ChartContainer config={chartConfig}>
              <PieChart>
                <Pie
                  data={pieData}
                  dataKey="weight"
                  nameKey="variant_name"
                  cx="50%"
                  cy="50%"
                  outerRadius={100}
                  label={({ percentage }) => percentage}
                  isAnimationActive={false}
                >
                  {pieData.map((entry) => (
                    <Cell
                      key={`cell-${entry.variant_name}`}
                      fill={chartConfig[entry.variant_name]?.color}
                    />
                  ))}
                </Pie>
                <ChartTooltip content={<CustomTooltipContent />} />
              </PieChart>
            </ChartContainer>
            <ChartLegend
              items={variantWeights.map((v) => v.variant_name)}
              colors={variantWeights.map(
                (v) => chartConfig[v.variant_name]?.color ?? "",
              )}
            />
          </>
        )}
        {footer}
      </CardContent>
    </Card>
  );
});
