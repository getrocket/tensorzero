import { cn } from "~/utils/common";

export type VariantScope = "active" | "all";

interface ActiveVariantsToggleProps {
  value: VariantScope;
  onValueChange: (value: VariantScope) => void;
  activeCount: number;
  totalCount: number;
}

export function ActiveVariantsToggle({
  value,
  onValueChange,
  activeCount,
  totalCount,
}: ActiveVariantsToggleProps) {
  return (
    <div
      role="group"
      aria-label="Filter variants"
      className="border-border bg-bg-tertiary inline-flex shrink-0 items-center rounded-md border p-0.5"
    >
      <button
        type="button"
        aria-pressed={value === "active"}
        onClick={() => onValueChange("active")}
        className={cn(
          "cursor-pointer rounded-sm px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-colors",
          value === "active"
            ? "bg-bg-primary text-fg-primary shadow-xs"
            : "text-fg-tertiary hover:text-fg-secondary",
        )}
      >
        Show active ({activeCount})
      </button>
      <button
        type="button"
        aria-pressed={value === "all"}
        onClick={() => onValueChange("all")}
        className={cn(
          "cursor-pointer rounded-sm px-2.5 py-1 text-xs font-medium whitespace-nowrap transition-colors",
          value === "all"
            ? "bg-bg-primary text-fg-primary shadow-xs"
            : "text-fg-tertiary hover:text-fg-secondary",
        )}
      >
        Show all ({totalCount})
      </button>
    </div>
  );
}
