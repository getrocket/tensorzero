import { useRevalidator } from "react-router";
import { Button, ButtonIcon } from "~/components/ui/button";
import { Refresh } from "~/components/icons/Icons";

export function RefreshButton() {
  const revalidator = useRevalidator();

  const handleRefresh = () => {
    revalidator.revalidate();
  };

  return (
    <Button
      variant="outline"
      size="sm"
      onClick={handleRefresh}
      disabled={revalidator.state === "loading"}
    >
      <ButtonIcon as={Refresh} variant="tertiary" />
      Refresh
    </Button>
  );
}
