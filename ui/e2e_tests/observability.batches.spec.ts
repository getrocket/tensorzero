import { test, expect } from "@playwright/test";

test("should show the batch inference list page", async ({ page }) => {
  await page.goto("/observability/batches");
  await expect(page.getByText("Batch ID")).toBeVisible();

  // Assert that "error" is not in the page
  await expect(page.getByText("error", { exact: false })).not.toBeVisible();
});

test("should filter the batch inference list by status", async ({ page }) => {
  await page.goto("/observability/batches");
  await page.getByRole("tab", { name: "Completed" }).click();
  await expect(page).toHaveURL(/status=completed/);
  await expect(page.getByText("Batch ID")).toBeVisible();

  // Assert that "error" is not in the page
  await expect(page.getByText("error", { exact: false })).not.toBeVisible();
});

test("should show not found for an unknown batch", async ({ page }) => {
  await page.goto(
    "/observability/batches/00000000-0000-7000-8000-000000000000",
  );
  await expect(page.getByText("Error 404")).toBeVisible();
});
