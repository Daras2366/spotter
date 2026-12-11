import { createFileRoute } from "@tanstack/react-router";
import { SpotterLayout } from "@/components/spotter/app-shell";
import { HistoryPage } from "@/components/spotter/spotter-pages";

export const Route = createFileRoute("/history")({
  head: () => ({
    meta: [
      { title: "History | Spotter" },
      {
        name: "description",
        content: "Browse illustrative bodyweight squat session history in Spotter.",
      },
      { property: "og:title", content: "History | Spotter" },
      { property: "og:description", content: "A sample workout history for the Spotter MVP." },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: HistoryRoute,
});

function HistoryRoute() {
  return (
    <SpotterLayout>
      <HistoryPage />
    </SpotterLayout>
  );
}
