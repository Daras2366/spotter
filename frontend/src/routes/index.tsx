import { createFileRoute } from "@tanstack/react-router";
import { SpotterLayout } from "@/components/spotter/app-shell";
import { OverviewPage } from "@/components/spotter/spotter-pages";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "Overview | Spotter" },
      {
        name: "description",
        content: "Explore your bodyweight squat practice in the Spotter demo dashboard.",
      },
      { property: "og:title", content: "Overview | Spotter" },
      {
        property: "og:description",
        content: "A warm, thoughtful dashboard for bodyweight squat practice.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: OverviewRoute,
});

function OverviewRoute() {
  return (
    <SpotterLayout>
      <OverviewPage />
    </SpotterLayout>
  );
}
