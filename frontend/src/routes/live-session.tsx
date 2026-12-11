import { createFileRoute } from "@tanstack/react-router";
import { SpotterLayout } from "@/components/spotter/app-shell";
import { LiveSessionPage } from "@/components/spotter/live-session-real";

export const Route = createFileRoute("/live-session")({
  head: () => ({
    meta: [
      { title: "Live Session | Spotter" },
      {
        name: "description",
        content: "Live local webcam bodyweight squat counting and experimental form feedback.",
      },
      { property: "og:title", content: "Live Session | Spotter" },
      {
        property: "og:description",
        content: "Local webcam bodyweight squat session with experimental research feedback.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: LiveSessionRoute,
});

function LiveSessionRoute() {
  return (
    <SpotterLayout>
      <LiveSessionPage />
    </SpotterLayout>
  );
}
