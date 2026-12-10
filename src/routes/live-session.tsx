import { createFileRoute } from "@tanstack/react-router";
import { SpotterLayout } from "@/components/spotter/app-shell";
import { LiveSessionPage } from "@/components/spotter/spotter-pages";

export const Route = createFileRoute("/live-session")({
  head: () => ({
    meta: [
      { title: "Live Session | Spotter" },
      { name: "description", content: "Preview the Spotter bodyweight squat session experience. No camera or model is connected." },
      { property: "og:title", content: "Live Session | Spotter" },
      { property: "og:description", content: "A clearly labeled demonstration of the Spotter squat session screen." },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: LiveSessionRoute,
});

function LiveSessionRoute() {
  return <SpotterLayout><LiveSessionPage /></SpotterLayout>;
}