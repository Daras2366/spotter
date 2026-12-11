import { createFileRoute } from "@tanstack/react-router";
import { SpotterLayout } from "@/components/spotter/app-shell";
import { SettingsPage } from "@/components/spotter/spotter-pages";

export const Route = createFileRoute("/settings")({
  head: () => ({
    meta: [
      { title: "Settings | Spotter" },
      { name: "description", content: "Preview Spotter profile, camera, and display preferences." },
      { property: "og:title", content: "Settings | Spotter" },
      {
        property: "og:description",
        content: "Example settings for the Spotter workout assistant.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: SettingsRoute,
});

function SettingsRoute() {
  return (
    <SpotterLayout>
      <SettingsPage />
    </SpotterLayout>
  );
}
