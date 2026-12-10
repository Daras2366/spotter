import { useState, type ReactNode } from "react";
import { Link, useRouterState } from "@tanstack/react-router";
import {
  Activity,
  Bell,
  ChevronDown,
  CircleHelp,
  History,
  LayoutDashboard,
  Menu,
  PersonStanding,
  Settings,
  Video,
  X,
  type LucideIcon,
} from "lucide-react";

type SpotterPath = "/" | "/live-session" | "/history" | "/settings";

const navigationItems: Array<{ to: SpotterPath; label: string; icon: LucideIcon }> = [
  { to: "/", label: "Overview", icon: LayoutDashboard },
  { to: "/live-session", label: "Live Session", icon: Video },
  { to: "/history", label: "History", icon: History },
  { to: "/settings", label: "Settings", icon: Settings },
];

function Brand() {
  return (
    <div className="flex items-center gap-3 px-1">
      <div className="flex size-11 shrink-0 items-center justify-center rounded-2xl bg-primary text-primary-foreground shadow-sm">
        <PersonStanding aria-hidden="true" className="size-6" strokeWidth={2.2} />
      </div>
      <div className="min-w-0">
        <div className="text-[19px] font-bold leading-tight tracking-tight text-foreground">Spotter</div>
        <div className="mt-0.5 text-[11px] font-medium text-muted-foreground">AI Workout Assistant</div>
      </div>
    </div>
  );
}

function Navigation({
  currentPath,
  onNavigate,
}: {
  currentPath: string;
  onNavigate?: () => void;
}) {
  return (
    <nav aria-label="Main navigation" className="mt-9 space-y-1.5">
      {navigationItems.map((item) => {
        const active = currentPath === item.to;
        const Icon = item.icon;
        return (
          <Link
            key={item.to}
            to={item.to}
            onClick={onNavigate}
            aria-current={active ? "page" : undefined}
            className={`group flex min-h-12 items-center gap-3 rounded-2xl px-3.5 text-sm font-semibold transition-colors ${
              active
                ? "bg-primary text-primary-foreground shadow-sm"
                : "text-muted-foreground hover:bg-card hover:text-foreground"
            }`}
          >
            <Icon aria-hidden="true" className="size-[18px] shrink-0" strokeWidth={1.9} />
            <span>{item.label}</span>
            {item.label === "Live Session" && !active && (
              <span className="ml-auto size-2 rounded-full bg-coral" aria-label="Demo mode" />
            )}
          </Link>
        );
      })}
    </nav>
  );
}

function SidebarContent({ currentPath, onNavigate }: { currentPath: string; onNavigate?: (() => void) | undefined }) {
  return (
    <div className="flex h-full flex-col px-5 py-6">
      <Brand />
      <Navigation currentPath={currentPath} onNavigate={onNavigate} />
      <div className="mt-auto rounded-[24px] border border-border/70 bg-card/85 p-4">
        <div className="mb-3 flex size-10 items-center justify-center rounded-2xl bg-peach text-coral">
          <Activity aria-hidden="true" className="size-5" />
        </div>
        <p className="text-xs font-bold text-foreground">Your form, in focus</p>
        <p className="mt-1 text-[11px] leading-relaxed text-muted-foreground">
          A small step toward more mindful movement.
        </p>
        <div className="mt-3 inline-flex rounded-full bg-mint px-2.5 py-1 text-[10px] font-bold text-deep-teal">
          MVP · Bodyweight squats only
        </div>
      </div>
      <div className="mt-4 flex items-center gap-2 px-1 text-[11px] text-muted-foreground">
        <CircleHelp aria-hidden="true" className="size-3.5" />
        <span>Feedback is experimental</span>
      </div>
    </div>
  );
}

function titleForPath(path: string) {
  if (path === "/live-session") return "Live Session";
  if (path === "/history") return "Workout History";
  if (path === "/settings") return "Settings";
  return "Welcome back!";
}

export function SpotterLayout({ children }: { children: ReactNode }) {
  const currentPath = useRouterState({ select: (router) => router.location.pathname });
  const [mobileOpen, setMobileOpen] = useState(false);
  const [notificationsOpen, setNotificationsOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const pageTitle = titleForPath(currentPath);

  return (
    <div className="min-h-screen bg-background text-foreground lg:flex">
      <aside className="sticky top-0 hidden h-screen w-[250px] shrink-0 border-r border-border/70 bg-sidebar lg:block">
        <SidebarContent currentPath={currentPath} />
      </aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden">
          <button
            aria-label="Close navigation"
            className="absolute inset-0 size-full cursor-default bg-foreground/30"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative h-full w-[min(86vw,310px)] bg-sidebar shadow-xl">
            <button
              aria-label="Close navigation menu"
              className="absolute right-4 top-4 z-10 rounded-xl p-2 text-muted-foreground hover:bg-muted"
              onClick={() => setMobileOpen(false)}
            >
              <X aria-hidden="true" className="size-5" />
            </button>
            <SidebarContent currentPath={currentPath} onNavigate={() => setMobileOpen(false)} />
          </aside>
        </div>
      )}

      <div className="min-w-0 flex-1">
        <header className="relative z-20 flex min-h-[84px] items-center justify-between gap-3 border-b border-border/70 bg-background/90 px-4 sm:px-6 lg:px-8">
          <div className="flex min-w-0 items-center gap-3">
            <button
              aria-label="Open navigation menu"
              className="flex size-10 shrink-0 items-center justify-center rounded-xl border border-border bg-card text-foreground lg:hidden"
              onClick={() => setMobileOpen(true)}
            >
              <Menu aria-hidden="true" className="size-5" />
            </button>
            <div className="min-w-0">
              <h1 className="truncate text-lg font-bold tracking-tight text-foreground sm:text-xl">
                {pageTitle}
              </h1>
              <p className="mt-0.5 truncate text-xs text-muted-foreground sm:text-sm">
                Your camera-based workout assistant.
              </p>
            </div>
          </div>

          <div className="flex shrink-0 items-center gap-2 sm:gap-3">
            <div className="relative">
              <button
                aria-label="Notifications"
                aria-expanded={notificationsOpen}
                className="relative flex size-10 items-center justify-center rounded-xl border border-border bg-card text-muted-foreground transition-colors hover:text-foreground"
                onClick={() => {
                  setNotificationsOpen((open) => !open);
                  setProfileOpen(false);
                }}
              >
                <Bell aria-hidden="true" className="size-[18px]" />
                <span className="absolute right-2 top-2 size-1.5 rounded-full bg-coral" />
              </button>
              {notificationsOpen && (
                <div className="absolute right-0 top-12 z-30 w-64 rounded-2xl border border-border bg-card p-4 shadow-xl">
                  <p className="text-sm font-bold">You’re all caught up</p>
                  <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">
                    Notifications are shown as examples in this demo workspace.
                  </p>
                </div>
              )}
            </div>
            <div className="relative">
              <button
                aria-label="Open profile menu"
                aria-expanded={profileOpen}
                className="flex items-center gap-2 rounded-2xl border border-border bg-card py-1.5 pl-1.5 pr-2.5 text-left"
                onClick={() => {
                  setProfileOpen((open) => !open);
                  setNotificationsOpen(false);
                }}
              >
                <span className="flex size-8 items-center justify-center rounded-xl bg-peach text-xs font-bold text-deep-teal">
                  DA
                </span>
                <span className="hidden text-xs font-semibold text-foreground sm:block">Demo athlete</span>
                <ChevronDown aria-hidden="true" className="size-3.5 text-muted-foreground" />
              </button>
              {profileOpen && (
                <div className="absolute right-0 top-12 z-30 w-48 rounded-2xl border border-border bg-card p-2 shadow-xl">
                  <div className="px-3 py-2">
                    <p className="text-xs font-semibold">Demo athlete</p>
                    <p className="mt-0.5 text-[11px] text-muted-foreground">Demo workspace</p>
                  </div>
                  <Link
                    to="/settings"
                    onClick={() => setProfileOpen(false)}
                    className="block rounded-xl px-3 py-2 text-xs font-semibold text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
                  >
                    Profile & settings
                  </Link>
                </div>
              )}
            </div>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1480px] px-4 pb-10 pt-5 sm:px-6 sm:pt-7 lg:px-8 lg:pt-8">
          {children}
        </main>
      </div>
    </div>
  );
}