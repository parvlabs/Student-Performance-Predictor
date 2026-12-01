"use client";

import * as React from "react";
import {
  Sidebar,
  SidebarFooter,
  SidebarHeader,
  SidebarItem,
  SidebarNav,
  SidebarSection,
  SidebarToggle,
  useSidebar,
} from "@/components/ui/sidebar";
import {
  IconChartAreaLine,
  IconFolders,
  IconLayoutDashboard,
  IconReportAnalytics,
  IconSettings,
  IconUsers,
} from "@tabler/icons-react";

function WorkspaceMark() {
  const { collapsed } = useSidebar();
  return (
    <div className="flex min-w-0 items-center gap-2.5">
      <div className="flex size-6 shrink-0 items-center justify-center rounded-[7px] bg-[#1F4E79] text-[12px] font-bold text-white">
        S
      </div>
      {!collapsed && (
        <span className="truncate text-[13.5px] font-semibold leading-none">
          Student Predictor
        </span>
      )}
    </div>
  );
}

function UserFooter() {
  const { collapsed } = useSidebar();
  return (
    <div className="flex items-center gap-2.5">
      <div className="flex size-7 shrink-0 items-center justify-center rounded-full bg-[#1F4E79]/15 text-xs font-semibold text-[#1F4E79]">
        AA
      </div>
      {!collapsed && (
        <div className="min-w-0 flex-1">
          <div className="truncate text-[12.5px] font-medium leading-tight">
            Academic Analytics
          </div>
          <div className="truncate text-[11px] leading-tight text-slate-500">
            Cohort 2026
          </div>
        </div>
      )}
    </div>
  );
}

export default function SidebarDemoPage() {
  const [active, setActive] = React.useState("overview");

  const items = [
    { id: "overview", label: "Overview", icon: <IconLayoutDashboard className="size-[18px]" stroke={1.75} /> },
    { id: "students", label: "Students", icon: <IconUsers className="size-[18px]" stroke={1.75} />, badge: "990" },
    { id: "subjects", label: "Subjects", icon: <IconFolders className="size-[18px]" stroke={1.75} /> },
    { id: "models", label: "Models", icon: <IconChartAreaLine className="size-[18px]" stroke={1.75} /> },
  ];

  return (
    <div className="flex min-h-screen items-center justify-center bg-slate-100 p-6">
      <div className="flex h-[520px] w-full max-w-4xl overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
        <Sidebar variant="collapsible" width={240} aria-label="Main navigation">
          <SidebarHeader>
            <WorkspaceMark />
            <SidebarToggle className="ml-auto" />
          </SidebarHeader>
          <SidebarNav>
            <SidebarSection label="Analytics">
              {items.map((item) => (
                <SidebarItem
                  key={item.id}
                  icon={item.icon}
                  active={active === item.id}
                  badge={
                    item.badge ? (
                      <span className="rounded-md bg-slate-200/70 px-1.5 py-0.5 text-[10.5px] font-medium text-slate-600 tabular-nums">
                        {item.badge}
                      </span>
                    ) : undefined
                  }
                  onClick={() => setActive(item.id)}
                >
                  {item.label}
                </SidebarItem>
              ))}
            </SidebarSection>
            <SidebarSection label="Exports & Config">
              <SidebarItem
                icon={<IconReportAnalytics className="size-[18px]" stroke={1.75} />}
                active={active === "reports"}
                onClick={() => setActive("reports")}
              >
                Reports
              </SidebarItem>
              <SidebarItem
                icon={<IconSettings className="size-[18px]" stroke={1.75} />}
                active={active === "settings"}
                onClick={() => setActive("settings")}
              >
                Settings
              </SidebarItem>
            </SidebarSection>
          </SidebarNav>
          <SidebarFooter>
            <UserFooter />
          </SidebarFooter>
        </Sidebar>
        <div className="flex flex-1 flex-col justify-between p-6">
          <div>
            <h1 className="text-lg font-semibold capitalize text-slate-900">{active}</h1>
            <p className="mt-1 text-sm text-slate-500">
              Collapsible, keyboard-accessible sidebar component integrated at{" "}
              <code>@/components/ui/sidebar</code>.
            </p>
          </div>
          <a
            href="/"
            className="self-start rounded-full bg-[#1F4E79] px-4 py-2 text-xs font-semibold text-white"
          >
            Back to Corbel Dashboard
          </a>
        </div>
      </div>
    </div>
  );
}
