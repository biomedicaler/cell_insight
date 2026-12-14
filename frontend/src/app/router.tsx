import { createBrowserRouter, Navigate } from "react-router-dom";
import { AppShell } from "./AppShell";
import { TrainingConfigurationPage } from "../features/configuration/TrainingConfigurationPage";
import { TrainingTasksPage } from "../features/tasks/TrainingTasksPage";
import { lazy, Suspense } from "react";
import { RunResultPage } from "../features/runs/RunResultPage";
import { OverviewPage } from "../features/overview/OverviewPage";
import { SettingsPage } from "../features/settings/SettingsPage";
const TrainingMonitorPage = lazy(() =>
  import("../features/monitor/TrainingMonitorPage").then((module) => ({
    default: module.TrainingMonitorPage,
  })),
);
export const router = createBrowserRouter([
  {
    element: <AppShell />,
    children: [
      { path: "/overview", element: <OverviewPage /> },
      { path: "/training/new", element: <TrainingConfigurationPage /> },
      { path: "/training/tasks", element: <TrainingTasksPage /> },
      {
        path: "/training/tasks/:taskId",
        element: (
          <Suspense fallback={<main className="page">正在载入训练监控…</main>}>
            <TrainingMonitorPage />
          </Suspense>
        ),
      },
      { path: "/runs/:runId", element: <RunResultPage /> },
      { path: "/settings", element: <SettingsPage /> },
      { path: "*", element: <Navigate to="/overview" replace /> },
    ],
  },
]);
