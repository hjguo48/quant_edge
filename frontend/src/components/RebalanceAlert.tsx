import { lazy, Suspense, useEffect, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { fetchApi } from "../hooks/useApi";

// Heavy dialog UI (Radix Dialog + icons + animations) loads only when a
// rebalance is actually detected, keeping the always-mounted shell lean.
const RebalanceAlertDialog = lazy(() => import("./RebalanceAlertDialog"));

const LS_KEY = "qe.rebalanceAlert.lastWeek";

export interface RebalanceSummary {
  week_number: number;
  signal_date: string;
  turnover: number;
  holding_count: number;
  gross_exposure: number;
  portfolio_beta: number | null;
}

/**
 * Global, page-agnostic detector for a new weekly rebalance. Polls the light
 * /summary endpoint, compares week_number against the last acknowledged week in
 * localStorage, and surfaces the alert dialog once per new rebalance. The first
 * visit sets a silent baseline (no popup).
 */
const RebalanceAlert = () => {
  const [activeWeek, setActiveWeek] = useState<number | null>(null);

  const summaryQuery = useQuery<RebalanceSummary>({
    queryKey: ["rebalance-alert", "summary"],
    queryFn: () => fetchApi<RebalanceSummary>("/api/portfolio/summary"),
    refetchInterval: 5 * 60 * 1000,
    refetchOnWindowFocus: true,
    staleTime: 60 * 1000,
  });
  const week = summaryQuery.data?.week_number ?? null;

  useEffect(() => {
    if (week == null) return;
    const stored = localStorage.getItem(LS_KEY);
    if (stored == null) {
      localStorage.setItem(LS_KEY, String(week));
      return;
    }
    if (week > Number(stored)) {
      // eslint-disable-next-line react-hooks/set-state-in-effect -- surface alert on detected rebalance
      setActiveWeek(week);
    }
  }, [week]);

  const dismiss = () => {
    if (activeWeek != null) localStorage.setItem(LS_KEY, String(activeWeek));
    setActiveWeek(null);
  };

  if (activeWeek == null) return null;

  return (
    <Suspense fallback={null}>
      <RebalanceAlertDialog
        activeWeek={activeWeek}
        summary={summaryQuery.data ?? null}
        onDismiss={dismiss}
      />
    </Suspense>
  );
};

export default RebalanceAlert;
