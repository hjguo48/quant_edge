import { useEffect, useState, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { useTranslation } from "react-i18next";
import { useNavigate } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { Sparkles, ArrowRight, X } from "lucide-react";
import { fetchApi } from "../hooks/useApi";
import { getSectorColor } from "../constants/sectorColors";
import type { RebalanceSummary } from "./RebalanceAlert";

interface RebalanceOrder {
  ticker: string;
  weight_prev: number;
  weight_new: number;
  weight_delta: number;
  sector?: string | null;
}

interface RebalanceResponse {
  signal_date: string;
  orders: RebalanceOrder[];
}

interface RebalanceAlertDialogProps {
  activeWeek: number;
  summary: RebalanceSummary | null;
  onDismiss: () => void;
}

const EPS = 1e-6;
const PAGE_COUNT = 4;

// Solid (flat) parcel palette, in-platform colors: vivid green body, darker
// green lid, gold ribbon, crisp dark-green outlines.
const BOX_BODY = "#0BA83C";
const BOX_LID = "#089431";
const BOX_LINE = "#063f15";
const RIBBON = "#F59E0B";

type Phase = "drop" | "open" | "content" | "closing-panel" | "closing-box" | "closing-exit";
type ChangeKind = "new" | "exit" | "adjust";

function classify(o: RebalanceOrder): ChangeKind {
  if (o.weight_prev < EPS) return "new";
  if (o.weight_new < EPS) return "exit";
  return "adjust";
}

const pct = (w: number, d = 1) => `${(w * 100).toFixed(d)}%`;

/** Letter-by-letter rise-in reveal. */
function RevealText({ text, className, delay = 0, step = 0.028 }: { text: string; className?: string; delay?: number; step?: number }) {
  return (
    <span className={className} aria-label={text}>
      {Array.from(text).map((ch, i) => (
        <span key={i} className="char-rise" style={{ animationDelay: `${delay + i * step}s` }} aria-hidden="true">
          {ch}
        </span>
      ))}
    </span>
  );
}

function sectorDot(sector?: string | null) {
  return <span className="w-2 h-2 rounded-[2px] shrink-0" style={{ background: getSectorColor(sector?.trim() || "Unknown").text }} />;
}

const RebalanceAlertDialog = ({ activeWeek, summary, onDismiss }: RebalanceAlertDialogProps) => {
  const { t } = useTranslation();
  const navigate = useNavigate();

  const rebalanceQuery = useQuery<RebalanceResponse>({
    queryKey: ["rebalance-alert", "rebalance", activeWeek],
    queryFn: () => fetchApi<RebalanceResponse>("/api/portfolio/rebalance"),
    staleTime: 60 * 1000,
  });
  const ready = rebalanceQuery.isSuccess;

  const orders = rebalanceQuery.data?.orders ?? [];
  const added = orders.filter((o) => classify(o) === "new").sort((a, b) => b.weight_new - a.weight_new);
  const exited = orders.filter((o) => classify(o) === "exit").sort((a, b) => b.weight_prev - a.weight_prev);
  const adjusted = orders
    .filter((o) => classify(o) === "adjust" && Math.abs(o.weight_delta) > EPS)
    .sort((a, b) => Math.abs(b.weight_delta) - Math.abs(a.weight_delta));
  const signalDate = rebalanceQuery.data?.signal_date ?? summary?.signal_date ?? "";

  const [phase, setPhase] = useState<Phase>("drop");
  const [page, setPage] = useState(0);
  const [dir, setDir] = useState(1);
  const goTo = (i: number) => { setDir(i > page ? 1 : -1); setPage(i); };
  const go = (d: number) => { setDir(d); setPage((p) => Math.min(PAGE_COUNT - 1, Math.max(0, p + d))); };

  // Forward entrance: parcel drops, lid opens, panel expands.
  useEffect(() => {
    if (!ready) return;
    const t1 = setTimeout(() => setPhase("open"), 900);
    const t2 = setTimeout(() => setPhase("content"), 1380);
    return () => { clearTimeout(t1); clearTimeout(t2); };
  }, [ready]);

  // Reverse close chain: panel back into box → lid shuts → parcel lifts away → dismiss.
  useEffect(() => {
    if (phase === "closing-panel") { const x = setTimeout(() => setPhase("closing-box"), 400); return () => clearTimeout(x); }
    if (phase === "closing-box") { const x = setTimeout(() => setPhase("closing-exit"), 460); return () => clearTimeout(x); }
    if (phase === "closing-exit") { const x = setTimeout(() => { navigate("/portfolio"); onDismiss(); }, 620); return () => clearTimeout(x); }
  }, [phase]); // eslint-disable-line react-hooks/exhaustive-deps

  const startReverseClose = () => setPhase((p) => (p.startsWith("closing") ? p : "closing-panel"));

  // Body scroll lock + keyboard (Esc closes instantly, arrows page).
  useEffect(() => {
    const prev = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onDismiss();
      else if (phase === "content" && e.key === "ArrowRight") go(1);
      else if (phase === "content" && e.key === "ArrowLeft") go(-1);
    };
    window.addEventListener("keydown", onKey);
    return () => { document.body.style.overflow = prev; window.removeEventListener("keydown", onKey); };
  }, [phase]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!ready) return null;

  const tabs = [
    t("portfolio.rebalanceAlert.overview", { defaultValue: "Overview" }),
    t("portfolio.rebalanceAlert.added", { defaultValue: "Added" }),
    t("portfolio.rebalanceAlert.exited", { defaultValue: "Exited" }),
    t("portfolio.rebalanceAlert.adjusted", { defaultValue: "Adjusted" }),
  ];

  const parcelVisible = phase === "drop" || phase === "open" || phase === "closing-box" || phase === "closing-exit";
  const panelVisible = phase === "content" || phase === "closing-panel";
  const parcelAnim = phase === "drop" || phase === "open" ? "parcel-drop" : phase === "closing-exit" ? "parcel-lift" : "";
  const lidClass = phase === "open" ? "open" : phase === "closing-box" ? "close" : "";

  const Stat = ({ label, value }: { label: string; value: string }) => (
    <div className="rounded-xl bg-muted/30 px-3 py-2.5 border border-border/40">
      <div className="text-[10px] uppercase tracking-wider text-muted-foreground/70 font-bold">{label}</div>
      <div className="text-lg font-black font-mono text-foreground mt-0.5">{value}</div>
    </div>
  );

  const ListRow = ({ o, i, right }: { o: RebalanceOrder; i: number; right: ReactNode }) => (
    <div className={`fade-in-up stagger-${Math.min(i + 1, 6)} flex items-center justify-between gap-2 py-1.5 border-b border-border/30`}>
      <span className="flex items-center gap-2 min-w-0">
        {sectorDot(o.sector)}
        <span className="font-mono font-bold text-sm text-foreground">{o.ticker}</span>
        <span className="text-[11px] text-muted-foreground truncate">
          {t(`sectors.${o.sector?.trim() || "Unknown"}`, { defaultValue: o.sector?.trim() || "—" })}
        </span>
      </span>
      <span className="font-mono text-[11px] shrink-0 whitespace-nowrap">{right}</span>
    </div>
  );

  const Empty = () => (
    <div className="py-10 text-center text-xs text-muted-foreground">
      {t("portfolio.rebalanceAlert.empty", { defaultValue: "No changes here" })}
    </div>
  );

  const renderPage = () => {
    if (page === 0) {
      return (
        <div>
          <RevealText text={tabs[0]} className="block text-sm font-bold text-foreground mb-3" />
          <div className="grid grid-cols-2 gap-2">
            <Stat label={t("portfolio.rebalanceAlert.statHoldings", { defaultValue: "Holdings" })} value={summary?.holding_count != null ? String(summary.holding_count) : "—"} />
            <Stat label={t("portfolio.rebalanceAlert.statGross", { defaultValue: "Gross" })} value={summary?.gross_exposure != null ? pct(summary.gross_exposure, 0) : "—"} />
            <Stat label={t("portfolio.rebalanceAlert.statTurnover", { defaultValue: "Turnover" })} value={summary?.turnover != null ? pct(summary.turnover, 0) : "—"} />
            <Stat label={t("portfolio.rebalanceAlert.statBeta", { defaultValue: "Beta" })} value={summary?.portfolio_beta != null ? summary.portfolio_beta.toFixed(2) : "—"} />
          </div>
          <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] font-mono mt-4 fade-in-up stagger-3">
            <span className="text-bull font-bold">{t("portfolio.rebalanceAlert.summaryNew", { count: added.length, defaultValue: "{{count}} new" })}</span>
            <span className="text-bear font-bold">{t("portfolio.rebalanceAlert.summaryExited", { count: exited.length, defaultValue: "{{count}} exited" })}</span>
            <span className="text-muted-foreground">{t("portfolio.rebalanceAlert.summaryAdjusted", { count: adjusted.length, defaultValue: "{{count}} adjusted" })}</span>
          </div>
        </div>
      );
    }
    if (page === 1) {
      return (
        <div>
          <RevealText text={`${tabs[1]} · ${added.length}`} className="block text-sm font-bold text-bull mb-2" />
          {added.length === 0 ? <Empty /> : added.map((o, i) => (
            <ListRow key={o.ticker} o={o} i={i} right={<span className="text-bull font-bold">{pct(o.weight_new)}</span>} />
          ))}
        </div>
      );
    }
    if (page === 2) {
      return (
        <div>
          <RevealText text={`${tabs[2]} · ${exited.length}`} className="block text-sm font-bold text-bear mb-2" />
          {exited.length === 0 ? <Empty /> : exited.map((o, i) => (
            <ListRow key={o.ticker} o={o} i={i} right={<span className="text-muted-foreground">{t("portfolio.rebalanceAlert.was", { pct: (o.weight_prev * 100).toFixed(1), defaultValue: "was {{pct}}%" })}</span>} />
          ))}
        </div>
      );
    }
    return (
      <div>
        <RevealText text={`${tabs[3]} · ${adjusted.length}`} className="block text-sm font-bold text-foreground mb-2" />
        {adjusted.length === 0 ? <Empty /> : adjusted.map((o, i) => {
          const upd = o.weight_delta > 0;
          return (
            <ListRow key={o.ticker} o={o} i={i} right={
              <span className="text-foreground">
                {pct(o.weight_prev)} <span className="text-muted-foreground/60">→</span> {pct(o.weight_new)}
                <span className={`ml-1.5 font-bold ${upd ? "text-bull" : "text-bear"}`}>{upd ? "+" : ""}{(o.weight_delta * 100).toFixed(1)}%</span>
              </span>
            } />
          );
        })}
      </div>
    );
  };

  return createPortal(
    <div
      className="fixed inset-0 z-[100] flex items-center justify-center bg-background/70 backdrop-blur-md fade-in-up"
      onClick={onDismiss}
      role="dialog"
      aria-modal="true"
      aria-label={t("portfolio.rebalanceAlert.title", { defaultValue: "Portfolio Rebalanced" })}
    >
      {parcelVisible && (
        // ── Parcel: solid green box, crisp lines ──
        <div className={`${parcelAnim} relative`} style={{ width: 150, height: 124 }} onClick={(e) => e.stopPropagation()}>
          <div
            className="absolute bottom-0 left-1/2 -translate-x-1/2 w-[132px] h-[88px] rounded-xl overflow-hidden shadow-2xl"
            style={{ background: BOX_BODY, border: `2px solid ${BOX_LINE}` }}
          >
            <div className="absolute left-1/2 -translate-x-1/2 top-0 h-full w-4" style={{ background: RIBBON }} />
          </div>
          <div
            className={`parcel-lid absolute top-[16px] left-1/2 -translate-x-1/2 w-[146px] h-[28px] rounded-lg shadow-lg ${lidClass}`}
            style={{ background: BOX_LID, border: `2px solid ${BOX_LINE}` }}
          >
            <div className="absolute left-1/2 -translate-x-1/2 top-0 h-full w-4" style={{ background: RIBBON }} />
            <div className="absolute left-1/2 -translate-x-1/2 -top-2.5 w-4 h-5 rounded-sm" style={{ background: RIBBON }} />
          </div>
        </div>
      )}

      {panelVisible && (
        // ── Fixed-size content panel (scrolls internally) ──
        <div
          className={`${phase === "content" ? "panel-expand" : "panel-collapse"} w-[min(92vw,440px)] h-[min(86vh,560px)] rounded-2xl border border-border/80 bg-card/95 backdrop-blur-xl shadow-2xl flex flex-col overflow-hidden`}
          onClick={(e) => e.stopPropagation()}
        >
          <div className="px-6 pt-5 pb-3 border-b border-border/60 relative shrink-0">
            <button type="button" onClick={onDismiss} className="absolute top-4 right-4 text-muted-foreground hover:text-foreground transition-colors" aria-label="Close">
              <X size={16} />
            </button>
            <div className="flex items-center gap-2">
              <Sparkles size={16} className="text-primary shrink-0" />
              <h2 className="text-base font-bold text-foreground">
                <RevealText text={t("portfolio.rebalanceAlert.title", { defaultValue: "Portfolio Rebalanced" })} />
              </h2>
            </div>
            <p className="text-xs text-muted-foreground mt-1 font-mono">
              {t("portfolio.rebalanceAlert.subtitle", { week: activeWeek, date: signalDate, defaultValue: "Model tracking portfolio · Week {{week}} · {{date}}" })}
            </p>
            {/* Left-aligned page tabs — the only navigation. */}
            <div className="flex gap-1.5 mt-3">
              {tabs.map((lbl, i) => (
                <button
                  key={lbl}
                  type="button"
                  onClick={() => goTo(i)}
                  className={`text-[11px] font-bold px-2.5 py-1 rounded-md transition-colors ${page === i ? "bg-primary/15 text-primary" : "text-muted-foreground hover:text-foreground"}`}
                >
                  {lbl}
                </button>
              ))}
            </div>
          </div>

          <div className="flex-1 overflow-y-auto px-5 py-4">
            <div key={page} className={dir > 0 ? "page-in-right" : "page-in-left"}>
              {renderPage()}
            </div>
          </div>

          <div className="px-5 py-3 border-t border-border/60 shrink-0">
            <button
              type="button"
              onClick={startReverseClose}
              className="w-full text-xs font-bold py-2 rounded-lg bg-primary/10 text-primary hover:bg-primary/20 transition-colors inline-flex items-center justify-center gap-1.5"
            >
              {t("portfolio.rebalanceAlert.viewFull", { defaultValue: "View detail" })}
              <ArrowRight size={13} />
            </button>
          </div>
        </div>
      )}
    </div>,
    document.body,
  );
};

export default RebalanceAlertDialog;
