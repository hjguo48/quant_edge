import { useMemo } from "react";
import { useTranslation } from "react-i18next";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "./ui/dialog";
import { getSectorColor } from "../constants/sectorColors";

export interface SectorHolding {
  ticker: string;
  weight: number;
  score: number;
  sector?: string | null;
  company_name?: string | null;
}

export interface SectorSelection {
  name: string;
  isOther: boolean;
}

interface SectorHoldingsDialogProps {
  selection: SectorSelection | null;
  holdings: SectorHolding[];
  /** Sector keys aggregated into the "Other" slice. */
  overflowSectors: string[];
  onOpenChange: (open: boolean) => void;
  onSelectTicker: (ticker: string) => void;
}

const OTHER_COLOR = "#94a3b8";

/** Mirror Portfolio's aggregation key: trimmed sector or "Unknown". */
function sectorKey(h: SectorHolding): string {
  return h.sector?.trim() || "Unknown";
}

interface SectorGroup {
  sector: string;
  weight: number;
  holdings: SectorHolding[];
}

const SectorHoldingsDialog = ({
  selection,
  holdings,
  overflowSectors,
  onOpenChange,
  onSelectTicker,
}: SectorHoldingsDialogProps) => {
  const { t } = useTranslation();

  const groups = useMemo<SectorGroup[]>(() => {
    if (!selection) return [];
    const sortByWeight = (a: SectorHolding, b: SectorHolding) => b.weight - a.weight;
    if (selection.isOther) {
      const set = new Set(overflowSectors);
      const grouped = new Map<string, SectorHolding[]>();
      for (const h of holdings) {
        const key = sectorKey(h);
        if (!set.has(key)) continue;
        const bucket = grouped.get(key);
        if (bucket) bucket.push(h);
        else grouped.set(key, [h]);
      }
      return Array.from(grouped.entries())
        .map(([sector, hs]) => ({
          sector,
          holdings: hs.slice().sort(sortByWeight),
          weight: hs.reduce((sum, h) => sum + h.weight, 0),
        }))
        .sort((a, b) => b.weight - a.weight);
    }
    const hs = holdings.filter((h) => sectorKey(h) === selection.name).slice().sort(sortByWeight);
    return [{ sector: selection.name, holdings: hs, weight: hs.reduce((sum, h) => sum + h.weight, 0) }];
  }, [selection, holdings, overflowSectors]);

  // Single-pass derivation of header/footer/bar-scaling stats.
  const { count, headerWeight, avgScore, maxWeight } = useMemo(() => {
    let count = 0;
    let headerWeight = 0;
    let scoreSum = 0;
    let maxWeight = 1e-6;
    for (const g of groups) {
      for (const h of g.holdings) {
        count += 1;
        headerWeight += h.weight;
        scoreSum += h.score ?? 0;
        if (h.weight > maxWeight) maxWeight = h.weight;
      }
    }
    return { count, headerWeight, avgScore: count ? scoreSum / count : 0, maxWeight };
  }, [groups]);

  const isOther = selection?.isOther ?? false;
  const titleColor = isOther ? OTHER_COLOR : getSectorColor(selection?.name).text;
  const title = !selection
    ? ""
    : isOther
      ? t("portfolio.sectorWeights.other", { defaultValue: "Other" })
      : t(`sectors.${selection.name}`, { defaultValue: selection.name });

  // Weights are already portfolio fractions (0-1); show raw %, matching the
  // holdings table so the same ticker reads identically across views.
  const pct = (weight: number) => (weight * 100).toFixed(1);

  const renderRow = (h: SectorHolding) => (
    <button
      key={h.ticker}
      type="button"
      onClick={() => onSelectTicker(h.ticker)}
      className="w-full flex items-center gap-3 px-3 py-1.5 rounded-lg hover:bg-muted/50 transition-colors text-left"
    >
      <span className="font-mono font-bold text-sm text-foreground w-14 shrink-0">{h.ticker}</span>
      <span className="text-xs text-muted-foreground truncate flex-1 min-w-0">
        {h.company_name || t("portfolio.sectorHoldings.noCompany", { defaultValue: "—" })}
      </span>
      <span className="w-24 shrink-0 flex items-center gap-1.5">
        <span className="h-1.5 flex-1 rounded-full bg-muted overflow-hidden">
          <span
            className="block h-full rounded-full"
            style={{ width: `${(h.weight / maxWeight) * 100}%`, background: getSectorColor(sectorKey(h)).text }}
          />
        </span>
        <span className="font-mono text-[11px] text-foreground w-10 text-right">{pct(h.weight)}%</span>
      </span>
      <span className="font-mono text-[11px] text-muted-foreground w-20 text-right shrink-0">
        {(h.score ?? 0).toFixed(4)}
      </span>
    </button>
  );

  return (
    <Dialog open={selection != null} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-xl p-0 gap-0 overflow-hidden">
        <DialogHeader className="px-5 pt-5 pb-3 pr-12 border-b border-border space-y-1 text-left">
          <DialogTitle className="flex items-center gap-2 text-base">
            <span
              className="w-2.5 h-2.5 rounded-[3px] shrink-0"
              style={{ background: titleColor }}
            />
            <span className="truncate">{title}</span>
          </DialogTitle>
          <DialogDescription className="font-mono text-xs">
            {t("portfolio.sectorHoldings.ofPortfolio", { pct: pct(headerWeight), defaultValue: "{{pct}}% of portfolio" })}
            {" · "}
            {t("portfolio.sectorHoldings.holdings", { count })}
          </DialogDescription>
        </DialogHeader>

        <div className="max-h-[58vh] overflow-y-auto px-2 pb-2">
          {count === 0 ? (
            <div className="py-10 text-center text-xs text-muted-foreground">
              {t("portfolio.sectorWeights.noHoldings", { defaultValue: "No holdings to display" })}
            </div>
          ) : (
            <>
              {/* Column header — sticky so labels stay visible while scrolling. */}
              <div className="sticky top-0 z-10 bg-background flex items-center gap-3 px-3 pt-2 pb-1.5 text-[10px] uppercase tracking-wider text-muted-foreground/60 font-bold">
                <span className="w-14 shrink-0">{t("portfolio.sectorHoldings.colTicker", { defaultValue: "Ticker" })}</span>
                <span className="flex-1 min-w-0">{t("portfolio.sectorHoldings.colCompany", { defaultValue: "Company" })}</span>
                <span className="w-24 shrink-0 text-right">{t("portfolio.sectorHoldings.colWeight", { defaultValue: "Weight" })}</span>
                <span className="w-20 shrink-0 text-right">{t("portfolio.sectorHoldings.colScore", { defaultValue: "Alpha Score" })}</span>
              </div>

              {isOther
                ? groups.map((g) => (
                    <div key={g.sector}>
                      <div className="flex items-center justify-between px-3 pt-2.5 pb-0.5">
                        <span className="flex items-center gap-1.5 text-xs font-semibold text-foreground min-w-0">
                          <span
                            className="w-2 h-2 rounded-[2px] shrink-0"
                            style={{ background: getSectorColor(g.sector).text }}
                          />
                          <span className="truncate">{t(`sectors.${g.sector}`, { defaultValue: g.sector })}</span>
                        </span>
                        <span className="font-mono text-[10px] text-muted-foreground whitespace-nowrap">
                          {pct(g.weight)}% · {g.holdings.length}
                        </span>
                      </div>
                      {g.holdings.map(renderRow)}
                    </div>
                  ))
                : groups[0]?.holdings.map(renderRow)}
            </>
          )}
        </div>

        <div className="px-5 py-3 border-t border-border flex items-center justify-between text-[11px] text-muted-foreground">
          <span>
            {t("portfolio.sectorHoldings.holdings", { count })}
            {isOther && (
              <>
                {" · "}
                {t("portfolio.sectorHoldings.acrossSectors", { count: groups.length })}
              </>
            )}
          </span>
          {count > 0 && (
            <span className="font-mono">
              {t("portfolio.sectorHoldings.avgScore", { score: avgScore.toFixed(4) })}
            </span>
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
};

export default SectorHoldingsDialog;
