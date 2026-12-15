"use client";

import {
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactNode,
} from "react";
import {
  AnimatePresence,
  MotionConfig,
  animate,
  motion,
  useMotionValue,
  useMotionValueEvent,
  useReducedMotion,
  useTransform,
} from "motion/react";
import {
  ArrowUp,
  BookOpen,
  ChartColumn,
  Check,
  Clock,
  Download,
  FileText,
  Info,
  LayoutGrid,
  Moon,
  Search,
  Settings,
  SlidersHorizontal,
  Sparkles,
  Sun,
  Upload,
  Users,
  X,
} from "lucide-react";
import {
  Sidebar,
  SidebarFooter,
  SidebarHeader,
  SidebarItem,
  SidebarNav,
  SidebarNested,
  SidebarSection,
  SidebarToggle,
  useSidebar,
} from "@/components/ui/sidebar";

/* =========================================================================
   Corbel-styled Student Performance Predictor Dashboard
   Powered by FastAPI + scikit-learn + pandas backend (api.py).
   ========================================================================= */

export type CorbelPalette = "mono" | "pastel" | "ocean" | "sage";
export type CorbelTheme = "light" | "dark";

export interface CorbelDashboardProps {
  storeName?: string;
  ownerName?: string;
  palette?: CorbelPalette;
  theme?: CorbelTheme;
  apiBase?: string;
  className?: string;
}

interface Kpis {
  total_students: number;
  avg_final_score: number;
  avg_attendance: number;
  pass_rate: number;
}

interface CleaningReport {
  initial_rows: number;
  duplicates_removed: number;
  total_missing_imputed: number;
  values_clipped: number;
  outliers_flagged: number;
  final_rows: number;
}

interface AttendanceBand {
  "Attendance Band": string;
  Students: number;
  "Average Final Score (%)": number;
  "Average Study Hours / Day": number;
  "Pass Rate (%)": number;
}

interface SubjectStat {
  Subject: string;
  Students: number;
  "Mean (%)": number;
  "Median (%)": number;
  "Std Dev": number;
  "Pass Rate (%)": number;
}

interface ModelRow {
  model_name: string;
  cv_r2_mean: number;
  cv_rmse_mean: number;
  test_mae: number;
  test_mse: number;
  test_rmse: number;
  test_r2: number;
}

interface StudentRecord {
  student_id: string;
  attendance: number;
  study_hours: number;
  assignment_avg: number;
  previous_score: number;
  final_score: number;
  predicted_score?: number;
  range_low?: number;
  range_high?: number;
  predicted_category?: string;
  math_score?: number;
  science_score?: number;
  computer_score?: number;
  english_score?: number;
  performance_category: string;
}

interface OverviewData {
  source_label: string;
  disclaimer: string;
  kpis: Kpis;
  cleaning_report: CleaningReport;
  category_counts: Record<string, number>;
  attendance_bands: AttendanceBand[];
  subjects: SubjectStat[];
  correlation: { labels: string[]; matrix: number[][] };
  descriptive_stats: Record<string, string | number>[];
  metrics: {
    best_model: string;
    best_test_rmse: number;
    best_test_r2: number;
    models: ModelRow[];
    feature_importance: Record<string, number>;
    test_actual?: number[];
    test_predicted?: number[];
    test_residuals?: number[];
  };
  students: StudentRecord[];
}

interface PredictResult {
  predicted_score: number;
  category: string;
  range_low: number;
  range_high: number;
  rmse: number;
  disclaimer: string;
}

const EXPO: [number, number, number, number] = [0.16, 1, 0.3, 1];
const IN_OUT: [number, number, number, number] = [0.65, 0, 0.35, 1];
const BACK: [number, number, number, number] = [0.22, 1, 0.36, 1];
const CALM: [number, number, number, number] = [0.22, 1, 0.36, 1];

const num = (n: number) => Math.round(n).toLocaleString("en-US");
const dec1 = (n: number) => `${n.toFixed(1)}%`;
const initialsOf = (name: string) =>
  name.split(/\s+/).filter(Boolean).slice(0, 2).map((w) => w.charAt(0).toUpperCase()).join("");

const STYLE = `
.cb{
  --cb-bg:#e6ecef;--cb-mesh-a:#bcd9f2;--cb-mesh-b:#bfe6d6;--cb-mesh-c:#f6cfc7;
  --cb-glass:rgba(255,255,255,.58);--cb-glass-2:rgba(255,255,255,.72);--cb-glass-3:rgba(255,255,255,.9);--cb-rim:rgba(255,255,255,.85);
  --cb-float:#fbfcfd;--cb-surface:#fbfcfd;--cb-surface-2:rgba(255,255,255,.55);
  --cb-well:rgba(20,32,42,.06);--cb-line:rgba(20,32,42,.09);--cb-line-2:rgba(20,32,42,.16);
  --cb-shadow:0 1px 0 rgba(255,255,255,.7) inset,0 24px 48px -30px rgba(28,60,82,.3);
  --cb-shadow-pop:0 24px 60px -18px rgba(20,40,56,.34),0 2px 6px rgba(20,40,56,.08);
  --cb-text:#14202a;--cb-muted:#4c5a65;--cb-faint:#5f6d78;
  --cb-primary:#1F4E79;--cb-primary-2:#8ec3ea;--cb-primary-ink:#1F4E79;--cb-primary-soft:#d6e8f5;
  --cb-pill:#14202a;--cb-on-pill:#f3f7f8;--cb-dock:#14202a;--cb-on-dock:#f3f7f8;
  --cb-sky:#a9d2f1;--cb-mint:#a7e1ca;--cb-coral:#f6b4a3;--cb-lemon:#f1e08f;
  --cb-ocean:#1f4d6a;--cb-oc-1:#a9d2f1;--cb-oc-2:#a7e1ca;--cb-oc-3:#f1e08f;--cb-sat:1;
  --cb-c1:#1F4E79;--cb-c2:#5a9bc8;--cb-c3:#2f9a7e;--cb-c4:#df7659;--cb-c5:#cf9426;
  --cb-hatch:rgba(31,78,121,.22);--cb-hatch-bg:rgba(31,78,121,.05);
  --cb-heat-0:#e3ebef;--cb-heat-1:#cbe1f0;--cb-heat-2:#98c5e5;--cb-heat-3:#5a9bc8;--cb-heat-4:#1F4E79;
  --cb-up:#22735c;--cb-up-soft:#d5eee4;--cb-down:#b1412a;--cb-down-soft:#f8e1da;
  --cb-warn:#85580a;--cb-warn-soft:#f5ead2;--cb-sea:#1b6e78;--cb-sea-soft:#d3ecee;
  --background:var(--cb-bg);--foreground:var(--cb-text);--muted-foreground:var(--cb-muted);--border:var(--cb-line);--card:var(--cb-float);
  color-scheme:light;color:var(--cb-text);background:var(--cb-bg);
  font-family:'Inter','Segoe UI',ui-sans-serif,system-ui,-apple-system,sans-serif;
  font-size:14px;font-weight:500;line-height:1.45;font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased;
}
.cb[data-theme="dark"]{
  --cb-bg:#0c1216;--cb-mesh-a:rgba(70,140,200,.32);--cb-mesh-b:rgba(46,160,128,.24);--cb-mesh-c:rgba(230,120,95,.15);
  --cb-glass:rgba(255,255,255,.05);--cb-glass-2:rgba(255,255,255,.085);--cb-glass-3:#1d272e;--cb-rim:rgba(255,255,255,.075);
  --cb-float:#1a242b;--cb-surface:#172129;--cb-surface-2:rgba(255,255,255,.06);
  --cb-well:rgba(255,255,255,.065);--cb-line:rgba(255,255,255,.085);--cb-line-2:rgba(255,255,255,.16);
  --cb-shadow:0 1px 0 rgba(255,255,255,.05) inset,0 24px 48px -30px rgba(0,0,0,.7);
  --cb-shadow-pop:0 24px 60px -18px rgba(0,0,0,.7),0 0 0 1px rgba(255,255,255,.08);
  --cb-text:#e8eef1;--cb-muted:#a7b3bb;--cb-faint:#8d9aa3;
  --cb-primary:#79b6e3;--cb-primary-2:#a9d2f1;--cb-primary-ink:#a9d2f1;--cb-primary-soft:rgba(121,182,227,.15);
  --cb-pill:#e8eef1;--cb-on-pill:#0f171c;--cb-dock:rgba(255,255,255,.08);--cb-on-dock:#e8eef1;--cb-ocean:#24597a;
  --cb-c1:#79b6e3;--cb-c2:#b8daf3;--cb-c3:#5fcaa8;--cb-c4:#f09a82;--cb-c5:#e7b552;
  --cb-hatch:rgba(140,195,235,.26);--cb-hatch-bg:rgba(140,195,235,.06);
  --cb-heat-0:#172128;--cb-heat-1:#1d3a50;--cb-heat-2:#27597b;--cb-heat-3:#3e83b4;--cb-heat-4:#8ec3ea;
  --cb-up:#6fd3b0;--cb-up-soft:rgba(111,211,176,.13);--cb-down:#f2937c;--cb-down-soft:rgba(242,147,124,.13);
  --cb-warn:#e8bd62;--cb-warn-soft:rgba(232,189,98,.13);--cb-sea:#6ccbd3;--cb-sea-soft:rgba(108,203,211,.13);
  color-scheme:dark;
}
.cb[data-palette="mono"]{
  --cb-bg:#efefed;--cb-mesh-a:#e1e1de;--cb-mesh-b:#f9f9f7;--cb-mesh-c:#e6e6e3;
  --cb-glass:rgba(255,255,255,.64);--cb-glass-2:rgba(255,255,255,.78);--cb-glass-3:rgba(255,255,255,.94);--cb-rim:rgba(255,255,255,.92);
  --cb-float:#fcfcfb;--cb-surface:#fcfcfb;--cb-well:rgba(17,17,17,.06);--cb-line:rgba(17,17,17,.09);--cb-line-2:rgba(17,17,17,.17);
  --cb-text:#121212;--cb-muted:#4f4f4c;--cb-faint:#636360;
  --cb-primary:#121212;--cb-primary-2:#a3a39e;--cb-primary-ink:#121212;--cb-primary-soft:#e4e4e1;
  --cb-pill:#121212;--cb-on-pill:#f6f6f4;--cb-dock:#121212;--cb-on-dock:#f6f6f4;
  --cb-sky:#121212;--cb-mint:#ffffff;--cb-lemon:#e2e2de;--cb-coral:#d2d2cd;
  --cb-ocean:#121212;--cb-oc-1:#ffffff;--cb-oc-2:#8e8e89;--cb-oc-3:#cfcfca;
  --cb-c1:#121212;--cb-c2:#6a6a66;--cb-c3:#8e8e89;--cb-c4:#b4b4af;--cb-c5:#c8c8c3;
  --cb-hatch:rgba(0,0,0,.16);--cb-hatch-bg:rgba(0,0,0,.035);
  --cb-heat-0:#e8e8e5;--cb-heat-1:#d0d0cc;--cb-heat-2:#a6a6a1;--cb-heat-3:#696965;--cb-heat-4:#121212;--cb-sat:0;
}
.cb[data-palette="mono"][data-theme="dark"]{
  --cb-bg:#0b0b0b;--cb-mesh-a:rgba(255,255,255,.05);--cb-mesh-b:rgba(255,255,255,.025);--cb-mesh-c:rgba(255,255,255,.035);
  --cb-glass:rgba(255,255,255,.045);--cb-glass-2:rgba(255,255,255,.08);--cb-glass-3:#202020;--cb-rim:rgba(255,255,255,.075);
  --cb-float:#1a1a1a;--cb-surface:#161616;--cb-text:#ededeb;--cb-muted:#a9a9a5;--cb-faint:#8e8e8a;
  --cb-primary:#ededeb;--cb-primary-2:#6c6c68;--cb-primary-ink:#ffffff;--cb-primary-soft:rgba(255,255,255,.1);
  --cb-pill:#ededeb;--cb-on-pill:#111111;--cb-dock:rgba(255,255,255,.08);--cb-on-dock:#ededeb;--cb-ocean:#222222;
  --cb-c1:#ededeb;--cb-c2:#a9a9a5;--cb-c3:#8e8e8a;--cb-c4:#6c6c68;--cb-c5:#c4c4bf;
  --cb-heat-0:#1a1a1a;--cb-heat-1:#2e2e2e;--cb-heat-2:#4c4c4a;--cb-heat-3:#8a8a86;--cb-heat-4:#ededeb;
}
.cb[data-palette="ocean"]{
  --cb-bg:#e4ebf0;--cb-mesh-a:#b4d3ef;--cb-mesh-b:#b6e2e6;--cb-mesh-c:#cfe0f3;
  --cb-sky:#9fcbef;--cb-mint:#9fdce0;--cb-lemon:#cfe3f5;--cb-coral:#8fc6d6;
  --cb-ocean:#173f5f;--cb-oc-1:#9fcbef;--cb-oc-2:#9fdce0;--cb-oc-3:#ffffff;
}
.cb[data-palette="ocean"][data-theme="dark"]{
  --cb-bg:#0a1118;--cb-mesh-a:rgba(60,130,200,.34);--cb-mesh-b:rgba(40,160,170,.24);--cb-mesh-c:rgba(90,140,210,.16);
  --cb-ocean:#1e4c70;
}
.cb[data-palette="sage"]{
  --cb-bg:#e9ebe4;--cb-mesh-a:#cfe3c8;--cb-mesh-b:#e6e2c6;--cb-mesh-c:#c9e2d6;
  --cb-primary:#2f6b4f;--cb-primary-2:#9ccdb2;--cb-primary-ink:#245640;--cb-primary-soft:#dcede3;
  --cb-sky:#bfe0c4;--cb-mint:#a9dcc6;--cb-lemon:#ece2a8;--cb-coral:#e9c9a7;
  --cb-ocean:#234a3a;--cb-oc-1:#bfe0c4;--cb-oc-2:#ece2a8;--cb-oc-3:#ffffff;
  --cb-c1:#2f6b4f;--cb-c2:#9ccdb2;--cb-c3:#5c9a3e;--cb-c4:#d0864f;--cb-c5:#c79a2a;
  --cb-heat-0:#e5ebe3;--cb-heat-1:#cfe5d6;--cb-heat-2:#9fcbb0;--cb-heat-3:#5f9e7c;--cb-heat-4:#2f6b4f;
}
.cb[data-palette="sage"][data-theme="dark"]{
  --cb-bg:#0c120f;--cb-mesh-a:rgba(80,160,110,.28);--cb-mesh-b:rgba(200,180,90,.14);--cb-mesh-c:rgba(60,150,130,.2);
  --cb-primary:#8fd1ad;--cb-primary-2:#b9e3c8;--cb-primary-ink:#b9e3c8;--cb-primary-soft:rgba(143,209,173,.15);--cb-ocean:#2a5845;
  --cb-c1:#8fd1ad;--cb-c2:#c9e8d3;--cb-c3:#a6d36f;--cb-c4:#f0a576;--cb-c5:#e7c159;
  --cb-heat-0:#151d18;--cb-heat-1:#1d3a2b;--cb-heat-2:#295c43;--cb-heat-3:#3f8d64;--cb-heat-4:#8fd1ad;
}
.cb *,.cb *::before,.cb *::after{box-sizing:border-box}
.cb button{cursor:pointer}
.cb-muted{color:var(--cb-muted)}.cb-faint{color:var(--cb-faint)}
.cb-pane{position:relative;min-width:0;border-radius:22px;background:var(--cb-glass);box-shadow:inset 0 0 0 1px var(--cb-rim),var(--cb-shadow)}
.cb-float{background:var(--cb-float);box-shadow:var(--cb-shadow-pop),inset 0 0 0 1px var(--cb-line)}
.cb-well{background:var(--cb-well)}
.cb-btn{display:inline-flex;align-items:center;justify-content:center;gap:7px;height:40px;padding:0 16px;border-radius:999px;background:var(--cb-glass-2);box-shadow:inset 0 0 0 1px var(--cb-line-2);font-weight:600;font-size:13.5px;white-space:nowrap;transition:background-color .2s,color .2s}
.cb-btn:hover{background:var(--cb-glass-3)}
.cb-btn-ink{background:var(--cb-pill);color:var(--cb-on-pill);box-shadow:none}
.cb-input{width:100%;height:40px;padding:0 14px;border:0;border-radius:14px;background:var(--cb-glass-2);box-shadow:inset 0 0 0 1px var(--cb-line-2);color:var(--cb-text);font:inherit}
.cb-av{display:inline-grid;place-items:center;flex:none;border-radius:50%;font-weight:700;background:hsl(var(--h) 58% 88%);color:hsl(var(--h) 45% 24%)}
.cb-tile{
  --cb-text:#14202a;--cb-muted:rgba(20,32,42,.76);--cb-faint:rgba(20,32,42,.7);
  --cb-well:rgba(20,32,42,.08);--cb-line:rgba(20,32,42,.12);--cb-line-2:rgba(20,32,42,.2);
  --cb-surface:rgba(255,255,255,.7);--cb-primary:#14202a;--cb-c1:#14202a;--cb-c2:rgba(20,32,42,.32);--cb-c3:#14202a;
  color:var(--cb-text);border-radius:22px;
}
.cb-sky{background:var(--cb-sky)}.cb-mint{background:var(--cb-mint)}.cb-lemon{background:var(--cb-lemon)}.cb-coral{background:var(--cb-coral)}
.cb-ocean,.cb[data-palette="mono"]:not([data-theme="dark"]) .cb-sky{
  --cb-text:#f3f7f8;--cb-muted:rgba(243,247,248,.78);--cb-faint:rgba(243,247,248,.7);
  --cb-well:rgba(255,255,255,.12);--cb-line:rgba(255,255,255,.14);--cb-line-2:rgba(255,255,255,.24);
  --cb-surface:var(--cb-ocean);--cb-primary:#f3f7f8;--cb-c1:var(--cb-oc-1);--cb-c2:var(--cb-oc-2);--cb-c4:var(--cb-oc-3);
  color:var(--cb-text);
}
.cb-ocean{background:var(--cb-ocean);border-radius:22px}
.cb-hatch{background:repeating-linear-gradient(-45deg,var(--cb-hatch) 0 2px,transparent 2px 7px),var(--cb-hatch-bg)}
.cb-lens{background:linear-gradient(180deg,var(--cb-primary-2),var(--cb-primary) 40%,var(--cb-primary-ink));box-shadow:inset 0 1px 0 rgba(255,255,255,.35)}
.cb-tip{background:var(--cb-pill);color:var(--cb-on-pill);box-shadow:var(--cb-shadow-pop)}
.cb-mesh i{position:absolute;border-radius:50%;filter:blur(60px);opacity:.95}
.cb-mesh i:nth-child(1){width:62vmax;height:62vmax;left:-18vmax;top:-24vmax;background:radial-gradient(closest-side,var(--cb-mesh-a),transparent);animation:cb-drift-a 26s ease-in-out infinite alternate}
.cb-mesh i:nth-child(2){width:70vmax;height:70vmax;right:-24vmax;bottom:-30vmax;background:radial-gradient(closest-side,var(--cb-mesh-b),transparent);animation:cb-drift-b 32s ease-in-out infinite alternate}
.cb-mesh i:nth-child(3){width:46vmax;height:46vmax;right:8vmax;top:-16vmax;background:radial-gradient(closest-side,var(--cb-mesh-c),transparent);animation:cb-drift-c 22s ease-in-out infinite alternate}
@keyframes cb-drift-a{to{transform:translate3d(8vmax,6vmax,0) scale(1.08)}}
@keyframes cb-drift-b{to{transform:translate3d(-7vmax,-5vmax,0) scale(1.1)}}
@keyframes cb-drift-c{to{transform:translate3d(-6vmax,7vmax,0) scale(.92)}}
.cb-dock-btn{position:relative;display:grid;place-items:center;width:44px;height:44px;border-radius:50%;opacity:.74;transition:opacity .2s,background-color .2s}
.cb-dock-btn:hover,.cb-dock-btn[aria-current="page"]{opacity:1;background:rgba(255,255,255,.13)}
.cb-dock-btn[aria-current="page"]::after{content:'';position:absolute;right:3px;top:50%;width:5px;height:5px;margin-top:-2.5px;border-radius:50%;background:var(--cb-mint)}
.cb-tipr{position:absolute;left:calc(100% + 14px);top:50%;translate:0 -50%;padding:6px 10px;border-radius:10px;background:var(--cb-float);color:var(--cb-text);box-shadow:var(--cb-shadow-pop);font-size:12.5px;font-weight:600;white-space:nowrap;pointer-events:none;opacity:0;transition:opacity .18s}
.cb-dock-btn:hover .cb-tipr{opacity:1}
.cb-scroll{scrollbar-width:thin;scrollbar-color:var(--cb-line-2) transparent}
.cb-noscroll{scrollbar-width:none}.cb-noscroll::-webkit-scrollbar{display:none}
.cb-row{transition:background-color .15s}.cb-row:hover{background:var(--cb-surface-2)}
::view-transition-old(root),::view-transition-new(root){animation:none;mix-blend-mode:normal}
`;

function Logo({ className = "" }: { className?: string }) {
  return (
    <svg viewBox="0 0 24 24" className={className} aria-hidden="true">
      <path d="M4.5 3.5h15v4.2h-4.6v4.4h-4.4v4.4H6.6v4h-2.1z" fill="currentColor" />
    </svg>
  );
}

function Count({ value, format, duration = 1.0, delay = 0 }: { value: number; format: (n: number) => string; duration?: number; delay?: number }) {
  const reduce = useReducedMotion();
  const mv = useMotionValue(0);
  const text = useTransform(mv, (v) => format(v));
  useEffect(() => {
    if (reduce) { mv.set(value); return; }
    const c = animate(mv, value, { duration, delay, ease: [0.33, 1, 0.68, 1] });
    return () => c.stop();
  }, [value, duration, delay, reduce, mv]);
  return <motion.span>{text}</motion.span>;
}

function InfoDot({ text }: { text: string }) {
  return (
    <span className="cb-faint inline-grid place-items-center rounded-full" title={text} aria-label={text}>
      <Info size={14} aria-hidden="true" />
    </span>
  );
}

function Segmented<T extends string>({ items, value, onChange, label, counts }: {
  items: { id: T; label: string }[]; value: T; onChange: (v: T) => void; label: string; counts?: Partial<Record<T, number>>;
}) {
  const i = Math.max(0, items.findIndex((x) => x.id === value));
  return (
    <div role="tablist" aria-label={label} className="cb-well relative inline-grid auto-cols-fr grid-flow-col rounded-full p-[3px]">
      <span className="pointer-events-none absolute inset-y-[3px] left-[3px]" style={{ width: `calc((100% - 6px) / ${items.length})` }} aria-hidden="true">
        <motion.span
          className="block h-full rounded-full bg-[var(--cb-glass-3)] shadow-[0_2px_8px_rgba(20,40,56,.1)] [.cb[data-theme=dark]_&]:bg-white/15"
          initial={false}
          animate={{ x: `${i * 100}%` }}
          transition={{ duration: 0.45, ease: EXPO }}
        />
      </span>
      {items.map((it) => {
        const on = it.id === value;
        const n = counts?.[it.id];
        return (
          <button
            key={it.id}
            type="button"
            role="tab"
            aria-selected={on}
            onClick={() => onChange(it.id)}
            className={`relative z-[1] inline-flex h-8 items-center justify-center gap-1.5 whitespace-nowrap rounded-full px-3.5 text-[12.5px] font-semibold transition-colors ${on ? "" : "cb-muted hover:text-[var(--cb-text)]"}`}
          >
            {it.label}
            {n !== undefined && (
              <span className={`min-w-5 rounded-full px-1.5 text-center text-[11px] font-semibold leading-[18px] ${on ? "bg-[var(--cb-primary-soft)] text-[var(--cb-primary-ink)]" : "cb-well cb-faint"}`}>{n}</span>
            )}
          </button>
        );
      })}
    </div>
  );
}

function PillTabs<T extends string>({ items, value, onSelect, label }: {
  items: { id: T; label: string; count?: number }[]; value: T; onSelect: (v: T) => void; label: string;
}) {
  const track = useRef<HTMLDivElement>(null);
  const l = useMotionValue(0);
  const r = useMotionValue(0);
  const t = useMotionValue(0);
  const b = useMotionValue(0);
  const op = useMotionValue(0);
  const clip = useTransform([l, r, t, b], ([a, c, d, e]) => `inset(${d}px ${c}px ${e}px ${a}px round 999px)`);
  const prev = useRef<[number, number] | null>(null);
  const reduce = useReducedMotion();

  const place = useCallback((animated: boolean) => {
    const box = track.current;
    if (!box) return;
    const el = box.querySelector<HTMLElement>(`[data-tab="${value}"]`);
    if (!el || !el.offsetWidth) return;
    const W = box.scrollWidth, H = box.offsetHeight;
    const L0 = el.offsetLeft, R0 = W - (el.offsetLeft + el.offsetWidth);
    t.set(el.offsetTop); b.set(H - (el.offsetTop + el.offsetHeight));
    const p = prev.current;
    prev.current = [L0, R0];
    if (!animated || reduce || !p) { l.set(L0); r.set(R0); animate(op, 1, { duration: 0 }); return; }
    const right = L0 > p[0];
    animate(l, L0, { duration: right ? 0.55 : 0.36, ease: right ? IN_OUT : BACK });
    animate(r, R0, { duration: right ? 0.36 : 0.55, ease: right ? BACK : IN_OUT });
  }, [value, reduce, l, r, t, b, op]);

  useLayoutEffect(() => { place(true); }, [place]);
  useEffect(() => {
    const box = track.current;
    if (!box) return;
    const ro = new ResizeObserver(() => place(false));
    ro.observe(box);
    return () => ro.disconnect();
  }, [place]);

  const renderRow = (copy: boolean) =>
    items.map((it) => {
      const inner = (
        <>
          {it.label}
          {it.count !== undefined && (
            <span className={`min-w-5 rounded-full px-1.5 text-center text-[11px] font-bold leading-4 ${copy ? "bg-white/20" : "cb-well"}`}>{it.count}</span>
          )}
        </>
      );
      const cls = "inline-flex items-center gap-1.5 whitespace-nowrap rounded-full px-4 py-2.5 text-[13.5px] font-semibold";
      return copy ? (
        <span key={it.id} className={cls}>{inner}</span>
      ) : (
        <button key={it.id} type="button" data-tab={it.id} onClick={() => onSelect(it.id)} className={`${cls} relative z-[1] hover:bg-[var(--cb-well)]`}>
          {inner}
        </button>
      );
    });

  return (
    <nav aria-label={label} className="cb-noscroll min-w-0 max-w-full overflow-x-auto rounded-full bg-[var(--cb-glass)] shadow-[inset_0_0_0_1px_var(--cb-rim)]">
      <div ref={track} className="relative flex w-max gap-0.5 p-1">
        {renderRow(false)}
        <motion.span aria-hidden="true" className="pointer-events-none absolute inset-0 z-[2] flex gap-0.5 p-1 bg-[var(--cb-pill)] text-[var(--cb-on-pill)]" style={{ clipPath: clip, opacity: op }}>
          {renderRow(true)}
        </motion.span>
      </div>
    </nav>
  );
}

function RiseTitle({ text }: { text: string }) {
  return (
    <motion.h1 key={text} initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5, ease: EXPO }} className="text-[28px] font-semibold leading-[1.08] tracking-[-0.025em] lg:text-[34px]">
      {text}
    </motion.h1>
  );
}

const TICKS = 31;
const GAUGE_ARC = "M30 125 A90 90 0 0 1 210 125";
const TICK_LINES = Array.from({ length: TICKS }, (_, i) => {
  const a = Math.PI - (i / (TICKS - 1)) * Math.PI;
  const r1 = 104, r2 = i % 5 === 0 ? 113 : 109;
  return { x1: 120 + r1 * Math.cos(a), y1: 125 - r1 * Math.sin(a), x2: 120 + r2 * Math.cos(a), y2: 125 - r2 * Math.sin(a) };
});

function ModelGauge({ r2, rmse, modelName }: { r2: number; rmse: number; modelName: string }) {
  const id = useId().replace(/:/g, "");
  const score = Math.round(r2 * 100);
  const v = useMotionValue(0);
  useEffect(() => {
    const c = animate(v, score, { duration: 1.4, delay: 0.3, ease: IN_OUT });
    return () => c.stop();
  }, [score, v]);
  const len = useTransform(v, (x) => x / 100);
  const kx = useTransform(v, (x) => 120 + 90 * Math.cos(Math.PI - (x / 100) * Math.PI));
  const ky = useTransform(v, (x) => 125 - 90 * Math.sin(Math.PI - (x / 100) * Math.PI));
  const txt = useTransform(v, (x) => `${Math.round(x)}%`);
  const [lit, setLit] = useState(-1);
  useMotionValueEvent(v, "change", (x) => setLit(x > 0.5 ? Math.round((x / 100) * (TICKS - 1)) : -1));

  return (
    <div className="flex flex-col justify-between h-full">
      <header className="mb-2 flex items-center justify-between">
        <h2 className="flex items-center gap-1.5 text-[15px] font-semibold">
          Model accuracy (R²) <InfoDot text="Test R² score of the selected regression model on the 20% held-out set." />
        </h2>
      </header>
      <div className="relative mx-auto w-full max-w-[270px]">
        <svg viewBox="0 0 240 136" className="block h-auto w-full overflow-visible" role="img" aria-label={`Model R² ${score}%`}>
          <defs>
            <linearGradient id={`${id}g`} x1="0" x2="1" y1="0" y2="0">
              <stop offset="0" style={{ stopColor: "var(--cb-c2)" }} />
              <stop offset=".6" style={{ stopColor: "var(--cb-c1)" }} />
              <stop offset="1" style={{ stopColor: "var(--cb-c4)" }} />
            </linearGradient>
          </defs>
          {TICK_LINES.map((t, i) => (
            <line key={i} x1={t.x1} y1={t.y1} x2={t.x2} y2={t.y2} stroke="var(--cb-primary)" strokeWidth={2} strokeLinecap="round" style={{ opacity: i <= lit ? 0.85 : 0.16 }} />
          ))}
          <path d={GAUGE_ARC} fill="none" stroke="var(--cb-well)" strokeWidth={16} strokeLinecap="round" />
          <motion.path d={GAUGE_ARC} fill="none" stroke={`url(#${id}g)`} strokeWidth={16} strokeLinecap="round" style={{ pathLength: len }} />
          <motion.circle r={10} cx={kx} cy={ky} fill="var(--cb-surface)" stroke="var(--cb-primary)" strokeWidth={3} />
          <motion.circle r={4} cx={kx} cy={ky} fill="var(--cb-primary)" />
        </svg>
        <div className="absolute inset-x-0 bottom-0 grid justify-items-center">
          <motion.b className="text-[32px] font-semibold leading-none tracking-[-0.03em]">{txt}</motion.b>
          <small className="cb-faint text-xs mt-1">RMSE ±{rmse.toFixed(1)} pts</small>
        </div>
      </div>
      <div className="mt-4 grid gap-1">
        <h3 className="text-sm font-semibold">{modelName}</h3>
        <p className="cb-muted text-[12.5px]">Trained on attendance, study hours, assignments, and previous score without target leakage.</p>
      </div>
    </div>
  );
}

function AttendanceBandChart({ bands }: { bands: AttendanceBand[] }) {
  const [active, setActive] = useState(Math.max(0, bands.length - 1));
  const current = bands[active];
  return (
    <>
      <header className="mb-3.5 flex flex-wrap items-center justify-between gap-2">
        <h2 className="flex items-center gap-1.5 text-[15px] font-semibold">
          Final score by attendance band <InfoDot text="Average final exam score and pass rate grouped by attendance percentage." />
        </h2>
        {current && (
          <span className="cb-faint text-[12.5px]">
            {current["Attendance Band"]}: <b className="text-[var(--cb-text)]">{current["Average Final Score (%)"].toFixed(1)}%</b> avg ({current.Students} students)
          </span>
        )}
      </header>
      <div className="grid grid-cols-4 items-end gap-4 pt-6 h-[220px]">
        {bands.map((b, i) => {
          const score = b["Average Final Score (%)"];
          const isHot = i === active;
          return (
            <button
              key={b["Attendance Band"]}
              type="button"
              onMouseEnter={() => setActive(i)}
              onClick={() => setActive(i)}
              className="group flex h-full flex-col items-center justify-end gap-2 focus:outline-none"
            >
              <span className="text-xs font-semibold text-[var(--cb-text)]">{score.toFixed(1)}%</span>
              <div className="cb-well relative h-[150px] w-full max-w-[54px] overflow-hidden rounded-2xl">
                <motion.div
                  className={`absolute inset-x-0 bottom-0 rounded-2xl ${isHot ? "cb-lens" : "cb-hatch"}`}
                  initial={{ height: "0%" }}
                  animate={{ height: `${Math.min(100, score)}%` }}
                  transition={{ duration: 0.8, ease: EXPO, delay: i * 0.08 }}
                />
              </div>
              <span className={`text-xs ${isHot ? "font-semibold text-[var(--cb-text)]" : "cb-faint"}`}>{b["Attendance Band"]}</span>
            </button>
          );
        })}
      </div>
    </>
  );
}

function StudyAttendanceHeatmap({ students }: { students: StudentRecord[] }) {
  const attBands = ["<60%", "60-74%", "75-89%", "90-100%"];
  const studyBands = ["<2h", "2-3.5h", "3.5-5h", ">5h"];
  const grid = useMemo(() => {
    const counts = Array.from({ length: 4 }, () => Array(4).fill(0));
    const sums = Array.from({ length: 4 }, () => Array(4).fill(0));
    for (const s of students) {
      const r = s.attendance < 60 ? 0 : s.attendance < 75 ? 1 : s.attendance < 90 ? 2 : 3;
      const c = s.study_hours < 2 ? 0 : s.study_hours < 3.5 ? 1 : s.study_hours < 5 ? 2 : 3;
      counts[r][c] += 1;
      sums[r][c] += s.final_score;
    }
    return counts.map((row, r) => row.map((cnt, c) => ({ cnt, avg: cnt > 0 ? sums[r][c] / cnt : 0 })));
  }, [students]);

  const maxCnt = Math.max(1, ...grid.flat().map((g) => g.cnt));
  const [hot, setHot] = useState<{ r: number; c: number } | null>(null);

  return (
    <div>
      <header className="mb-3.5 flex items-center justify-between">
        <h2 className="flex items-center gap-1.5 text-[15px] font-semibold">
          Attendance × study hours <InfoDot text="Student count and average final score across attendance and daily study brackets." />
        </h2>
        {hot && (
          <span className="cb-faint text-xs">
            {attBands[hot.r]} · {studyBands[hot.c]}: <b className="text-[var(--cb-text)]">{grid[hot.r][hot.c].cnt}</b> ({grid[hot.r][hot.c].avg.toFixed(1)}%)
          </span>
        )}
      </header>
      <div className="grid grid-cols-[72px_repeat(4,minmax(0,1fr))] items-center gap-2">
        <span />
        {studyBands.map((sb) => <span key={sb} className="cb-faint text-center text-[11px]">{sb}</span>)}
        {grid.map((row, r) => (
          <div key={attBands[r]} className="contents">
            <span className="cb-faint text-[11px]">{attBands[r]}</span>
            {row.map((cell, c) => {
              const lvl = cell.cnt === 0 ? 0 : Math.min(4, Math.max(1, Math.ceil((cell.cnt / maxCnt) * 4)));
              return (
                <div
                  key={c}
                  onMouseEnter={() => setHot({ r, c })}
                  onMouseLeave={() => setHot(null)}
                  className="grid h-10 place-items-center rounded-xl text-xs font-semibold transition-transform hover:scale-[1.03]"
                  style={{
                    background: `var(--cb-heat-${lvl})`,
                    color: lvl >= 3 ? "var(--cb-on-pill)" : "var(--cb-text)",
                  }}
                >
                  {cell.cnt}
                </div>
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
}

function CategoryDonut({ counts, total }: { counts: Record<string, number>; total: number }) {
  const cats = ["Excellent", "Good", "Average", "Needs Improvement"];
  const [focus, setFocus] = useState(-1);
  let acc = 0;
  const segs = cats.map((label) => {
    const val = counts[label] ?? 0;
    const len = total > 0 ? (val / total) * 100 : 0;
    const s = { label, val, start: acc, len };
    acc += len;
    return s;
  });
  const active = focus >= 0 ? segs[focus] : segs[1];

  return (
    <>
      <header className="mb-3.5 flex items-center">
        <h2 className="flex items-center gap-1.5 text-[15px] font-semibold">
          Performance categories <InfoDot text="Distribution across Excellent (>=85), Good (70-84), Average (50-69), and Needs Improvement (<50)." />
        </h2>
      </header>
      <div className="grid grid-cols-[minmax(0,1fr)_156px] items-center gap-4 max-sm:grid-cols-1">
        <ul className="m-0 grid list-none gap-1 p-0">
          {segs.map((s, i) => (
            <li key={s.label}>
              <button
                type="button"
                onMouseEnter={() => setFocus(i)}
                onMouseLeave={() => setFocus(-1)}
                className={`flex w-full items-center gap-2.5 rounded-lg px-2 py-1.5 text-left transition-opacity hover:bg-[var(--cb-well)] ${focus >= 0 && focus !== i ? "opacity-45" : ""}`}
              >
                <i className="h-2.5 w-2.5 flex-none rounded-[3px]" style={{ background: `var(--cb-c${i + 1})` }} />
                <span className="cb-muted flex-1 text-[12.5px]">{s.label}</span>
                <b className="text-[12.5px] font-semibold">{s.val}</b>
              </button>
            </li>
          ))}
        </ul>
        <div className="relative aspect-square w-[156px] justify-self-center">
          <svg viewBox="0 0 160 160" className="block h-full w-full overflow-visible">
            <circle cx="80" cy="80" r="62" fill="none" stroke="var(--cb-well)" strokeWidth={20} />
            {segs.map((s, i) => (
              <motion.circle
                key={s.label}
                cx="80"
                cy="80"
                r="62"
                fill="none"
                strokeWidth={20}
                stroke={`var(--cb-c${i + 1})`}
                onMouseEnter={() => setFocus(i)}
                onMouseLeave={() => setFocus(-1)}
                initial={{ pathLength: 0, rotate: -90 }}
                animate={{
                  pathLength: Math.max(0, s.len - 1.4) / 100,
                  rotate: -90 + (s.start + 0.7) * 3.6,
                  opacity: focus < 0 || focus === i ? 1 : 0.35,
                }}
                transition={{ duration: 0.9, ease: IN_OUT, delay: i * 0.12 }}
                style={{ originX: "50%", originY: "50%" }}
              />
            ))}
          </svg>
          <div className="pointer-events-none absolute inset-0 grid place-content-center text-center">
            <b className="text-[22px] font-semibold leading-none">{total > 0 ? `${Math.round(((active?.val ?? 0) / total) * 100)}%` : "0%"}</b>
            <small className="cb-faint text-[11px] mt-1">{active?.label}</small>
          </div>
        </div>
      </div>
    </>
  );
}

type View = "overview" | "students" | "subjects" | "predict" | "models" | "reports" | "settings";

function SidebarBrand({ name }: { name: string }) {
  const { collapsed } = useSidebar();
  return (
    <div className="flex min-w-0 items-center gap-2.5">
      <span className="grid h-7 w-7 flex-none place-items-center rounded-[8px] bg-[var(--cb-pill)] text-[var(--cb-on-pill)]">
        <Logo className="h-4 w-4" />
      </span>
      {!collapsed && (
        <span className="truncate text-[13.5px] font-bold tracking-[-0.01em]">{name}</span>
      )}
    </div>
  );
}

function SidebarThemeFooter({
  theme,
  onToggleTheme,
  ownerName,
}: {
  theme: CorbelTheme;
  onToggleTheme: (el: HTMLElement | null) => void;
  ownerName: string;
}) {
  const { collapsed } = useSidebar();
  return (
    <div className="flex w-full items-center justify-between gap-2">
      <div className="flex min-w-0 items-center gap-2.5">
        <span className="cb-av h-7 w-7 text-[11px]" style={{ ["--h" as string]: "206" } as CSSProperties}>
          {initialsOf(ownerName)}
        </span>
        {!collapsed && (
          <div className="min-w-0">
            <p className="truncate text-xs font-semibold leading-tight">{ownerName}</p>
            <p className="cb-faint truncate text-[11px] leading-tight">Cohort 2026</p>
          </div>
        )}
      </div>
      {!collapsed && (
        <button
          type="button"
          onClick={(e) => onToggleTheme(e.currentTarget)}
          aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
          className="grid h-8 w-8 flex-none place-items-center rounded-lg hover:bg-[var(--cb-well)]"
        >
          {theme === "dark" ? <Sun size={16} /> : <Moon size={16} />}
        </button>
      )}
    </div>
  );
}

export default function CorbelDashboard({
  storeName = "Student Performance Predictor",
  ownerName = "Academic Analytics",
  palette: paletteProp = "ocean",
  theme: themeProp = "light",
  apiBase = process.env.NEXT_PUBLIC_API_BASE ?? "",
  className = "",
}: CorbelDashboardProps) {
  const reduce = useReducedMotion();
  const rootRef = useRef<HTMLDivElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const [theme, setTheme] = useState<CorbelTheme>(themeProp);
  const [palette, setPalette] = useState<CorbelPalette>(paletteProp);
  const [view, setView] = useState<View>("overview");
  const [data, setData] = useState<OverviewData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [toasts, setToasts] = useState<{ id: number; text: string }[]>([]);

  // Sidebar cohort filters
  const [minAtt, setMinAtt] = useState(0);
  const [minStudy, setMinStudy] = useState(0);

  // Students tab state
  const [catFilter, setCatFilter] = useState<string>("All");
  const [query, setQuery] = useState("");
  const [selectedStudent, setSelectedStudent] = useState<StudentRecord | null>(null);

  // Predict tab state
  const [att, setAtt] = useState(82);
  const [study, setStudy] = useState(4.0);
  const [assign, setAssign] = useState(75);
  const [prevScore, setPrevScore] = useState(72);
  const [prediction, setPrediction] = useState<PredictResult | null>(null);
  const [sensitivity, setSensitivity] = useState<{ att10: number; study1: number } | null>(null);

  const toast = useCallback((text: string) => {
    const id = Date.now() + Math.random();
    setToasts((t) => [...t.slice(-2), { id, text }]);
    window.setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), 3000);
  }, []);

  const fetchOverview = useCallback(async () => {
    try {
      const res = await fetch(`${apiBase}/api/overview`);
      if (!res.ok) throw new Error(`API error (${res.status})`);
      const json: OverviewData = await res.json();
      setData(json);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not reach backend API.");
    }
  }, [apiBase]);

  useEffect(() => { fetchOverview(); }, [fetchOverview]);

  const runPrediction = useCallback(async () => {
    try {
      const postPred = async (a: number, s: number) => {
        const res = await fetch(`${apiBase}/api/predict`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            attendance: Math.min(100, a),
            study_hours: Math.min(24, s),
            assignment_avg: assign,
            previous_score: prevScore,
          }),
        });
        if (!res.ok) throw new Error("Prediction request failed");
        return (await res.json()) as PredictResult;
      };

      const [base, plusAtt, plusStudy] = await Promise.all([
        postPred(att, study),
        postPred(att + 10, study),
        postPred(att, study + 1),
      ]);
      setPrediction(base);
      setSensitivity({
        att10: +(plusAtt.predicted_score - base.predicted_score).toFixed(1),
        study1: +(plusStudy.predicted_score - base.predicted_score).toFixed(1),
      });
    } catch (err) {
      toast(err instanceof Error ? err.message : "Prediction failed");
    }
  }, [apiBase, att, study, assign, prevScore, toast]);

  useEffect(() => {
    if (view === "predict" && !prediction) runPrediction();
  }, [view, prediction, runPrediction]);

  const handleUpload = async (file: File) => {
    const form = new FormData();
    form.append("file", file);
    try {
      const res = await fetch(`${apiBase}/api/upload`, { method: "POST", body: form });
      const json = await res.json();
      if (!res.ok) throw new Error(json.detail || "Upload validation failed");
      setData(json);
      toast(`Loaded ${file.name} (${json.kpis.total_students} students)`);
    } catch (err) {
      toast(err instanceof Error ? err.message : "Upload failed");
    }
  };

  const toggleTheme = (btn: HTMLElement | null) => {
    const next: CorbelTheme = theme === "dark" ? "light" : "dark";
    const flip = () => { if (rootRef.current) rootRef.current.dataset.theme = next; setTheme(next); };
    const doc = document as Document & { startViewTransition?: (cb: () => void) => { ready: Promise<void> } };
    if (!doc.startViewTransition || reduce || !btn) { flip(); return; }
    const r = btn.getBoundingClientRect();
    const x = r.left + r.width / 2, y = r.top + r.height / 2;
    const end = Math.hypot(Math.max(x, window.innerWidth - x), Math.max(y, window.innerHeight - y));
    doc.startViewTransition(flip).ready.then(() => {
      document.documentElement.animate(
        { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${end}px at ${x}px ${y}px)`] },
        { duration: 600, easing: "cubic-bezier(.65,0,.35,1)", pseudoElement: "::view-transition-new(root)" },
      );
    }).catch(() => {});
  };

  const primaryTabs: { id: View; label: string; icon: ReactNode; count?: number }[] = [
    { id: "overview", label: "Overview", icon: <LayoutGrid size={17} /> },
    { id: "students", label: "Students", icon: <Users size={17} />, count: data?.kpis.total_students },
    { id: "subjects", label: "Subjects", icon: <BookOpen size={17} /> },
    { id: "predict", label: "Predict", icon: <SlidersHorizontal size={17} /> },
    { id: "models", label: "Models", icon: <ChartColumn size={17} /> },
  ];

  const toolItems: { id: View; label: string; icon: ReactNode }[] = [
    { id: "reports", label: "Reports", icon: <FileText size={17} /> },
    { id: "settings", label: "Appearance & Data", icon: <Settings size={17} /> },
  ];

  const cohortStudents = useMemo(() => {
    if (!data) return [];
    return data.students.filter((s) => s.attendance >= minAtt && s.study_hours >= minStudy);
  }, [data, minAtt, minStudy]);

  const cohortKpis = useMemo<Kpis>(() => {
    const n = cohortStudents.length;
    if (n === 0) return { total_students: 0, avg_final_score: 0, avg_attendance: 0, pass_rate: 0 };
    const sumScore = cohortStudents.reduce((a, s) => a + s.final_score, 0);
    const sumAtt = cohortStudents.reduce((a, s) => a + s.attendance, 0);
    const passed = cohortStudents.filter((s) => s.final_score >= 50).length;
    return {
      total_students: n,
      avg_final_score: +(sumScore / n).toFixed(1),
      avg_attendance: +(sumAtt / n).toFixed(1),
      pass_rate: +((passed / n) * 100).toFixed(1),
    };
  }, [cohortStudents]);

  const cohortCategoryCounts = useMemo(() => {
    const counts: Record<string, number> = { Excellent: 0, Good: 0, Average: 0, "Needs Improvement": 0 };
    for (const s of cohortStudents) {
      counts[s.performance_category] = (counts[s.performance_category] ?? 0) + 1;
    }
    return counts;
  }, [cohortStudents]);

  const cohortBands = useMemo<AttendanceBand[]>(() => {
    const defs = [
      { label: "Below 60%", test: (a: number) => a < 60 },
      { label: "60-74%", test: (a: number) => a >= 60 && a < 75 },
      { label: "75-89%", test: (a: number) => a >= 75 && a < 90 },
      { label: "90-100%", test: (a: number) => a >= 90 },
    ];
    return defs.map((d) => {
      const grp = cohortStudents.filter((s) => d.test(s.attendance));
      const cnt = grp.length;
      return {
        "Attendance Band": d.label,
        Students: cnt,
        "Average Final Score (%)": cnt ? +(grp.reduce((a, s) => a + s.final_score, 0) / cnt).toFixed(1) : 0,
        "Average Study Hours / Day": cnt ? +(grp.reduce((a, s) => a + s.study_hours, 0) / cnt).toFixed(1) : 0,
        "Pass Rate (%)": cnt ? +((grp.filter((s) => s.final_score >= 50).length / cnt) * 100).toFixed(1) : 0,
      };
    });
  }, [cohortStudents]);

  const filteredStudents = useMemo(() => {
    return cohortStudents.filter((s) => {
      const catOk = catFilter === "All" || s.performance_category === catFilter;
      const q = query.trim().toLowerCase();
      const qOk = !q || s.student_id.toLowerCase().includes(q) || s.performance_category.toLowerCase().includes(q);
      return catOk && qOk;
    });
  }, [cohortStudents, catFilter, query]);

  const titles: Record<View, string> = {
    overview: "Cohort overview",
    students: "Student explorer",
    subjects: "Subject analysis",
    predict: "Predict final score",
    models: "Model performance",
    reports: "Reports & exports",
    settings: "Appearance & data",
  };

  return (
    <MotionConfig reducedMotion="user">
      <div ref={rootRef} data-theme={theme} data-palette={palette} className={`cb relative isolate min-h-screen w-full overflow-x-clip ${className}`}>
        <style>{STYLE}</style>
        <div className="cb-mesh pointer-events-none fixed inset-0 -z-10 overflow-hidden" aria-hidden="true"><i /><i /><i /></div>

        <input
          ref={fileRef}
          type="file"
          accept=".csv"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) handleUpload(f);
            e.target.value = "";
          }}
        />

        <div className="relative mx-auto flex h-screen w-full max-w-[100rem] overflow-hidden">
          {/* Real Collapsible Sidebar (@/components/ui/sidebar) */}
          <div className="hidden h-full lg:block">
            <Sidebar
              variant="collapsible"
              width={244}
              collapsedWidth={64}
              aria-label="Main navigation"
              className="bg-[var(--cb-glass)] backdrop-blur-md"
            >
              <SidebarHeader>
                <SidebarBrand name="Student Predictor" />
                <SidebarToggle className="ml-auto" />
              </SidebarHeader>
              <SidebarNav>
                <SidebarSection label="Analytics">
                  {primaryTabs.map((item) => (
                    <SidebarItem
                      key={item.id}
                      icon={item.icon}
                      active={view === item.id}
                      badge={
                        item.count !== undefined ? (
                          <span className="rounded-md bg-[var(--cb-well)] px-1.5 py-0.5 text-[10.5px] font-semibold tabular-nums">
                            {item.count}
                          </span>
                        ) : undefined
                      }
                      onClick={() => setView(item.id)}
                    >
                      {item.label}
                    </SidebarItem>
                  ))}
                </SidebarSection>
                <SidebarSection label="Tools">
                  {toolItems.map((item) => (
                    <SidebarItem
                      key={item.id}
                      icon={item.icon}
                      active={view === item.id}
                      onClick={() => setView(item.id)}
                    >
                      {item.label}
                    </SidebarItem>
                  ))}
                  <SidebarNested
                    icon={<SlidersHorizontal size={17} />}
                    label="Cohort Filters"
                    defaultOpen={false}
                    active={minAtt > 0 || minStudy > 0}
                  >
                    <div className="grid gap-2.5 px-2 py-2 text-xs">
                      <label className="grid gap-1">
                        <span className="flex justify-between cb-muted">
                          <span>Min Attendance</span>
                          <b>{minAtt}%</b>
                        </span>
                        <input
                          type="range"
                          min={0}
                          max={95}
                          step={5}
                          value={minAtt}
                          onChange={(e) => setMinAtt(Number(e.target.value))}
                          className="w-full accent-[var(--cb-primary)]"
                        />
                      </label>
                      <label className="grid gap-1">
                        <span className="flex justify-between cb-muted">
                          <span>Min Study Hrs</span>
                          <b>{minStudy}h</b>
                        </span>
                        <input
                          type="range"
                          min={0}
                          max={8}
                          step={0.5}
                          value={minStudy}
                          onChange={(e) => setMinStudy(Number(e.target.value))}
                          className="w-full accent-[var(--cb-primary)]"
                        />
                      </label>
                      {(minAtt > 0 || minStudy > 0) && (
                        <button
                          type="button"
                          onClick={() => { setMinAtt(0); setMinStudy(0); }}
                          className="rounded-md bg-[var(--cb-well)] px-2 py-1 text-[11px] font-semibold hover:bg-[var(--cb-line)]"
                        >
                          Reset ({cohortKpis.total_students} shown)
                        </button>
                      )}
                    </div>
                  </SidebarNested>
                </SidebarSection>
              </SidebarNav>
              <SidebarFooter>
                <SidebarThemeFooter
                  theme={theme}
                  onToggleTheme={toggleTheme}
                  ownerName={ownerName}
                />
              </SidebarFooter>
            </Sidebar>
          </div>

          <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
            {/* Top Bar */}
            <header className="grid grid-cols-[minmax(0,1fr)_auto] items-center gap-4 px-4 pb-3 pt-4 sm:px-6 lg:grid-cols-[auto_1fr_auto] lg:pb-4 lg:pt-5">
              <div className="grid min-w-0 leading-[1.2]">
                <b className="truncate text-[17px] font-bold tracking-[-0.02em]">{storeName}</b>
                <small className="cb-muted whitespace-nowrap text-xs">{data?.source_label ?? "Connecting..."}</small>
              </div>

              <div className="hidden justify-self-center lg:block">
                <PillTabs<View> label="Quick switcher" items={primaryTabs} value={primaryTabs.some((t) => t.id === view) ? view : "overview"} onSelect={setView} />
              </div>

              <div className="flex items-center gap-2.5 justify-self-end">
                <button type="button" onClick={() => fileRef.current?.click()} className="cb-btn">
                  <Upload size={15} /> Upload CSV
                </button>
                <button
                  type="button"
                  onClick={(e) => toggleTheme(e.currentTarget)}
                  aria-label="Toggle theme"
                  className="cb-btn h-10 w-10 p-0 lg:hidden"
                >
                  {theme === "dark" ? <Sun size={16} /> : <Moon size={16} />}
                </button>
              </div>
            </header>

            {/* Main Content */}
            <main className="cb-scroll min-w-0 flex-1 overflow-y-auto px-4 pb-24 sm:px-6 lg:pb-10">
            <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
              <RiseTitle text={titles[view]} />
              <div className="flex items-center gap-2 lg:hidden overflow-x-auto">
                {primaryTabs.map((t) => (
                  <button key={t.id} type="button" onClick={() => setView(t.id)} className={`cb-btn h-8 px-3 text-xs ${view === t.id ? "cb-btn-ink" : ""}`}>
                    {t.label}
                  </button>
                ))}
              </div>
              {data && (
                <div className="inline-flex h-[34px] items-center gap-2 rounded-full bg-[var(--cb-mint)] px-3.5 text-[13px] font-semibold text-[#14202a]">
                  <Clock size={14} /> {data.metrics.best_model} · R² {(data.metrics.best_test_r2 * 100).toFixed(1)}%
                </div>
              )}
            </div>

            {error && (
              <div className="cb-pane p-6 text-center">
                <p className="font-semibold text-[var(--cb-down)]">{error}</p>
                <p className="cb-muted mt-1 text-sm">Ensure the FastAPI server is running on {apiBase}.</p>
                <button type="button" onClick={fetchOverview} className="cb-btn cb-btn-ink mt-4">Retry</button>
              </div>
            )}

            {data && (
              <AnimatePresence mode="wait">
                <motion.div key={view} initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -6 }} transition={{ duration: 0.35, ease: EXPO }}>
                  {view === "overview" && (
                    <div className="grid grid-cols-12 gap-4">
                      <section className="col-span-12 grid grid-cols-2 gap-4 xl:grid-cols-4">
                        <article className="cb-tile cb-sky grid gap-2 px-5 py-4">
                          <h2 className="cb-muted text-[12.5px] font-semibold">Total students</h2>
                          <p className="text-[28px] font-semibold"><Count value={cohortKpis.total_students} format={num} /></p>
                          <button type="button" onClick={() => setView("students")} className="cb-muted text-left text-xs font-semibold underline">Explore records</button>
                        </article>
                        <article className="cb-tile cb-mint grid gap-2 px-5 py-4">
                          <h2 className="cb-muted text-[12.5px] font-semibold">Average final score</h2>
                          <p className="text-[28px] font-semibold"><Count value={cohortKpis.avg_final_score} format={dec1} /></p>
                          <button type="button" onClick={() => setView("predict")} className="cb-muted text-left text-xs font-semibold underline">Predict score</button>
                        </article>
                        <article className="cb-tile cb-lemon grid gap-2 px-5 py-4">
                          <h2 className="cb-muted text-[12.5px] font-semibold">Average attendance</h2>
                          <p className="text-[28px] font-semibold"><Count value={cohortKpis.avg_attendance} format={dec1} /></p>
                          <button type="button" onClick={() => setView("subjects")} className="cb-muted text-left text-xs font-semibold underline">View subjects</button>
                        </article>
                        <article className="cb-tile cb-coral grid gap-2 px-5 py-4">
                          <h2 className="cb-muted text-[12.5px] font-semibold">Pass rate (&gt;=50%)</h2>
                          <p className="text-[28px] font-semibold"><Count value={cohortKpis.pass_rate} format={dec1} /></p>
                          <button type="button" onClick={() => setView("models")} className="cb-muted text-left text-xs font-semibold underline">Model metrics</button>
                        </article>
                      </section>

                      <section className="cb-ocean col-span-12 p-5 xl:col-span-4">
                        <ModelGauge r2={data.metrics.best_test_r2} rmse={data.metrics.best_test_rmse} modelName={data.metrics.best_model} />
                      </section>

                      <section className="cb-pane col-span-12 p-5 xl:col-span-8">
                        <AttendanceBandChart bands={cohortBands} />
                      </section>

                      <section className="cb-pane col-span-12 p-5 xl:col-span-7">
                        <StudyAttendanceHeatmap students={cohortStudents} />
                      </section>

                      <section className="cb-pane col-span-12 p-5 xl:col-span-5">
                        <CategoryDonut counts={cohortCategoryCounts} total={cohortKpis.total_students} />
                      </section>
                    </div>
                  )}

                  {view === "students" && (
                    <div className="flex flex-col gap-4">
                      <div className="flex flex-wrap items-center justify-between gap-3">
                        <Segmented
                          label="Performance category"
                          value={catFilter}
                          onChange={setCatFilter}
                          items={[
                            { id: "All", label: "All" },
                            { id: "Excellent", label: "Excellent" },
                            { id: "Good", label: "Good" },
                            { id: "Average", label: "Average" },
                            { id: "Needs Improvement", label: "Needs Improvement" },
                          ]}
                          counts={{ All: cohortKpis.total_students, ...cohortCategoryCounts }}
                        />
                        <label className="relative min-w-[220px]">
                          <Search size={15} className="cb-faint pointer-events-none absolute left-3.5 top-1/2 -translate-y-1/2" />
                          <input className="cb-input rounded-full pl-9" placeholder="Search Student ID or category" value={query} onChange={(e) => setQuery(e.target.value)} />
                        </label>
                      </div>

                      <div className="cb-pane overflow-hidden">
                        <div className="cb-scroll max-h-[540px] overflow-auto">
                          <table className="w-full border-collapse text-[13.5px]">
                            <thead className="sticky top-0 bg-[var(--cb-surface)]">
                              <tr className="cb-muted text-left text-xs border-b border-[var(--cb-line)]">
                                <th className="py-3 pl-5 pr-3">Student ID</th>
                                <th className="px-3 py-3 text-right">Attendance</th>
                                <th className="px-3 py-3 text-right">Study Hrs</th>
                                <th className="px-3 py-3 text-right">Assignments</th>
                                <th className="px-3 py-3 text-right">Previous</th>
                                <th className="px-3 py-3 text-right">Final Score</th>
                                <th className="py-3 pl-3 pr-5">Category</th>
                              </tr>
                            </thead>
                            <tbody>
                              {filteredStudents.slice(0, 120).map((s) => (
                                <tr key={s.student_id} onClick={() => setSelectedStudent(s)} className="cb-row cursor-pointer border-b border-[var(--cb-line)]">
                                  <td className="py-2.5 pl-5 pr-3 font-semibold">{s.student_id}</td>
                                  <td className="px-3 py-2.5 text-right">{s.attendance.toFixed(1)}%</td>
                                  <td className="px-3 py-2.5 text-right">{s.study_hours.toFixed(1)}</td>
                                  <td className="px-3 py-2.5 text-right">{s.assignment_avg.toFixed(1)}%</td>
                                  <td className="px-3 py-2.5 text-right">{s.previous_score.toFixed(1)}%</td>
                                  <td className="px-3 py-2.5 text-right font-semibold">{s.final_score.toFixed(1)}%</td>
                                  <td className="py-2.5 pl-3 pr-5">{s.performance_category}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    </div>
                  )}

                  {view === "subjects" && (
                    <div className="grid grid-cols-12 gap-4">
                      <section className="cb-pane col-span-12 p-5 xl:col-span-6">
                        <h2 className="mb-4 text-[15px] font-semibold">Subject comparison</h2>
                        <div className="grid gap-4">
                          {data.subjects.map((sub) => (
                            <div key={sub.Subject} className="grid gap-1.5">
                              <div className="flex justify-between text-sm">
                                <span className="font-semibold">{sub.Subject}</span>
                                <span className="cb-muted">{sub["Mean (%)"].toFixed(1)}% mean · {sub["Pass Rate (%)"].toFixed(1)}% pass</span>
                              </div>
                              <div className="cb-well h-3 overflow-hidden rounded-full">
                                <motion.div className="h-full rounded-full bg-[var(--cb-primary)]" initial={{ width: 0 }} animate={{ width: `${sub["Mean (%)"]}%` }} transition={{ duration: 0.7, ease: EXPO }} />
                              </div>
                            </div>
                          ))}
                        </div>
                      </section>

                      <section className="cb-pane col-span-12 p-5 xl:col-span-6">
                        <h2 className="mb-4 text-[15px] font-semibold">Feature correlation matrix (Pearson r)</h2>
                        <div className="overflow-x-auto">
                          <table className="w-full text-xs">
                            <thead>
                              <tr>
                                <th className="p-2 text-left" />
                                {data.correlation.labels.map((l) => <th key={l} className="p-2 text-center font-semibold">{l.replace(" (%)", "")}</th>)}
                              </tr>
                            </thead>
                            <tbody>
                              {data.correlation.matrix.map((row, r) => (
                                <tr key={data.correlation.labels[r]}>
                                  <td className="p-2 font-semibold">{data.correlation.labels[r]}</td>
                                  {row.map((val, c) => (
                                    <td key={c} className="p-2 text-center rounded" style={{ background: `color-mix(in srgb, var(--cb-primary) ${Math.round(val * 35)}%, transparent)` }}>
                                      {val.toFixed(2)}
                                    </td>
                                  ))}
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </section>
                    </div>
                  )}

                  {view === "predict" && (
                    <div className="grid grid-cols-12 gap-4">
                      <section className="cb-pane col-span-12 grid gap-4 p-6 xl:col-span-7">
                        <h2 className="text-[16px] font-semibold">Student habit inputs</h2>
                        {[
                          { label: "Attendance (%)", val: att, set: setAtt, min: 0, max: 100, step: 1 },
                          { label: "Study hours per day", val: study, set: setStudy, min: 0, max: 24, step: 0.5 },
                          { label: "Assignment average (%)", val: assign, set: setAssign, min: 0, max: 100, step: 1 },
                          { label: "Previous score (%)", val: prevScore, set: setPrevScore, min: 0, max: 100, step: 1 },
                        ].map((f) => (
                          <label key={f.label} className="grid gap-1.5">
                            <div className="flex justify-between text-sm">
                              <span className="font-semibold">{f.label}</span>
                              <span className="font-bold text-[var(--cb-primary-ink)]">{f.val}</span>
                            </div>
                            <input type="range" min={f.min} max={f.max} step={f.step} value={f.val} onChange={(e) => f.set(Number(e.target.value))} className="w-full accent-[var(--cb-primary)]" />
                          </label>
                        ))}
                        <button type="button" onClick={runPrediction} className="cb-btn cb-btn-ink mt-2 justify-self-start">
                          <Sparkles size={15} /> Calculate prediction
                        </button>
                      </section>

                      <section className="cb-ocean col-span-12 flex flex-col justify-between p-6 xl:col-span-5">
                        <div>
                          <p className="cb-muted text-xs font-semibold uppercase tracking-wider">Predicted final score</p>
                          <p className="mt-2 text-[48px] font-semibold leading-none">{prediction ? `${prediction.predicted_score.toFixed(1)}%` : "—"}</p>
                          {prediction && (
                            <div className="mt-4 grid gap-2 text-sm">
                              <p><b>Performance category:</b> {prediction.category}</p>
                              <p><b>Estimated range:</b> {prediction.range_low.toFixed(1)}% to {prediction.range_high.toFixed(1)}% (RMSE ±{prediction.rmse.toFixed(1)})</p>
                            </div>
                          )}
                          {sensitivity && (
                            <div className="mt-4 flex flex-wrap gap-2">
                              <span className="rounded-full bg-white/15 px-3 py-1 text-xs font-semibold">
                                +10% Attendance: {sensitivity.att10 >= 0 ? "+" : ""}{sensitivity.att10} pts
                              </span>
                              <span className="rounded-full bg-white/15 px-3 py-1 text-xs font-semibold">
                                +1 hr/day Study: {sensitivity.study1 >= 0 ? "+" : ""}{sensitivity.study1} pts
                              </span>
                            </div>
                          )}
                        </div>
                        <p className="cb-muted mt-6 border-t border-[var(--cb-line)] pt-3 text-xs">{data.disclaimer}</p>
                      </section>
                    </div>
                  )}

                  {view === "models" && (
                    <div className="grid grid-cols-12 gap-4">
                      <section className="cb-pane col-span-12 overflow-hidden p-5">
                        <h2 className="mb-3 text-[16px] font-semibold">Cross-validation & test evaluation ({data.metrics.best_model} selected)</h2>
                        <div className="overflow-x-auto">
                          <table className="w-full text-sm">
                            <thead>
                              <tr className="cb-muted border-b border-[var(--cb-line)] text-left text-xs">
                                <th className="py-2.5 pr-4">Model</th>
                                <th className="px-3 py-2.5 text-right">5-Fold CV R²</th>
                                <th className="px-3 py-2.5 text-right">5-Fold CV RMSE</th>
                                <th className="px-3 py-2.5 text-right">Test MAE</th>
                                <th className="px-3 py-2.5 text-right">Test RMSE</th>
                                <th className="pl-3 py-2.5 text-right">Test R²</th>
                              </tr>
                            </thead>
                            <tbody>
                              {data.metrics.models.map((m) => (
                                <tr key={m.model_name} className="border-b border-[var(--cb-line)] last:border-b-0">
                                  <td className="py-3 pr-4 font-semibold">{m.model_name}</td>
                                  <td className="px-3 py-3 text-right">{m.cv_r2_mean.toFixed(4)}</td>
                                  <td className="px-3 py-3 text-right">{m.cv_rmse_mean.toFixed(4)}</td>
                                  <td className="px-3 py-3 text-right">{m.test_mae.toFixed(4)}</td>
                                  <td className="px-3 py-3 text-right">{m.test_rmse.toFixed(4)}</td>
                                  <td className="pl-3 py-3 text-right font-semibold">{m.test_r2.toFixed(4)}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </section>

                      {data.metrics.test_actual && data.metrics.test_predicted && (
                        <section className="cb-pane col-span-12 p-5 xl:col-span-6">
                          <h2 className="mb-3 text-[15px] font-semibold">Predicted vs. actual scores (test set)</h2>
                          <svg viewBox="0 0 300 200" className="h-52 w-full">
                            <line x1="28" y1="176" x2="288" y2="16" stroke="var(--cb-line-2)" strokeDasharray="4 4" strokeWidth="1.5" />
                            {data.metrics.test_actual.map((act, idx) => {
                              const pr = data.metrics.test_predicted?.[idx] ?? act;
                              const cx = 28 + (Math.min(100, Math.max(0, act)) / 100) * 260;
                              const cy = 176 - (Math.min(100, Math.max(0, pr)) / 100) * 160;
                              return <circle key={idx} cx={cx} cy={cy} r={2.6} fill="var(--cb-primary)" opacity={0.65} />;
                            })}
                            <text x="158" y="195" textAnchor="middle" fontSize="10" fill="var(--cb-faint)">Actual Score (%)</text>
                          </svg>
                        </section>
                      )}

                      {data.metrics.test_predicted && data.metrics.test_residuals && (
                        <section className="cb-pane col-span-12 p-5 xl:col-span-6">
                          <h2 className="mb-3 text-[15px] font-semibold">Model residuals vs. predicted score</h2>
                          <svg viewBox="0 0 300 200" className="h-52 w-full">
                            <line x1="28" y1="96" x2="288" y2="96" stroke="var(--cb-line-2)" strokeDasharray="4 4" strokeWidth="1.5" />
                            {data.metrics.test_predicted.map((pr, idx) => {
                              const res = data.metrics.test_residuals?.[idx] ?? 0;
                              const cx = 28 + (Math.min(100, Math.max(0, pr)) / 100) * 260;
                              const cy = 96 - Math.max(-25, Math.min(25, res)) * 3.0;
                              return <circle key={idx} cx={cx} cy={cy} r={2.6} fill="var(--cb-c2)" opacity={0.7} />;
                            })}
                            <text x="158" y="195" textAnchor="middle" fontSize="10" fill="var(--cb-faint)">Predicted Score (%)</text>
                          </svg>
                        </section>
                      )}

                      <section className="cb-pane col-span-12 p-5">
                        <h2 className="mb-3 text-[16px] font-semibold">Feature importance</h2>
                        <div className="grid gap-3">
                          {Object.entries(data.metrics.feature_importance).map(([feat, imp]) => (
                            <div key={feat} className="grid gap-1">
                              <div className="flex justify-between text-sm">
                                <span className="font-semibold capitalize">{feat.replace("_", " ")}</span>
                                <span>{(imp * 100).toFixed(1)}%</span>
                              </div>
                              <div className="cb-well h-2.5 overflow-hidden rounded-full">
                                <motion.div className="h-full rounded-full bg-[var(--cb-primary)]" initial={{ width: 0 }} animate={{ width: `${imp * 100}%` }} transition={{ duration: 0.7, ease: EXPO }} />
                              </div>
                            </div>
                          ))}
                        </div>
                      </section>
                    </div>
                  )}

                  {view === "reports" && (
                    <div className="grid gap-4">
                      <div className="cb-pane flex flex-wrap items-center justify-between gap-4 p-6">
                        <div>
                          <h2 className="text-[17px] font-semibold">Export academic summary & predictions</h2>
                          <p className="cb-muted text-sm">Generated directly from the active cleaned cohort via ReportLab and scikit-learn.</p>
                        </div>
                        <div className="flex flex-wrap gap-2.5">
                          <a href={`${apiBase}/api/reports/pdf`} className="cb-btn cb-btn-ink"><Download size={15} /> Download PDF summary</a>
                          <a href={`${apiBase}/api/reports/csv`} className="cb-btn"><Download size={15} /> Download predictions CSV</a>
                          <a href={`${apiBase}/api/template`} className="cb-btn"><Download size={15} /> CSV upload template</a>
                        </div>
                      </div>
                      <div className="cb-pane overflow-hidden p-5">
                        <h3 className="mb-3 text-[15px] font-semibold">Batch prediction preview (first 10 students)</h3>
                        <div className="overflow-x-auto">
                          <table className="w-full text-xs">
                            <thead>
                              <tr className="cb-muted border-b border-[var(--cb-line)] text-left">
                                <th className="py-2 pr-3">Student ID</th>
                                <th className="px-2 py-2 text-right">Actual Score</th>
                                <th className="px-2 py-2 text-right">Predicted Score</th>
                                <th className="px-2 py-2 text-right">Estimated Range</th>
                                <th className="pl-2 py-2">Predicted Category</th>
                              </tr>
                            </thead>
                            <tbody>
                              {cohortStudents.slice(0, 10).map((s) => (
                                <tr key={s.student_id} className="border-b border-[var(--cb-line)] last:border-b-0">
                                  <td className="py-2 pr-3 font-semibold">{s.student_id}</td>
                                  <td className="px-2 py-2 text-right">{s.final_score.toFixed(1)}%</td>
                                  <td className="px-2 py-2 text-right font-semibold">{(s.predicted_score ?? s.final_score).toFixed(1)}%</td>
                                  <td className="px-2 py-2 text-right">{(s.range_low ?? 0).toFixed(1)}% – {(s.range_high ?? 100).toFixed(1)}%</td>
                                  <td className="pl-2 py-2">{s.predicted_category ?? s.performance_category}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                      <div className="cb-pane overflow-hidden p-5">
                        <h3 className="mb-3 text-[15px] font-semibold">Descriptive statistics</h3>
                        <div className="overflow-x-auto">
                          <table className="w-full text-xs">
                            <thead>
                              <tr className="cb-muted border-b border-[var(--cb-line)] text-left">
                                <th className="py-2 pr-3">Metric</th>
                                <th className="px-2 py-2 text-right">Count</th>
                                <th className="px-2 py-2 text-right">Mean</th>
                                <th className="px-2 py-2 text-right">Median</th>
                                <th className="px-2 py-2 text-right">Std Dev</th>
                                <th className="px-2 py-2 text-right">Q1</th>
                                <th className="pl-2 py-2 text-right">Q3</th>
                              </tr>
                            </thead>
                            <tbody>
                              {data.descriptive_stats.map((row) => (
                                <tr key={String(row.Metric)} className="border-b border-[var(--cb-line)] last:border-b-0">
                                  <td className="py-2 pr-3 font-semibold">{row.Metric}</td>
                                  <td className="px-2 py-2 text-right">{row.Count}</td>
                                  <td className="px-2 py-2 text-right">{row.Mean}</td>
                                  <td className="px-2 py-2 text-right">{row.Median}</td>
                                  <td className="px-2 py-2 text-right">{row["Std Dev"]}</td>
                                  <td className="px-2 py-2 text-right">{row["Q1 (25%)"]}</td>
                                  <td className="pl-2 py-2 text-right">{row["Q3 (75%)"]}</td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      </div>
                    </div>
                  )}

                  {view === "settings" && (
                    <div className="grid gap-4">
                      <div className="cb-pane grid gap-4 p-6">
                        <h2 className="text-[17px] font-semibold">Appearance</h2>
                        <div className="flex flex-wrap items-center justify-between gap-3">
                          <span className="font-semibold">Theme</span>
                          <Segmented label="Theme" value={theme} onChange={(t) => setTheme(t)} items={[{ id: "light", label: "Light" }, { id: "dark", label: "Dark" }]} />
                        </div>
                        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--cb-line)] pt-4">
                          <span className="font-semibold">Colour palette</span>
                          <Segmented
                            label="Palette"
                            value={palette}
                            onChange={(p) => setPalette(p)}
                            items={[
                              { id: "ocean", label: "Ocean" },
                              { id: "mono", label: "Mono" },
                              { id: "pastel", label: "Pastel" },
                              { id: "sage", label: "Sage" },
                            ]}
                          />
                        </div>
                      </div>
                      <div className="cb-pane grid gap-2 p-6">
                        <h2 className="text-[17px] font-semibold">Data cleaning summary</h2>
                        <p className="cb-muted text-sm">
                          Initial rows: <b>{data.cleaning_report.initial_rows}</b> · Duplicates removed: <b>{data.cleaning_report.duplicates_removed}</b> · Values imputed: <b>{data.cleaning_report.total_missing_imputed}</b> · IQR outliers flagged: <b>{data.cleaning_report.outliers_flagged}</b>
                        </p>
                      </div>
                    </div>
                  )}
                </motion.div>
              </AnimatePresence>
            )}

            {data && (
              <p className="cb-faint mt-6 text-xs">
                Data source: {data.source_label}. {data.disclaimer}
              </p>
            )}
          </main>
          </div>
        </div>

        {/* Student Details Side Sheet */}
        <AnimatePresence>
          {selectedStudent && (
            <div className="fixed inset-0 z-[70]">
              <motion.div className="absolute inset-0 bg-black/30 backdrop-blur-sm" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} onClick={() => setSelectedStudent(null)} />
              <motion.div
                className="cb-float absolute bottom-3 right-3 top-3 flex w-[min(420px,calc(100vw-24px))] flex-col rounded-[26px] p-6"
                initial={{ x: "105%" }}
                animate={{ x: 0 }}
                exit={{ x: "105%" }}
                transition={{ duration: 0.45, ease: EXPO }}
              >
                <div className="flex items-center justify-between border-b border-[var(--cb-line)] pb-4">
                  <h2 className="text-xl font-bold">{selectedStudent.student_id}</h2>
                  <button type="button" onClick={() => setSelectedStudent(null)} className="cb-btn h-9 w-9 p-0"><X size={16} /></button>
                </div>
                <div className="mt-4 grid gap-3 text-sm">
                  <div className="cb-well rounded-xl p-3.5">
                    <p className="cb-faint text-xs">Final score</p>
                    <p className="text-2xl font-bold">{selectedStudent.final_score.toFixed(1)}% · {selectedStudent.performance_category}</p>
                  </div>
                  <div className="grid grid-cols-2 gap-2.5">
                    <div className="cb-well rounded-xl p-3"><span className="cb-faint block text-xs">Attendance</span><b>{selectedStudent.attendance.toFixed(1)}%</b></div>
                    <div className="cb-well rounded-xl p-3"><span className="cb-faint block text-xs">Study hours</span><b>{selectedStudent.study_hours.toFixed(1)} hrs/day</b></div>
                    <div className="cb-well rounded-xl p-3"><span className="cb-faint block text-xs">Assignments</span><b>{selectedStudent.assignment_avg.toFixed(1)}%</b></div>
                    <div className="cb-well rounded-xl p-3"><span className="cb-faint block text-xs">Previous score</span><b>{selectedStudent.previous_score.toFixed(1)}%</b></div>
                  </div>
                  {selectedStudent.math_score !== undefined && (
                    <div className="mt-2 border-t border-[var(--cb-line)] pt-3">
                      <p className="mb-2 flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider cb-faint"><BookOpen size={13} /> Subject scores</p>
                      <div className="grid grid-cols-2 gap-2 text-xs">
                        <div>Mathematics: <b>{selectedStudent.math_score?.toFixed(1)}%</b></div>
                        <div>Science: <b>{selectedStudent.science_score?.toFixed(1)}%</b></div>
                        <div>Computer: <b>{selectedStudent.computer_score?.toFixed(1)}%</b></div>
                        <div>English: <b>{selectedStudent.english_score?.toFixed(1)}%</b></div>
                      </div>
                    </div>
                  )}
                </div>
              </motion.div>
            </div>
          )}
        </AnimatePresence>

        {/* Toasts */}
        <div className="pointer-events-none fixed inset-x-3 bottom-20 z-[90] grid justify-items-center gap-2 lg:bottom-5">
          <AnimatePresence>
            {toasts.map((t) => (
              <motion.div key={t.id} initial={{ opacity: 0, y: 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: 8 }} className="flex items-center gap-2 rounded-full bg-[var(--cb-pill)] px-4 py-2 text-xs font-semibold text-[var(--cb-on-pill)] shadow-lg">
                <Check size={14} /> {t.text}
              </motion.div>
            ))}
          </AnimatePresence>
        </div>
      </div>
    </MotionConfig>
  );
}
