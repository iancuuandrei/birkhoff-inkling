import React, { useMemo, useState } from "react";
import { FigureAblation } from "./components/FigureAblation";
import { FigureTrainingCurves } from "./components/FigureTrainingCurves";
import { FigureArchitectureAndLoops } from "./components/FigureArchitectureAndLoops";
import { FigureSocialPreview } from "./components/FigureSocialPreview";

type TabKey = "all" | "ablation" | "curves" | "architecture" | "social";

const TABS: { key: TabKey; label: string }[] = [
  { key: "all", label: "All figures" },
  { key: "ablation", label: "Ablation" },
  { key: "curves", label: "Curves" },
  { key: "architecture", label: "Architecture" },
  { key: "social", label: "Social card" },
];

export const App: React.FC = () => {
  const exportTarget = useMemo(() => {
    const params = new URLSearchParams(window.location.search);
    return params.get("export");
  }, []);

  const [tab, setTab] = useState<TabKey>("all");

  if (exportTarget === "fig1") {
    return <FigureAblation exportMode />;
  }
  if (exportTarget === "fig2") {
    return <FigureTrainingCurves exportMode />;
  }
  if (exportTarget === "fig3") {
    return <FigureArchitectureAndLoops exportMode />;
  }
  if (exportTarget === "social") {
    return <FigureSocialPreview />;
  }

  return (
    <div className="app-shell">
      <nav className="masthead" aria-label="Birkhoff-Loop figures">
        <div style={{ display: "flex", alignItems: "baseline", flexWrap: "wrap", rowGap: 4 }}>
          <a
            className="wordmark"
            href="https://github.com/iancuuandrei/birkhoff-loop"
            target="_blank"
            rel="noreferrer"
          >
            birkhoff-loop
          </a>
          <span className="masthead-meta">
            FineWeb10B 5-way ablation · RTX PRO 6000 Blackwell
          </span>
        </div>

        <div className="segmented" role="group" aria-label="Figure view">
          {TABS.map((t) => (
            <button
              key={t.key}
              type="button"
              aria-pressed={tab === t.key}
              onClick={() => setTab(t.key)}
            >
              {t.label}
            </button>
          ))}
        </div>
      </nav>

      <main>
        {(tab === "all" || tab === "ablation") && <FigureAblation />}

        {tab === "all" && <hr className="section-divider" />}

        {(tab === "all" || tab === "curves") && <FigureTrainingCurves />}

        {tab === "all" && <hr className="section-divider" />}

        {(tab === "all" || tab === "architecture") && <FigureArchitectureAndLoops />}

        {tab === "social" && (
          <div style={{ overflowX: "auto", paddingBottom: 8 }}>
            <div style={{ display: "inline-block", border: "1px solid var(--rule)" }}>
              <FigureSocialPreview />
            </div>
          </div>
        )}
      </main>
    </div>
  );
};

export default App;
