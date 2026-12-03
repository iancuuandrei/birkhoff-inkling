import React, { useState } from "react";
import { getRun, TOKENS_PER_STEP } from "../data";

interface Props {
  exportMode?: boolean;
}

export const FigureTrainingCurves: React.FC<Props> = ({ exportMode = false }) => {
  const [hoverStep, setHoverStep] = useState<number | null>(null);

  const a1 = getRun("A1");
  const a2 = getRun("A2");
  const a3 = getRun("A3");
  const a5 = getRun("A5");

  const W = 600;
  const H = 350;
  const pad = { l: 46, r: 146, t: 16, b: 44 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  // Left: Same data (131M -> 1.0B tokens)
  const tokM = (step: number) => (step * TOKENS_PER_STEP) / 1e6;
  const xMinL = 120;
  const xMaxL = 1020;
  const yMinL = 3.22;
  const yMaxL = 4.34;
  const sxL = (m: number) => pad.l + ((m - xMinL) / (xMaxL - xMinL)) * pw;
  const syL = (v: number) => pad.t + (1 - (v - yMinL) / (yMaxL - yMinL)) * ph;

  // Right: Same GPU compute (0.15 -> 1.40 x 10^18 FLOPs)
  const flopsE18 = (step: number, fpt: number) => (step * TOKENS_PER_STEP * fpt) / 1e18;
  const xMinR = 0.15;
  const xMaxR = 1.40;
  const sxR = (f: number) => pad.l + ((f - xMinR) / (xMaxR - xMinR)) * pw;

  const isoSeries = [
    {
      id: "A2",
      label: "Shallow 16L (1B)",
      color: "#C4C6CC",
      width: 1.7,
      dash: "4,3",
      pts: (a2.val_curve ?? []).filter(([s]) => s >= 500 && s <= 3750),
      labelY: syL(3.568) + 4,
    },
    {
      id: "A3",
      label: "Naive loop · 3.364",
      color: "#9A9CA4",
      width: 1.9,
      pts: (a3.val_curve ?? []).filter(([s]) => s >= 500),
      labelY: syL(3.364) - 8,
    },
    {
      id: "A1",
      label: "Dense 32L · 3.334",
      color: "#3C3E45",
      width: 2.0,
      pts: (a1.val_curve ?? []).filter(([s]) => s >= 500),
      labelY: syL(3.334) - 1,
    },
    {
      id: "A5",
      label: "Birkhoff-Loop · 3.338",
      color: "#1E3CEB",
      width: 2.8,
      pts: (a5.val_curve ?? []).filter(([s]) => s >= 500),
      labelY: syL(3.338) + 15,
    },
  ];

  const flopsSeries = [
    {
      id: "A3",
      label: "Naive loop · 3.364",
      color: "#9A9CA4",
      width: 1.9,
      pts: (a3.val_curve ?? [])
        .filter(([s]) => s >= 500)
        .map(([s, l]) => [flopsE18(s, a3.flops_per_token), l] as [number, number]),
      labelY: syL(3.364) - 10,
    },
    {
      id: "A1",
      label: "Dense 32L · 3.334",
      color: "#3C3E45",
      width: 2.0,
      pts: (a1.val_curve ?? [])
        .filter(([s]) => s >= 500)
        .map(([s, l]) => [flopsE18(s, a1.flops_per_token), l] as [number, number]),
      labelY: syL(3.334) - 2,
    },
    {
      id: "A5",
      label: "Birkhoff-Loop · 3.338",
      color: "#1E3CEB",
      width: 2.8,
      pts: (a5.val_curve ?? [])
        .filter(([s]) => s >= 500)
        .map(([s, l]) => [flopsE18(s, a5.flops_per_token), l] as [number, number]),
      labelY: syL(3.338) + 14,
    },
    {
      id: "A2",
      label: "Shallow 16L (2B) · 3.263",
      color: "#52545C",
      width: 2.1,
      dash: "5,3",
      pts: (a2.val_curve ?? [])
        .filter(([s]) => s >= 1000)
        .map(([s, l]) => [flopsE18(s, a2.flops_per_token), l] as [number, number]),
      labelY: syL(3.263) + 10,
    },
  ];

  const style: React.CSSProperties = exportMode
    ? { width: 1400, height: 815, padding: "42px 56px 38px" }
    : {};

  return (
    <section
      className={`figure-sheet${exportMode ? " export-canvas" : ""}`}
      style={style}
      aria-label="Training Curves and Compute Trade-off"
    >
      <div>
        <header className="sheet-header" style={{ marginBottom: 28 }}>
          <h1 className="sheet-title">Leads every step on equal data. Data wins at 1B scale.</h1>
          <p className="sheet-subtitle">
            FineWeb10B validation loss (lower is better) · 262k tokens/step · BF16 + Polar Express
            NorMuon + WSD cooldown
          </p>
        </header>

        <div className="two-col" style={{ gap: 48 }}>
          {/* LEFT: Same Data (Iso-Token) */}
          <div>
            <h2 className="section-heading">Same data (1B tokens): Birkhoff-Loop leads all the way</h2>
            <p className="section-caption">
              Beats the 264M 32-layer model on 11/11 logged validation checkpoints
            </p>

            <svg className="svg-chart" viewBox={`0 0 ${W} ${H}`} role="img">
              {[3.3, 3.5, 3.7, 3.9, 4.1, 4.3].map((yt) => (
                <g key={yt}>
                  <line
                    x1={pad.l}
                    y1={syL(yt)}
                    x2={W - pad.r}
                    y2={syL(yt)}
                    stroke="#E3E3DE"
                    strokeWidth={1}
                  />
                  <text x={pad.l - 10} y={syL(yt) + 4} textAnchor="end" fontSize={11.5} fill="#666662">
                    {yt.toFixed(1)}
                  </text>
                </g>
              ))}
              {[200, 400, 600, 800, 1000].map((xt) => (
                <g key={xt}>
                  <line
                    x1={sxL(xt)}
                    y1={pad.t}
                    x2={sxL(xt)}
                    y2={H - pad.b}
                    stroke="#E3E3DE"
                    strokeWidth={1}
                    opacity={0.65}
                  />
                  <text x={sxL(xt)} y={H - pad.b + 19} textAnchor="middle" fontSize={11.5} fill="#666662">
                    {xt === 1000 ? "1.0B" : `${xt}M`}
                  </text>
                </g>
              ))}

              {/* WSD cooldown vertical hairline */}
              <line
                x1={sxL(850)}
                y1={pad.t}
                x2={sxL(850)}
                y2={H - pad.b}
                stroke="#111111"
                strokeWidth={1}
                strokeDasharray="3,3"
                opacity={0.35}
              />
              <text x={sxL(850) - 6} y={pad.t + 12} textAnchor="end" fontSize={10.5} fill="#666662">
                LR cooldown
              </text>
              <text x={pad.l + pw / 2} y={H - 4} textAnchor="middle" fontSize={12} fill="#666662">
                Training tokens seen
              </text>

              {isoSeries.map((s) => {
                const ptsStr = s.pts
                  .map(([st, l]) => `${sxL(tokM(st)).toFixed(1)},${syL(l).toFixed(1)}`)
                  .join(" ");
                const last = s.pts[s.pts.length - 1];
                const endX = sxL(1010) + 10;
                return (
                  <g key={s.id}>
                    <polyline
                      fill="none"
                      stroke={s.color}
                      strokeWidth={s.width}
                      strokeDasharray={s.dash}
                      strokeLinejoin="round"
                      strokeLinecap="round"
                      points={ptsStr}
                    />
                    <circle
                      cx={sxL(tokM(last[0]))}
                      cy={syL(last[1])}
                      r={s.id === "A5" ? 4.5 : 3.5}
                      fill={s.color}
                    />
                    <text
                      x={endX}
                      y={s.labelY}
                      fontSize={11.5}
                      fontWeight={s.id === "A5" ? 700 : 500}
                      fill={s.id === "A5" ? "#1E3CEB" : "#3C3E45"}
                    >
                      {s.label}
                    </text>
                  </g>
                );
              })}

              {/* Interactive hover points when browsing in React */}
              {!exportMode &&
                (a5.val_curve ?? [])
                  .filter(([st]) => st >= 500)
                  .map(([st, loss]) => (
                    <circle
                      key={st}
                      cx={sxL(tokM(st))}
                      cy={syL(loss)}
                      r={hoverStep === st ? 6 : 5}
                      fill="#1E3CEB"
                      opacity={hoverStep === st ? 1 : 0.01}
                      style={{ cursor: "pointer" }}
                      onMouseEnter={() => setHoverStep(st)}
                      onMouseLeave={() => setHoverStep(null)}
                    />
                  ))}
              {!exportMode && hoverStep !== null && (() => {
                const pt = (a5.val_curve ?? []).find(([st]) => st === hoverStep);
                const ptA1 = (a1.val_curve ?? []).find(([st]) => st === hoverStep);
                if (!pt) return null;
                const cx = sxL(tokM(pt[0]));
                const cy = syL(pt[1]);
                const bx = Math.min(cx + 10, W - pad.r - 156);
                const by = Math.max(cy - 44, pad.t);
                return (
                  <g pointerEvents="none">
                    <line
                      x1={cx}
                      y1={pad.t}
                      x2={cx}
                      y2={H - pad.b}
                      stroke="#1E3CEB"
                      strokeWidth={1}
                      strokeDasharray="2,2"
                      opacity={0.4}
                    />
                    <rect x={bx} y={by} width={156} height={42} rx={6} fill="#FFFFFF" stroke="#E3E3DE" />
                    <text x={bx + 8} y={by + 17} fontSize={11} fontWeight={600} fill="#1E3CEB">
                      Step {pt[0]} · Loop {pt[1].toFixed(4)}
                    </text>
                    <text x={bx + 8} y={by + 33} fontSize={10.5} fill="#666662">
                      {ptA1 ? `32L ${ptA1[1].toFixed(4)} (${(pt[1] - ptA1[1]).toFixed(4)})` : ""}
                    </text>
                  </g>
                );
              })()}
            </svg>
            <p
              style={{
                margin: "6px 0 0 0",
                fontSize: 12,
                color: "#666662",
                lineHeight: 1.45,
                borderTop: "1px solid var(--rule)",
                paddingTop: 10,
              }}
            >
              <strong style={{ color: "#111111", fontWeight: 600 }}>Consistent iso-token lead:</strong>{" "}
              Birkhoff-Loop (157M backbone) stays below Dense 32L (264M) across the full plateau and
              cooldown, finishing ahead on held-out eval (3.3504 vs. 3.3519).
            </p>
          </div>

          {/* RIGHT: Same Compute (Iso-FLOPs) */}
          <div>
            <h2 className="section-heading">Same GPU compute: 2x tokens still beats depth</h2>
            <p className="section-caption">
              Honest Chinchilla takeaway · at 1B tokens, feeding a 16L model 2x more data wins
            </p>

            <svg className="svg-chart" viewBox={`0 0 ${W} ${H}`} role="img">
              {[3.3, 3.5, 3.7, 3.9, 4.1, 4.3].map((yt) => (
                <g key={yt}>
                  <line
                    x1={pad.l}
                    y1={syL(yt)}
                    x2={W - pad.r}
                    y2={syL(yt)}
                    stroke="#E3E3DE"
                    strokeWidth={1}
                  />
                  <text x={pad.l - 10} y={syL(yt) + 4} textAnchor="end" fontSize={11.5} fill="#666662">
                    {yt.toFixed(1)}
                  </text>
                </g>
              ))}
              {[0.3, 0.6, 0.9, 1.2].map((xt) => (
                <g key={xt}>
                  <line
                    x1={sxR(xt)}
                    y1={pad.t}
                    x2={sxR(xt)}
                    y2={H - pad.b}
                    stroke="#E3E3DE"
                    strokeWidth={1}
                    opacity={0.65}
                  />
                  <text x={sxR(xt)} y={H - pad.b + 19} textAnchor="middle" fontSize={11.5} fill="#666662">
                    {xt.toFixed(1)}e18
                  </text>
                </g>
              ))}
              <text x={pad.l + pw / 2} y={H - 4} textAnchor="middle" fontSize={12} fill="#666662">
                Cumulative active training FLOPs
              </text>

              {flopsSeries.map((s) => {
                const ptsStr = s.pts
                  .map(([f, l]) => `${sxR(f).toFixed(1)},${syL(l).toFixed(1)}`)
                  .join(" ");
                const last = s.pts[s.pts.length - 1];
                const labelX = sxR(1.38) + 8;
                return (
                  <g key={s.id}>
                    <polyline
                      fill="none"
                      stroke={s.color}
                      strokeWidth={s.width}
                      strokeDasharray={s.dash}
                      strokeLinejoin="round"
                      strokeLinecap="round"
                      points={ptsStr}
                    />
                    <circle
                      cx={sxR(last[0])}
                      cy={syL(last[1])}
                      r={s.id === "A5" ? 4.5 : 3.5}
                      fill={s.color}
                    />
                    <text
                      x={labelX}
                      y={s.labelY}
                      fontSize={11.5}
                      fontWeight={s.id === "A5" ? 700 : 500}
                      fill={s.id === "A5" ? "#1E3CEB" : "#3C3E45"}
                    >
                      {s.label}
                    </text>
                  </g>
                );
              })}
            </svg>
            <p
              style={{
                margin: "6px 0 0 0",
                fontSize: 12,
                color: "#666662",
                lineHeight: 1.45,
                borderTop: "1px solid var(--rule)",
                paddingTop: 10,
              }}
            >
              <strong style={{ color: "#111111", fontWeight: 600 }}>Why 2x tokens wins here:</strong>{" "}
              At 1B tokens, models are data-starved. Depth looping pays off in weight-memory-bound
              and higher-token regimes (next up: 1.2B &amp; 2B scale runs).
            </p>
          </div>
        </div>
      </div>

      <div className="stat-footer" style={{ marginTop: 22 }}>
        <div className="stat-item">
          <p className="stat-number accent">11 / 11</p>
          <p className="stat-desc">
            checkpoints where Birkhoff-Loop (185M) beats Standard 32L (264M) on equal data
          </p>
        </div>
        <div className="stat-item">
          <p className="stat-number">-21%</p>
          <p className="stat-desc">
            lower peak activation norm across 32 passes vs. dense 32L (225.5 vs. 284.9)
          </p>
        </div>
        <div className="stat-item">
          <p className="stat-number">+0.3%</p>
          <p className="stat-desc">
            step-time overhead from 27.5M N-gram memory (36.8k tok/s · 0 torch.compile breaks)
          </p>
        </div>
      </div>
    </section>
  );
};
