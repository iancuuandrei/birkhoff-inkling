import React from "react";
import { getRun } from "../data";

interface Props {
  exportMode?: boolean;
}

export const FigureArchitectureAndLoops: React.FC<Props> = ({ exportMode = false }) => {
  const a3 = getRun("A3");
  const a4 = getRun("A4");
  const a5 = getRun("A5");

  const ks = [1, 2, 3, 4, 5];
  const kW = 580;
  const kH = 264;
  const pad = { l: 46, r: 144, t: 16, b: 44 };
  const pw = kW - pad.l - pad.r;
  const ph = kH - pad.t - pad.b;
  const yMin = 3.05;
  const yMax = 5.55;

  const sx = (k: number) => pad.l + ((k - 1) / 4) * pw;
  const sy = (v: number) => pad.t + (1 - (v - yMin) / (yMax - yMin)) * ph;

  const curves = [
    {
      id: "A3",
      label: "Naive loop · 3.95",
      color: "#A0A2AA",
      width: 2.0,
      vals: ks.map((k) => a3.loop_extrapolation?.[String(k)] ?? 0),
      endYOff: -14,
    },
    {
      id: "A4",
      label: "+ Birkhoff · 3.93",
      color: "#3C3E45",
      width: 2.0,
      vals: ks.map((k) => a4.loop_extrapolation?.[String(k)] ?? 0),
      endYOff: 2,
    },
    {
      id: "A5",
      label: "Birkhoff-Loop · 3.90",
      color: "#1E3CEB",
      width: 2.8,
      vals: ks.map((k) => a5.loop_extrapolation?.[String(k)] ?? 0),
      endYOff: 18,
    },
  ];

  const style: React.CSSProperties = exportMode
    ? { width: 1400, height: 800, padding: "42px 56px 38px" }
    : {};

  return (
    <section
      className={`figure-sheet${exportMode ? " export-canvas" : ""}`}
      style={style}
      aria-label="Architecture and Loop Depth Sweep"
    >
      <div>
        <header className="sheet-header" style={{ marginBottom: 24 }}>
          <h1 className="sheet-title">Reuse 8 layers three times. Keep signals bounded.</h1>
          <p className="sheet-subtitle">
            Exact 24-permutation doubly-stochastic mixing stabilizes looped residuals · zero-retraining
            pass-count sweep at inference
          </p>
        </header>

        {/* Top: Ultra-clean architectural comparison (zero overflow, crystal clear) */}
        <div style={{ marginBottom: 24 }}>
          <svg className="svg-chart" viewBox="0 0 1288 232" role="img">
            <defs>
              <marker id="arrow-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#9A9CA4" />
              </marker>
              <marker id="arrow-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#1E3CEB" />
              </marker>
            </defs>

            {/* Row 1: Standard 32-layer Transformer */}
            <text x={0} y={35} fontSize={15} fontWeight={600} fill="#666662">
              Standard 32L
            </text>
            <text x={0} y={53} fontSize={12} fill="#8C8E96">
              264.1M unique weights
            </text>

            <rect x={198} y={14} width={160} height={54} rx={8} fill="#FFFFFF" stroke="#E3E3DE" />
            <text x={214} y={37} fontSize={13} fontWeight={600} fill="#3C3E45">
              Token Input
            </text>
            <text x={214} y={54} fontSize={11} fill="#8C8E96">
              1 residual stream
            </text>

            <line x1={358} y1={41} x2={402} y2={41} stroke="#9A9CA4" strokeWidth={1.5} markerEnd="url(#arrow-gray)" />

            <rect x={410} y={14} width={580} height={54} rx={8} fill="#FFFFFF" stroke="#E3E3DE" />
            <text x={428} y={37} fontSize={13} fontWeight={600} fill="#3C3E45">
              32 Separate Physical Transformer Layers
            </text>
            <text x={428} y={54} fontSize={11} fill="#8C8E96">
              L1 → L2 → ··· → L32 · every layer stores its own full weight matrices
            </text>

            <line x1={990} y1={41} x2={1026} y2={41} stroke="#9A9CA4" strokeWidth={1.5} markerEnd="url(#arrow-gray)" />

            <rect x={1034} y={14} width={250} height={54} rx={8} fill="#FFFFFF" stroke="#E3E3DE" />
            <text x={1052} y={37} fontSize={14} fontWeight={700} fill="#3C3E45">
              28.56 PPL · 3.3519
            </text>
            <text x={1052} y={54} fontSize={11} fill="#8C8E96">
              1.1186 UTF-8 bits/byte
            </text>

            {/* Row 2: Birkhoff-Loop Full */}
            <rect x={0} y={120} width={8} height={8} rx={2} fill="#1E3CEB" />
            <text x={16} y={129} fontSize={15} fontWeight={700} fill="#111111">
              Birkhoff-Loop
            </text>
            <text x={16} y={147} fontSize={12} fill="#666662">
              157.3M backbone
            </text>
            <text x={16} y={163} fontSize={11.5} fill="#8C8E96">
              + 27.5M lookup table
            </text>

            <rect x={198} y={108} width={210} height={74} rx={8} fill="#FFFFFF" stroke="#D5D7DF" />
            <text x={214} y={131} fontSize={13} fontWeight={600} fill="#111111">
              4 Prelude Layers
            </text>
            <text x={214} y={149} fontSize={11} fill="#666662">
              O(1) N-gram lookup at L1 &amp; L3
            </text>
            <text x={214} y={165} fontSize={11} fill="#666662">
              Lifts into 4 parallel streams
            </text>

            <line x1={408} y1={145} x2={440} y2={145} stroke="#1E3CEB" strokeWidth={1.8} markerEnd="url(#arrow-blue)" />

            {/* Highlighted Shared Looped Core */}
            <rect x={448} y={98} width={384} height={94} rx={8} fill="#FFFFFF" stroke="#1E3CEB" strokeWidth={1.8} />
            <text x={466} y={122} fontSize={13.5} fontWeight={700} fill="#1E3CEB">
              8 Shared Core Layers × 3 Passes = 24 Visits
            </text>
            <text x={466} y={142} fontSize={11.5} fill="#111111">
              Exact 24-permutation Birkhoff mixing (norm bounded ≤ 1)
            </text>
            <text x={466} y={160} fontSize={11.5} fill="#666662">
              Depth attention across visits · fresh per-pass KV cache
            </text>
            <text x={466} y={177} fontSize={11} fill="#666662">
              Low-rank cross-loop gate + differential attention
            </text>

            {/* Cobalt feedback loop arrow */}
            <path
              d="M 784 192 L 784 214 L 496 214 L 496 198"
              fill="none"
              stroke="#1E3CEB"
              strokeWidth={1.6}
              markerEnd="url(#arrow-blue)"
            />
            <text x={640} y={228} textAnchor="middle" fontSize={11} fontWeight={600} fill="#1E3CEB">
              Loop 3x through the same 8 layers (16 physical layers → 32 logical layers)
            </text>

            <line x1={832} y1={145} x2={862} y2={145} stroke="#1E3CEB" strokeWidth={1.8} markerEnd="url(#arrow-blue)" />

            <rect x={870} y={108} width={120} height={74} rx={8} fill="#FFFFFF" stroke="#D5D7DF" />
            <text x={886} y={135} fontSize={13} fontWeight={600} fill="#111111">
              4 Coda Layers
            </text>
            <text x={886} y={153} fontSize={11} fill="#666662">
              Output head
            </text>
            <text x={886} y={168} fontSize={11} fill="#666662">
              + MTP loss
            </text>

            <line x1={990} y1={145} x2={1026} y2={145} stroke="#1E3CEB" strokeWidth={1.8} markerEnd="url(#arrow-blue)" />

            <rect x={1034} y={108} width={250} height={74} rx={8} fill="#FFFFFF" stroke="#111111" strokeWidth={1.5} />
            <text x={1052} y={134} fontSize={14.5} fontWeight={700} fill="#1E3CEB">
              28.51 PPL · 3.3504
            </text>
            <text x={1052} y={152} fontSize={11.5} fill="#111111">
              1.1172 UTF-8 bits/byte
            </text>
            <text x={1052} y={168} fontSize={11} fill="#666662">
              -30% total · -40% backbone weights
            </text>
          </svg>
        </div>

        {/* Bottom: K=1..5 Inference Depth Sweep + Clean Benchmark Ledger */}
        <div className="two-col" style={{ borderTop: "1px solid var(--rule)", paddingTop: 22 }}>
          <div>
            <h2 className="section-heading">Changing loop count at inference (trained at K = 3)</h2>
            <p className="section-caption">
              Sharp optimum at trained depth K = 3 · Birkhoff routing stabilizes single-pass early exit
            </p>

            <svg className="svg-chart" viewBox={`0 0 ${kW} ${kH}`} role="img">
              {[3.2, 3.8, 4.4, 5.0, 5.5].map((yt) => (
                <g key={yt}>
                  <line
                    x1={pad.l}
                    y1={sy(yt)}
                    x2={kW - pad.r}
                    y2={sy(yt)}
                    stroke="#E3E3DE"
                    strokeWidth={1}
                  />
                  <text x={pad.l - 10} y={sy(yt) + 4} textAnchor="end" fontSize={11} fill="#666662">
                    {yt.toFixed(1)}
                  </text>
                </g>
              ))}
              {ks.map((k) => {
                const trained = k === 3;
                return (
                  <g key={k}>
                    <line
                      x1={sx(k)}
                      y1={pad.t}
                      x2={sx(k)}
                      y2={kH - pad.b}
                      stroke={trained ? "#111111" : "#E3E3DE"}
                      strokeWidth={trained ? 1.1 : 1}
                      strokeDasharray={trained ? "3,3" : undefined}
                      opacity={trained ? 0.55 : 0.7}
                    />
                    <text
                      x={sx(k)}
                      y={kH - pad.b + 18}
                      textAnchor="middle"
                      fontSize={11.5}
                      fontWeight={trained ? 700 : 400}
                      fill={trained ? "#111111" : "#666662"}
                    >
                      {trained ? "K=3 (trained)" : `K=${k}`}
                    </text>
                  </g>
                );
              })}

              {curves.map((c) => {
                const pts = ks.map((k, i) => `${sx(k).toFixed(1)},${sy(c.vals[i]).toFixed(1)}`).join(" ");
                return (
                  <g key={c.id}>
                    <polyline
                      fill="none"
                      stroke={c.color}
                      strokeWidth={c.width}
                      strokeLinejoin="round"
                      strokeLinecap="round"
                      points={pts}
                    />
                    {ks.map((k, i) => (
                      <circle
                        key={k}
                        cx={sx(k)}
                        cy={sy(c.vals[i])}
                        r={c.id === "A5" ? 4.3 : 3.5}
                        fill={c.color}
                      />
                    ))}
                    <text
                      x={sx(5) + 10}
                      y={sy(c.vals[4]) + c.endYOff}
                      fontSize={11.5}
                      fontWeight={c.id === "A5" ? 700 : 500}
                      fill={c.id === "A5" ? "#1E3CEB" : "#3C3E45"}
                    >
                      {c.label}
                    </text>
                  </g>
                );
              })}

              {/* Direct callouts with generous open whitespace */}
              <text x={sx(3)} y={sy(3.3121) + 18} textAnchor="middle" fontSize={11.5} fontWeight={700} fill="#1E3CEB">
                3.312 best
              </text>
              <line
                x1={sx(1)}
                y1={sy(4.8616) + 6}
                x2={sx(1)}
                y2={sy(3.78)}
                stroke="#3C3E45"
                strokeWidth={1}
                strokeDasharray="2,2"
              />
              <text x={sx(1) + 4} y={sy(3.62)} fontSize={11} fontWeight={600} fill="#3C3E45">
                4.86 (+Birkhoff)
              </text>
            </svg>
          </div>

          <div>
            <h2 className="section-heading">Complete 5-run FineWeb10B benchmark</h2>
            <p className="section-caption">
              All runs on NVIDIA RTX PRO 6000 Blackwell · BF16 + torch.compile
            </p>

            <table className="ledger-table">
              <thead>
                <tr>
                  <th>Model</th>
                  <th className="num">Params</th>
                  <th className="num">Loss</th>
                  <th className="num">PPL</th>
                  <th className="num">Tok/s</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Standard 32-layer (1B tok)</td>
                  <td className="num">264.1M</td>
                  <td className="num">3.3519</td>
                  <td className="num">28.56</td>
                  <td className="num">74.6k</td>
                </tr>
                <tr>
                  <td>Shallow 16-layer (2B tok)</td>
                  <td className="num">153.7M</td>
                  <td className="num">3.3014</td>
                  <td className="num">27.15</td>
                  <td className="num">125.1k</td>
                </tr>
                <tr>
                  <td>Naive 16-layer loop (1B tok)</td>
                  <td className="num">154.0M</td>
                  <td className="num">3.3785</td>
                  <td className="num">29.33</td>
                  <td className="num">58.4k</td>
                </tr>
                <tr>
                  <td>+ Birkhoff routing (1B tok)</td>
                  <td className="num">157.3M</td>
                  <td className="num">3.3650</td>
                  <td className="num">28.93</td>
                  <td className="num">37.1k</td>
                </tr>
                <tr className="hero-row">
                  <td>Birkhoff-Loop Full (1B tok)</td>
                  <td className="num">184.8M</td>
                  <td className="num">3.3504</td>
                  <td className="num">28.51</td>
                  <td className="num">36.8k</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
};
