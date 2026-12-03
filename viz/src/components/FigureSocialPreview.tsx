import React from "react";
import { getRun } from "../data";

/**
 * Exact 1280x640 GitHub / LinkedIn Social Preview card.
 * Designed for instant 2-second comprehension even at mobile thumbnail size.
 */
export const FigureSocialPreview: React.FC = () => {
  const a1 = getRun("A1");
  const a3 = getRun("A3");
  const a4 = getRun("A4");
  const a5 = getRun("A5");

  // Compact left-to-right recovery bars (0% -> 106%, longer bar = better!)
  const W = 470;
  const H = 370;
  const gx0 = 136;
  const gxW = 228;
  const pctMax = 115;
  const mapPct = (p: number) => gx0 + (p / pctMax) * gxW;
  const refX = mapPct(100);
  const fullGap = a3.eval_ppl - a1.eval_ppl;
  const pctOf = (ppl: number) => Math.round(((a3.eval_ppl - ppl) / fullGap) * 100);

  const rows = [
    { name: "Naive 16L loop", ppl: a3.eval_ppl, pct: 0, col: "#C7C8CE", accent: false, note: "0% base" },
    { name: "+ Birkhoff", ppl: a4.eval_ppl, pct: pctOf(a4.eval_ppl), col: "#52545C", accent: false, note: "52% closed" },
    { name: "Birkhoff-Loop", ppl: a5.eval_ppl, pct: pctOf(a5.eval_ppl), col: "#1E3CEB", accent: true, note: "106% · wins" },
  ];

  // Mini backbone bar comparison below the gap chart
  const maxM = 270;
  const mbW = 300;
  const mapM = (m: number) => (m / maxM) * mbW;

  return (
    <div
      style={{
        width: 1280,
        height: 640,
        background: "#F7F7F5",
        padding: "50px 62px 46px",
        display: "grid",
        gridTemplateColumns: "1.14fr 0.86fr",
        gap: 44,
        alignItems: "stretch",
      }}
    >
      {/* Left editorial column */}
      <div style={{ display: "flex", flexDirection: "column", justifyContent: "space-between" }}>
        <div>
          <div style={{ display: "flex", alignItems: "baseline", gap: 14, marginBottom: 34 }}>
            <span style={{ fontSize: 18, fontWeight: 700, letterSpacing: "-0.025em", color: "#111111" }}>
              birkhoff-loop
            </span>
            <span style={{ fontSize: 14, color: "#666662" }}>
              iancuuandrei/birkhoff-loop · FineWeb10B ablation
            </span>
          </div>

          <h1
            style={{
              margin: "0 0 18px 0",
              fontSize: 52,
              fontWeight: 700,
              letterSpacing: "-0.04em",
              lineHeight: 1.05,
              color: "#111111",
            }}
          >
            16 layers that match 32.
            <br />
            40% smaller backbone.
          </h1>

          <p style={{ margin: 0, fontSize: 17, color: "#666662", lineHeight: 1.5, maxWidth: "46ch" }}>
            Reusing 8 middle layers 3 times with exact 24-permutation Birkhoff routing and O(1)
            N-gram memory beats a 264M-parameter 32-layer Transformer on equal data.
          </p>
        </div>

        {/* Bottom 3-column typographic strip */}
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
            gap: 24,
          }}
        >
          <div style={{ borderTop: "1px solid #E3E3DE", paddingTop: 14 }}>
            <div style={{ fontSize: 34, fontWeight: 700, letterSpacing: "-0.03em", color: "#1E3CEB" }}>
              -40%
            </div>
            <div style={{ fontSize: 13, color: "#666662", marginTop: 4 }}>
              backbone weights (157M vs. 264M)
            </div>
          </div>
          <div style={{ borderTop: "1px solid #E3E3DE", paddingTop: 14 }}>
            <div style={{ fontSize: 34, fontWeight: 700, letterSpacing: "-0.03em", color: "#111111" }}>
              28.51
            </div>
            <div style={{ fontSize: 13, color: "#666662", marginTop: 4 }}>
              perplexity vs. 28.56 (32-layer dense)
            </div>
          </div>
          <div style={{ borderTop: "1px solid #E3E3DE", paddingTop: 14 }}>
            <div style={{ fontSize: 34, fontWeight: 700, letterSpacing: "-0.03em", color: "#111111" }}>
              106%
            </div>
            <div style={{ fontSize: 13, color: "#666662", marginTop: 4 }}>
              of naive-looping gap closed (p &lt; 10⁻⁴)
            </div>
          </div>
        </div>
      </div>

      {/* Right crystal-clear visual comparison */}
      <div
        style={{
          display: "flex",
          flexDirection: "column",
          justifyContent: "center",
          borderLeft: "1px solid #E3E3DE",
          paddingLeft: 40,
        }}
      >
        <div style={{ fontSize: 16, fontWeight: 600, letterSpacing: "-0.02em", marginBottom: 4 }}>
          Recovering 32-layer accuracy
        </div>
        <div style={{ fontSize: 13, color: "#666662", marginBottom: 14 }}>
          Gap closed from naive loop to Dense 32L (longer bar = better)
        </div>

        <svg className="svg-chart" viewBox={`0 0 ${W} ${H}`} role="img">
          {/* Reference finish line at 100% (Dense 32L = 28.56 PPL) */}
          <line
            x1={refX}
            y1={24}
            x2={refX}
            y2={182}
            stroke="#111111"
            strokeWidth={1.4}
            strokeDasharray="4,3"
          />
          <text x={refX} y={14} textAnchor="middle" fontSize={11.5} fontWeight={600} fill="#111111">
            32L target (100%)
          </text>

          {rows.map((r, i) => {
            const cy = 54 + i * 52;
            const w = r.pct === 0 ? 10 : Math.max(mapPct(r.pct) - gx0, 10);
            return (
              <g key={r.name}>
                <text
                  x={0}
                  y={cy + 4}
                  fontSize={13.5}
                  fontWeight={r.accent ? 700 : 500}
                  fill={r.accent ? "#111111" : "#3C3E45"}
                >
                  {r.name}
                </text>
                <rect x={gx0} y={cy - 10} width={gxW} height={20} rx={4} fill="#ECECE8" opacity={0.7} />
                <rect x={gx0} y={cy - 10} width={w} height={20} rx={4} fill={r.col} />
                {r.pct > 0 && (
                  <text
                    x={gx0 + w - 8}
                    y={cy + 4}
                    textAnchor="end"
                    fontSize={11}
                    fontWeight={700}
                    fill="#FFFFFF"
                  >
                    {r.pct}%
                  </text>
                )}
                <text
                  x={378}
                  y={cy + 1}
                  fontSize={13.5}
                  fontWeight={r.accent ? 700 : 600}
                  fill={r.accent ? "#1E3CEB" : "#111111"}
                >
                  {r.ppl.toFixed(2)} PPL
                </text>
                <text x={378} y={cy + 15} fontSize={10.5} fill={r.accent ? "#1E3CEB" : "#666662"}>
                  {r.note}
                </text>
              </g>
            );
          })}

          {/* Divider before Backbone Size comparison */}
          <line x1={0} y1={212} x2={W} y2={212} stroke="#E3E3DE" strokeWidth={1} />

          <text x={0} y={240} fontSize={14} fontWeight={600} fill="#111111">
            Transformer backbone weights
          </text>

          {/* Standard 32L bar */}
          <text x={0} y={266} fontSize={12} fill="#666662">
            Standard 32-layer
          </text>
          <rect x={0} y={274} width={mapM(264.1)} height={24} rx={4} fill="#D4D5DA" />
          <text x={mapM(264.1) + 10} y={290} fontSize={12.5} fontWeight={600} fill="#3C3E45">
            264M
          </text>

          {/* Birkhoff-Loop bar */}
          <text x={0} y={322} fontSize={12} fontWeight={600} fill="#111111">
            Birkhoff-Loop (16L × 3)
          </text>
          <rect x={0} y={330} width={mapM(157.3)} height={24} rx={4} fill="#1E3CEB" />
          <rect
            x={mapM(157.3) + 3}
            y={330}
            width={mapM(27.5)}
            height={24}
            rx={4}
            fill="#D9E0FC"
            stroke="#1E3CEB"
            strokeWidth={1}
          />
          <text x={mapM(184.8) + 12} y={346} fontSize={12.5} fontWeight={700} fill="#1E3CEB">
            157M + 27M lookup (-40% backbone)
          </text>
        </svg>
      </div>
    </div>
  );
};
