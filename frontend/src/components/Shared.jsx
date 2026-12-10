import React from "react";

// Confidence gauge: semicircle SVG, colour changes with confidence level
export function ConfidenceGauge({ value, label }) {
  const pct = Math.max(0, Math.min(100, value));
  const color = pct >= 80 ? "#16a34a" : pct >= 65 ? "#d97706" : "#dc2626";
  const r = 80, c = Math.PI * r; // half-circumference
  return (
    <div className="flex flex-col items-center">
      <svg viewBox="0 0 200 110" className="w-48">
        <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="#e2e8f0" strokeWidth="16" strokeLinecap="round" />
        <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke={color} strokeWidth="16" strokeLinecap="round"
          strokeDasharray={`${(pct / 100) * c} ${c}`} />
        <text x="100" y="92" textAnchor="middle" className="fill-slate-800" fontSize="28" fontWeight="700">
          {pct.toFixed(0)}%
        </text>
      </svg>
      <span className="text-xs text-slate-500 -mt-1">{label || "Model confidence"}</span>
    </div>
  );
}

export function Card({ title, children, className = "" }) {
  return (
    <section className={`bg-white rounded-xl shadow-sm border border-slate-200 p-5 ${className}`}>
      {title && <h3 className="font-semibold text-slate-800 mb-3">{title}</h3>}
      {children}
    </section>
  );
}

export function ClinicianSummary({ text }) {
  return (
    <div className="rounded-xl border-l-4 border-sky-600 bg-sky-50 p-4">
      <h3 className="font-semibold text-sky-900 mb-1">Clinical Decision Support Summary</h3>
      <p className="text-sm text-sky-950 leading-relaxed">{text}</p>
    </div>
  );
}

export function BiasIndicators({ flags }) {
  return (
    <Card title="Reliability & Bias Indicators">
      {flags.length === 0 ? (
        <p className="text-sm text-green-700">No warning flags raised for this prediction.</p>
      ) : (
        <ul className="space-y-2">
          {flags.map((f, i) => (
            <li key={i} className="text-sm bg-amber-50 border border-amber-200 text-amber-900 rounded-lg px-3 py-2">
              ⚠ {f}
            </li>
          ))}
        </ul>
      )}
    </Card>
  );
}

export function ErrorBox({ msg }) {
  return msg ? <div className="rounded-lg bg-red-50 border border-red-200 text-red-800 text-sm p-3">{msg}</div> : null;
}
