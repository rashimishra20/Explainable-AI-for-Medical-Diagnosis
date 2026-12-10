import React, { useState } from "react";
import TabularDiagnosis from "./TabularDiagnosis.jsx";
import ImageDiagnosis from "./ImageDiagnosis.jsx";

const TABS = [
  { id: "tab", label: "Clinical Data (SHAP / LIME)" },
  { id: "img", label: "Medical Imaging (Grad-CAM)" },
];

export default function App() {
  const [tab, setTab] = useState("tab");
  return (
    <div className="min-h-screen">
      <header className="bg-slate-900 text-white">
        <div className="max-w-6xl mx-auto px-6 py-5">
          <h1 className="text-xl font-bold">Explainable AI for Medical Diagnosis</h1>
          <p className="text-slate-300 text-sm">Transparent predictions with feature- and region-level explanations</p>
        </div>
      </header>
      <div className="bg-amber-100 text-amber-900 text-xs text-center py-1.5">
        Research prototype - not a medical device. Not for clinical use.
      </div>
      <main className="max-w-6xl mx-auto px-6 py-6">
        <nav className="flex gap-2 mb-6">
          {TABS.map((t) => (
            <button key={t.id} onClick={() => setTab(t.id)}
              className={`px-4 py-2 rounded-lg text-sm font-medium transition ${
                tab === t.id ? "bg-sky-600 text-white" : "bg-white border border-slate-200 text-slate-600 hover:bg-slate-100"}`}>
              {t.label}
            </button>
          ))}
        </nav>
        {/* Both stay mounted so results survive tab switches */}
        <div className={tab === "tab" ? "" : "hidden"}><TabularDiagnosis /></div>
        <div className={tab === "img" ? "" : "hidden"}><ImageDiagnosis /></div>
      </main>
    </div>
  );
}
