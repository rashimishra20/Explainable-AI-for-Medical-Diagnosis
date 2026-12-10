import React, { useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { predictTabular } from "./api.js";
import { BiasIndicators, Card, ClinicianSummary, ConfidenceGauge, ErrorBox } from "./components/Shared.jsx";

// key, label, default, step
const FIELDS = [
  ["Pregnancies", "Pregnancies", 2, 1],
  ["Glucose", "Glucose (mg/dL)", 148, 1],
  ["BloodPressure", "Diastolic BP (mmHg)", 72, 1],
  ["SkinThickness", "Skin thickness (mm)", 35, 1],
  ["Insulin", "Insulin (mu U/ml)", 120, 1],
  ["BMI", "BMI", 33.6, 0.1],
  ["DiabetesPedigreeFunction", "Pedigree function", 0.63, 0.01],
  ["Age", "Age (years)", 50, 1],
];

export default function TabularDiagnosis() {
  const [form, setForm] = useState(Object.fromEntries(FIELDS.map(([k, , d]) => [k, d])));
  const [res, setRes] = useState(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState("");

  async function submit(e) {
    e.preventDefault();
    setLoading(true); setErr("");
    try {
      // Convert every input to a number before sending
      setRes(await predictTabular(Object.fromEntries(Object.entries(form).map(([k, v]) => [k, Number(v)]))));
    } catch (x) { setErr(x.message); } finally { setLoading(false); }
  }

  const high = res?.predicted_class === 1;
  // Recharts data: positive SHAP pushes toward high risk (red), negative toward low (blue)
  const shapData = res?.shap.features.map((f) => ({ name: `${f.feature} = ${f.value.toFixed(1)}`, shap: +f.shap.toFixed(4) }));
  const limeData = res?.lime.map((l) => ({ name: l.rule, weight: +l.weight.toFixed(4) }));

  return (
    <div className="grid lg:grid-cols-3 gap-6">
      <Card title="Patient Clinical Metrics" className="lg:col-span-1 self-start">
        <form onSubmit={submit} className="space-y-3">
          {FIELDS.map(([k, label, , step]) => (
            <label key={k} className="block text-sm text-slate-600">
              {label}
              <input type="number" step={step} required value={form[k]}
                onChange={(e) => setForm({ ...form, [k]: e.target.value })}
                className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-1.5 focus:outline-none focus:ring-2 focus:ring-sky-500" />
            </label>
          ))}
          <button disabled={loading}
            className="w-full bg-sky-600 hover:bg-sky-700 disabled:opacity-50 text-white font-medium rounded-lg py-2">
            {loading ? "Analysing…" : "Run Assessment"}
          </button>
          <ErrorBox msg={err} />
        </form>
      </Card>

      <div className="lg:col-span-2 space-y-6">
        {!res ? (
          <Card><p className="text-slate-500 text-sm">Enter patient values and run the assessment to see the prediction and its explanation.</p></Card>
        ) : (
          <>
            <Card>
              <div className="flex flex-wrap items-center justify-around gap-4">
                <div className="text-center">
                  <p className="text-xs text-slate-500">Prediction</p>
                  <p className={`text-xl font-bold ${high ? "text-red-600" : "text-green-600"}`}>{res.prediction}</p>
                  <p className="text-xs text-slate-400 mt-1">Held-out accuracy {(res.model_accuracy * 100).toFixed(0)}%</p>
                </div>
                <ConfidenceGauge value={res.confidence} />
                <div className="text-center">
                  <p className="text-xs text-slate-500">SHAP–LIME agreement</p>
                  <p className="text-xl font-bold text-slate-800">{(res.explanation_agreement * 100).toFixed(0)}%</p>
                  <p className="text-xs text-slate-400 mt-1">top-3 feature overlap</p>
                </div>
              </div>
            </Card>

            <ClinicianSummary text={res.clinical_summary} />

            <Card title="SHAP Feature Contributions (→ right raises risk, ← lowers risk)">
              <ResponsiveContainer width="100%" height={320}>
                <BarChart data={shapData} layout="vertical" margin={{ left: 30, right: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis type="number" />
                  <YAxis type="category" dataKey="name" width={170} tick={{ fontSize: 12 }} />
                  <Tooltip />
                  <ReferenceLine x={0} stroke="#475569" />
                  <Bar dataKey="shap">
                    {shapData.map((d, i) => <Cell key={i} fill={d.shap >= 0 ? "#dc2626" : "#2563eb"} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
              <p className="text-xs text-slate-400">Baseline (average) high-risk probability: {(res.shap.base_value * 100).toFixed(0)}%</p>
            </Card>

            <Card title="LIME Local Explanation">
              <ResponsiveContainer width="100%" height={320}>
                <BarChart data={limeData} layout="vertical" margin={{ left: 30, right: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis type="number" />
                  <YAxis type="category" dataKey="name" width={200} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <ReferenceLine x={0} stroke="#475569" />
                  <Bar dataKey="weight">
                    {limeData.map((d, i) => <Cell key={i} fill={d.weight >= 0 ? "#dc2626" : "#2563eb"} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </Card>

            <BiasIndicators flags={res.bias_indicators.flags} />
          </>
        )}
      </div>
    </div>
  );
}
