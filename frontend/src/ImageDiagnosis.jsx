import React, { useEffect, useRef, useState } from "react";
import { predictImage } from "./api.js";
import { BiasIndicators, Card, ClinicianSummary, ConfidenceGauge, ErrorBox } from "./components/Shared.jsx";

export default function ImageDiagnosis() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [drag, setDrag] = useState(false);
  const [res, setRes] = useState(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState("");
  const input = useRef();

  // Create / revoke the object URL used for the local preview
  useEffect(() => {
    if (!file) return setPreview(null);
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function pick(f) {
    if (!f) return;
    if (!f.type.startsWith("image/")) return setErr("Please choose a PNG or JPEG image.");
    setErr(""); setRes(null); setFile(f);
  }

  async function analyse() {
    setLoading(true); setErr("");
    try { setRes(await predictImage(file)); } catch (x) { setErr(x.message); } finally { setLoading(false); }
  }

  const sick = res?.predicted_class === 1;
  return (
    <div className="space-y-6">
      <Card title="Upload Chest X-Ray / Scan">
        <div
          onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files[0]); }}
          onClick={() => input.current.click()}
          className={`cursor-pointer border-2 border-dashed rounded-xl p-10 text-center transition ${
            drag ? "border-sky-500 bg-sky-50" : "border-slate-300 hover:bg-slate-50"}`}>
          <p className="text-slate-600 text-sm">{file ? file.name : "Drag & drop an image here, or click to browse"}</p>
          <input ref={input} type="file" accept="image/*" hidden onChange={(e) => pick(e.target.files[0])} />
        </div>
        <div className="mt-4 flex items-center gap-3">
          <button onClick={analyse} disabled={!file || loading}
            className="bg-sky-600 hover:bg-sky-700 disabled:opacity-50 text-white font-medium rounded-lg px-5 py-2">
            {loading ? "Analysing…" : "Analyse Image"}
          </button>
          <ErrorBox msg={err} />
        </div>
      </Card>

      {res && (
        <>
          <Card>
            <div className="flex flex-wrap items-center justify-around gap-4">
              <div className="text-center">
                <p className="text-xs text-slate-500">Prediction</p>
                <p className={`text-xl font-bold ${sick ? "text-red-600" : "text-green-600"}`}>{res.prediction}</p>
              </div>
              <ConfidenceGauge value={res.confidence} />
              <div className="w-56 space-y-2">
                {Object.entries(res.probabilities).map(([k, v]) => (
                  <div key={k}>
                    <div className="flex justify-between text-xs text-slate-600"><span>{k}</span><span>{v.toFixed(1)}%</span></div>
                    <div className="h-2 bg-slate-200 rounded"><div className="h-2 rounded bg-sky-600" style={{ width: `${v}%` }} /></div>
                  </div>
                ))}
              </div>
            </div>
          </Card>

          <Card title="Visual Explanation: Original vs Grad-CAM">
            <div className="grid sm:grid-cols-2 gap-4">
              {[["Original", res.original_image], ["Grad-CAM heatmap (warm = more influential)", res.gradcam_image]].map(([t, b64]) => (
                <figure key={t}>
                  <img src={`data:image/png;base64,${b64}`} alt={t} className="rounded-lg w-full border border-slate-200" />
                  <figcaption className="text-xs text-slate-500 mt-1 text-center">{t}</figcaption>
                </figure>
              ))}
            </div>
          </Card>

          <ClinicianSummary text={res.clinical_summary} />
          <BiasIndicators flags={res.bias_indicators.flags} />
        </>
      )}
    </div>
  );
}
