// Single place for backend calls. Override with VITE_API_URL in .env
const BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

async function handle(res) {
  if (!res.ok) {
    const e = await res.json().catch(() => ({}));
    const d = e.detail;
    throw new Error(typeof d === "string" ? d : d ? JSON.stringify(d) : `Request failed (${res.status})`);
  }
  return res.json();
}

export const predictTabular = (body) =>
  fetch(`${BASE}/api/v1/predict/tabular`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  }).then(handle);

export const predictImage = (file) => {
  const fd = new FormData();
  fd.append("file", file);
  return fetch(`${BASE}/api/v1/predict/image`, { method: "POST", body: fd }).then(handle);
};
