/**
 * API client wrapping SentinelPay FastAPI endpoints.
 */

const API_BASE = "";

async function handleResponse(res) {
  const contentType = res.headers.get("content-type") || "";
  const isJson = contentType.includes("application/json");
  const body = isJson ? await res.json() : await res.text();

  if (!res.ok) {
    const detail = isJson && body.detail ? body.detail : String(body);
    throw new Error(detail || `HTTP ${res.status}`);
  }
  return body;
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/api/health`);
  return handleResponse(res);
}

export async function fetchModels() {
  const res = await fetch(`${API_BASE}/api/models`);
  return handleResponse(res);
}

export async function fetchSamples() {
  const res = await fetch(`${API_BASE}/api/samples`);
  return handleResponse(res);
}

export async function fetchSampleCsvBlob() {
  const res = await fetch(`${API_BASE}/api/samples/csv`);
  if (!res.ok) {
    throw new Error(`Failed to fetch sample CSV (HTTP ${res.status})`);
  }
  return res.blob();
}

export async function predictSingle(payload) {
  const res = await fetch(`${API_BASE}/api/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleResponse(res);
}

export async function predictBatchCsv(file, modelId, threshold) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("model_id", modelId);
  formData.append("threshold", String(threshold));

  const res = await fetch(`${API_BASE}/api/predict/batch`, {
    method: "POST",
    body: formData,
  });
  return handleResponse(res);
}
