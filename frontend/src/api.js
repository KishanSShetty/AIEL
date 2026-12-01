// API service layer
const BASE = 'http://localhost:8000';

async function apiFetch(path, options = {}) {
  const isFormData = options.body instanceof FormData;
  const headers = isFormData ? (options.headers || {}) : { 'Content-Type': 'application/json', ...(options.headers || {}) };
  const res = await fetch(`${BASE}${path}`, {
    ...options,
    headers,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Request failed');
  }
  return res.json();
}

export const api = {
  baseUrl: BASE,
  getInfo: () => apiFetch('/dataset/info'),
  getSamples: (n = 20) => apiFetch(`/dataset/samples?n=${n}`),
  getDistributions: () => apiFetch('/dataset/distributions'),
  classify: (body) => apiFetch('/classify', { method: 'POST', body: JSON.stringify(body) }),
  compare: (classifier, n_splits) =>
    apiFetch(`/classify/compare?classifier=${classifier}&n_splits=${n_splits}`, { method: 'POST' }),
  predict: (body) => apiFetch('/predict', { method: 'POST', body: JSON.stringify(body) }),
  predictMri: (formData) => apiFetch('/mri/predict', { method: 'POST', body: formData }),
  predictMultimodal: (formData) => apiFetch('/predict/multimodal', { method: 'POST', body: formData }),
};
