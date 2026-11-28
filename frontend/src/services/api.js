/**
 * api.js — Centralised Axios API client.
 * All backend calls go through this module so the base URL
 * is configured in one place via the VITE_API_URL environment variable.
 */

import axios from 'axios';

const BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api';

export const api = axios.create({
  baseURL: BASE_URL,
  timeout: 120000, // 2 min — training can be slow on CPU
});

// ── Response interceptor — normalize errors ────────────────────────────────
api.interceptors.response.use(
  (response) => response,
  (error) => {
    const msg =
      error?.response?.data?.detail ||
      error?.response?.data?.message ||
      error?.message ||
      'An unexpected error occurred.';
    return Promise.reject(new Error(msg));
  },
);

// ── API functions ─────────────────────────────────────────────────────────

export const healthApi = {
  check: () => api.get('/health').then((r) => r.data),
};

export const datasetApi = {
  getSummary: (datasetPath = null) =>
    api
      .get('/dataset/summary', { params: datasetPath ? { dataset_path: datasetPath } : {} })
      .then((r) => r.data),

  validate: (datasetPath = null) =>
    api
      .post('/dataset/validate', { dataset_path: datasetPath })
      .then((r) => r.data),
};

export const modelsApi = {
  getStatus: () => api.get('/models/status').then((r) => r.data),

  train: (modelName, datasetPath = null) =>
    api
      .post(`/models/train/${modelName}`, { dataset_path: datasetPath })
      .then((r) => r.data),
};

export const evaluationApi = {
  getSummary: () => api.get('/evaluation/summary').then((r) => r.data),

  getModel: (modelName) =>
    api.get(`/evaluation/${modelName}`).then((r) => r.data),
};

export const predictionApi = {
  predict: (file, modelName) => {
    const formData = new FormData();
    formData.append('file', file);
    formData.append('model_name', modelName);
    return api
      .post('/predict', formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      })
      .then((r) => r.data);
  },
};
