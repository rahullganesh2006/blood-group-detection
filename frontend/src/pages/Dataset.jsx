/**
 * Dataset.jsx — Dataset management and validation page.
 */
import { useState, useEffect } from 'react';
import { Database, CheckCircle, AlertTriangle, XCircle, RefreshCw, FolderOpen } from 'lucide-react';
import { datasetApi } from '../services/api';
import LoadingSpinner from '../components/LoadingSpinner';
import DisclaimerBanner from '../components/DisclaimerBanner';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';

export default function Dataset() {
  const [dataset, setDataset] = useState(null);
  const [loading, setLoading] = useState(true);
  const [validating, setValidating] = useState(false);
  const [customPath, setCustomPath] = useState('');
  const [error, setError] = useState(null);

  const fetchSummary = async (path = null) => {
    setLoading(true);
    setError(null);
    try {
      const data = await datasetApi.getSummary(path || null);
      setDataset(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const handleValidate = async () => {
    setValidating(true);
    setError(null);
    try {
      const data = await datasetApi.validate(customPath || null);
      setDataset(data);
    } catch (e) {
      setError(e.message);
    } finally {
      setValidating(false);
    }
  };

  useEffect(() => {
    fetchSummary();
  }, []);

  const chartData = dataset?.class_distribution?.map((c) => ({
    label: c.label,
    count: c.count,
  })) || [];

  return (
    <div className="max-w-5xl mx-auto px-4 sm:px-6 py-8 space-y-6 animate-fade-in">
      <div className="flex items-center gap-3">
        <Database className="w-7 h-7 text-navy-500" />
        <div>
          <h1 className="section-title">Dataset Management</h1>
          <p className="text-slate-500 text-sm">Scan, validate, and inspect your fingerprint dataset</p>
        </div>
      </div>

      <DisclaimerBanner compact />

      {/* ── Path Config ── */}
      <div className="card p-6">
        <h2 className="font-semibold text-navy-500 mb-3 flex items-center gap-2">
          <FolderOpen className="w-4 h-4" /> Dataset Directory
        </h2>
        <div className="flex gap-3">
          <input
            type="text"
            value={customPath}
            onChange={(e) => setCustomPath(e.target.value)}
            placeholder="data/raw (default) — or enter custom path"
            className="flex-1 border border-slate-200 rounded-lg px-4 py-2.5 text-sm focus:outline-none focus:ring-2 focus:ring-navy-500/30 focus:border-navy-500"
            id="dataset-path-input"
          />
          <button
            onClick={handleValidate}
            disabled={validating}
            className="btn-primary text-sm"
            id="validate-dataset-btn"
          >
            {validating ? 'Scanning…' : 'Scan & Validate'}
          </button>
          <button
            onClick={() => fetchSummary()}
            className="btn-secondary text-sm"
            id="refresh-dataset-btn"
            title="Refresh"
          >
            <RefreshCw className={`w-4 h-4 ${loading ? 'animate-spin' : ''}`} />
          </button>
        </div>
        <p className="text-xs text-slate-400 mt-2">
          Expected structure: <code className="bg-slate-100 px-1 rounded">dataset_root/ClassName/image.jpg</code>{' '}
          or a CSV manifest with <code className="bg-slate-100 px-1 rounded">image_path, label</code> columns.
        </p>
      </div>

      {error && (
        <div className="bg-red-50 border border-red-200 rounded-xl p-4 flex items-start gap-3 text-red-700 text-sm">
          <XCircle className="w-5 h-5 mt-0.5 flex-shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {loading && <LoadingSpinner label="Scanning dataset…" />}

      {!loading && dataset && (
        <>
          {/* ── Status ── */}
          <div className={`card p-6 border-l-4 ${dataset.is_valid ? 'border-l-emerald-400' : 'border-l-red-400'}`}>
            <div className="flex items-center gap-3 mb-2">
              {dataset.is_valid
                ? <CheckCircle className="w-6 h-6 text-emerald-500" />
                : <XCircle className="w-6 h-6 text-red-500" />}
              <h2 className="text-lg font-semibold text-navy-500">
                {dataset.is_valid ? 'Dataset Valid — Ready for Training' : 'Dataset Not Ready'}
              </h2>
            </div>
            <p className="text-sm text-slate-600">
              Path: <code className="bg-slate-100 px-1.5 rounded text-xs">{dataset.dataset_path}</code>
            </p>
          </div>

          {/* ── Stats Grid ── */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            {[
              { label: 'Total Images', value: dataset.total_images, color: 'text-navy-500' },
              { label: 'Classes', value: dataset.class_distribution.length, color: 'text-purple-600' },
              { label: 'Unreadable', value: dataset.unreadable_images, color: dataset.unreadable_images > 0 ? 'text-amber-600' : 'text-slate-400' },
              { label: 'Duplicates', value: dataset.duplicate_count, color: dataset.duplicate_count > 0 ? 'text-amber-600' : 'text-slate-400' },
            ].map(({ label, value, color }) => (
              <div key={label} className="card p-4 text-center">
                <div className={`text-3xl font-bold ${color}`}>{value}</div>
                <div className="text-sm text-slate-500 mt-1">{label}</div>
              </div>
            ))}
          </div>

          {/* ── Class Distribution Chart ── */}
          {chartData.length > 0 && (
            <div className="card p-6">
              <h2 className="font-semibold text-navy-500 mb-4">Class Distribution</h2>
              <ResponsiveContainer width="100%" height={250}>
                <BarChart data={chartData} margin={{ top: 5, right: 20, bottom: 5, left: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                  <XAxis dataKey="label" tick={{ fontSize: 12 }} />
                  <YAxis tick={{ fontSize: 12 }} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#1a237e" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
              <p className="text-xs text-slate-400 mt-3 text-center">
                Imbalanced classes may affect model evaluation reliability.
              </p>
            </div>
          )}

          {/* ── Warnings ── */}
          {dataset.warnings.length > 0 && (
            <div className="card p-5">
              <h3 className="font-semibold text-amber-700 mb-3 flex items-center gap-2">
                <AlertTriangle className="w-4 h-4" /> Warnings ({dataset.warnings.length})
              </h3>
              <ul className="space-y-2">
                {dataset.warnings.map((w, i) => (
                  <li key={i} className="text-sm text-amber-700 bg-amber-50 rounded-lg px-3 py-2">
                    {w}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {/* ── Errors ── */}
          {dataset.errors.length > 0 && (
            <div className="card p-5">
              <h3 className="font-semibold text-red-700 mb-3 flex items-center gap-2">
                <XCircle className="w-4 h-4" /> Errors ({dataset.errors.length})
              </h3>
              <ul className="space-y-2">
                {dataset.errors.map((e, i) => (
                  <li key={i} className="text-sm text-red-700 bg-red-50 rounded-lg px-3 py-2">
                    {e}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {/* ── Dataset Setup Guide ── */}
          {!dataset.is_valid && (
            <div className="card p-6 bg-blue-50 border border-blue-200">
              <h3 className="font-semibold text-blue-800 mb-3">📋 How to Set Up the Dataset</h3>
              <ol className="text-sm text-blue-700 space-y-2 list-decimal list-inside">
                <li>Download the dataset from Kaggle: <code className="bg-blue-100 px-1 rounded">rajumavinmar/finger-print-based-blood-group-dataset</code></li>
                <li>Extract the ZIP file to <code className="bg-blue-100 px-1 rounded">data/raw/</code></li>
                <li>Expected structure: <code className="bg-blue-100 px-1 rounded">data/raw/A+/</code>, <code className="bg-blue-100 px-1 rounded">data/raw/B+/</code>, etc.</li>
                <li>Click "Scan & Validate" above to verify the dataset.</li>
              </ol>
            </div>
          )}
        </>
      )}
    </div>
  );
}
