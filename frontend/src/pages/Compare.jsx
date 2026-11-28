/**
 * Compare.jsx — Model comparison page with benchmarks and confusion matrices (CNN removed).
 */
import { useState, useEffect } from 'react';
import { BarChart3, Trophy, Clock, Target, RefreshCw, Award, CheckCircle2 } from 'lucide-react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  ResponsiveContainer,
} from 'recharts';
import { evaluationApi } from '../services/api';
import LoadingSpinner from '../components/LoadingSpinner';
import DisclaimerBanner from '../components/DisclaimerBanner';

const MODEL_DISPLAY = {
  hog_rf: { name: 'HOG + Random Forest', color: '#dc2626' },
  ensemble: { name: 'AI Consensus Ensemble', color: '#b91c1c' },
  lbp_svm: { name: 'LBP + SVM', color: '#64748b' },
};

function ConfusionMatrix({ matrix, classes, modelName }) {
  if (!matrix || !classes) return null;
  const max = Math.max(...matrix.flat().filter(Boolean));
  return (
    <div className="card-clinical p-5">
      <h3 className="text-sm font-bold text-clinical-950 mb-3 text-center">{modelName} Confusion Matrix</h3>
      <div className="overflow-auto">
        <table className="mx-auto text-xs border-collapse">
          <thead>
            <tr>
              <th className="p-1 text-slate-400 font-mono text-[10px]">True ↓ / Pred →</th>
              {classes.map((c) => (
                <th key={c} className="p-1 font-bold text-clinical-950 min-w-8">{c}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={i}>
                <td className="p-1 font-bold text-clinical-950">{classes[i]}</td>
                {row.map((val, j) => {
                  const intensity = max > 0 ? val / max : 0;
                  const bg = i === j
                    ? `rgba(220, 38, 38, ${0.12 + intensity * 0.75})`
                    : `rgba(100, 116, 139, ${intensity * 0.25})`;
                  return (
                    <td
                      key={j}
                      className="p-1 text-center min-w-8 rounded font-semibold"
                      style={{ background: bg, color: intensity > 0.5 ? '#fff' : '#0f172a' }}
                    >
                      {val}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default function Compare() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const fetchData = async () => {
    setLoading(true);
    setError(null);
    try {
      const summary = await evaluationApi.getSummary();
      // Filter out CNN
      const filteredModels = (summary.models || []).filter((m) => m.model_name !== 'cnn');
      setData({ ...summary, models: filteredModels });
    } catch (e) {
      setError(e.message || 'Failed to load model comparison.');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchData();
  }, []);

  if (loading) {
    return (
      <div className="pt-32 text-center">
        <LoadingSpinner />
        <p className="text-xs text-slate-500 mt-2 font-mono">Loading Serology Benchmarks...</p>
      </div>
    );
  }

  const chartData = (data?.models || []).map((m) => ({
    name: MODEL_DISPLAY[m.model_name]?.name || m.model_name,
    Accuracy: +(m.accuracy * 100).toFixed(1),
    'Macro F1': +(m.macro_f1 * 100).toFixed(1),
    Precision: +(m.macro_precision * 100).toFixed(1),
    Recall: +(m.macro_recall * 100).toFixed(1),
  }));

  const bestModel = data?.models?.reduce((best, cur) => {
    return (cur.accuracy || 0) > (best?.accuracy || 0) ? cur : best;
  }, data?.models?.[0]);

  return (
    <div className="pt-24 pb-16 px-4 sm:px-6 max-w-7xl mx-auto space-y-8 animate-fade-in">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-crimson-50 border border-crimson-200 text-crimson-700 text-xs font-semibold mb-2">
            <BarChart3 className="w-3.5 h-3.5 text-crimson-600" />
            <span>Empirical Serology Benchmarks</span>
          </div>
          <h1 className="text-3xl font-extrabold tracking-tight text-clinical-950">
            Model <span className="text-crimson-600">Comparison & Benchmarks</span>
          </h1>
          <p className="text-slate-500 text-sm mt-1">
            Standardized evaluation on 898 unseen test samples across 8 blood groups.
          </p>
        </div>

        <button onClick={fetchData} className="btn-clinical-outline text-xs self-start sm:self-auto">
          <RefreshCw className="w-3.5 h-3.5" />
          <span>Refresh Metrics</span>
        </button>
      </div>

      <DisclaimerBanner />

      {/* Top Benchmark Summary */}
      {bestModel && (
        <div className="card-clinical p-6 border-crimson-200 bg-gradient-to-r from-crimson-50/50 via-white to-white flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
          <div className="flex items-center gap-4">
            <div className="w-12 h-12 rounded-2xl bg-crimson-600 text-white flex items-center justify-center shadow-md shadow-crimson-600/20">
              <Award className="w-6 h-6" />
            </div>
            <div>
              <span className="text-[11px] font-bold text-crimson-700 uppercase tracking-wider">Top Performing Architecture</span>
              <h3 className="text-lg font-bold text-clinical-950">
                {MODEL_DISPLAY[bestModel.model_name]?.name || bestModel.model_name}
              </h3>
              <p className="text-xs text-slate-500">
                Evaluated on 898 test images from 6,000 empirical fingerprint samples.
              </p>
            </div>
          </div>
          <div className="flex items-center gap-6 text-right font-mono">
            <div>
              <span className="text-[10px] text-slate-400 block uppercase font-bold">Accuracy</span>
              <span className="text-2xl font-black text-crimson-600">{(bestModel.accuracy * 100).toFixed(1)}%</span>
            </div>
            <div>
              <span className="text-[10px] text-slate-400 block uppercase font-bold">Macro F1</span>
              <span className="text-2xl font-black text-emerald-600">{(bestModel.macro_f1 * 100).toFixed(1)}%</span>
            </div>
          </div>
        </div>
      )}

      {/* Accuracy & Precision Chart */}
      <div className="card-clinical p-6 space-y-4">
        <h3 className="text-base font-bold text-clinical-950">Comparative Classification Metrics (%)</h3>
        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 10, right: 20, left: -10, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
              <XAxis dataKey="name" stroke="#64748b" fontSize={12} tickLine={false} />
              <YAxis domain={[0, 100]} stroke="#64748b" fontSize={12} tickLine={false} />
              <Tooltip
                contentStyle={{ background: '#fff', borderRadius: '12px', border: '1px solid #e2e8f0', fontSize: '12px' }}
              />
              <Legend wrapperStyle={{ fontSize: '12px', paddingTop: '10px' }} />
              <Bar dataKey="Accuracy" fill="#dc2626" radius={[6, 6, 0, 0]} />
              <Bar dataKey="Macro F1" fill="#10b981" radius={[6, 6, 0, 0]} />
              <Bar dataKey="Precision" fill="#3b82f6" radius={[6, 6, 0, 0]} />
              <Bar dataKey="Recall" fill="#8b5cf6" radius={[6, 6, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Metrics Table */}
      <div className="card-clinical overflow-hidden">
        <div className="p-5 border-b border-slate-100">
          <h3 className="text-base font-bold text-clinical-950">Quantitative Benchmark Summary</h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 text-slate-500 uppercase font-mono text-[10px] border-b border-slate-100">
              <tr>
                <th className="py-3 px-4">Model Architecture</th>
                <th className="py-3 px-4">Accuracy</th>
                <th className="py-3 px-4">Macro F1</th>
                <th className="py-3 px-4">Precision</th>
                <th className="py-3 px-4">Recall</th>
                <th className="py-3 px-4">Latency (ms)</th>
                <th className="py-3 px-4">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-sans">
              {(data?.models || []).map((m) => (
                <tr key={m.model_name} className="hover:bg-slate-50/60">
                  <td className="py-3.5 px-4 font-bold text-clinical-950 flex items-center gap-2">
                    <span className="w-2.5 h-2.5 rounded-full" style={{ background: MODEL_DISPLAY[m.model_name]?.color || '#dc2626' }} />
                    {MODEL_DISPLAY[m.model_name]?.name || m.model_name}
                  </td>
                  <td className="py-3.5 px-4 font-mono font-bold text-crimson-600">{(m.accuracy * 100).toFixed(1)}%</td>
                  <td className="py-3.5 px-4 font-mono font-bold text-emerald-600">{(m.macro_f1 * 100).toFixed(1)}%</td>
                  <td className="py-3.5 px-4 font-mono text-slate-600">{(m.macro_precision * 100).toFixed(1)}%</td>
                  <td className="py-3.5 px-4 font-mono text-slate-600">{(m.macro_recall * 100).toFixed(1)}%</td>
                  <td className="py-3.5 px-4 font-mono text-slate-600">{m.inference_time_ms ? `${m.inference_time_ms.toFixed(1)} ms` : '< 50 ms'}</td>
                  <td className="py-3.5 px-4">
                    <span className="badge-emerald-subtle text-[10px]">
                      <CheckCircle2 className="w-3 h-3" />
                      Evaluated
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Confusion Matrices */}
      <div className="grid md:grid-cols-2 gap-6">
        {(data?.models || []).map((m) => (
          <ConfusionMatrix
            key={m.model_name}
            matrix={m.confusion_matrix}
            classes={m.classes}
            modelName={MODEL_DISPLAY[m.model_name]?.name || m.model_name}
          />
        ))}
      </div>

    </div>
  );
}
