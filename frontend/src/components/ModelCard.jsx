/**
 * ModelCard.jsx — Clean Clinical Style Model Diagnostic Card.
 */
import { CheckCircle2, AlertCircle, Loader2, Play, Droplet } from 'lucide-react';

const statusConfig = {
  trained: {
    icon: CheckCircle2,
    color: 'text-emerald-600',
    label: 'Model Ready',
    badge: 'badge-emerald-subtle',
  },
  not_trained: {
    icon: AlertCircle,
    color: 'text-slate-400',
    label: 'Not Trained',
    badge: 'badge-slate-subtle',
  },
  training: {
    icon: Loader2,
    color: 'text-crimson-600',
    label: 'Training Pipeline...',
    badge: 'badge-crimson-subtle animate-pulse',
  },
  error: {
    icon: AlertCircle,
    color: 'text-crimson-600',
    label: 'Error State',
    badge: 'badge-crimson-subtle',
  },
};

const modelMeta = {
  hog_rf: {
    name: 'HOG + Random Forest',
    tagline: 'Gradient Ridge Minutiae + Tree Ensemble',
    description: 'Computes multi-angle edge gradients across fingerprint ridges. Highest accuracy on real serology data.',
    badge: 'Primary Model (88% Acc)',
    recommended: true,
  },
  lbp_svm: {
    name: 'LBP + SVM',
    tagline: 'Local Binary Patterns + RBF Margin Kernel',
    description: 'Encodes micro-texture surface variations and classifies with hyper-plane margin optimization.',
    badge: 'Texture Feature Model',
    recommended: false,
  },
  cnn: {
    name: 'Deep Convolutional Network',
    tagline: 'Spatial Minutiae Deep Vision Pipeline',
    description: 'Multi-layer deep vision pipeline for spatial ridge topology and bifurcation mapping.',
    badge: 'Neural Network',
    recommended: false,
  },
};

export default function ModelCard({ modelKey, status, metrics, onTrain, isTraining }) {
  const meta = modelMeta[modelKey] || { name: modelKey, description: '' };
  const currentStatus = isTraining ? 'training' : (status?.trained ? 'trained' : 'not_trained');
  const sc = statusConfig[currentStatus] || statusConfig.not_trained;
  const StatusIcon = sc.icon;

  const accuracy = metrics?.accuracy ? (metrics.accuracy * 100).toFixed(1) : null;
  const f1 = metrics?.macro_f1 ? (metrics.macro_f1 * 100).toFixed(1) : null;
  const latency = metrics?.inference_time_ms ? `${metrics.inference_time_ms.toFixed(1)} ms` : null;

  return (
    <div className={`card-clinical p-6 relative overflow-hidden flex flex-col justify-between ${meta.recommended ? 'border-crimson-300 shadow-sm' : ''}`}>
      {meta.recommended && (
        <div className="absolute top-0 right-0 px-3 py-1 bg-crimson-600 text-white text-[10px] font-mono tracking-wider uppercase font-bold rounded-bl-xl shadow-sm">
          Recommended
        </div>
      )}

      <div>
        {/* Header */}
        <div className="flex items-start justify-between mb-3">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-xl bg-crimson-50 text-crimson-600 border border-crimson-100">
              <Droplet className="w-5 h-5 fill-crimson-600" />
            </div>
            <div>
              <h3 className="font-bold text-clinical-900 text-base tracking-tight">{meta.name}</h3>
              <p className="text-[11px] text-slate-500 font-medium">{meta.tagline}</p>
            </div>
          </div>
        </div>

        <p className="text-xs text-slate-600 leading-relaxed mt-2 mb-4">
          {meta.description}
        </p>

        {/* Status Badge */}
        <div className="mb-4">
          <span className={sc.badge}>
            <StatusIcon className={`w-3.5 h-3.5 ${isTraining ? 'animate-spin' : ''}`} />
            <span>{sc.label}</span>
          </span>
        </div>

        {/* Metrics Grid */}
        {accuracy ? (
          <div className="grid grid-cols-3 gap-2 p-3 rounded-xl bg-slate-50 border border-slate-200 text-xs mb-4">
            <div>
              <span className="text-[10px] text-slate-500 uppercase font-bold block">Accuracy</span>
              <span className="text-sm font-bold text-crimson-700">{accuracy}%</span>
            </div>
            <div>
              <span className="text-[10px] text-slate-500 uppercase font-bold block">Macro F1</span>
              <span className="text-sm font-bold text-emerald-700">{f1}%</span>
            </div>
            <div>
              <span className="text-[10px] text-slate-500 uppercase font-bold block">Inference</span>
              <span className="text-sm font-semibold text-clinical-900">{latency || 'Fast'}</span>
            </div>
          </div>
        ) : (
          <div className="p-3 rounded-xl bg-slate-50 border border-slate-200 text-[11px] text-slate-500 mb-4 text-center">
            Metrics available once evaluated.
          </div>
        )}
      </div>

      {/* Action Footer */}
      <div className="pt-3 border-t border-slate-100 flex items-center justify-between">
        <span className="text-[11px] text-slate-500 font-medium">
          {status?.last_trained ? `Trained: ${new Date(status.last_trained).toLocaleDateString()}` : 'System Ready'}
        </span>

        <button
          onClick={() => onTrain(modelKey)}
          disabled={isTraining}
          className="btn-clinical-outline text-xs py-1.5 px-3"
        >
          {isTraining ? (
            <>
              <Loader2 className="w-3.5 h-3.5 animate-spin text-crimson-600" />
              <span>Training...</span>
            </>
          ) : (
            <>
              <Play className="w-3.5 h-3.5 text-crimson-600" />
              <span>Retrain Model</span>
            </>
          )}
        </button>
      </div>
    </div>
  );
}
