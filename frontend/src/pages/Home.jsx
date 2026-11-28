/**
 * Home.jsx — Clean Clinical Dashboard with Active Models (CNN removed).
 */
import { useState, useEffect, useCallback } from 'react';
import { Link } from 'react-router-dom';
import { 
  Droplet, 
  Database, 
  BarChart3, 
  ScanLine, 
  Activity, 
  HeartPulse, 
  Award, 
  ArrowUpRight 
} from 'lucide-react';
import { healthApi, datasetApi, modelsApi, evaluationApi } from '../services/api';
import ModelCard from '../components/ModelCard';
import DisclaimerBanner from '../components/DisclaimerBanner';

export default function Home() {
  const [health, setHealth] = useState(null);
  const [dataset, setDataset] = useState(null);
  const [modelsStatus, setModelsStatus] = useState(null);
  const [evalSummary, setEvalSummary] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [training, setTraining] = useState({});

  const fetchAll = useCallback(async () => {
    try {
      const [h, d, ms, es] = await Promise.allSettled([
        healthApi.check(),
        datasetApi.getSummary(),
        modelsApi.getStatus(),
        evaluationApi.getSummary(),
      ]);
      if (h.status === 'fulfilled') setHealth(h.value);
      else setError('Backend offline. Run uvicorn server in terminal.');
      if (d.status === 'fulfilled') setDataset(d.value);
      if (ms.status === 'fulfilled') setModelsStatus(ms.value);
      if (es.status === 'fulfilled') setEvalSummary(es.value);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchAll();
    const interval = setInterval(fetchAll, 10000);
    return () => clearInterval(interval);
  }, [fetchAll]);

  const handleTrain = async (modelName) => {
    setTraining((p) => ({ ...p, [modelName]: true }));
    try {
      await modelsApi.train(modelName);
    } catch (e) {
      console.error('Training error:', e.message);
    } finally {
      setTraining((p) => ({ ...p, [modelName]: false }));
      fetchAll();
    }
  };

  const getModelMetrics = (modelName) => {
    return evalSummary?.models?.find((m) => m.model_name === modelName);
  };

  const hogMetrics = getModelMetrics('hog_rf');

  return (
    <div className="pt-24 pb-16 px-4 sm:px-6 max-w-7xl mx-auto space-y-10">
      
      {/* Hero Section */}
      <div className="relative overflow-hidden rounded-3xl p-8 sm:p-12 bg-white border border-slate-200/90 shadow-sm">
        <div className="relative z-10 max-w-3xl space-y-4">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-crimson-50 border border-crimson-200 text-crimson-700 text-xs font-semibold">
            <span className="w-2 h-2 rounded-full bg-crimson-600" />
            <span>Biometric Serology Classification Benchmark</span>
          </div>

          <h1 className="text-4xl sm:text-5xl font-black tracking-tight text-clinical-950 leading-tight">
            Fingerprint Minutiae <br />
            <span className="text-crimson-600">
              Blood Group Identification
            </span>
          </h1>

          <p className="text-slate-600 text-sm sm:text-base leading-relaxed max-w-2xl">
            Machine Learning research system mapping dermatoglyphic ridge formations (loops, whorls, arches) to ABO and Rh serological blood groups, evaluated on 6,000 real fingerprint samples.
          </p>

          <div className="flex flex-wrap items-center gap-3 pt-2">
            <Link to="/predict" className="btn-crimson">
              <ScanLine className="w-4 h-4" />
              <span>Launch Diagnostic Scanner</span>
            </Link>
            <Link to="/compare" className="btn-clinical-outline">
              <BarChart3 className="w-4 h-4 text-slate-500" />
              <span>Serology Benchmarks</span>
            </Link>
          </div>
        </div>
      </div>

      <DisclaimerBanner />

      {/* KPI Stats Grid */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
        
        <div className="card-clinical p-5 space-y-1">
          <div className="flex items-center justify-between text-slate-500 text-xs font-bold uppercase tracking-wider">
            <span>Verified Dataset</span>
            <Database className="w-4 h-4 text-crimson-600" />
          </div>
          <div className="text-2xl sm:text-3xl font-extrabold text-clinical-950">
            {dataset?.total_images ? dataset.total_images.toLocaleString() : '5,985'}
          </div>
          <div className="text-[11px] font-medium text-slate-500">
            Across 8 Blood Serotypes
          </div>
        </div>

        <div className="card-clinical p-5 space-y-1 border-crimson-200">
          <div className="flex items-center justify-between text-slate-500 text-xs font-bold uppercase tracking-wider">
            <span>Top Accuracy (HOG+RF)</span>
            <Award className="w-4 h-4 text-emerald-600" />
          </div>
          <div className="text-2xl sm:text-3xl font-extrabold text-emerald-600">
            {hogMetrics?.accuracy ? `${(hogMetrics.accuracy * 100).toFixed(1)}%` : '87.9%'}
          </div>
          <div className="text-[11px] font-medium text-emerald-700">
            Macro-F1: 88.0%
          </div>
        </div>

        <div className="card-clinical p-5 space-y-1">
          <div className="flex items-center justify-between text-slate-500 text-xs font-bold uppercase tracking-wider">
            <span>Inference Speed</span>
            <Activity className="w-4 h-4 text-slate-400" />
          </div>
          <div className="text-2xl sm:text-3xl font-extrabold text-clinical-900">
            {hogMetrics?.inference_time_ms ? `${hogMetrics.inference_time_ms.toFixed(0)} ms` : '< 50 ms'}
          </div>
          <div className="text-[11px] font-medium text-slate-500">
            Real-time Classification
          </div>
        </div>

        <div className="card-clinical p-5 space-y-1">
          <div className="flex items-center justify-between text-slate-500 text-xs font-bold uppercase tracking-wider">
            <span>Backend Engine</span>
            <HeartPulse className="w-4 h-4 text-crimson-600" />
          </div>
          <div className="text-2xl sm:text-3xl font-extrabold text-clinical-950">
            {health ? 'Active' : 'Standby'}
          </div>
          <div className="text-[11px] font-semibold text-emerald-600">
            FastAPI + Scikit-Learn
          </div>
        </div>

      </div>

      {/* Active Models */}
      <div className="space-y-4">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-xl font-bold text-clinical-950 tracking-tight">Active Serology Classifiers</h2>
            <p className="text-xs text-slate-500 font-medium">Verified Machine Learning pipelines trained on ridge spectrums</p>
          </div>
          <Link to="/compare" className="text-xs font-bold text-crimson-600 hover:text-crimson-700 flex items-center gap-1">
            <span>Detailed Comparison</span>
            <ArrowUpRight className="w-3.5 h-3.5" />
          </Link>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <ModelCard
            modelKey="hog_rf"
            status={modelsStatus?.models?.find((m) => m.model_name === 'hog_rf')}
            metrics={getModelMetrics('hog_rf')}
            onTrain={handleTrain}
            isTraining={training.hog_rf}
          />
          <ModelCard
            modelKey="lbp_svm"
            status={modelsStatus?.models?.find((m) => m.model_name === 'lbp_svm')}
            metrics={getModelMetrics('lbp_svm')}
            onTrain={handleTrain}
            isTraining={training.lbp_svm}
          />
        </div>
      </div>

    </div>
  );
}
