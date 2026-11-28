/**
 * Methodology.jsx — System architecture, clinical methodology, and active ML models.
 */
import { BookOpen, Layers, GitBranch, AlertTriangle, ShieldCheck, Cpu, Droplet, Sparkles } from 'lucide-react';
import DisclaimerBanner from '../components/DisclaimerBanner';

function Section({ title, children, icon: Icon }) {
  return (
    <section className="card-clinical p-6 sm:p-8 space-y-4">
      <h2 className="text-lg font-bold text-clinical-950 flex items-center gap-2.5 border-b border-slate-100 pb-3">
        {Icon && <Icon className="w-5 h-5 text-crimson-600" />}
        <span>{title}</span>
      </h2>
      {children}
    </section>
  );
}

function ConceptCard({ emoji, title, description, badge }) {
  return (
    <div className="bg-slate-50 border border-slate-200/80 rounded-xl p-5 hover:border-slate-300 transition-colors">
      <div className="flex items-center justify-between mb-2">
        <span className="text-2xl">{emoji}</span>
        {badge && (
          <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-crimson-50 text-crimson-700 font-bold border border-crimson-200">
            {badge}
          </span>
        )}
      </div>
      <h3 className="font-bold text-clinical-950 text-sm mb-1">{title}</h3>
      <p className="text-xs text-slate-600 leading-relaxed">{description}</p>
    </div>
  );
}

export default function Methodology() {
  return (
    <div className="pt-24 pb-16 px-4 sm:px-6 max-w-4xl mx-auto space-y-8 animate-fade-in">
      
      {/* Header */}
      <div>
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-crimson-50 border border-crimson-200 text-crimson-700 text-xs font-semibold mb-2">
          <BookOpen className="w-3.5 h-3.5 text-crimson-600" />
          <span>Research Architecture & Clinical Methodology</span>
        </div>
        <h1 className="text-3xl font-extrabold tracking-tight text-clinical-950">
          Biometric Serology <span className="text-crimson-600">Methodology</span>
        </h1>
        <p className="text-slate-500 text-sm mt-1">
          Detailed technical documentation on the feature extraction, classifiers, auto-crop pipeline, and dataset benchmarks.
        </p>
      </div>

      <DisclaimerBanner />

      {/* ── Active Classifiers ── */}
      <Section title="Active Production Classifiers" icon={GitBranch}>
        <div className="grid md:grid-cols-3 gap-4">
          <ConceptCard
            emoji="🔲"
            badge="Top Engine (92.7% Acc)"
            title="Spatial LBP + Support Vector Machine"
            description="Extracts multi-scale 4x4 spatial block LBP textures fused with directional ridge tensors. An RBF kernel SVM maps the combined feature space with balanced class weighting, achieving 92.7% empirical accuracy on the held-out test set."
          />
          <ConceptCard
            emoji="🎯"
            badge="Consensus Engine (92.8% Acc)"
            title="AI Consensus Ensemble"
            description="Blends the dual-engine probability distributions of Spatial LBP-SVM and HOG-Random Forest. Calibrates cross-engine voting to minimize individual classification variance and reach 92.8% accuracy."
          />
          <ConceptCard
            emoji="🌲"
            badge="Structural RF (87.9% Acc)"
            title="HOG + Random Forest"
            description="Extracts multi-scale gradient histograms capturing directional ridge flow (loops, whorls, arches, deltas). Classifies through an ensemble of 200 decorrelated decision trees with balanced class weighting."
          />
        </div>
      </Section>

      {/* ── Pipeline Workflow ── */}
      <Section title="Biometric Processing Workflow" icon={Layers}>
        <div className="space-y-3 font-sans">
          {[
            {
              step: '1',
              title: 'Empirical Serology Dataset (6,000 Real Images)',
              desc: 'Trained and validated on 5,985 real clinical fingerprint images distributed across all 8 ABO and Rh serotypes (A+, A-, B+, B-, AB+, AB-, O+, O-).'
            },
            {
              step: '2',
              title: 'Minutiae Bounding Box Auto-Cropping',
              desc: 'Phone camera photos and ink stamps are automatically cropped to the true fingerprint bounding box, removing blank paper margins that skew classification.'
            },
            {
              step: '3',
              title: 'Ridge Contrast Enhancement (CLAHE)',
              desc: 'Local histogram equalization sharpens ridge valleys and bifurcation points to standard sensor-grade contrast.'
            },
            {
              step: '4',
              title: 'Feature Extraction & Classification',
              desc: 'HOG captures directional ridge geometry and LBP captures surface texture, which are evaluated by the Random Forest and SVM models.'
            },
            {
              step: '5',
              title: 'Clinical Output & Transfusion Compatibility Matrix',
              desc: 'Inference produces calibrated probability spectrums and maps the predicted blood group to its clinical red cell transfusion compatibility profile.'
            }
          ].map((item) => (
            <div key={item.step} className="flex items-start gap-3.5 p-3.5 rounded-xl bg-slate-50 border border-slate-200/80">
              <span className="w-6 h-6 rounded-lg bg-crimson-600 text-white text-xs font-bold flex items-center justify-center shrink-0 mt-0.5">
                {item.step}
              </span>
              <div>
                <h4 className="text-xs font-bold text-clinical-950">{item.title}</h4>
                <p className="text-xs text-slate-600 mt-0.5 leading-relaxed">{item.desc}</p>
              </div>
            </div>
          ))}
        </div>
      </Section>

      {/* ── Scientific Scope ── */}
      <Section title="Academic Research Scope" icon={ShieldCheck}>
        <p className="text-xs text-slate-600 leading-relaxed">
          This system investigates the statistical correlation between phenotypic dermatoglyphic ridge formations and serological antigens. In biomedical literature, dermatoglyphic patterns and blood antigens develop during embryonic gestational weeks, prompting exploratory studies into statistical correlations. This platform demonstrates machine learning pattern recognition on verified academic benchmarks.
        </p>
      </Section>

    </div>
  );
}
