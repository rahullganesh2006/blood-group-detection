/**
 * DisclaimerBanner.jsx — Mayo Clinic / Hospital Protocol Notice Banner.
 */
import { useState } from 'react';
import { AlertCircle, ChevronDown, ChevronUp } from 'lucide-react';

export default function DisclaimerBanner() {
  const [open, setOpen] = useState(false);

  return (
    <div className="mb-6 rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden transition-all duration-200">
      <div 
        onClick={() => setOpen(!open)}
        className="px-4 py-2.5 flex items-center justify-between cursor-pointer hover:bg-slate-50 transition-colors"
      >
        <div className="flex items-center gap-2.5 text-xs text-clinical-700">
          <AlertCircle className="w-4 h-4 text-crimson-600 shrink-0" />
          <span className="font-semibold text-clinical-900">Academic & Clinical Research Notice:</span>
          <span className="text-slate-500 hidden sm:inline">
            Fingerprint dermatoglyphic minutiae statistical mapping to ABO / Rh serotypes.
          </span>
        </div>
        <div className="flex items-center gap-1 text-[11px] font-semibold text-crimson-600">
          <span>{open ? 'Hide details' : 'Protocol details'}</span>
          {open ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
        </div>
      </div>

      {open && (
        <div className="px-4 pb-3 pt-2 border-t border-slate-100 text-xs text-slate-600 space-y-1.5 leading-relaxed bg-slate-50/50">
          <p>
            • This academic system correlates dermatoglyphic patterns (loops, whorls, arches) to blood serotypes (A, B, AB, O, Rh+/-) using Machine Learning (HOG+RF, LBP+SVM).
          </p>
          <p>
            • All outputs represent algorithmic correlations. <strong className="text-clinical-900">They do not replace in-vitro agglutination antibody tests</strong> for clinical blood transfusion or cross-matching.
          </p>
        </div>
      )}
    </div>
  );
}
