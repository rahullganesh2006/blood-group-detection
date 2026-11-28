/**
 * Navbar.jsx — Clean navigation with the highlighted Blood Group Scanner button placed on the far right.
 */
import { Link, useLocation } from 'react-router-dom';
import { 
  Droplet, 
  BarChart3, 
  ScanLine, 
  Database, 
  BookOpen, 
  LayoutDashboard
} from 'lucide-react';

const navItems = [
  { path: '/', label: 'Overview', icon: LayoutDashboard },
  { path: '/dataset', label: 'Dataset', icon: Database },
  { path: '/compare', label: 'Benchmarks', icon: BarChart3 },
  { path: '/methodology', label: 'Methodology', icon: BookOpen },
];

export default function Navbar() {
  const location = useLocation();
  const isScannerActive = location.pathname === '/predict';

  return (
    <nav className="fixed top-0 left-0 right-0 z-50 px-4 sm:px-6 pt-3">
      <div className="max-w-7xl mx-auto bg-white/95 backdrop-blur-md border border-slate-200/90 rounded-2xl shadow-sm px-4 py-2.5">
        <div className="flex items-center justify-between">
          
          {/* Brand */}
          <Link to="/" className="flex items-center gap-3 group">
            <div className="w-10 h-10 rounded-xl bg-crimson-600 flex items-center justify-center text-white shadow-sm group-hover:bg-crimson-700 transition-colors">
              <Droplet className="w-5 h-5 fill-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-base font-extrabold text-clinical-900 tracking-tight">
                  HemoPrint <span className="text-crimson-600">AI</span>
                </span>
                <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-crimson-50 text-crimson-700 font-semibold border border-crimson-200">
                  Medical Serology
                </span>
              </div>
              <div className="text-[11px] text-slate-500 font-medium">
                Fingerprint Minutiae to Blood Group
              </div>
            </div>
          </Link>

          {/* Standard Nav Items (Centered) */}
          <div className="hidden md:flex items-center gap-1.5">
            {navItems.map(({ path, label, icon: Icon }) => {
              const isActive = location.pathname === path;
              return (
                <Link
                  key={path}
                  to={path}
                  className={`px-3.5 py-2 rounded-xl text-xs font-semibold transition-all duration-150 flex items-center gap-1.5 ${
                    isActive
                      ? 'bg-slate-100 text-clinical-950 font-bold'
                      : 'text-slate-600 hover:text-clinical-900 hover:bg-slate-100/70'
                  }`}
                >
                  <Icon className={`w-3.5 h-3.5 ${isActive ? 'text-crimson-600' : 'text-slate-400'}`} />
                  <span>{label}</span>
                </Link>
              );
            })}
          </div>

          {/* Far Right: Highlighted Blood Group Scanner Button */}
          <div className="flex items-center">
            <Link
              to="/predict"
              className={`px-4 py-2 rounded-xl text-xs font-bold transition-all duration-200 flex items-center gap-2 shadow-sm ${
                isScannerActive
                  ? 'bg-crimson-600 text-white shadow-md shadow-crimson-600/30 ring-2 ring-crimson-600 ring-offset-1'
                  : 'bg-crimson-600 text-white hover:bg-crimson-700 hover:shadow-md hover:shadow-crimson-600/25 active:scale-95'
              }`}
            >
              <ScanLine className="w-4 h-4 text-white" />
              <span>Blood Group Scanner</span>
              <span className="w-1.5 h-1.5 rounded-full bg-white animate-pulse" />
            </Link>
          </div>

        </div>
      </div>
    </nav>
  );
}
