/**
 * App.jsx — Root application with routing.
 */
import { BrowserRouter, Routes, Route } from 'react-router-dom';
import Navbar from './components/Navbar';
import Home from './pages/Home';
import Dataset from './pages/Dataset';
import Predict from './pages/Predict';
import Compare from './pages/Compare';
import Methodology from './pages/Methodology';

export default function App() {
  return (
    <BrowserRouter>
      <div className="min-h-screen bg-slate-50">
        <Navbar />
        {/* Offset for fixed navbar */}
        <main className="pt-16">
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/dataset" element={<Dataset />} />
            <Route path="/predict" element={<Predict />} />
            <Route path="/compare" element={<Compare />} />
            <Route path="/methodology" element={<Methodology />} />
            <Route path="*" element={
              <div className="text-center py-32 text-slate-400">
                <p className="text-xl font-semibold">404 — Page not found</p>
              </div>
            } />
          </Routes>
        </main>
        {/* Footer */}
        <footer className="mt-16 border-t border-slate-200 py-6 text-center text-xs text-slate-400">
          BloodPrint AI — Academic Research Project · Python + FastAPI + React · 
          Experimental use only — not a medical diagnostic tool.
        </footer>
      </div>
    </BrowserRouter>
  );
}
