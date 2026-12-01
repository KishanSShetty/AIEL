import React, { useEffect, useState } from 'react';
import Dashboard from './components/Dashboard';
import MriDetector from './components/MriDetector';
import Predict from './components/Predict';
import Classify from './components/Classify';
import About from './components/About';
import { api } from './api';

const TABS = [
  { id: 'dashboard', label: '📊 Overview' },
  { id: 'mri',       label: '🧠 MRI & Multimodal' },
  { id: 'predict',   label: '🩺 Biomarkers' },
  { id: 'classify',  label: '🔬 Experiments' },
  { id: 'about',     label: '📖 About' },
];

export default function App() {
  const [tab, setTab] = useState('mri');
  const [info, setInfo] = useState(null);
  const [connected, setConnected] = useState(null); // null=checking, true, false

  useEffect(() => {
    api.getInfo()
      .then(d => { setInfo(d); setConnected(true); })
      .catch(() => setConnected(false));
  }, []);

  return (
    <div className="app">
      <nav className="navbar">
        <div>
          <div className="navbar-brand">
            🧠 Alzheimer's Multimodal Classifier
          </div>
          <div className="navbar-brand">
            <span>MRI Vision Transformer + Empirical & Simulated Biomarkers</span>
          </div>
        </div>

        <div className="nav-tabs">
          {TABS.map(t => (
            <button key={t.id} className={`nav-tab ${tab === t.id ? 'active' : ''}`}
              onClick={() => setTab(t.id)}>
              {t.label}
            </button>
          ))}
        </div>

        <div style={{
          marginLeft: 'auto',
          display: 'flex', alignItems: 'center', gap: '0.4rem',
          fontSize: '0.75rem',
          color: connected === null ? '#94a3b8' : connected ? '#10b981' : '#ef4444'
        }}>
          <div style={{
            width: 8, height: 8, borderRadius: '50%',
            background: connected === null ? '#94a3b8' : connected ? '#10b981' : '#ef4444',
            boxShadow: connected ? '0 0 6px #10b981' : 'none'
          }} />
          {connected === null ? 'Connecting…' : connected ? 'API Online' : 'API Offline'}
        </div>
      </nav>

      <main className="main">
        {connected === false && (
          <div className="alert alert-error" style={{ marginBottom: '1.5rem' }}>
            ⚠️ <strong>Cannot reach backend API</strong> at <code>{api.baseUrl}</code>.
            Please start the backend from <code>backend/</code> using <code>uvicorn app:app --port 8000</code>.
          </div>
        )}

        {tab === 'dashboard' && <Dashboard info={info} />}
        {tab === 'mri'       && <MriDetector info={info} />}
        {tab === 'predict'   && <Predict />}
        {tab === 'classify'  && <Classify />}
        {tab === 'about'     && <About />}
      </main>

      <footer style={{
        textAlign: 'center', padding: '1.5rem',
        color: '#475569', fontSize: '0.75rem',
        borderTop: '1px solid #1e293b',
      }}>
        Research demo only. Not a medical device. Not for diagnosis. · Based on Triebkorn et al. (2022) & OASIS ViT ·
        <a href="https://alz-journals.onlinelibrary.wiley.com/doi/full/10.1002/trc2.12303"
          target="_blank" rel="noreferrer"
          style={{ color: '#6366f1', marginLeft: '0.3rem' }}>
          Original Paper
        </a>
      </footer>
    </div>
  );
}
