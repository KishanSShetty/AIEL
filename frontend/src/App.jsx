import React, { useEffect, useState } from 'react';
import Dashboard from './components/Dashboard';
import Classify from './components/Classify';
import Predict from './components/Predict';
import About from './components/About';
import { api } from './api';

const TABS = [
  { id: 'dashboard', label: '📊 Overview', icon: '📊' },
  { id: 'classify',  label: '🔬 Classify',  icon: '🔬' },
  { id: 'predict',   label: '🩺 Predict',   icon: '🩺' },
  { id: 'about',     label: '📖 About',     icon: '📖' },
];

export default function App() {
  const [tab, setTab] = useState('dashboard');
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
            🧠 Alzheimer's ML Classifier
          </div>
          <div className="navbar-brand">
            <span>Combining Empirical + Simulated Brain Features</span>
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

        {/* Connection status */}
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
            ⚠️ <strong>Cannot reach backend API</strong> at <code>http://localhost:8000</code>.
            Please start the backend: <code>uvicorn app:app --reload</code> from the <code>backend/</code> directory.
          </div>
        )}

        {tab === 'dashboard' && <Dashboard info={info} />}
        {tab === 'classify'  && <Classify />}
        {tab === 'predict'   && <Predict />}
        {tab === 'about'     && <About />}
      </main>

      <footer style={{
        textAlign: 'center', padding: '1.5rem',
        color: '#475569', fontSize: '0.75rem',
        borderTop: '1px solid #1e293b',
      }}>
        Based on Triebkorn et al. (2022) · Brain Simulation Section, Charité Universitätsmedizin Berlin ·
        <a href="https://alz-journals.onlinelibrary.wiley.com/doi/full/10.1002/trc2.12303"
          target="_blank" rel="noreferrer"
          style={{ color: '#6366f1', marginLeft: '0.3rem' }}>
          Original Paper
        </a>
      </footer>
    </div>
  );
}
