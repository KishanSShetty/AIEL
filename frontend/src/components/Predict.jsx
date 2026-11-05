import React, { useState } from 'react';
import { RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis, ResponsiveContainer } from 'recharts';
import { api } from '../api';

const THRESHOLDS = {
  tau:    { HC: [0.0, 0.45], MCI: [0.45, 0.75], AD: [0.75, 2.0] },
  pet:    { HC: [0.0, 0.5],  MCI: [0.5, 0.75],  AD: [0.75, 2.0] },
  abeta:  { HC: [0.0, 0.6],  MCI: [0.6, 0.85],  AD: [0.85, 2.0] },
  volume: { AD: [0.0, 0.7],  MCI: [0.7, 0.9],   HC: [0.9, 1.5]  },
  freq:   { AD: [5.0, 8.0],  MCI: [8.0, 9.5],   HC: [9.5, 15.0] },
};

const CLASS_COLORS = { HC: '#10b981', MCI: '#f59e0b', AD: '#ef4444' };
const CLASS_DESC = {
  HC:  { label: 'Healthy Control', icon: '✅', desc: 'No significant cognitive impairment detected. Normal biomarker profile.' },
  MCI: { label: 'Mild Cognitive Impairment', icon: '⚠️', desc: 'Early signs of cognitive decline. Elevated biomarkers — monitor closely.' },
  AD:  { label: "Alzheimer's Disease", icon: '🔴', desc: 'Significant biomarker burden consistent with AD. Specialist evaluation recommended.' },
};

function SliderField({ label, min, max, step, value, onChange, unit = '', hint = '' }) {
  const pct = ((value - min) / (max - min)) * 100;
  return (
    <div className="form-group" style={{ marginBottom: '1rem' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.3rem' }}>
        <label className="form-label">{label}</label>
        <span style={{ fontSize: '0.9rem', fontWeight: 600, color: '#f1f5f9' }}>
          {typeof value === 'number' ? value.toFixed(2) : value} {unit}
        </span>
      </div>
      <input type="range" className="slider" min={min} max={max} step={step}
        value={value} onChange={e => onChange(Number(e.target.value))} />
      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.7rem', color: '#475569', marginTop: '0.2rem' }}>
        <span>{min}</span>
        <span style={{ fontSize: '0.7rem', color: '#64748b' }}>{hint}</span>
        <span>{max}</span>
      </div>
    </div>
  );
}

export default function Predict() {
  const [form, setForm] = useState({ tau: 0.5, pet: 0.55, abeta: 0.6, volume: 0.9, freq: 9.5 });
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  function set(key) { return v => setForm(f => ({ ...f, [key]: v })); }

  async function handlePredict() {
    setLoading(true); setError(null); setResult(null);
    try {
      const r = await api.predict(form);
      setResult(r);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  // Radar data for the patient profile
  const radarData = [
    { feature: 'Tau', value: form.tau / 2.0 },
    { feature: 'PET', value: form.pet / 2.0 },
    { feature: 'Amyloid-β', value: form.abeta / 2.0 },
    { feature: 'Volume', value: form.volume / 1.5 },
    { feature: 'Freq', value: (form.freq - 5) / 10 },
  ];

  const predicted = result?.predicted_class;
  const proba = result?.probabilities ?? {};

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      <div>
        <h2 className="section-title">🩺 Patient Prediction</h2>
        <p className="section-sub">
          Adjust biomarker values using the sliders below to predict the patient's
          classification (HC / MCI / AD) using the trained model.
        </p>
      </div>

      {error && <div className="alert alert-error">⚠ {error}</div>}

      <div className="grid grid-2">
        {/* Input panel */}
        <div className="card">
          <div className="card-title">🎚 Biomarker Input</div>

          <SliderField label="Tau (regional mean)" min={0} max={2} step={0.01}
            value={form.tau} onChange={set('tau')}
            hint="↑ in AD" />
          <SliderField label="FDG-PET (mean)" min={0} max={2} step={0.01}
            value={form.pet} onChange={set('pet')}
            hint="↑ in early stages" />
          <SliderField label="Amyloid-β (mean)" min={0} max={2} step={0.01}
            value={form.abeta} onChange={set('abeta')}
            hint="↑ in AD" />
          <SliderField label="Brain Volume (normalized)" min={0.3} max={1.5} step={0.01}
            value={form.volume} onChange={set('volume')}
            hint="↓ in AD" />
          <SliderField label="Neural Frequency (Hz)" min={5} max={15} step={0.1}
            value={form.freq} onChange={set('freq')}
            hint="↓ in AD" />

          <button className="btn btn-primary" onClick={handlePredict} disabled={loading}
            style={{ width: '100%', justifyContent: 'center', marginTop: '0.5rem' }}>
            {loading ? <><span className="spinner" /> Predicting…</> : '🔮 Predict Classification'}
          </button>
        </div>

        {/* Profile radar */}
        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          <div className="card-title">🧬 Patient Biomarker Profile</div>
          <ResponsiveContainer width="100%" height={220}>
            <RadarChart data={radarData} outerRadius={80}>
              <PolarGrid stroke="#334155" />
              <PolarAngleAxis dataKey="feature" tick={{ fill: '#94a3b8', fontSize: 12 }} />
              <PolarRadiusAxis domain={[0, 1]} tick={false} axisLine={false} />
              <Radar name="Patient" dataKey="value"
                stroke={predicted ? CLASS_COLORS[predicted] : '#6366f1'}
                fill={predicted ? CLASS_COLORS[predicted] : '#6366f1'}
                fillOpacity={0.25} strokeWidth={2} />
            </RadarChart>
          </ResponsiveContainer>

          {/* Quick profile hint */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
            {[
              { label: 'Tau', val: form.tau, high: 0.75, low: 0.45 },
              { label: 'PET', val: form.pet, high: 0.75, low: 0.5 },
              { label: 'Amyloid-β', val: form.abeta, high: 0.85, low: 0.6 },
              { label: 'Volume', val: form.volume, high: 1.5, low: 0.9, invert: true },
              { label: 'Frequency', val: form.freq, high: 15, low: 9.5, invert: true },
            ].map(({ label, val, high, low, invert }) => {
              const severity = invert
                ? (val >= high ? 'low' : val >= low ? 'mid' : 'high')
                : (val <= low ? 'low' : val <= high ? 'mid' : 'high');
              const colors = { low: '#10b981', mid: '#f59e0b', high: '#ef4444' };
              const labels2 = { low: 'Normal', mid: 'Borderline', high: 'Elevated' };
              return (
                <div key={label} style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem' }}>
                  <span style={{ color: '#94a3b8' }}>{label}</span>
                  <span style={{ color: colors[severity], fontWeight: 600 }}>{labels2[severity]}</span>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Result */}
      {result && (
        <div className="card" style={{
          border: `2px solid ${CLASS_COLORS[predicted]}`,
          background: `rgba(${predicted === 'HC' ? '16,185,129' : predicted === 'MCI' ? '245,158,11' : '239,68,68'},0.08)`
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', marginBottom: '1rem', flexWrap: 'wrap' }}>
            <span style={{ fontSize: '2.5rem' }}>{CLASS_DESC[predicted]?.icon}</span>
            <div>
              <div style={{ fontSize: '1.4rem', fontWeight: 700, color: CLASS_COLORS[predicted] }}>
                {CLASS_DESC[predicted]?.label}
              </div>
              <div style={{ color: '#94a3b8', fontSize: '0.875rem' }}>{CLASS_DESC[predicted]?.desc}</div>
            </div>
          </div>

          {/* Probability bars */}
          <div style={{ marginTop: '1rem' }}>
            <div style={{ fontSize: '0.8rem', color: '#94a3b8', marginBottom: '0.5rem', fontWeight: 500 }}>
              Class Probabilities
            </div>
            {Object.entries(proba).map(([cls, prob]) => (
              <div key={cls} style={{ marginBottom: '0.6rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginBottom: '0.25rem' }}>
                  <span className={`badge badge-${cls}`}>{cls}</span>
                  <span style={{ color: CLASS_COLORS[cls], fontWeight: 700 }}>{(prob * 100).toFixed(1)}%</span>
                </div>
                <div className="score-bar" style={{ height: 10 }}>
                  <div className="score-bar-fill"
                    style={{ width: `${prob * 100}%`, background: CLASS_COLORS[cls] }} />
                </div>
              </div>
            ))}
          </div>

          <div className="alert alert-info" style={{ marginTop: '1rem', marginBottom: 0 }}>
            ⚠️ This is a research tool using synthetic data. Not for clinical use.
          </div>
        </div>
      )}
    </div>
  );
}

