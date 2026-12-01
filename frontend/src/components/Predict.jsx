import React, { useState } from 'react';
import {
  RadarChart, Radar, PolarGrid, PolarAngleAxis,
  PolarRadiusAxis, ResponsiveContainer
} from 'recharts';
import { api } from '../api';

const CLASS_COLORS = { HC: '#10b981', MCI: '#f59e0b', AD: '#ef4444' };

const CLASS_DESC = {
  HC:  { label: 'Healthy Control',           icon: 'HC',  desc: 'No significant cognitive impairment detected. Normal biomarker profile.' },
  MCI: { label: 'Mild Cognitive Impairment', icon: 'MCI', desc: 'Early signs of cognitive decline. Elevated biomarkers — monitor closely.' },
  AD:  { label: "Alzheimer's Disease",       icon: 'AD',  desc: 'Significant biomarker burden consistent with AD. Specialist evaluation recommended.' },
};

function SliderField({ label, min, max, step, value, onChange, hint = '' }) {
  return (
    <div className="form-group" style={{ marginBottom: '1.1rem' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.3rem' }}>
        <label className="form-label">{label}</label>
        <span style={{ fontSize: '0.95rem', fontWeight: 700, color: '#f1f5f9' }}>
          {typeof value === 'number' ? value.toFixed(2) : value}
        </span>
      </div>
      <input
        type="range"
        className="slider"
        min={min} max={max} step={step}
        value={value}
        onChange={e => onChange(Number(e.target.value))}
        style={{ width: '100%' }}
      />
      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.7rem', color: '#475569', marginTop: '0.2rem' }}>
        <span>{min}</span>
        <span style={{ color: '#64748b' }}>{hint}</span>
        <span>{max}</span>
      </div>
    </div>
  );
}

function SeverityLabel({ label, val, high, low, invert }) {
  const severity = invert
    ? (val >= high ? 'Normal' : val >= low ? 'Borderline' : 'Elevated')
    : (val <= low  ? 'Normal' : val <= high ? 'Borderline' : 'Elevated');
  const colors = { Normal: '#10b981', Borderline: '#f59e0b', Elevated: '#ef4444' };
  return (
    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem', marginBottom: '0.4rem' }}>
      <span style={{ color: '#94a3b8' }}>{label}</span>
      <span style={{ color: colors[severity], fontWeight: 600 }}>{severity}</span>
    </div>
  );
}

export default function Predict() {
  const [form, setForm] = useState({ tau: 0.5, pet: 0.55, abeta: 0.60, volume: 0.90, freq: 9.5 });
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError]   = useState(null);

  const set = key => v => setForm(f => ({ ...f, [key]: v }));

  async function handlePredict() {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const r = await api.predict({ ...form });
      setResult(r);
    } catch (e) {
      setError(e.message || 'Prediction failed');
    } finally {
      setLoading(false);
    }
  }

  const radarData = [
    { feature: 'Tau',       value: form.tau / 2.0 },
    { feature: 'PET',       value: form.pet / 2.0 },
    { feature: 'Amyloid-B', value: form.abeta / 2.0 },
    { feature: 'Volume',    value: form.volume / 1.5 },
    { feature: 'Freq',      value: (form.freq - 5) / 10 },
  ];

  const predicted = result ? result.predicted_class : null;
  const proba     = result ? result.probabilities  : {};
  const riskScore = result ? result.risk_score     : null;
  const predColor = predicted ? CLASS_COLORS[predicted] : '#6366f1';

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      <div>
        <h2 className="section-title">Patient Prediction</h2>
        <p className="section-sub">
          Adjust biomarker values using the sliders to predict the patient's
          classification (HC / MCI / AD) using the trained SVM model.
        </p>
      </div>

      {error && (
        <div className="alert alert-error">
          Error: {error}
        </div>
      )}

      <div className="grid grid-2">
        {/* ── Input panel ── */}
        <div className="card">
          <div className="card-title">Biomarker Input</div>

          <SliderField label="Tau (regional mean)"        min={0}   max={2}  step={0.01} value={form.tau}    onChange={set('tau')}    hint="higher in AD" />
          <SliderField label="FDG-PET (mean)"             min={0}   max={2}  step={0.01} value={form.pet}    onChange={set('pet')}    hint="higher in AD" />
          <SliderField label="Amyloid-B (mean)"           min={0}   max={2}  step={0.01} value={form.abeta}  onChange={set('abeta')}  hint="higher in AD" />
          <SliderField label="Brain Volume (normalized)"  min={0.3} max={1.5} step={0.01} value={form.volume} onChange={set('volume')} hint="lower in AD"  />
          <SliderField label="Neural Frequency (Hz)"      min={5}   max={15} step={0.1}  value={form.freq}   onChange={set('freq')}   hint="lower in AD"  />

          <button
            className="btn btn-primary"
            onClick={handlePredict}
            disabled={loading}
            style={{ width: '100%', justifyContent: 'center', marginTop: '0.75rem', padding: '0.75rem' }}
          >
            {loading
              ? <><span className="spinner" /> Predicting...</>
              : 'Predict Classification'}
          </button>
        </div>

        {/* ── Radar + severity ── */}
        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          <div className="card-title">Patient Biomarker Profile</div>

          <ResponsiveContainer width="100%" height={210}>
            <RadarChart data={radarData} outerRadius={75}>
              <PolarGrid stroke="#334155" />
              <PolarAngleAxis dataKey="feature" tick={{ fill: '#94a3b8', fontSize: 12 }} />
              <PolarRadiusAxis domain={[0, 1]} tick={false} axisLine={false} />
              <Radar
                name="Patient"
                dataKey="value"
                stroke={predColor}
                fill={predColor}
                fillOpacity={0.25}
                strokeWidth={2}
              />
            </RadarChart>
          </ResponsiveContainer>

          <div style={{ borderTop: '1px solid #334155', paddingTop: '0.75rem' }}>
            <SeverityLabel label="Tau"       val={form.tau}    high={0.75} low={0.45} />
            <SeverityLabel label="PET"       val={form.pet}    high={0.75} low={0.5}  />
            <SeverityLabel label="Amyloid-B" val={form.abeta}  high={0.85} low={0.6}  />
            <SeverityLabel label="Volume"    val={form.volume} high={1.5}  low={0.9}  invert />
            <SeverityLabel label="Frequency" val={form.freq}   high={15}   low={9.5}  invert />
          </div>
        </div>
      </div>

      {/* ── Result card ── */}
      {result && predicted && (
        <div
          className="card"
          style={{
            border: `2px solid ${predColor}`,
            background: `rgba(${
              predicted === 'HC'  ? '16,185,129' :
              predicted === 'MCI' ? '245,158,11' :
                                   '239,68,68'
            }, 0.08)`,
          }}
        >
          {/* Header */}
          <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', marginBottom: '1.25rem', flexWrap: 'wrap' }}>
            <div style={{
              width: 56, height: 56, borderRadius: '50%',
              background: predColor,
              display: 'flex', alignItems: 'center', justifyContent: 'center',
              fontSize: '1rem', fontWeight: 800, color: '#fff', flexShrink: 0,
            }}>
              {CLASS_DESC[predicted].icon}
            </div>
            <div>
              <div style={{ fontSize: '1.4rem', fontWeight: 700, color: predColor }}>
                {CLASS_DESC[predicted].label}
              </div>
              <div style={{ color: '#94a3b8', fontSize: '0.875rem' }}>
                {CLASS_DESC[predicted].desc}
              </div>
            </div>
          </div>

          {/* Risk score bar */}
          {riskScore !== null && (
            <div style={{ marginBottom: '1.25rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', marginBottom: '0.4rem' }}>
                <span style={{ color: '#94a3b8' }}>Composite Risk Score</span>
                <span style={{ fontWeight: 700, color: predColor }}>{(riskScore * 100).toFixed(1)}%</span>
              </div>
              <div className="score-bar" style={{ height: 10 }}>
                <div
                  className="score-bar-fill"
                  style={{ width: `${riskScore * 100}%`, background: predColor }}
                />
              </div>
            </div>
          )}

          {/* Class probabilities */}
          <div style={{ fontSize: '0.8rem', color: '#94a3b8', marginBottom: '0.6rem', fontWeight: 600 }}>
            Class Probabilities
          </div>
          {Object.entries(proba).map(([cls, prob]) => (
            <div key={cls} style={{ marginBottom: '0.65rem' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem', marginBottom: '0.25rem' }}>
                <span className={`badge badge-${cls}`}>{cls}</span>
                <span style={{ color: CLASS_COLORS[cls], fontWeight: 700 }}>
                  {(prob * 100).toFixed(1)}%
                </span>
              </div>
              <div className="score-bar" style={{ height: 9 }}>
                <div
                  className="score-bar-fill"
                  style={{ width: `${prob * 100}%`, background: CLASS_COLORS[cls] }}
                />
              </div>
            </div>
          ))}

          <div className="alert alert-info" style={{ marginTop: '1rem', marginBottom: 0 }}>
            This is a research tool using synthetic data. Not for clinical use.
          </div>
        </div>
      )}
    </div>
  );
}
