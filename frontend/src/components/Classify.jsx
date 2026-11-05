import React, { useState } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer,
  LineChart, Line, CartesianGrid, ErrorBar, Cell, Legend
} from 'recharts';
import { api } from '../api';

const FSET_COLORS = { empirical: '#10b981', simulated: '#f59e0b', combined: '#6366f1' };
const FSET_LABELS = { empirical: 'Empirical', simulated: 'Simulated', combined: 'Combined' };

function ConfusionMatrix({ cm, cmNorm }) {
  const labels = ['HC', 'MCI', 'AD'];
  const palette = {
    0: { bg: 'rgba(16,185,129,ALPHA)', text: '#10b981' },
    1: { bg: 'rgba(245,158,11,ALPHA)', text: '#f59e0b' },
    2: { bg: 'rgba(239,68,68,ALPHA)', text: '#ef4444' },
  };

  if (!cm) return null;

  return (
    <div>
      <div style={{ display: 'grid', gridTemplateColumns: 'auto repeat(3, 1fr)', gap: 3 }}>
        {/* header row */}
        <div />
        {labels.map(l => (
          <div key={l} style={{ textAlign: 'center', fontSize: '0.75rem', color: '#94a3b8', padding: '0.4rem', fontWeight: 600 }}>
            {l}
          </div>
        ))}
        {/* data rows */}
        {labels.map((rowLabel, r) => (
          <React.Fragment key={r}>
            <div style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'flex', alignItems: 'center', paddingRight: '0.5rem', fontWeight: 600 }}>
              {rowLabel}
            </div>
            {labels.map((_, c) => {
              const val = cm[r][c];
              const norm = cmNorm ? cmNorm[r][c] : val / (cm[r].reduce((a, b) => a + b, 0) || 1);
              const alpha = 0.15 + norm * 0.75;
              const isDiag = r === c;
              return (
                <div key={c} style={{
                  background: palette[r].bg.replace('ALPHA', alpha.toFixed(2)),
                  borderRadius: 6,
                  padding: '0.6rem',
                  textAlign: 'center',
                  border: isDiag ? `2px solid ${palette[r].text}` : '2px solid transparent',
                }}>
                  <div style={{ fontSize: '1.1rem', fontWeight: 700, color: isDiag ? palette[r].text : '#f1f5f9' }}>{val}</div>
                  <div style={{ fontSize: '0.65rem', color: '#94a3b8' }}>{(norm * 100).toFixed(0)}%</div>
                </div>
              );
            })}
          </React.Fragment>
        ))}
      </div>
      <div style={{ fontSize: '0.75rem', color: '#64748b', marginTop: '0.75rem' }}>
        Rows = True label &nbsp;|&nbsp; Cols = Predicted label
      </div>
    </div>
  );
}

function MetricRow({ label, value, max = 1 }) {
  const pct = Math.min(value / max, 1);
  const color = pct > 0.75 ? '#10b981' : pct > 0.5 ? '#f59e0b' : '#ef4444';
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.3rem', marginBottom: '0.75rem' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem' }}>
        <span style={{ color: '#94a3b8' }}>{label}</span>
        <span style={{ fontWeight: 600, color }}>{(value * 100).toFixed(1)}%</span>
      </div>
      <div className="score-bar">
        <div className="score-bar-fill" style={{ width: `${pct * 100}%`, background: color }} />
      </div>
    </div>
  );
}

export default function Classify() {
  const [featureSet, setFeatureSet] = useState('empirical');
  const [classifier, setClassifier] = useState('svm');
  const [nSplits, setNSplits] = useState(10);
  const [result, setResult] = useState(null);
  const [compareResult, setCompareResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [comparing, setComparing] = useState(false);
  const [error, setError] = useState(null);
  const [activeTab, setActiveTab] = useState('single');

  async function runClassify() {
    setLoading(true); setError(null); setResult(null);
    try {
      const r = await api.classify({ feature_set: featureSet, classifier, n_splits: nSplits });
      setResult(r);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  async function runCompare() {
    setComparing(true); setError(null); setCompareResult(null);
    try {
      const r = await api.compare(classifier, nSplits);
      setCompareResult(r);
    } catch (e) {
      setError(e.message);
    } finally {
      setComparing(false);
    }
  }

  // Per-class metrics from report
  const classMetrics = result?.report
    ? ['HC', 'MCI', 'AD'].map(cls => ({
        cls,
        precision: result.report[cls]?.precision ?? 0,
        recall: result.report[cls]?.recall ?? 0,
        f1: result.report[cls]?.['f1-score'] ?? 0,
      }))
    : [];

  // F1 distribution for box-like chart
  const f1Data = result?.f1_scores?.map((v, i) => ({ run: i + 1, f1: v })) ?? [];

  // Compare bar data
  const compareData = compareResult
    ? Object.entries(compareResult).map(([fset, v]) => ({
        name: FSET_LABELS[fset],
        'Mean F1': v.mean_f1,
        'Accuracy': v.accuracy,
        fill: FSET_COLORS[fset],
      }))
    : [];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      <div>
        <h2 className="section-title">🔬 Classification Experiment</h2>
        <p className="section-sub">
          Run nested cross-validation using SVM or Random Forest with empirical,
          simulated, or combined brain features.
        </p>
      </div>

      {/* Tabs */}
      <div className="tab-group">
        {[['single', 'Single Run'], ['compare', 'Compare Feature Sets']].map(([id, label]) => (
          <button key={id} className={`tab-btn ${activeTab === id ? 'active' : ''}`}
            onClick={() => setActiveTab(id)}>
            {label}
          </button>
        ))}
      </div>

      {error && <div className="alert alert-error">⚠ {error}</div>}

      {/* Controls */}
      <div className="card">
        <div className="card-title">⚙️ Configuration</div>
        <div className="grid grid-3" style={{ gap: '1rem', marginBottom: '1rem' }}>
          {activeTab === 'single' && (
            <div className="form-group">
              <label className="form-label">Feature Set</label>
              <select className="select" value={featureSet} onChange={e => setFeatureSet(e.target.value)}>
                <option value="empirical">Empirical (Tau, PET, Aβ, Volume)</option>
                <option value="simulated">Simulated (Freq, Bifurc)</option>
                <option value="combined">Combined (All)</option>
              </select>
            </div>
          )}
          <div className="form-group">
            <label className="form-label">Classifier</label>
            <select className="select" value={classifier} onChange={e => setClassifier(e.target.value)}>
              <option value="svm">SVM (RBF Kernel)</option>
              <option value="rfc">Random Forest</option>
            </select>
          </div>
          <div className="form-group">
            <label className="form-label">CV Splits: {nSplits}</label>
            <div className="range-row">
              <input type="range" className="slider" min={5} max={30} value={nSplits}
                onChange={e => setNSplits(Number(e.target.value))} />
              <span className="range-val">{nSplits}</span>
            </div>
          </div>
        </div>
        <div style={{ display: 'flex', gap: '0.75rem' }}>
          {activeTab === 'single' ? (
            <button className="btn btn-primary" onClick={runClassify} disabled={loading}>
              {loading ? <><span className="spinner" /> Running…</> : '▶ Run Classification'}
            </button>
          ) : (
            <button className="btn btn-primary" onClick={runCompare} disabled={comparing}>
              {comparing ? <><span className="spinner" /> Comparing…</> : '⚡ Compare All Feature Sets'}
            </button>
          )}
        </div>
        {(loading || comparing) && (
          <div className="alert alert-info" style={{ marginTop: '0.75rem', marginBottom: 0 }}>
            Running cross-validation… this may take 15-30 seconds.
          </div>
        )}
      </div>

      {/* Single run results */}
      {activeTab === 'single' && result && (
        <>
          {/* Score cards */}
          <div className="grid grid-4">
            <div className="stat-card">
              <div className="stat-label">Mean F1 (Weighted)</div>
              <div className="stat-value" style={{ color: '#6366f1' }}>{(result.mean_f1 * 100).toFixed(1)}%</div>
              <div className="stat-sub">±{(result.std_f1 * 100).toFixed(1)}% std</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Accuracy</div>
              <div className="stat-value" style={{ color: '#10b981' }}>{(result.accuracy * 100).toFixed(1)}%</div>
              <div className="stat-sub">Over all folds</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">Feature Set</div>
              <div className="stat-value" style={{ fontSize: '1.4rem', color: FSET_COLORS[result.feature_set] }}>
                {FSET_LABELS[result.feature_set]}
              </div>
              <div className="stat-sub">{result.classifier.toUpperCase()}</div>
            </div>
            <div className="stat-card">
              <div className="stat-label">CV Splits</div>
              <div className="stat-value" style={{ color: '#8b5cf6' }}>{result.f1_scores.length}</div>
              <div className="stat-sub">Stratified shuffle</div>
            </div>
          </div>

          <div className="grid grid-2">
            {/* Confusion matrix */}
            <div className="card">
              <div className="card-title">🔲 Confusion Matrix</div>
              <ConfusionMatrix cm={result.confusion_matrix} cmNorm={result.confusion_matrix_normalized} />
            </div>

            {/* Per-class metrics */}
            <div className="card">
              <div className="card-title">📈 Per-Class Metrics</div>
              {classMetrics.map(({ cls, precision, recall, f1 }) => (
                <div key={cls} style={{ marginBottom: '1rem', paddingBottom: '1rem', borderBottom: '1px solid #334155' }}>
                  <div style={{ marginBottom: '0.5rem' }}>
                    <span className={`badge badge-${cls}`}>{cls}</span>
                  </div>
                  <MetricRow label="Precision" value={precision} />
                  <MetricRow label="Recall" value={recall} />
                  <MetricRow label="F1 Score" value={f1} />
                </div>
              ))}
            </div>
          </div>

          {/* F1 scores per fold */}
          <div className="card">
            <div className="card-title">📉 F1 Score per CV Fold</div>
            <ResponsiveContainer width="100%" height={200}>
              <LineChart data={f1Data} margin={{ left: -10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                <XAxis dataKey="run" label={{ value: 'Fold', position: 'insideBottom', fill: '#94a3b8', fontSize: 12 }} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 8 }}
                  formatter={v => [(v * 100).toFixed(1) + '%', 'F1']}
                />
                <Line type="monotone" dataKey="f1" stroke="#6366f1" strokeWidth={2}
                  dot={{ fill: '#6366f1', r: 3 }} activeDot={{ r: 5 }} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </>
      )}

      {/* Compare results */}
      {activeTab === 'compare' && compareResult && (
        <>
          <div className="grid grid-3">
            {Object.entries(compareResult).map(([fset, v]) => (
              <div className="stat-card" key={fset}>
                <div className="stat-label">{FSET_LABELS[fset]}</div>
                <div className="stat-value" style={{ color: FSET_COLORS[fset] }}>
                  {(v.mean_f1 * 100).toFixed(1)}%
                </div>
                <div className="stat-sub">F1 ±{(v.std_f1 * 100).toFixed(1)}% | Acc {(v.accuracy * 100).toFixed(1)}%</div>
              </div>
            ))}
          </div>

          <div className="card">
            <div className="card-title">📊 Feature Set Comparison</div>
            <ResponsiveContainer width="100%" height={260}>
              <BarChart data={compareData} margin={{ left: -10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#334155" />
                <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 13 }} />
                <YAxis domain={[0, 1]} tick={{ fill: '#94a3b8', fontSize: 12 }}
                  tickFormatter={v => `${(v * 100).toFixed(0)}%`} />
                <Tooltip
                  contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 8 }}
                  formatter={v => [(v * 100).toFixed(1) + '%']}
                />
                <Legend wrapperStyle={{ color: '#94a3b8', fontSize: '0.8rem' }} />
                <Bar dataKey="Mean F1" radius={[6, 6, 0, 0]}>
                  {compareData.map((d, i) => <Cell key={i} fill={d.fill} />)}
                </Bar>
                <Bar dataKey="Accuracy" radius={[6, 6, 0, 0]} fill="#8b5cf6" fillOpacity={0.6} />
              </BarChart>
            </ResponsiveContainer>
            <div className="alert alert-info" style={{ marginTop: '0.75rem', marginBottom: 0 }}>
              💡 The <strong>Combined</strong> feature set typically outperforms individual feature sets,
              as brain simulation augments empirical biomarkers (Triebkorn et al. 2022).
            </div>
          </div>
        </>
      )}
    </div>
  );
}

