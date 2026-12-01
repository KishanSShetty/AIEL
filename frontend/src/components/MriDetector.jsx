import React, { useState } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell
} from 'recharts';
import { api } from '../api';

const STAGE_COLORS = { HC: '#10b981', MCI: '#f59e0b', AD: '#ef4444' };
const MRI_CLASS_COLORS = {
  'Non Demented': '#10b981',
  'Very mild Dementia': '#f59e0b',
  'Mild Dementia': '#f97316',
  'Moderate Dementia': '#ef4444',
};

export default function MriDetector({ info }) {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [threshold, setThreshold] = useState(0.6);
  const [temperature, setTemperature] = useState(info?.default_temperature ?? 1.0);
  const [useMultimodal, setUseMultimodal] = useState(true);

  // Fusion weights (default 55% MRI / 45% Biomarkers, always normalized to 100%)
  const [mriWeightPct, setMriWeightPct] = useState(55);
  const bioWeightPct = 100 - mriWeightPct;

  // Biomarker inputs for multimodal fusion
  const [bio, setBio] = useState({
    tau: 0.50,
    pet: 0.55,
    abeta: 0.60,
    volume: 0.90,
    freq: 9.5,
  });

  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  function handleFileChange(e) {
    const f = e.target.files?.[0];
    if (!f) return;
    setFile(f);
    setPreviewUrl(URL.createObjectURL(f));
    setResult(null);
    setError(null);
  }

  async function handleAnalyze() {
    if (!file) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('temperature', String(temperature));
      fd.append('confidence_threshold', String(threshold));

      if (useMultimodal) {
        fd.append('tau', String(bio.tau));
        fd.append('pet', String(bio.pet));
        fd.append('abeta', String(bio.abeta));
        fd.append('volume', String(bio.volume));
        fd.append('freq', String(bio.freq));
        fd.append('mri_weight', String(mriWeightPct / 100));
        fd.append('biomarker_weight', String(bioWeightPct / 100));
        const res = await api.predictMultimodal(fd);
        setResult({ mode: 'multimodal', data: res });
      } else {
        const res = await api.predictMri(fd);
        setResult({ mode: 'mri', data: res });
      }
    } catch (e) {
      setError(e.message || 'MRI analysis failed');
    } finally {
      setLoading(false);
    }
  }

  const mriData = result
    ? (result.mode === 'multimodal' ? result.data.mri_result : result.data)
    : null;
  const multiData = result?.mode === 'multimodal' ? result.data : null;

  const mriChartData = mriData
    ? Object.entries(mriData.probabilities).map(([cls, prob]) => ({
        name: cls,
        prob: Number((prob * 100).toFixed(1)),
        fill: MRI_CLASS_COLORS[cls] || '#6366f1',
      }))
    : [];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      {/* Mandatory Safety Banner */}
      <div
        style={{
          background: 'rgba(245, 158, 11, 0.14)',
          border: '1px solid rgba(245, 158, 11, 0.45)',
          borderLeft: '5px solid #f59e0b',
          borderRadius: 10,
          padding: '0.9rem 1.2rem',
          color: '#fde68a',
          fontWeight: 600,
          fontSize: '0.92rem',
        }}
      >
        ⚠️ Research demo only. Not a medical device. Not for diagnosis.
      </div>

      <div>
        <h2 className="section-title">🧠 Alzheimer's MRI Detector & Multimodal Fusion</h2>
        <p className="section-sub">
          Upload a brain MRI scan (JPG/PNG) for Vision Transformer classification with Grad-CAM
          heatmap overlay, temperature scaling, and weighted fusion with clinical biomarkers.
        </p>
      </div>

      {error && <div className="alert alert-error">⚠️ {error}</div>}

      <div className="grid grid-2">
        {/* Left Controls */}
        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          <div className="card-title">⚙️ MRI & Calibration Settings</div>

          <div className="form-group">
            <label className="form-label">Brain MRI Image (JPG / PNG)</label>
            <input
              type="file"
              accept="image/jpeg,image/png,.jpg,.jpeg,.png"
              className="input"
              onChange={handleFileChange}
            />
          </div>

          <div className="form-group">
            <div style={{ display: 'flex', justifyContent: 'space-between' }}>
              <label className="form-label">Confidence Warning Threshold</label>
              <span style={{ fontSize: '0.85rem', fontWeight: 700 }}>{(threshold * 100).toFixed(0)}%</span>
            </div>
            <input
              type="range"
              className="slider"
              min={0}
              max={1}
              step={0.05}
              value={threshold}
              onChange={e => setThreshold(Number(e.target.value))}
            />
          </div>

          <div className="form-group">
            <label className="form-label">Temperature Scaling (T = 1.0 default)</label>
            <input
              type="number"
              className="input"
              min={0.1}
              max={5.0}
              step={0.1}
              value={temperature}
              onChange={e => setTemperature(Math.max(0.1, Math.min(5.0, Number(e.target.value) || 1.0)))}
            />
          </div>

          {/* Toggle Multimodal Fusion */}
          <label
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: '0.6rem',
              cursor: 'pointer',
              padding: '0.6rem 0.8rem',
              background: '#0f172a',
              borderRadius: 8,
              border: '1px solid #334155',
              fontSize: '0.875rem',
            }}
          >
            <input
              type="checkbox"
              checked={useMultimodal}
              onChange={e => setUseMultimodal(e.target.checked)}
            />
            <span>
              <strong>Enable Multimodal Weighted Fusion</strong> (combine MRI ViT + Biomarker SVM)
            </span>
          </label>

          {useMultimodal && (
            <div
              style={{
                background: '#0f172a',
                border: '1px solid #334155',
                borderRadius: 8,
                padding: '0.9rem',
                display: 'flex',
                flexDirection: 'column',
                gap: '0.75rem',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem' }}>
                <span style={{ color: '#a5b4fc', fontWeight: 600 }}>MRI ViT Weight: {mriWeightPct}%</span>
                <span style={{ color: '#6ee7b7', fontWeight: 600 }}>Biomarker SVM Weight: {bioWeightPct}%</span>
              </div>
              <input
                type="range"
                className="slider"
                min={0}
                max={100}
                step={5}
                value={mriWeightPct}
                onChange={e => setMriWeightPct(Number(e.target.value))}
              />
              <div className="grid grid-2" style={{ gap: '0.6rem' }}>
                {[
                  ['tau', 'Tau (0–2.5)', 0, 2.5, 0.05],
                  ['pet', 'PET (0–2.5)', 0, 2.5, 0.05],
                  ['abeta', 'Aβ (0–2.5)', 0, 2.5, 0.05],
                  ['volume', 'Volume (0.2–1.8)', 0.2, 1.8, 0.05],
                  ['freq', 'Freq Hz (4–16)', 4, 16, 0.2],
                ].map(([key, lbl, mn, mx, stp]) => (
                  <div key={key} className="form-group">
                    <label className="form-label" style={{ fontSize: '0.72rem' }}>
                      {lbl}: <strong>{bio[key]}</strong>
                    </label>
                    <input
                      type="range"
                      className="slider"
                      min={mn}
                      max={mx}
                      step={stp}
                      value={bio[key]}
                      onChange={e => setBio(b => ({ ...b, [key]: Number(e.target.value) }))}
                    />
                  </div>
                ))}
              </div>
            </div>
          )}

          <button
            className="btn btn-primary"
            onClick={handleAnalyze}
            disabled={!file || loading}
            style={{ justifyContent: 'center', padding: '0.75rem', marginTop: '0.25rem' }}
          >
            {loading ? (
              <>
                <span className="spinner" /> Running ViT + Grad-CAM…
              </>
            ) : (
              '🔍 Analyze MRI Scan'
            )}
          </button>
        </div>

        {/* Right Preview / Model Info */}
        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          <div className="card-title">🖼️ MRI Preview & Grad-CAM</div>
          {!mriData && !previewUrl && (
            <div
              style={{
                flex: 1,
                minHeight: 240,
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                border: '2px dashed #334155',
                borderRadius: 10,
                color: '#64748b',
                textAlign: 'center',
                padding: '1.5rem',
              }}
            >
              Upload a brain MRI slice on the left to inspect Grad-CAM attention and classification probabilities.
            </div>
          )}

          {!mriData && previewUrl && (
            <div style={{ textAlign: 'center' }}>
              <img
                src={previewUrl}
                alt="Uploaded MRI preview"
                style={{ maxHeight: 280, borderRadius: 10, border: '1px solid #334155', maxWidth: '100%' }}
              />
              <p style={{ fontSize: '0.8rem', color: '#94a3b8', marginTop: '0.5rem' }}>
                Ready for analysis. Click &ldquo;Analyze MRI Scan&rdquo;.
              </p>
            </div>
          )}

          {mriData && (
            <div className="grid grid-2" style={{ gap: '1rem' }}>
              <div style={{ textAlign: 'center' }}>
                <div style={{ fontSize: '0.8rem', color: '#94a3b8', marginBottom: '0.4rem' }}>
                  Resized Grayscale (224×224)
                </div>
                <img
                  src={mriData.original_image}
                  alt="Grayscale MRI"
                  style={{ width: '100%', borderRadius: 8, border: '1px solid #334155' }}
                />
              </div>
              <div style={{ textAlign: 'center' }}>
                <div style={{ fontSize: '0.8rem', color: '#94a3b8', marginBottom: '0.4rem' }}>
                  Grad-CAM Overlay (α = 0.4)
                </div>
                <img
                  src={mriData.heatmap_overlay}
                  alt="Grad-CAM Overlay"
                  style={{ width: '100%', borderRadius: 8, border: '1px solid #334155' }}
                />
              </div>
            </div>
          )}

          {mriData && (
            <div style={{ fontSize: '0.75rem', color: '#94a3b8', display: 'flex', gap: '1rem', flexWrap: 'wrap' }}>
              <span>Device: <strong>{mriData.device}</strong></span>
              <span>Processor: <strong>{mriData.processor_source}</strong></span>
              <span>T = <strong>{mriData.temperature}</strong></span>
            </div>
          )}
        </div>
      </div>

      {/* MRI Results Section */}
      {mriData && (
        <div className="grid grid-2">
          <div className="card">
            <div className="card-title">📊 ViT MRI Prediction</div>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '1rem' }}>
              <div>
                <div style={{ fontSize: '0.8rem', color: '#94a3b8' }}>Predicted Class</div>
                <div
                  style={{
                    fontSize: '1.5rem',
                    fontWeight: 800,
                    color: MRI_CLASS_COLORS[mriData.predicted_class] || '#f1f5f9',
                  }}
                >
                  {mriData.predicted_class}
                </div>
              </div>
              <div style={{ textAlign: 'right' }}>
                <div style={{ fontSize: '0.8rem', color: '#94a3b8' }}>Top Probability</div>
                <div style={{ fontSize: '1.5rem', fontWeight: 700, color: '#f1f5f9' }}>
                  {(mriData.confidence * 100).toFixed(1)}%
                </div>
              </div>
            </div>

            {mriData.low_confidence && (
              <div
                style={{
                  background: 'rgba(245, 158, 11, 0.15)',
                  border: '1px solid rgba(245, 158, 11, 0.4)',
                  borderRadius: 8,
                  padding: '0.75rem 1rem',
                  color: '#fde68a',
                  fontSize: '0.85rem',
                  marginBottom: '1rem',
                }}
              >
                ⚠️ <strong>Low Confidence Warning:</strong> Top probability ({(mriData.confidence * 100).toFixed(1)}%)
                is below threshold ({(mriData.confidence_threshold * 100).toFixed(0)}%). Interpret with caution.
              </div>
            )}

            <ResponsiveContainer width="100%" height={200}>
              <BarChart data={mriChartData} layout="vertical" margin={{ left: 25, right: 20 }}>
                <XAxis type="number" domain={[0, 100]} tick={{ fill: '#94a3b8', fontSize: 11 }} unit="%" />
                <YAxis type="category" dataKey="name" width={125} tick={{ fill: '#f1f5f9', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 8 }}
                  formatter={v => [`${v}%`, 'Probability']}
                />
                <Bar dataKey="prob" radius={[0, 6, 6, 0]}>
                  {mriChartData.map((d, i) => (
                    <Cell key={i} fill={d.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>

          {/* Combined Multimodal Result Card */}
          {multiData ? (
            <div
              className="card"
              style={{
                border: `2px solid ${STAGE_COLORS[multiData.predicted_stage]}`,
              }}
            >
              <div className="card-title">🔗 Combined Multimodal Staging</div>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem' }}>
                <div>
                  <div style={{ fontSize: '0.8rem', color: '#94a3b8' }}>Fused Clinical Stage</div>
                  <div
                    style={{
                      fontSize: '1.6rem',
                      fontWeight: 800,
                      color: STAGE_COLORS[multiData.predicted_stage],
                    }}
                  >
                    {multiData.predicted_stage}
                  </div>
                </div>
                <div style={{ textAlign: 'right' }}>
                  <div style={{ fontSize: '0.8rem', color: '#94a3b8' }}>Combined Risk Score</div>
                  <div style={{ fontSize: '1.4rem', fontWeight: 700, color: '#f1f5f9' }}>
                    {(multiData.combined_risk_score * 100).toFixed(1)}%
                  </div>
                </div>
              </div>

              <div style={{ fontSize: '0.78rem', color: '#94a3b8', marginBottom: '1rem' }}>
                Fusion Weights: <strong>MRI {(multiData.weights_used.mri * 100).toFixed(0)}%</strong> +{' '}
                <strong>Biomarkers {(multiData.weights_used.biomarker * 100).toFixed(0)}%</strong>
              </div>

              {['HC', 'MCI', 'AD'].map(stage => {
                const fusedP = multiData.stage_probabilities[stage];
                const mriP = multiData.mri_result.stage_probabilities[stage];
                const bioP = multiData.biomarker_result.probabilities[stage];
                return (
                  <div key={stage} style={{ marginBottom: '0.75rem' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.82rem', marginBottom: '0.2rem' }}>
                      <span className={`badge badge-${stage}`}>{stage}</span>
                      <span style={{ color: '#94a3b8', fontSize: '0.75rem' }}>
                        MRI {(mriP * 100).toFixed(1)}% | Bio {(bioP * 100).toFixed(1)}% →{' '}
                        <strong style={{ color: STAGE_COLORS[stage] }}>{(fusedP * 100).toFixed(1)}%</strong>
                      </span>
                    </div>
                    <div className="score-bar" style={{ height: 9 }}>
                      <div
                        className="score-bar-fill"
                        style={{ width: `${fusedP * 100}%`, background: STAGE_COLORS[stage] }}
                      />
                    </div>
                  </div>
                );
              })}

              {multiData.low_confidence && (
                <div className="alert alert-error" style={{ marginTop: '0.5rem', marginBottom: 0 }}>
                  ⚠️ Combined confidence ({(multiData.confidence * 100).toFixed(1)}%) is below threshold.
                </div>
              )}
            </div>
          ) : (
            <div className="card">
              <div className="card-title">📋 Detailed MRI Probabilities</div>
              <table className="table">
                <thead>
                  <tr>
                    <th>OASIS Class</th>
                    <th>Mapped Stage</th>
                    <th>Probability</th>
                  </tr>
                </thead>
                <tbody>
                  {[
                    ['Non Demented', 'HC'],
                    ['Very mild Dementia', 'MCI'],
                    ['Mild Dementia', 'AD'],
                    ['Moderate Dementia', 'AD'],
                  ].map(([cls, stage]) => (
                    <tr key={cls}>
                      <td>{cls}</td>
                      <td><span className={`badge badge-${stage}`}>{stage}</span></td>
                      <td>{(mriData.probabilities[cls] * 100).toFixed(2)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
