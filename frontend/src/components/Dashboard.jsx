import React, { useEffect, useState } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer,
  RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis,
  Legend, Cell
} from 'recharts';
import { api } from '../api';

const CLASS_COLORS = { HC: '#10b981', MCI: '#f59e0b', AD: '#ef4444' };

export default function Dashboard({ info }) {
  const [distributions, setDistributions] = useState(null);
  const [samples, setSamples] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([api.getDistributions(), api.getSamples(30)])
      .then(([dist, s]) => {
        setDistributions(dist);
        setSamples(s.samples);
      })
      .catch(console.error)
      .finally(() => setLoading(false));
  }, []);

  if (!info || loading) {
    return (
      <div className="loading-overlay">
        <div className="loading-spinner-lg" />
        <p>Loading dashboard…</p>
      </div>
    );
  }

  // Bar chart: class distribution
  const classData = Object.entries(info.class_distribution).map(([cls, count]) => ({
    cls, count, fill: CLASS_COLORS[cls]
  }));

  // Radar chart: mean feature values per class
  const features = ['tau', 'pet', 'abeta', 'volume', 'freq'];
  const featureLabels = { tau: 'Tau', pet: 'PET', abeta: 'Aβ', volume: 'Volume', freq: 'Freq' };
  const radarData = features.map(f => ({
    feature: featureLabels[f],
    HC:  distributions?.HC?.[f]  ?? 0,
    MCI: distributions?.MCI?.[f] ?? 0,
    AD:  distributions?.AD?.[f]  ?? 0,
  }));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      <div>
        <h2 className="section-title">📊 Dataset Overview</h2>
        <p className="section-sub">
          Synthetic dataset modeled on the Triebkorn et al. (2022) feature structure —
          {info.n_subjects} subjects × 3 classes with empirical + simulated brain features.
        </p>
      </div>

      {/* Stats row */}
      <div className="grid grid-4">
        <div className="stat-card">
          <div className="stat-label">Total Subjects</div>
          <div className="stat-value" style={{ color: '#6366f1' }}>{info.n_subjects}</div>
          <div className="stat-sub">Synthetic dataset</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Empirical Features</div>
          <div className="stat-value" style={{ color: '#10b981' }}>{info.n_empirical_features}</div>
          <div className="stat-sub">Tau, PET, Aβ, Volume</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Simulated Features</div>
          <div className="stat-value" style={{ color: '#f59e0b' }}>{info.n_simulated_features}</div>
          <div className="stat-sub">Brain dynamics</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Combined Features</div>
          <div className="stat-value" style={{ color: '#8b5cf6' }}>{info.n_combined_features}</div>
          <div className="stat-sub">Emp + Sim</div>
        </div>
      </div>

      {/* Charts row */}
      <div className="grid grid-2">
        {/* Class distribution */}
        <div className="card">
          <div className="card-title">🧠 Class Distribution</div>
          <ResponsiveContainer width="100%" height={220}>
            <BarChart data={classData} margin={{ left: -10 }}>
              <XAxis dataKey="cls" tick={{ fill: '#94a3b8', fontSize: 13 }} />
              <YAxis tick={{ fill: '#94a3b8', fontSize: 12 }} />
              <Tooltip
                contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 8 }}
                labelStyle={{ color: '#f1f5f9' }}
              />
              <Bar dataKey="count" radius={[6, 6, 0, 0]}>
                {classData.map((d, i) => <Cell key={i} fill={d.fill} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <div style={{ display: 'flex', gap: '0.75rem', marginTop: '0.75rem', flexWrap: 'wrap' }}>
            {Object.entries(info.class_distribution).map(([cls, count]) => (
              <span key={cls} className={`badge badge-${cls}`}>
                {cls}: {count}
              </span>
            ))}
          </div>
        </div>

        {/* Radar chart */}
        <div className="card">
          <div className="card-title">🕸 Feature Profile by Class</div>
          <ResponsiveContainer width="100%" height={220}>
            <RadarChart data={radarData} outerRadius={80}>
              <PolarGrid stroke="#334155" />
              <PolarAngleAxis dataKey="feature" tick={{ fill: '#94a3b8', fontSize: 12 }} />
              <PolarRadiusAxis tick={{ fill: '#475569', fontSize: 10 }} />
              {Object.entries(CLASS_COLORS).map(([cls, color]) => (
                <Radar key={cls} name={cls} dataKey={cls}
                  stroke={color} fill={color} fillOpacity={0.15} strokeWidth={2} />
              ))}
              <Legend
                wrapperStyle={{ color: '#94a3b8', fontSize: '0.8rem' }}
                formatter={(value) => <span style={{ color: CLASS_COLORS[value] }}>{value}</span>}
              />
              <Tooltip
                contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 8 }}
              />
            </RadarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Sample data table */}
      <div className="card">
        <div className="card-title">📋 Sample Data Preview</div>
        <div style={{ overflowX: 'auto' }}>
          <table className="table">
            <thead>
              <tr>
                <th>ID</th><th>Class</th>
                <th>Tau (mean)</th><th>PET (mean)</th>
                <th>Aβ (mean)</th><th>Volume (mean)</th>
                <th>Freq (mean)</th><th>Bifurc</th>
              </tr>
            </thead>
            <tbody>
              {samples.map(s => (
                <tr key={s.subject_id}>
                  <td>{s.subject_id}</td>
                  <td><span className={`badge badge-${s.class_label}`}>{s.class_label}</span></td>
                  <td>{s.tau_mean}</td>
                  <td>{s.pet_mean}</td>
                  <td>{s.abeta_mean}</td>
                  <td>{s.volume_mean}</td>
                  <td>{s.freq_mean}</td>
                  <td>{s.bifurcation}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Feature description */}
      <div className="card">
        <div className="card-title">ℹ️ Feature Descriptions</div>
        <div className="grid grid-2" style={{ gap: '1rem' }}>
          {[
            { name: 'Tau_reg', type: 'Empirical', desc: 'Regional tau-PET tracer binding — measures neurofibrillary tangle burden across 68 brain regions.' },
            { name: 'PET', type: 'Empirical', desc: 'FDG-PET glucose metabolism — reflects synaptic activity and neuronal health across regions.' },
            { name: 'Abeta_reg', type: 'Empirical', desc: 'Amyloid-beta regional burden — detects amyloid plaques, an early AD biomarker.' },
            { name: 'Volumes', type: 'Empirical', desc: 'MRI-based brain region volumes — structural atrophy marker across 34 cortical/subcortical areas.' },
            { name: 'Freq_reg', type: 'Simulated', desc: 'Regional oscillation frequencies from computational brain model — reflects altered neural dynamics in AD.' },
            { name: 'Bifurcations', type: 'Simulated', desc: 'Bifurcation parameter from brain simulation — indicates proximity to critical state transitions.' },
          ].map(f => (
            <div key={f.name} style={{ display: 'flex', gap: '0.75rem' }}>
              <div>
                <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center', marginBottom: '0.3rem' }}>
                  <code style={{ background: '#334155', padding: '0.1rem 0.4rem', borderRadius: 4, fontSize: '0.8rem' }}>
                    {f.name}
                  </code>
                  <span className={`badge ${f.type === 'Empirical' ? 'badge-HC' : 'badge-MCI'}`} style={{ fontSize: '0.7rem' }}>
                    {f.type}
                  </span>
                </div>
                <p style={{ fontSize: '0.8rem', color: '#94a3b8', lineHeight: 1.5 }}>{f.desc}</p>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

