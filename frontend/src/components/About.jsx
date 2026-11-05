import React from 'react';

export default function About() {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem', maxWidth: 900 }}>
      <div>
        <h2 className="section-title">📖 About this Project</h2>
        <p className="section-sub">
          ML Classification of Alzheimer's Disease — combining empirical and simulated brain features.
        </p>
      </div>

      <div className="card">
        <div className="card-title">🔬 Research Background</div>
        <p style={{ color: '#94a3b8', lineHeight: 1.7, marginBottom: '1rem' }}>
          This application implements the classification pipeline from{' '}
          <strong style={{ color: '#f1f5f9' }}>Triebkorn et al. (2022)</strong> — a study demonstrating
          that adding <em>simulated</em> brain features (from computational brain models) to
          traditional empirical biomarkers significantly improves Alzheimer's classification accuracy.
        </p>
        <p style={{ color: '#94a3b8', lineHeight: 1.7 }}>
          The key insight: brain simulation can <strong style={{ color: '#6366f1' }}>augment</strong> ML-based
          classification of dementia by capturing dynamic neural properties that static biomarkers miss.
        </p>
      </div>

      <div className="grid grid-2">
        <div className="card">
          <div className="card-title">🧪 Empirical Features</div>
          <ul style={{ color: '#94a3b8', lineHeight: 2, paddingLeft: '1.2rem', fontSize: '0.875rem' }}>
            <li><strong style={{ color: '#10b981' }}>Tau (τ-PET)</strong> — neurofibrillary tangle burden</li>
            <li><strong style={{ color: '#10b981' }}>FDG-PET</strong> — glucose metabolism / synaptic activity</li>
            <li><strong style={{ color: '#10b981' }}>Amyloid-β (AV45-PET)</strong> — amyloid plaque burden</li>
            <li><strong style={{ color: '#10b981' }}>MRI Volumes</strong> — structural brain atrophy</li>
            <li><strong style={{ color: '#10b981' }}>tPET</strong> — global tau-PET summary measure</li>
          </ul>
        </div>
        <div className="card">
          <div className="card-title">🤖 Simulated Features</div>
          <ul style={{ color: '#94a3b8', lineHeight: 2, paddingLeft: '1.2rem', fontSize: '0.875rem' }}>
            <li><strong style={{ color: '#f59e0b' }}>Freq_reg</strong> — regional oscillation frequencies from brain model</li>
            <li><strong style={{ color: '#f59e0b' }}>Bifurcations</strong> — proximity to critical state transitions</li>
            <li><strong style={{ color: '#f59e0b' }}>Capacity33</strong> — model capacity parameter</li>
            <li><strong style={{ color: '#f59e0b' }}>High/Low d33</strong> — dynamic range parameters</li>
            <li style={{ color: '#475569' }}>Derived from The Virtual Brain (TVB) platform</li>
          </ul>
        </div>
      </div>

      <div className="card">
        <div className="card-title">⚙️ ML Pipeline</div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: '1rem' }}>
          {[
            { step: '1', title: 'Feature Matrix', desc: 'Concatenate selected feature matrices (N×F)' },
            { step: '2', title: 'Preprocessing', desc: 'RobustScaler — robust to outliers' },
            { step: '3', title: 'Feature Selection', desc: 'Random Forest importances → top features' },
            { step: '4', title: 'Classification', desc: 'SVM (RBF) or Random Forest classifier' },
            { step: '5', title: 'Nested CV', desc: 'StratifiedShuffleSplit outer + inner loops' },
            { step: '6', title: 'Scoring', desc: 'Weighted F1 + accuracy + confusion matrix' },
          ].map(({ step, title, desc }) => (
            <div key={step} style={{
              background: '#334155', borderRadius: 10, padding: '1rem',
              borderLeft: '3px solid #6366f1'
            }}>
              <div style={{ fontSize: '0.7rem', color: '#6366f1', fontWeight: 700, marginBottom: '0.3rem' }}>
                STEP {step}
              </div>
              <div style={{ fontWeight: 600, fontSize: '0.875rem', marginBottom: '0.3rem' }}>{title}</div>
              <div style={{ fontSize: '0.78rem', color: '#94a3b8' }}>{desc}</div>
            </div>
          ))}
        </div>
      </div>

      <div className="card">
        <div className="card-title">📚 Citation</div>
        <div style={{
          background: '#0f172a', borderRadius: 8, padding: '1rem',
          fontFamily: 'monospace', fontSize: '0.8rem', color: '#94a3b8',
          lineHeight: 1.7, whiteSpace: 'pre-wrap'
        }}>
{`Triebkorn, Paul, et al.
"Brain simulation augments machine-learning-based classification of dementia."
Alzheimer's & Dementia: Translational Research & Clinical Interventions
8.1 (2022): e12303.
https://doi.org/10.1002/trc2.12303

Code: Dhindsa, K. (2025). Combining Simulated and Empirical Features in
Alzheimer's Disease Classification (Version 1.0.0) [Computer software]
https://github.com/kiretd/Alzheimers-Disease-Classification/`}
        </div>
      </div>

      <div className="card">
        <div className="card-title">⚠️ Disclaimer</div>
        <div className="alert alert-error" style={{ marginBottom: 0 }}>
          This frontend uses <strong>synthetic data</strong> generated to mimic the original dataset's
          statistical properties. The original dataset is not publicly available.
          This tool is for <strong>educational and research purposes only</strong> — not for clinical diagnosis.
        </div>
      </div>
    </div>
  );
}

