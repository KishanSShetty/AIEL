import React from 'react';

export default function About() {
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem', maxWidth: 960 }}>
      <div>
        <h2 className="section-title">📖 About this Combined Application</h2>
        <p className="section-sub">
          Unified Multimodal Alzheimer's Research Demo — integrating Vision Transformer MRI Grad-CAM analysis
          with Empirical + Simulated Biomarker ML classification.
        </p>
      </div>

      <div className="card">
        <div className="card-title">⚖️ Calibrated Modality & Risk Weights</div>
        <div className="grid grid-2" style={{ gap: '1rem' }}>
          <div>
            <h4 style={{ color: '#a5b4fc', marginBottom: '0.5rem', fontSize: '0.9rem' }}>
              Multimodal Stage Fusion (Default)
            </h4>
            <ul style={{ color: '#94a3b8', lineHeight: 1.9, paddingLeft: '1.2rem', fontSize: '0.85rem' }}>
              <li><strong style={{ color: '#a5b4fc' }}>MRI ViT Branch (55%)</strong> — OASIS Vision Transformer mapped to HC / MCI / AD</li>
              <li><strong style={{ color: '#10b981' }}>Biomarker SVM Branch (45%)</strong> — Empirical + Simulated SVM probabilities</li>
              <li>Adjustable interactively in the <em>MRI & Multimodal</em> tab (normalized to 100%)</li>
            </ul>
          </div>
          <div>
            <h4 style={{ color: '#6ee7b7', marginBottom: '0.5rem', fontSize: '0.9rem' }}>
              Biomarker Composite Risk Weights (100%)
            </h4>
            <ul style={{ color: '#94a3b8', lineHeight: 1.9, paddingLeft: '1.2rem', fontSize: '0.85rem' }}>
              <li><strong style={{ color: '#10b981' }}>Tau-PET (25%)</strong> &amp; <strong style={{ color: '#10b981' }}>Brain Volume Atrophy (25%)</strong></li>
              <li><strong style={{ color: '#10b981' }}>Amyloid-β (20%)</strong> &amp; <strong style={{ color: '#10b981' }}>FDG-PET (15%)</strong></li>
              <li><strong style={{ color: '#f59e0b' }}>Neural Oscillation Frequency (15%)</strong> — simulated slowing</li>
            </ul>
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-title">🔬 Research Background</div>
        <p style={{ color: '#94a3b8', lineHeight: 1.7, marginBottom: '1rem' }}>
          This application combines the classification pipeline from{' '}
          <strong style={{ color: '#f1f5f9' }}>Triebkorn et al. (2022)</strong> — showing that adding
          simulated whole-brain dynamical features to empirical biomarkers improves dementia staging — with
          a Hugging Face Vision Transformer (<code>fawadkhan/ViT_FineTuned_on_ImagesOASIS</code>) equipped
          with Grad-CAM spatial attention overlays and temperature scaling.
        </p>
      </div>

      <div className="card">
        <div className="card-title">⚠️ Limitations</div>
        <div className="alert alert-error" style={{ marginBottom: 0 }}>
          <strong>Research demo only. Not a medical device. Not for diagnosis.</strong>
          <ul style={{ marginTop: '0.5rem', paddingLeft: '1.2rem', lineHeight: 1.7 }}>
            <li><strong>Community-trained MRI model:</strong> Uses a public Hugging Face ViT checkpoint trained on slice-based OASIS images.</li>
            <li><strong>Possible train/test leakage:</strong> Public slice-level splits may contain slices from the same subject across partitions.</li>
            <li><strong>Synthetic biomarker cohort:</strong> Tabular/simulated features are generated synthetically to mimic published distributions.</li>
            <li><strong>Not clinically validated:</strong> Do not use outputs for medical diagnosis or treatment decisions.</li>
          </ul>
        </div>
      </div>
    </div>
  );
}
