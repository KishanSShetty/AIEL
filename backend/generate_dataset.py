"""Standalone script to generate the synthetic dataset CSV."""
import numpy as np
import pandas as pd
import pathlib

np.random.seed(42)

def generate_synthetic_data(n_subjects=180, random_state=42):
    rng = np.random.RandomState(random_state)
    n_per_class = n_subjects // 3
    n_ad = n_subjects - 2 * n_per_class
    N_REGIONS, N_VOL = 68, 34

    class_params = {
        'HC':  dict(tau=0.28, tau_sd=0.18, pet=0.42, pet_sd=0.16,
                    abeta=0.45, abeta_sd=0.18, vol=1.00, vol_sd=0.12,
                    freq=10.2, freq_sd=1.1, bifurc=0.18, bifurc_sd=0.12),
        'MCI': dict(tau=0.52, tau_sd=0.20, pet=0.60, pet_sd=0.18,
                    abeta=0.68, abeta_sd=0.20, vol=0.86, vol_sd=0.13,
                    freq=9.1,  freq_sd=1.2, bifurc=0.48, bifurc_sd=0.15),
        'AD':  dict(tau=0.82, tau_sd=0.22, pet=0.88, pet_sd=0.18,
                    abeta=0.90, abeta_sd=0.18, vol=0.68, vol_sd=0.14,
                    freq=7.8,  freq_sd=1.3, bifurc=0.82, bifurc_sd=0.14),
    }

    Xdict = {k: [] for k in ['Tau_reg','PET','Abeta_reg','Volumes','tPET','Freq_reg','Bifurcations']}
    Y_list = []

    for label_idx, (cls, p) in enumerate(class_params.items(), start=1):
        n = n_per_class if label_idx < 3 else n_ad
        region_factor = rng.normal(0, 0.12, (n, 1))

        tau   = (rng.normal(p['tau'],   p['tau_sd'],   (n, N_REGIONS)) + region_factor*0.4).clip(0, 2.5)
        pet   = (rng.normal(p['pet'],   p['pet_sd'],   (n, N_REGIONS)) + region_factor*0.3).clip(0, 2.5)
        abeta = (rng.normal(p['abeta'], p['abeta_sd'], (n, N_REGIONS)) + region_factor*0.35).clip(0, 2.5)
        vols  = (rng.normal(p['vol'],   p['vol_sd'],   (n, N_VOL))     - region_factor*0.2).clip(0.2, 1.8)
        tpet  = rng.normal(p['pet'],    p['pet_sd']*1.2, (n, 1)).clip(0, 2.5)
        freq  = (rng.normal(p['freq'],  p['freq_sd'],  (n, N_REGIONS)) + region_factor*(-0.5)).clip(4, 16)
        bifurc = rng.normal(p['bifurc'], p['bifurc_sd'], (n, 1)).clip(0, 1)

        n_outliers = max(1, int(n * 0.05))
        outlier_idx = rng.choice(n, n_outliers, replace=False)
        tau[outlier_idx]   += rng.normal(0, 0.35, (n_outliers, N_REGIONS))
        pet[outlier_idx]   += rng.normal(0, 0.30, (n_outliers, N_REGIONS))
        abeta[outlier_idx] += rng.normal(0, 0.30, (n_outliers, N_REGIONS))

        Xdict['Tau_reg'].append(tau); Xdict['PET'].append(pet)
        Xdict['Abeta_reg'].append(abeta); Xdict['Volumes'].append(vols)
        Xdict['tPET'].append(tpet); Xdict['Freq_reg'].append(freq)
        Xdict['Bifurcations'].append(bifurc)
        Y_list.extend([label_idx] * n)

    for k in Xdict:
        Xdict[k] = np.vstack(Xdict[k])
    return Xdict, np.array(Y_list)

Xdict, Y = generate_synthetic_data(180)
CLASS_NAMES = ['HC', 'MCI', 'AD']
rows = []
for i in range(Y.shape[0]):
    rows.append({
        'subject_id':  i + 1,
        'class_label': CLASS_NAMES[int(Y[i]) - 1],
        'class_code':  int(Y[i]),
        'tau_mean':    round(float(np.mean(Xdict['Tau_reg'][i])),   4),
        'tau_std':     round(float(np.std(Xdict['Tau_reg'][i])),    4),
        'pet_mean':    round(float(np.mean(Xdict['PET'][i])),       4),
        'pet_std':     round(float(np.std(Xdict['PET'][i])),        4),
        'abeta_mean':  round(float(np.mean(Xdict['Abeta_reg'][i])), 4),
        'abeta_std':   round(float(np.std(Xdict['Abeta_reg'][i])),  4),
        'volume_mean': round(float(np.mean(Xdict['Volumes'][i])),   4),
        'volume_std':  round(float(np.std(Xdict['Volumes'][i])),    4),
        'tpet':        round(float(Xdict['tPET'][i][0]),            4),
        'freq_mean':   round(float(np.mean(Xdict['Freq_reg'][i])),  4),
        'freq_std':    round(float(np.std(Xdict['Freq_reg'][i])),   4),
        'bifurcation': round(float(Xdict['Bifurcations'][i][0]),    4),
        'risk_score':  round(float(
            0.25*np.mean(Xdict['Tau_reg'][i])/2.5 +
            0.25*np.mean(Xdict['Abeta_reg'][i])/2.5 +
            0.20*(1 - np.mean(Xdict['Volumes'][i])/1.8) +
            0.15*(1 - np.mean(Xdict['Freq_reg'][i])/16) +
            0.15*Xdict['Bifurcations'][i][0]
        ), 4),
    })

df = pd.DataFrame(rows)
out = pathlib.Path(__file__).parent / "synthetic_alzheimers_dataset.csv"
df.to_csv(out, index=False)
print(f"Saved {len(df)} rows to: {out}")
print(df.groupby('class_label')[['tau_mean','abeta_mean','volume_mean','risk_score']].mean().round(3))

