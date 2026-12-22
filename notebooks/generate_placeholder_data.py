"""Generate PLACEHOLDER (synthetic) data so the app and notebook run before the instructor's
lab files (Experiment 10 and 11, Plan A/B) are available.

!! These numbers are NOT measurements. They are Butler-Volmer curves with noise.
!! Replace data/raw/ with the real files and re-run notebooks/analysis.ipynb.
The 'true' parameters are written to notebooks/placeholder_truth.csv ONLY for round-trip testing.
"""
from pathlib import Path
import numpy as np, pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
(RAW / "curves").mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2026)
SRC = "SYNTHETIC placeholder (generate_placeholder_data.py); replace with Experiment 11 data"

# run_id, sample, solution, area, ba(mV/dec), bc(mV/dec), icorr(uA/cm2), ecorr(V vs SCE), iL(uA/cm2)
runs = [
    ("R01", "mild steel blank 1",     "3.5% NaCl",            1.00, 68, 128, 14.0, -0.655, 600),
    ("R02", "mild steel blank 2",     "3.5% NaCl",            1.00, 72, 135, 16.5, -0.662, 600),
    ("R03", "mild steel blank 3",     "3.5% NaCl",            0.95, 65, 122, 12.8, -0.648, 600),
    ("R04", "mild steel inhibited 1", "3.5% NaCl + inhibitor", 1.00, 80, 150, 3.1, -0.610, 400),
    ("R05", "mild steel inhibited 2", "3.5% NaCl + inhibitor", 1.00, 78, 145, 3.6, -0.618, 400),
    ("R06", "mild steel inhibited 3", "3.5% NaCl + inhibitor", 1.05, 83, 155, 2.8, -0.605, 400),
]
rows, truth = [], []
for rid, samp, sol, area, ba, bc, ic, ec, il in runs:
    e = np.arange(ec - 0.300, ec + 0.300, 0.0005)          # 0.5 mV step (0.167 mV/s -> 3 s/point)
    eta = e - ec
    ia = ic * (np.exp(2.303 * eta / (ba / 1e3)) - np.exp(-2.303 * eta / (bc / 1e3)))
    # cathodic branch: mild mass-transport limitation (oxygen)
    ic_part = ic * np.exp(-2.303 * eta / (bc / 1e3))
    ic_lim = ic_part / (1 + ic_part / il)
    ia = ic * np.exp(2.303 * eta / (ba / 1e3)) - ic_lim
    noise = rng.normal(0, 0.015, e.size) * np.abs(ia) + rng.normal(0, 0.02 * ic, e.size)
    ia = (ia + noise) * area * 1e-6                          # A
    pd.DataFrame({"e_v": np.round(e, 5), "i_a": ia}).to_csv(RAW / "curves" / f"{rid}.csv", index=False, float_format="%.6e")
    rows.append(dict(run_id=rid, sample=samp, solution=sol, area_cm2=area, scan_rate_mv_s=0.167, temp_c=25,
                     ref_electrode="SCE", date="2026-12-01", curve_file=f"curves/{rid}.csv", source=SRC))
    truth.append(dict(run_id=rid, ba_true=ba, bc_true=bc, icorr_true_ua_cm2=ic, ecorr_true_v=ec))
pd.DataFrame(rows).to_csv(RAW / "runs.csv", index=False)
pd.DataFrame(truth).to_csv(Path(__file__).parent / "placeholder_truth.csv", index=False)

# weight loss (immersion, 720 h, 3.5% NaCl, mild steel); rates set near, not equal to, the electrochemical ones
wl = []
for tid, area, t, rate_mm_y in [("W01", 10.0, 720, 0.185), ("W02", 10.2, 720, 0.172), ("W03", 9.8, 720, 0.198)]:
    w = rate_mm_y * area * t * 7.87 / 8.76e4
    m0 = round(float(rng.uniform(20.0, 24.0)), 4)
    wl.append(dict(test_id=tid, material="Fe / mild steel", area_cm2=area, time_h=t, mass_initial_g=m0,
                   mass_final_g=round(m0 - w, 4), density_g_cm3=7.87, source=SRC.replace("Experiment 11", "Experiment 10")))
pd.DataFrame(wl).to_csv(RAW / "weight_loss.csv", index=False)
print("placeholder data written to", RAW)
