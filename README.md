# G2 – Corrosion Rate Analyzer (Tafel extrapolation)

MME-429(L) Materials Engineering Lab-VI · Welding and Corrosion Lab · Open-Ended Lab (Experiment 12) · **Group 2**

A free, no-installation web app that takes a raw polarization curve, extracts the Tafel parameters (βa, βc, Ecorr, icorr), converts them to a corrosion rate (mm/y and mpy) and a service life, and cross-checks the result with the Stern–Geary method (ASTM G59) and weight-loss data (ASTM G1).

| Item | Link |
|---|---|
| Web app (Streamlit) | `https://YOUR-APP-NAME.streamlit.app` ← replace after deployment |
| Project website (Quarto + GitHub Pages) | `https://YOUR-GITHUB-USERNAME.github.io/G2_TafelAnalyzer/` ← replace |
| Repository | `https://github.com/YOUR-GITHUB-USERNAME/G2_TafelAnalyzer` ← replace |

## Team (4 students)
| Student | Responsibility |
|---|---|
| A – *name, reg. no.* | Data cleaning and Tafel fitting |
| B – *name, reg. no.* | Stern–Geary, weight loss, validation |
| C – *name, reg. no.* | Streamlit app |
| D – *name, reg. no.* | Website, report, user manual, README |

## ⚠ Data status
`data/raw/` currently holds **synthetic placeholder data** (source column says so). Replace it with the instructor's Experiment 10 (weight loss) and Experiment 11 (polarization) files, keep the same column names, run `notebooks/analysis.ipynb` (Run all) and re-check the report numbers.

## Structure
```
G2_TafelAnalyzer/
├── data/
│   ├── raw/               original data, never edited (curves/R01.csv…, runs.csv, weight_loss.csv)
│   ├── clean/             written only by the notebook (results.csv, materials.csv, linest_check_R01.xlsx)
│   └── data_dictionary.md every column: meaning, unit, type, source
├── data/G2_data_workbook.xlsx   Excel copy of all (placeholder) data with live formulas
├── notebooks/analysis.ipynb   full analysis, validation and self-checks
├── notebooks/generate_placeholder_data.py   makes the placeholder data (delete with real data)
├── app/app.py             Streamlit app
├── app/tafel_core.py      all calculations (shared by notebook and app)
├── site/                  Quarto website pages (+ site/img figures from the notebook)
├── .github/workflows/     publishes the website to GitHub Pages
├── requirements.txt
└── README.md
```

## Run it
* **Online (no installation):** open the app URL above.
* **Colab:** open `notebooks/analysis.ipynb` from GitHub in Google Colab, mount/clone the repo, *Run all*.
* **Locally:** `pip install -r requirements.txt` then `streamlit run app/app.py`.

## Method in brief
1. Current → current density (µA/cm²); plot E against log|i|.
2. Ecorr = zero-current crossing. Fit E = k + β·log|i| on each branch (auto-fit: straightest window, ≥ 1 decade, 30–250 mV from Ecorr).
3. icorr = 10^((kc − ka)/(βa − βc)) (intersection of the two lines).
4. CR (mm/y) = 3.27×10⁻³·icorr·EW/ρ; CR (mpy) = 0.1288·icorr·EW/ρ (ASTM G102).
5. Stern–Geary: icorr = B/Rp, B = βaβc/[2.303(βa+βc)], Rp from ±10 mV (ASTM G59). Weight loss: CR = 8.76×10⁴·W/(A·T·ρ) (ASTM G1).
6. icorr is reported as a range over several fitting windows; service life = allowance / CR; inhibitor efficiency from blank vs inhibited icorr.

## Limitations
Activation control and uniform corrosion only. Not reliable without a linear Tafel region, with diffusion control, IR drop or pitting.

## Sources and licences
ASTM G102, G59, G1, G5; Stern & Geary (1957); McCafferty (2005); Jones (1996); Fontana (1986). No textbook or paywalled figures are used: all plots are our own. Code: MIT-style academic use. No passwords or API keys are stored in this repository.
