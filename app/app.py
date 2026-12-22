"""Corrosion Rate Analyzer (Tafel extrapolation) - Group 2, MME-429(L) Open-Ended Lab."""
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import tafel_core as t  # noqa: E402

SAMPLES = {
    "R01 - mild steel, 3.5% NaCl, blank (placeholder data)": ROOT / "data/raw/curves/R01.csv",
    "R04 - mild steel, 3.5% NaCl + inhibitor (placeholder data)": ROOT / "data/raw/curves/R04.csv",
}
TEMPLATE_CSV = "e_v,i_a\n-0.9500,-5.1e-04\n-0.9495,-5.0e-04\n-0.9490,-4.9e-04\n"

st.set_page_config(page_title="Corrosion Rate Analyzer (Tafel)", page_icon="⚗️", layout="wide")


# ------------------------------------------------------------------ helpers
def warn(msg):
    st.warning("WARNING: " + msg, icon="⚠️")


def load(label, uploaded, sample_key, area):
    """Return validated dataframe or None (shows a warning)."""
    try:
        if uploaded is not None:
            return t.read_curve(uploaded, area)
        return t.read_curve(SAMPLES[sample_key], area)
    except t.InputError as e:
        warn(f"{label}: {e}")
    return None


def tafel_figure(o, ref_label, title):
    dd, R = o["dd"], o["result"]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    pos, neg = dd[dd.i_a > 0], dd[dd.i_a < 0]
    ax.plot(pos.logi, pos.e_v, ".", ms=2.5, color="tab:red", label="anodic data (i > 0)")
    ax.plot(neg.logi, neg.e_v, "x", ms=2.5, color="tab:blue", label="cathodic data (i < 0)")
    lc = np.log10(R.icorr_ua_cm2)
    for br, col, ls, nm in ((R.anodic, "darkred", "-", "anodic"), (R.cathodic, "navy", "--", "cathodic")):
        w = dd[(dd.e_v >= o["ecorr_v"] + (br.lo_mv / 1e3 if nm == "anodic" else -br.hi_mv / 1e3)) &
               (dd.e_v <= o["ecorr_v"] + (br.hi_mv / 1e3 if nm == "anodic" else -br.lo_mv / 1e3))]
        w = w[(w.i_a > 0) if nm == "anodic" else (w.i_a < 0)].dropna(subset=["logi"])
        xs = np.linspace(min(lc, w.logi.min()) - 0.05, w.logi.max() + 0.05, 40)
        ax.plot(xs, br.slope_v_dec * xs + br.intercept_v, ls, color=col, lw=1.4, alpha=.8, label=f"{nm} Tafel line")
        ax.plot(w.logi, br.slope_v_dec * w.logi + br.intercept_v, ls, color=col, lw=3.5, label=f"{nm} fit window")
    ax.plot(lc, R.ecorr_tafel_v, "ko", ms=8, label=f"intersection: icorr = {R.icorr_ua_cm2:.3g} uA/cm2")
    ax.axhline(o["ecorr_v"], color="gray", lw=.8, ls=":")
    ax.text(ax.get_xlim()[0], o["ecorr_v"], f" Ecorr = {o['ecorr_v']*1e3:.0f} mV ({ref_label})", va="bottom", fontsize=8)
    ax.set_xlabel("log10 |i|   (i in uA/cm2)")
    ax.set_ylabel(f"E (V vs {ref_label})")
    ax.set_title(title)
    ax.grid(alpha=.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    return fig


def fmt(x, d=3):
    return f"{x:.{d}g}"


# ------------------------------------------------------------------ header
st.title("Corrosion Rate Analyzer - Tafel extrapolation")
st.caption("MME-429(L) Materials Engineering Lab-VI, Open-Ended Lab (Experiment 12), Group 2. "
           "Raw polarization data -> Tafel parameters -> corrosion rate and service life, cross-checked by Stern-Geary and weight loss.")
st.error("**LIMITATIONS (always apply):** This analysis is valid only for **activation-controlled, uniform corrosion** with a "
         "**linear Tafel region** of at least one decade of current. It is **not reliable** with diffusion (mass-transport) control, "
         "uncompensated IR drop, pitting or passivation, a noisy or very short scan, or when the metal surface changes during the scan. "
         "Results are for teaching and screening, not for design sign-off.", icon="🚫")

# ------------------------------------------------------------------ sidebar inputs
sb = st.sidebar
sb.header("Inputs")
sb.subheader("1. Polarization curve")
src = sb.radio("Data source", ["Built-in sample curve", "Upload my CSV"], help="CSV with columns e_v (V) and i_a (A).")
up = None
sample_key = list(SAMPLES)[0]
if src == "Upload my CSV":
    up = sb.file_uploader("CSV file (columns: e_v, i_a)", type=["csv", "txt"])
    sb.download_button("Download CSV template", TEMPLATE_CSV, "curve_template.csv", "text/csv")
else:
    sample_key = sb.selectbox("Sample curve", list(SAMPLES))
area = sb.number_input("Electrode area (cm2)", min_value=0.0, value=1.0, step=0.1, format="%.3f",
                       help="Exposed area. Allowed range 0.001 to 1000 cm2.")
sb.subheader("2. Material")
mat_name = sb.selectbox("Material", list(t.MATERIALS) + ["Custom (enter EW and density)"])
if mat_name.startswith("Custom"):
    ew = sb.number_input("Equivalent weight EW (g/equiv)", min_value=0.0, value=27.92, step=0.1)
    rho = sb.number_input("Density (g/cm3)", min_value=0.0, value=7.87, step=0.01)
else:
    ew, rho = t.MATERIALS[mat_name][:2]
    sb.caption(f"EW = {ew} g/equiv, density = {rho} g/cm3")
ref_name = sb.selectbox("Reference electrode", list(t.REFERENCE_ELECTRODES))
sb.subheader("3. Fitting windows")
fit_mode = sb.radio("Window selection", ["Auto-fit", "Manual windows"])
an_win = ca_win = None
if fit_mode == "Manual windows":
    a1, a2 = sb.slider("Anodic window (mV from Ecorr)", 10, 300, (50, 150), step=5)
    c1, c2 = sb.slider("Cathodic window (mV from Ecorr)", 10, 300, (50, 150), step=5)
    an_win, ca_win = (a1, a2), (c1, c2)
sb.subheader("4. Engineering decisions")
allowance = sb.number_input("Corrosion allowance (mm)", min_value=0.0, value=3.0, step=0.5)
sb.subheader("5. Weight-loss test (optional)")
m0 = sb.number_input("Initial mass (g)", min_value=0.0, value=0.0, format="%.4f")
m1 = sb.number_input("Final mass (g)", min_value=0.0, value=0.0, format="%.4f")
wl_area = sb.number_input("Coupon area (cm2)", min_value=0.0, value=10.0, step=0.1)
wl_time = sb.number_input("Exposure time (h)", min_value=0.0, value=720.0, step=24.0)
sb.subheader("6. Inhibited curve (optional)")
use_inh = sb.checkbox("Compare with an inhibited curve (inhibitor efficiency)")
up_inh = None
inh_sample = list(SAMPLES)[1]
if use_inh:
    inh_src = sb.radio("Inhibited curve source", ["Built-in sample (R04)", "Upload CSV"])
    if inh_src == "Upload CSV":
        up_inh = sb.file_uploader("Inhibited curve CSV", type=["csv", "txt"], key="inh")

# ------------------------------------------------------------------ main
try:
    if src == "Upload my CSV" and up is None:
        st.info("Upload a CSV file in the sidebar (or switch to the built-in sample curve). Use the template if unsure.")
        st.stop()
    if mat_name.startswith("Custom") and (ew <= 0 or rho <= 0):
        warn("Custom material: EW and density must both be greater than 0.")
        st.stop()
    if src == "Built-in sample curve":
        st.warning("The built-in sample curve is **placeholder (synthetic) data** until the instructor's Experiment 11 "
                   "files are added to data/raw. Do not report it as a measurement.", icon="ℹ️")
    d = load("Curve", up, sample_key, area)
    if d is None:
        st.stop()
    if d.attrs.get("rows_dropped"):
        warn(f"{d.attrs['rows_dropped']} row(s) with non-numeric values were ignored.")
    if fit_mode == "Manual windows" and ((an_win[1] - an_win[0] < 30) or (ca_win[1] - ca_win[0] < 30)):
        warn("Each manual window must be at least 30 mV wide (outer limit minus inner limit).")
        st.stop()
    o = t.analyse(d, area, ew, rho, an_win, ca_win)
    R = o["result"]
    ref_off = t.REFERENCE_ELECTRODES[ref_name]
    ref_short = ref_name.split(" ")[0]
    if R is None:
        warn("No valid Tafel fit was found. Possible reasons: no straight region spanning one decade of current on both "
             "branches, a branch missing, or too few points. Try Manual windows with a wider range, check the sign of the "
             "current (anodic positive), and check that e_v is in volts and i_a in amperes.")
        st.stop()
    if not (20 <= R.ba_mv_dec <= 500 and 20 <= R.bc_mv_dec <= 500):
        warn("A Tafel slope is outside 20-500 mV/decade: not physically typical. Check the windows.")
    if min(R.r2_anodic, R.r2_cathodic) < 0.98:
        warn(f"Low fit quality (R2 anodic {R.r2_anodic:.3f}, cathodic {R.r2_cathodic:.3f}). The Tafel region may not be linear.")
    if R.anodic.decades < 1 or R.cathodic.decades < 1:
        warn("A fit window spans less than one decade of current: the extrapolation is less reliable.")

    cr, mpy = o["cr_mm_y"], o["cr_mpy"]
    tabs = st.tabs(["1 Tafel plot", "2 Fit results", "3 Corrosion rate", "4 Stern-Geary", "5 Uncertainty",
                    "6 Weight loss", "7 Decisions + download"])

    # ---- 1
    with tabs[0]:
        st.subheader("Output 1 - Tafel plot with fitted lines and their intersection")
        fig = tafel_figure(o, ref_short, f"Tafel plot ({'auto-fit' if o['mode']=='auto' else 'manual windows'})")
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Red dots / blue crosses = anodic / cathodic data. Solid thick segments = fit windows; thin lines = extrapolation. "
                   "Black circle = intersection, whose x-value gives icorr.")

    # ---- 2
    with tabs[1]:
        st.subheader("Output 2 - Fit results")
        tbl = pd.DataFrame({
            "Quantity": ["βa (anodic Tafel slope)", "βc (cathodic Tafel slope)", f"Ecorr (vs {ref_short})", "Ecorr (vs SHE)",
                         "icorr", "R² anodic fit", "R² cathodic fit", "Anodic window", "Cathodic window"],
            "Value": [f"{R.ba_mv_dec:.1f}", f"{R.bc_mv_dec:.1f}", f"{o['ecorr_v']*1e3:.1f}", f"{(o['ecorr_v']+ref_off)*1e3:.1f}",
                      f"{R.icorr_ua_cm2:.3f}", f"{R.r2_anodic:.4f}", f"{R.r2_cathodic:.4f}",
                      f"{R.anodic.lo_mv:.0f} to {R.anodic.hi_mv:.0f} ({R.anodic.n} points, {R.anodic.decades:.2f} decades)",
                      f"{R.cathodic.lo_mv:.0f} to {R.cathodic.hi_mv:.0f} ({R.cathodic.n} points, {R.cathodic.decades:.2f} decades)"],
            "Unit": ["mV/decade", "mV/decade", "mV", "mV", "µA/cm²", "-", "-", "mV from Ecorr", "mV from Ecorr"]})
        st.table(tbl.set_index("Quantity"))
        st.caption("Mode: " + ("auto-fit = straightest window with at least one decade of current on each branch."
                               if o["mode"] == "auto" else "manual windows set in the sidebar."))

    # ---- 3
    with tabs[2]:
        st.subheader("Output 3 - Corrosion rate and resistance rating (ASTM G102, Fontana)")
        c1, c2, c3 = st.columns(3)
        c1.metric("Corrosion rate", f"{cr:.4g} mm/y")
        c2.metric("Corrosion rate", f"{mpy:.4g} mpy")
        name, rng, note = o["fontana"]
        c3.metric("Fontana rating", name)
        st.write(f"**Rating in words:** {name} ({rng}). {note}.")
        st.caption(f"CR = 3.27×10⁻³ × icorr × EW / ρ with icorr = {R.icorr_ua_cm2:.3f} µA/cm², EW = {ew} g/equiv, ρ = {rho} g/cm³.")
        st.dataframe(pd.DataFrame([(n, f"< {l:g} mm/y" if l != float('inf') else "> 5 mm/y", r) for l, n, r, _ in t.FONTANA],
                                  columns=["Class", "Upper limit", "Equivalent (mpy)"]).assign(
            **{"Your result": ["◄ YOU ARE HERE" if n == name else "" for _, n, _, _ in t.FONTANA]}), hide_index=True)

    # ---- 4
    with tabs[3]:
        st.subheader("Output 4 - Stern-Geary cross-check (ASTM G59)")
        if o.get("rp") is None:
            warn("Rp could not be found: fewer than 5 points within ±10 mV of Ecorr, or the slope is not positive. "
                 "The Stern-Geary cross-check is not available for this curve.")
        else:
            B = t.stern_geary_b(R.ba_mv_dec, R.bc_mv_dec) * 1e3
            c1, c2, c3 = st.columns(3)
            c1.metric("Rp (±10 mV)", f"{o['rp']['rp_ohm_cm2']:.4g} Ω·cm²")
            c2.metric("icorr Stern-Geary", f"{o['icorr_sg']:.4g} µA/cm²")
            c3.metric("Difference vs Tafel", f"{o['sg_diff_pct']:+.1f} %")
            st.write(f"B = βa·βc / [2.303(βa+βc)] = **{B:.2f} mV**. icorr(SG) = B / Rp. Corrosion rate from Stern-Geary: "
                     f"**{o['cr_sg_mm_y']:.4g} mm/y**.")
            ad = abs(o["sg_diff_pct"])
            verdict = "GOOD agreement (within 20 %)" if ad < 20 else ("FAIR agreement (20 to 50 %)" if ad < 50 else "POOR agreement (over 50 %): check fit, IR drop, scan rate")
            st.write("**Verdict in words:** " + verdict)
            if o["rp"]["r2"] < 0.99 or o["rp"]["n"] < 10:
                warn(f"Rp fit has R² = {o['rp']['r2']:.3f} with {o['rp']['n']} points: treat the cross-check with care.")

    # ---- 5
    with tabs[4]:
        st.subheader("Output 5 - Uncertainty meter: icorr range over fitting windows")
        rg = o["range"]
        if rg is None:
            warn("Not enough valid window combinations to estimate a range.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("icorr minimum", f"{rg['min']:.4g} µA/cm²")
            c2.metric("icorr median", f"{rg['median']:.4g} µA/cm²")
            c3.metric("icorr maximum", f"{rg['max']:.4g} µA/cm²")
            st.write(f"**Spread = (max - min) / median = {rg['spread']*100:.1f} %** over {rg['n']} window combinations. **{rg['rating']}.**")
            fig, ax = plt.subplots(figsize=(6.5, 2.6))
            ax.hist(rg["values"], bins=min(12, max(3, rg["n"] // 3)), color="#999", edgecolor="k", hatch="//")
            ax.axvline(R.icorr_ua_cm2, color="k", lw=2, label=f"selected fit: {R.icorr_ua_cm2:.3g}")
            ax.set_xlabel("icorr (µA/cm²)")
            ax.set_ylabel("number of window combinations")
            ax.legend(fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.caption("Corrosion-rate range: %.4g to %.4g mm/y." % (t.cr_mm_y(rg["min"], ew, rho), t.cr_mm_y(rg["max"], ew, rho)))

    # ---- 6
    wl_cr = None
    with tabs[5]:
        st.subheader("Output 6 - Weight-loss comparison (ASTM G1)")
        if m0 == 0 and m1 == 0:
            st.info("Enter initial mass, final mass, coupon area and exposure time in the sidebar to compare. "
                    "Example (placeholder): 20.3297 g -> 20.2100 g, 10 cm², 720 h.")
        else:
            try:
                w = m0 - m1
                wl_cr = t.cr_weight_loss(w, wl_area, wl_time, rho)
                st.write(f"Mass loss W = **{w:.4f} g**. CR = 8.76×10⁴ × W / (A × T × ρ) = **{wl_cr:.4g} mm/y** ({wl_cr/0.0254:.4g} mpy).")
                if abs(wl_cr - cr) / wl_cr * 100 > 50:
                    warn("Tafel and weight-loss rates differ by more than 50 %. Check units, area, exposure time and fit quality.")
            except t.InputError as e:
                warn(str(e))
        labels, vals = ["Tafel"], [cr]
        if o.get("cr_sg_mm_y"):
            labels.append("Stern-Geary"); vals.append(o["cr_sg_mm_y"])
        if wl_cr:
            labels.append("Weight loss"); vals.append(wl_cr)
        fig, ax = plt.subplots(figsize=(6, 3.4))
        bars = ax.bar(labels, vals, color=["#c0392b", "#2c3e50", "#7f8c8d"][:len(vals)], edgecolor="k", hatch=["//", "..", "xx"][:len(vals)])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3g}", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("Corrosion rate (mm/y)")
        ax.set_title("Corrosion rate by method")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        if len(vals) > 1:
            st.write("Differences vs Tafel: " + "; ".join(f"{l} {((v-cr)/cr*100):+.1f} %" for l, v in zip(labels[1:], vals[1:])))

    # ---- 7
    with tabs[6]:
        st.subheader("Output 7 - Engineering decisions and downloadable summary")
        life = None
        try:
            life = t.service_life_years(allowance, cr)
            st.metric("Service life from corrosion allowance", f"{life:.1f} years")
            st.write(f"Service life = allowance / CR = {allowance:g} mm / {cr:.4g} mm/y = **{life:.1f} years** "
                     f"(range {allowance/t.cr_mm_y(o['range']['max'], ew, rho):.1f} to {allowance/t.cr_mm_y(o['range']['min'], ew, rho):.1f} years from the window range)"
                     if o["range"] else f"Service life = **{life:.1f} years**.")
            st.caption("Uniform corrosion only; local attack (pitting, crevice) can shorten life dramatically.")
        except t.InputError as e:
            warn(str(e))
        ie = None
        if use_inh:
            d2 = load("Inhibited curve", up_inh, inh_sample, area)
            if d2 is not None:
                o2 = t.analyse(d2, area, ew, rho, an_win, ca_win)
                if o2["result"] is None:
                    warn("No valid Tafel fit for the inhibited curve.")
                else:
                    ie = t.inhibitor_efficiency(R.icorr_ua_cm2, o2["result"].icorr_ua_cm2)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("icorr blank", f"{R.icorr_ua_cm2:.3g} µA/cm²")
                    c2.metric("icorr inhibited", f"{o2['result'].icorr_ua_cm2:.3g} µA/cm²")
                    c3.metric("Inhibitor efficiency", f"{ie:.1f} %")
                    st.write("IE = (icorr,blank - icorr,inh) / icorr,blank × 100. "
                             + ("**Negative value: the inhibitor made corrosion worse (or curves are swapped).**" if ie < 0 else
                                "Efficiency in words: " + ("excellent (over 90 %)" if ie > 90 else "good (70 to 90 %)" if ie > 70 else "moderate (40 to 70 %)" if ie > 40 else "poor (under 40 %)") + "."))
                    fig = tafel_figure(o2, ref_short, "Inhibited curve: Tafel plot")
                    st.pyplot(fig)
                    plt.close(fig)
        summary = pd.DataFrame([
            ("material", mat_name, ""), ("ew", ew, "g/equiv"), ("density", rho, "g/cm3"), ("area", area, "cm2"),
            ("reference_electrode", ref_name, ""), ("fit_mode", o["mode"], ""),
            ("ba", round(R.ba_mv_dec, 2), "mV/decade"), ("bc", round(R.bc_mv_dec, 2), "mV/decade"),
            ("ecorr_vs_ref", round(o["ecorr_v"] * 1e3, 2), "mV"), ("icorr", round(R.icorr_ua_cm2, 4), "uA/cm2"),
            ("r2_anodic", round(R.r2_anodic, 4), ""), ("r2_cathodic", round(R.r2_cathodic, 4), ""),
            ("icorr_min", round(o["range"]["min"], 4) if o["range"] else "", "uA/cm2"),
            ("icorr_max", round(o["range"]["max"], 4) if o["range"] else "", "uA/cm2"),
            ("cr_tafel", round(cr, 5), "mm/y"), ("cr_tafel", round(mpy, 4), "mpy"), ("fontana_rating", o["fontana"][0], ""),
            ("icorr_stern_geary", round(o["icorr_sg"], 4) if o.get("rp") else "", "uA/cm2"),
            ("cr_weight_loss", round(wl_cr, 5) if wl_cr else "", "mm/y"),
            ("service_life", round(life, 2) if life else "", "years"),
            ("inhibitor_efficiency", round(ie, 2) if ie is not None else "", "%"),
        ], columns=["quantity", "value", "unit"])
        summary["value"] = summary["value"].astype(str)
        st.dataframe(summary, hide_index=True)
        st.download_button("Download summary (CSV)", summary.to_csv(index=False), "tafel_summary.csv", "text/csv")
        txt = "CORROSION RATE ANALYZER - SUMMARY\n" + "\n".join(f"{q}: {v} {u}".strip() for q, v, u in summary.values) + \
              "\n\nLimitations: activation control and uniform corrosion only; not reliable without a linear region, " \
              "with diffusion control, IR drop or pitting.\n"
        st.download_button("Download summary (TXT)", txt, "tafel_summary.txt", "text/plain")

except Exception as exc:  # last line of defence: the app must never crash
    st.error(f"Unexpected problem ({type(exc).__name__}). Check the input file and settings, then try again. "
             "If it persists, report it with the file you used.")

st.divider()
st.caption("**Sources.** Equations: ASTM G102 (corrosion rate), ASTM G59 (Stern-Geary), ASTM G1 (weight loss); Stern & Geary, J. Electrochem. Soc. 104 (1957) 56-63; "
           "McCafferty, Corros. Sci. 47 (2005) 3202-3215; Fontana, Corrosion Engineering, 3rd ed. (rating table). Material EW and density: lab manual Group 2 section 3. "
           "Reference-electrode offsets vs SHE at 25 °C: SCE +0.241 V, Ag/AgCl (sat. KCl) +0.197 V, CSE +0.316 V. "
           "Sample data: placeholder until Experiment 10/11 data are added. Code: see GitHub repository.")
