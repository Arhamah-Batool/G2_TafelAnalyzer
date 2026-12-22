"""Core calculations for the Corrosion Rate Analyzer (Group 2, MME-429(L) OEL).

Used by both notebooks/analysis.ipynb and app/app.py so the numbers are identical.
Units: potential in V, current in A (input); current density in uA/cm2 (internal).
Equations: ASTM G102 (corrosion rate), ASTM G59 (Stern-Geary), ASTM G1 (weight loss).
"""
from __future__ import annotations
import io
from dataclasses import dataclass
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- constants
MATERIALS = {  # name: (EW, density g/cm3, source)
    "Fe / mild steel": (27.92, 7.87, "Lab manual, Group 2 section 3"),
    "Cu": (31.77, 8.96, "Lab manual, Group 2 section 3"),
    "Al": (8.99, 2.70, "Lab manual, Group 2 section 3"),
    "Zn": (32.69, 7.13, "Lab manual, Group 2 section 3"),
    "304 SS (check against ASTM G102)": (25.1, 7.94, "Lab manual (approx.); verify with ASTM G102"),
}
REFERENCE_ELECTRODES = {  # offset vs SHE in V (25 C)
    "SCE (saturated calomel)": 0.241,
    "Ag/AgCl (sat. KCl)": 0.197,
    "CSE (Cu/CuSO4 sat.)": 0.316,
    "SHE": 0.000,
}
K_MM_Y = 3.27e-3   # mm g /(uA cm yr)  ASTM G102
K_MPY = 0.1288     # mpy constant, ASTM G102 (as given in the lab manual)
K_WL = 8.76e4      # ASTM G1 constant for mm/y with W in g, A cm2, T h, rho g/cm3
REQUIRED_COLUMNS = ["e_v", "i_a"]


class InputError(ValueError):
    """Raised for wrong, missing or unrealistic inputs. The message is shown to the user."""


# ---------------------------------------------------------------- loading and checks
def read_curve(source, area_cm2: float) -> pd.DataFrame:
    """Read a polarization curve (CSV with columns e_v, i_a) and validate it."""
    if area_cm2 is None or not np.isfinite(area_cm2) or area_cm2 <= 0:
        raise InputError("Electrode area must be a number greater than 0 cm2.")
    if area_cm2 < 1e-3 or area_cm2 > 1000:
        raise InputError(f"Electrode area {area_cm2:g} cm2 is unrealistic (allowed 0.001 to 1000 cm2).")
    try:
        if hasattr(source, "read"):
            raw = source.read()
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8-sig", errors="replace")
            d = pd.read_csv(io.StringIO(raw), sep=None, engine="python")
        else:
            d = pd.read_csv(source, sep=None, engine="python")
    except pd.errors.EmptyDataError as exc:
        raise InputError("The file is empty. Upload a CSV with the columns e_v (V) and i_a (A).") from exc
    except Exception as exc:  # noqa: BLE001
        raise InputError(f"The file could not be read as CSV ({type(exc).__name__}). Use the template format.") from exc
    d.columns = [str(c).strip().lower() for c in d.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in d.columns]
    if missing:
        raise InputError(f"Missing column(s): {', '.join(missing)}. The file needs the columns e_v (V) and i_a (A). Found: {', '.join(d.columns) or 'none'}.")
    d = d[REQUIRED_COLUMNS].apply(pd.to_numeric, errors="coerce")
    n_bad = int(d.isna().any(axis=1).sum())
    d = d.dropna().reset_index(drop=True)
    if len(d) < 30:
        raise InputError(f"Only {len(d)} valid data rows. At least 30 rows are needed for a Tafel fit.")
    if np.isinf(d.values).any():
        raise InputError("The file contains infinite values.")
    if d.e_v.abs().max() > 5:
        raise InputError("Potential values above 5 V look wrong. Column e_v must be in volts (not mV).")
    if d.i_a.abs().max() > 100:
        raise InputError("Current values above 100 A look wrong. Column i_a must be in amperes.")
    if (d.i_a == 0).all():
        raise InputError("All currents are zero.")
    if d.e_v.max() - d.e_v.min() < 0.3:
        raise InputError("The potential range is under 0.3 V. A Tafel fit needs about +/-0.25 V around Ecorr.")
    d.attrs["rows_dropped"] = n_bad
    d.attrs["area_cm2"] = float(area_cm2)
    return d


def to_density(d: pd.DataFrame, area_cm2: float) -> pd.DataFrame:
    """Add current density (uA/cm2) and log10|i| columns."""
    out = d.copy()
    out["i_ua_cm2"] = out.i_a / area_cm2 * 1e6
    with np.errstate(divide="ignore"):
        out["logi"] = np.log10(np.abs(out.i_ua_cm2).replace(0, np.nan))
    return out


def find_ecorr(d: pd.DataFrame) -> float:
    """Ecorr (V): zero-current crossing by linear interpolation; fallback to min |i| (manual method)."""
    i, e = d.i_a.values, d.e_v.values
    sign = np.sign(i)
    idx = np.where(np.diff(sign) != 0)[0]
    if len(idx):
        # use the zero crossing closest to the minimum |i| point
        kmin = int(np.argmin(np.abs(i)))
        k = idx[np.argmin(np.abs(idx - kmin))]
        if i[k + 1] != i[k]:
            return float(e[k] - i[k] * (e[k + 1] - e[k]) / (i[k + 1] - i[k]))
    return float(e[int(np.argmin(np.abs(i)))])


# ---------------------------------------------------------------- Tafel fitting
@dataclass
class BranchFit:
    slope_v_dec: float
    intercept_v: float
    r2: float
    n: int
    decades: float
    lo_mv: float
    hi_mv: float


@dataclass
class TafelResult:
    ecorr_v: float
    ba_mv_dec: float
    bc_mv_dec: float
    icorr_ua_cm2: float
    ecorr_tafel_v: float
    r2_anodic: float
    r2_cathodic: float
    anodic: BranchFit
    cathodic: BranchFit


def _linfit(x, y):
    p = np.polyfit(x, y, 1)
    res = y - np.polyval(p, x)
    ss_res = float(np.sum(res ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return float(p[0]), float(p[1]), r2


def branch_fit(dd: pd.DataFrame, ecorr: float, lo_mv: float, hi_mv: float, branch: str) -> BranchFit | None:
    """Fit E = k + b*log10|i| on one branch between lo_mv and hi_mv away from Ecorr."""
    if branch == "anodic":
        w = dd[(dd.e_v > ecorr + lo_mv / 1e3) & (dd.e_v < ecorr + hi_mv / 1e3) & (dd.i_a > 0)]
    else:
        w = dd[(dd.e_v < ecorr - lo_mv / 1e3) & (dd.e_v > ecorr - hi_mv / 1e3) & (dd.i_a < 0)]
    w = w.dropna(subset=["logi"])
    if len(w) < 6 or w.logi.max() - w.logi.min() < 1e-6:
        return None
    b, k, r2 = _linfit(w.logi.values, w.e_v.values)
    return BranchFit(b, k, r2, len(w), float(w.logi.max() - w.logi.min()), lo_mv, hi_mv)


def combine(ecorr: float, a: BranchFit, c: BranchFit) -> TafelResult | None:
    """Intersect the two fitted lines: icorr = 10**((kc-ka)/(ba-bc)) (manual method)."""
    if a.slope_v_dec <= 0 or c.slope_v_dec >= 0:
        return None
    logi = (c.intercept_v - a.intercept_v) / (a.slope_v_dec - c.slope_v_dec)
    if not np.isfinite(logi) or abs(logi) > 8:
        return None
    return TafelResult(ecorr, a.slope_v_dec * 1e3, -c.slope_v_dec * 1e3, float(10 ** logi),
                       float(a.slope_v_dec * logi + a.intercept_v), a.r2, c.r2, a, c)


def manual_fit(dd, ecorr, an_win=(50, 150), ca_win=(50, 150)) -> TafelResult | None:
    a = branch_fit(dd, ecorr, *an_win, "anodic")
    c = branch_fit(dd, ecorr, *ca_win, "cathodic")
    if a is None or c is None:
        return None
    return combine(ecorr, a, c)


def auto_window(dd, ecorr, branch, min_decades=1.0, lo_grid=(30, 40, 50, 60, 70, 80, 100),
                hi_grid=range(100, 260, 10), min_points=8) -> BranchFit | None:
    """Straightest window (highest R2) that spans at least one decade of current.
    Ties within 0.0005 R2 go to the wider window."""
    best, best_key = None, None
    for lo in lo_grid:
        for hi in hi_grid:
            if hi - lo < 30:
                continue
            f = branch_fit(dd, ecorr, lo, hi, branch)
            if f is None or f.n < min_points or f.decades < min_decades:
                continue
            slope_ok = (20e-3 <= f.slope_v_dec <= 500e-3) if branch == "anodic" else (-500e-3 <= f.slope_v_dec <= -20e-3)
            if not slope_ok:
                continue
            key = (round(f.r2, 3), hi - lo)
            if best_key is None or key > best_key:
                best, best_key = f, key
    return best


def auto_fit(dd, ecorr) -> TafelResult | None:
    a = auto_window(dd, ecorr, "anodic")
    c = auto_window(dd, ecorr, "cathodic")
    if a is None or c is None:
        return None
    return combine(ecorr, a, c)


def icorr_range(dd, ecorr, an_wins=((30, 100), (40, 120), (50, 150), (50, 200), (60, 180), (80, 200), (50, 250)),
                ca_wins=((30, 100), (40, 120), (50, 150), (50, 200), (60, 180), (80, 200), (50, 250))):
    """icorr from many window combinations. Only windows spanning >= 0.8 decade are used."""
    vals = []
    for aw in an_wins:
        a = branch_fit(dd, ecorr, *aw, "anodic")
        if a is None or a.decades < 0.8:
            continue
        for cw in ca_wins:
            c = branch_fit(dd, ecorr, *cw, "cathodic")
            if c is None or c.decades < 0.8:
                continue
            r = combine(ecorr, a, c)
            if r is not None:
                vals.append((r.icorr_ua_cm2, aw, cw))
    if not vals:
        return None
    arr = np.array([v[0] for v in vals])
    med = float(np.median(arr))
    spread = float((arr.max() - arr.min()) / med) if med > 0 else float("nan")
    return {"min": float(arr.min()), "max": float(arr.max()), "median": med, "n": len(arr),
            "spread": spread, "rating": uncertainty_rating(spread), "values": arr}


def uncertainty_rating(spread: float) -> str:
    if not np.isfinite(spread):
        return "Unknown"
    if spread < 0.20:
        return "LOW uncertainty (spread under 20 % of the median)"
    if spread < 0.50:
        return "MODERATE uncertainty (spread 20 to 50 % of the median)"
    return "HIGH uncertainty (spread over 50 % of the median)"


# ---------------------------------------------------------------- Stern-Geary
def polarization_resistance(dd, ecorr, half_window_mv=10.0):
    """Rp (ohm cm2) = slope dE/di within +/- half_window_mv of Ecorr (ASTM G59)."""
    w = dd[(dd.e_v >= ecorr - half_window_mv / 1e3) & (dd.e_v <= ecorr + half_window_mv / 1e3)]
    if len(w) < 5:
        return None
    i_a_cm2 = w.i_ua_cm2.values * 1e-6
    slope, _, r2 = _linfit(i_a_cm2, w.e_v.values)
    if slope <= 0:
        return None
    return {"rp_ohm_cm2": float(slope), "r2": r2, "n": len(w)}


def stern_geary_b(ba_mv: float, bc_mv: float) -> float:
    """B (V) = ba*bc / (2.303 (ba+bc))."""
    ba, bc = ba_mv / 1e3, bc_mv / 1e3
    return ba * bc / (2.303 * (ba + bc))


def icorr_stern_geary(rp_ohm_cm2: float, ba_mv: float, bc_mv: float) -> float:
    """icorr in uA/cm2."""
    return stern_geary_b(ba_mv, bc_mv) / rp_ohm_cm2 * 1e6


# ---------------------------------------------------------------- rates
def cr_mm_y(icorr_ua_cm2: float, ew: float, rho: float) -> float:
    return K_MM_Y * icorr_ua_cm2 * ew / rho


def cr_mpy(icorr_ua_cm2: float, ew: float, rho: float) -> float:
    return K_MPY * icorr_ua_cm2 * ew / rho


def cr_weight_loss(w_g: float, area_cm2: float, time_h: float, rho: float) -> float:
    if min(area_cm2, time_h, rho) <= 0:
        raise InputError("Area, time and density must all be greater than 0.")
    if w_g <= 0:
        raise InputError("Mass loss must be greater than 0 g (initial mass minus final mass).")
    return K_WL * w_g / (area_cm2 * time_h * rho)


FONTANA = [  # upper limit mm/y, name, mpy range, comment
    (0.02, "Outstanding", "< 1 mpy", "Metal is suitable for critical parts"),
    (0.10, "Excellent", "1 to 5 mpy", "Suitable for pump shafts, valve seats, springs"),
    (0.50, "Good", "5 to 20 mpy", "Satisfactory if a higher rate is tolerable"),
    (1.00, "Fair", "20 to 50 mpy", "Use only with a corrosion allowance or short life"),
    (5.00, "Poor", "50 to 200 mpy", "Not recommended; short service life only"),
    (float("inf"), "Unacceptable", "> 200 mpy", "Not suitable"),
]


def fontana_rating(cr_mm_per_y: float) -> tuple[str, str, str]:
    for lim, name, rng, note in FONTANA:
        if cr_mm_per_y < lim:
            return name, rng, note
    return FONTANA[-1][1:4]


def service_life_years(allowance_mm: float, cr_mm_per_y: float) -> float:
    if allowance_mm is None or allowance_mm <= 0:
        raise InputError("Corrosion allowance must be greater than 0 mm.")
    if cr_mm_per_y <= 0:
        raise InputError("Corrosion rate must be greater than 0 mm/y to compute a service life.")
    return allowance_mm / cr_mm_per_y


def inhibitor_efficiency(icorr_blank: float, icorr_inh: float) -> float:
    """IE (%) = (icorr_blank - icorr_inh) / icorr_blank * 100."""
    if icorr_blank <= 0:
        raise InputError("Blank icorr must be greater than 0.")
    return (icorr_blank - icorr_inh) / icorr_blank * 100.0


# ---------------------------------------------------------------- full pipeline
def analyse(d: pd.DataFrame, area_cm2: float, ew: float, rho: float, an_win=None, ca_win=None):
    """Run the full analysis. Windows None = auto-fit. Returns dict (never raises on poor data)."""
    dd = to_density(d, area_cm2)
    ecorr = find_ecorr(d)
    if an_win is None or ca_win is None:
        res = auto_fit(dd, ecorr)
        mode = "auto"
    else:
        res = manual_fit(dd, ecorr, an_win, ca_win)
        mode = "manual"
    out = {"dd": dd, "ecorr_v": ecorr, "result": res, "mode": mode}
    if res is None:
        return out
    out["cr_mm_y"] = cr_mm_y(res.icorr_ua_cm2, ew, rho)
    out["cr_mpy"] = cr_mpy(res.icorr_ua_cm2, ew, rho)
    out["fontana"] = fontana_rating(out["cr_mm_y"])
    rg = icorr_range(dd, ecorr)
    if rg is not None:  # the chosen fit is always part of the reported range
        vals = np.append(rg["values"], res.icorr_ua_cm2)
        rg.update(min=float(vals.min()), max=float(vals.max()), median=float(np.median(vals)), n=len(vals),
                  values=vals)
        rg["spread"] = (rg["max"] - rg["min"]) / rg["median"]
        rg["rating"] = uncertainty_rating(rg["spread"])
    out["range"] = rg
    rp = polarization_resistance(dd, ecorr)
    out["rp"] = rp
    if rp:
        out["icorr_sg"] = icorr_stern_geary(rp["rp_ohm_cm2"], res.ba_mv_dec, res.bc_mv_dec)
        out["sg_diff_pct"] = (out["icorr_sg"] - res.icorr_ua_cm2) / res.icorr_ua_cm2 * 100
        out["cr_sg_mm_y"] = cr_mm_y(out["icorr_sg"], ew, rho)
    return out
