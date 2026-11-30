"""
20_hardware_analysis.py - the analysis fixed in docs/PREREGISTRATION.md (sections 5-7).

Inputs : hardware/confirmatory_7day/raw/DATE_results.csv      (counts and fidelity per circuit)
         hardware/confirmatory_7day/rankings/DATE_selection.csv (viab_*, error scores per circuit)
Outputs: results/hardware_confirmatory/unit_table.csv, circuits_joined.csv, summary.txt

Unit = one (date, backend) pair.
H1 (primary): D_B = F(model_b chain) - median F(random chains) per unit; exact one-sided sign-flip test
              of mean D_B, 95% percentile bootstrap over units, same analysis with dates as units.
              Supported only if p < 0.05 AND mean D_B > 0.
H2          : F(model_b) - F(baseline_today_errors); "matches" if the interval's lower end > -0.02.
Secondary   : see section 7 of the pre-registration. Intervals only, no p-value claims.

Nothing here depends on seeing results: the seed is fixed (42).
Run from the repository root:  python analysis/scripts/20_hardware_analysis.py
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
MARGIN = -0.02
N_BOOT = 10000
ROLES = ["model_b", "model_c", "model_b_repeat", "baseline_yesterday_errors",
         "baseline_today_errors", "baseline_history_viable"]


# ------------------------------------------------------------------ loading
def load(raw_dir: Path, sel_dir: Path) -> pd.DataFrame:
    frames = []
    for f in sorted(raw_dir.glob("*_results.csv")):
        r = pd.read_csv(f)
        date = f.name.split("_results")[0]
        sel_file = sel_dir / f"{date}_selection.csv"
        if not sel_file.exists():
            raise SystemExit(f"Missing {sel_file}")
        s = pd.read_csv(sel_file)
        keep = [c for c in ["date", "backend", "circuit_id", "viab_model_b", "viab_model_c",
                            "today_error_score", "yesterday_error_score"] if c in s.columns]
        frames.append(r.merge(s[keep], on=["date", "backend", "circuit_id"], how="left"))
    if not frames:
        raise SystemExit(f"No *_results.csv files in {raw_dir}")
    df = pd.concat(frames, ignore_index=True)
    df["rl"] = df["roles"].map(lambda s: set(str(s).split("|")))
    return df


# ------------------------------------------------------------------ statistics
def signflip_p(x, n_mc=200000, seed=SEED) -> float:
    """Exact one-sided sign-flip p for H: mean > 0. All 2^n sign patterns (Monte Carlo above n = 20)."""
    x = np.asarray(x, float)
    n = len(x)
    if n == 0:
        return float("nan")
    obs = x.mean()
    if n <= 20:
        signs = np.array(list(product([1, -1], repeat=n)))
        means = (signs * x).mean(axis=1)
    else:
        rng = np.random.default_rng(seed)
        means = (rng.choice([1, -1], size=(n_mc, n)) * x).mean(axis=1)
    return float(np.mean(means >= obs - 1e-12))


def boot_ci(x, n=N_BOOT, seed=SEED):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def fmt(v, d=4):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.{d}f}"


# ------------------------------------------------------------------ per unit
def unit_stats(g: pd.DataFrame) -> dict:
    def fid(role):
        x = g[g["rl"].map(lambda r: role in r)]
        return float(x["fidelity"].iloc[0]) if len(x) else np.nan

    rnd = g[g["rl"].map(lambda r: any(t.startswith("random_") for t in r))]
    distinct = g[~g["rl"].map(lambda r: r == {"model_b_repeat"})]
    out = {"n_circuits": len(g), "n_random": len(rnd),
           "random_median": float(rnd["fidelity"].median()) if len(rnd) else np.nan,
           "random_mean": float(rnd["fidelity"].mean()) if len(rnd) else np.nan,
           "shots": int(g["shots"].iloc[0])}
    for role in ROLES:
        out[f"F_{role}"] = fid(role)
    for role in ["model_b", "model_c", "baseline_yesterday_errors", "baseline_today_errors", "baseline_history_viable"]:
        out[f"D_{role}_vs_random_median"] = out[f"F_{role}"] - out["random_median"]
    out["D_B"] = out["D_model_b_vs_random_median"]
    for role in ["baseline_yesterday_errors", "baseline_today_errors", "baseline_history_viable", "model_c"]:
        out[f"B_minus_{role}"] = out["F_model_b"] - out[f"F_{role}"]
    fb = out["F_model_b"]
    out["rank_model_b"] = int(1 + (distinct["fidelity"] > fb).sum()) if not np.isnan(fb) else np.nan
    out["n_distinct_circuits"] = len(distinct)
    out["repeat_diff"] = out["F_model_b"] - out["F_model_b_repeat"]
    f = out["F_model_b"]
    out["binomial_se"] = float(np.sqrt(f * (1 - f) / out["shots"])) if not np.isnan(f) else np.nan
    for col, nm in [("viab_model_b", "spearman_viab_b"), ("today_error_score", "spearman_today_err"),
                    ("yesterday_error_score", "spearman_yest_err")]:
        if col in distinct and distinct[col].notna().sum() >= 5 and distinct[col].nunique() > 1:
            out[nm] = float(distinct[col].corr(distinct["fidelity"], method="spearman"))
        else:
            out[nm] = np.nan
    return out


def summarise(df: pd.DataFrame):
    units = []
    for (d, b), g in df.groupby(["date", "backend"]):
        u = unit_stats(g)
        u.update({"date": d, "backend": b})
        units.append(u)
    U = pd.DataFrame(units)
    cols = ["date", "backend"] + [c for c in U.columns if c not in ("date", "backend")]
    return U[cols]


def block(title, x, lines, one_sided=False):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    lo, hi = boot_ci(x)
    s = f"  {title}: n={len(x)}  mean {fmt(x.mean() if len(x) else np.nan)}  median {fmt(np.median(x) if len(x) else np.nan)}  95% CI [{fmt(lo)}, {fmt(hi)}]"
    if one_sided:
        s += f"  exact sign-flip p (one-sided) = {signflip_p(x):.4f}"
    lines.append(s)


def write_report(U: pd.DataFrame, out_dir: Path, planned_dates):
    ALL = U.copy()
    U = U[U["date"].isin(planned_dates)].copy()      # the primary and secondary analyses use ONLY pre-registered dates
    if U.empty:
        raise SystemExit("No units on the pre-registered dates were found.")
    extra_dates = sorted(set(ALL["date"]) - set(planned_dates))
    L = []
    L.append("HARDWARE ROUND - analysis fixed in docs/PREREGISTRATION.md")
    L.append(f"Pre-registered units analysed: {len(U)}  (dates {sorted(U['date'].unique())}, backends {sorted(U['backend'].unique())})")
    L.append(f"Planned dates: {planned_dates}. Missing units are reported as missing, never replaced.")
    if extra_dates:
        L.append(f"NOT pre-registered (see the sensitivity section at the end only): dates {extra_dates}")
    L.append("Units on the same date share one day of drift: p-values are NOT from independent samples.\n")

    L.append("== H1 (primary): Model B chain minus median random chain")
    block("units    D_B", U["D_B"], L, one_sided=True)
    day = U.groupby("date")["D_B"].mean()
    block("dates    D_B (mean over backends)", day.values, L, one_sided=True)
    pB = signflip_p(U["D_B"].dropna())
    meanB = float(U["D_B"].mean())
    verdict = "SUPPORTED" if (pB < 0.05 and meanB > 0) else "NOT SUPPORTED"
    L.append(f"  Pre-registered verdict (p < 0.05 and mean > 0): H1 {verdict}")
    L.append("  Caution: the unit-level p treats the 3 backends of one date as independent. The date-level p above "
             "is the conservative check; with only 2-3 dates it cannot go below 1/4 or 1/8.")
    for _, r in U.iterrows():
        L.append(f"    {r['date']} {r['backend']:<14} F_B {r['F_model_b']:.4f}  random median {r['random_median']:.4f}  "
                 f"random mean {r['random_mean']:.4f}  D_B {fmt(r['D_B'])}  rank {r['rank_model_b']}/{r['n_distinct_circuits']}")

    L.append("\n== H2 (secondary): Model B minus chain from today's IBM-reported errors")
    block("F_B - F_today_errors", U["B_minus_baseline_today_errors"], L)
    lo, _ = boot_ci(U["B_minus_baseline_today_errors"].dropna())
    L.append(f"  'Matches' (lower end > {MARGIN:+.2f}): {'YES' if lo > MARGIN else 'NO'}")

    L.append("\n== Secondary comparisons (intervals only)")
    block("F_B - F_yesterday_errors", U["B_minus_baseline_yesterday_errors"], L)
    block("F_B - F_history_viable", U["B_minus_baseline_history_viable"], L)
    block("F_B - F_model_c", U["B_minus_model_c"], L)
    block("Model C minus random median (labelled secondary)", U["D_model_c_vs_random_median"], L, one_sided=True)
    for nm in ["baseline_today_errors", "baseline_yesterday_errors", "baseline_history_viable"]:
        block(f"{nm} minus random median", U[f"D_{nm}_vs_random_median"], L)

    L.append("\n== Rank of the Model B chain among all distinct circuits of its unit (1 = best)")
    L.append("  " + ", ".join(f"{r['date']}/{r['backend'][4:]}: {int(r['rank_model_b'])}/{int(r['n_distinct_circuits'])}"
                              for _, r in U.dropna(subset=['rank_model_b']).iterrows()))

    L.append("\n== Does predicted viability track measured fidelity? (within-unit Spearman)")
    block("viab_model_b vs fidelity", U["spearman_viab_b"], L)
    block("today error score vs fidelity (expect negative)", U["spearman_today_err"], L)
    block("yesterday error score vs fidelity (expect negative)", U["spearman_yest_err"], L)

    L.append("\n== Run-to-run noise (same circuit twice in one job)")
    rd = U["repeat_diff"].dropna()
    if len(rd):
        L.append(f"  SD of (model_b - model_b_repeat) = {rd.std(ddof=1) if len(rd) > 1 else float('nan'):.4f}  "
                 f"mean |diff| = {rd.abs().mean():.4f}  "
                 f"binomial SE of one circuit = {U['binomial_se'].mean():.4f}  (difference of two has SE x sqrt(2))")

    if extra_dates:
        L.append("\n== SENSITIVITY, NOT PRE-REGISTERED: all collected units including the extra date(s) " + ", ".join(extra_dates))
        L.append("  Reported only to show whether the conclusion depends on the extra day. It does not replace H1 above.")
        block("units    D_B (all)", ALL["D_B"], L, one_sided=True)
        block("F_B - F_today_errors (all)", ALL["B_minus_baseline_today_errors"], L)
        ex = ALL[ALL["date"].isin(extra_dates)]
        block("extra date(s) only: D_B", ex["D_B"], L)
        for _, r in ex.iterrows():
            L.append(f"    {r['date']} {r['backend']:<14} F_B {r['F_model_b']:.4f}  random median {r['random_median']:.4f}  "
                     f"D_B {fmt(r['D_B'])}  rank {r['rank_model_b']}/{r['n_distinct_circuits']}")

    L.append("\n== Reading guide")
    L.append("  * With few units the interval is wide; effect sizes matter more than p.")
    L.append("  * Median and mean of the random chains are both reported: one broken random chain moves the mean.")
    L.append("  * Claims are limited to 3-qubit GHZ circuits on these three chips on these dates.")
    (out_dir / "summary.txt").write_text("\n".join(L) + "\n")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(ROOT / "hardware/confirmatory_7day/raw"))
    ap.add_argument("--sel-dir", default=str(ROOT / "hardware/confirmatory_7day/rankings"))
    ap.add_argument("--out-dir", default=str(ROOT / "results/hardware_confirmatory"))
    ap.add_argument("--planned", default="2026-11-27,2026-11-28,2026-11-29")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = load(Path(a.raw_dir), Path(a.sel_dir))
    df.drop(columns=["rl"]).to_csv(out / "circuits_joined.csv", index=False)
    U = summarise(df)
    U["preregistered"] = U["date"].isin(a.planned.split(","))
    U.to_csv(out / "unit_table.csv", index=False)
    print(write_report(U, out, a.planned.split(",")))


if __name__ == "__main__":
    main()
