"""Tests for 20_hardware_analysis.py on simulated data with a known answer."""
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "analysis/scripts/20_hardware_analysis.py"
spec = importlib.util.spec_from_file_location("hw_analysis", SCRIPT)
ha = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ha)

BACKENDS = ["ibm_fez", "ibm_kingston", "ibm_marrakesh"]


def simulate(tmp: Path, dates, effect_b, seed=0):
    """Random chains ~ 0.88 with a few broken ones; Model B = random-level + effect_b."""
    raw, sel = tmp / "raw", tmp / "sel"
    raw.mkdir()
    sel.mkdir()
    rng = np.random.default_rng(seed)
    for d in dates:
        rrows, srows = [], []
        for b in BACKENDS:
            roles = ["model_b|model_c", "baseline_today_errors", "baseline_yesterday_errors",
                     "baseline_history_viable"] + [f"random_{i:02d}" for i in range(1, 12)] + ["model_b_repeat"]
            for i, role in enumerate(roles):
                viab = float(rng.uniform(0.1, 0.95))
                if role.startswith("random"):
                    f = float(np.clip(0.80 + 0.12 * viab + rng.normal(0, 0.01), 0.1, 1))
                elif role == "model_b|model_c":
                    viab = 0.95
                    f = 0.80 + 0.12 * 0.5 + effect_b + rng.normal(0, 0.005)
                elif role == "model_b_repeat":
                    viab = 0.95
                    f = 0.80 + 0.12 * 0.5 + effect_b + rng.normal(0, 0.005)
                else:
                    f = 0.88 + rng.normal(0, 0.01)
                shots = 1024
                n000 = int(round(f * shots / 2))
                n111 = int(round(f * shots)) - n000
                cid = f"{b[4:7]}_{i:02d}"
                rrows.append({"date": d, "backend": b, "circuit_id": cid, "qubits": "1-2-3", "roles": role, "shots": shots,
                              "n000": n000, "n111": n111, "fidelity": (n000 + n111) / shots, "counts_json": "{}",
                              "job_id": "x", "job_usage_seconds": 6.0, "collected_utc": "t"})
                srows.append({"date": d, "backend": b, "circuit_id": cid, "viab_model_b": viab, "viab_model_c": viab,
                              "today_error_score": 0.1 - 0.08 * viab, "yesterday_error_score": 0.1 - 0.08 * viab})
        pd.DataFrame(rrows).to_csv(raw / f"{d}_results.csv", index=False)
        pd.DataFrame(srows).to_csv(sel / f"{d}_selection.csv", index=False)
    return raw, sel


def run(raw, sel, out):
    return subprocess.run([sys.executable, str(SCRIPT), "--raw-dir", str(raw), "--sel-dir", str(sel), "--out-dir", str(out)],
                          capture_output=True, text=True)


def test_signflip_exact():
    assert ha.signflip_p([1, 1, 1]) == 1 / 8
    assert ha.signflip_p([1, -1]) == 0.75
    assert ha.signflip_p([-1, -1, -1]) == 1.0
    assert abs(ha.signflip_p([0.1] * 6) - 1 / 64) < 1e-12


def test_detects_a_real_effect():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        raw, sel = simulate(t, ["2026-11-27", "2026-11-29"], effect_b=0.06)
        r = run(raw, sel, t / "out")
        assert r.returncode == 0, r.stderr
        U = pd.read_csv(t / "out/unit_table.csv")
        assert len(U) == 6 and U["D_B"].mean() > 0.03
        assert (U["rank_model_b"] <= 3).all()
        txt = (t / "out/summary.txt").read_text()
        assert "H1 SUPPORTED" in txt and "Pre-registered units analysed: 6" in txt
        assert "SENSITIVITY" not in txt               # no extra dates -> no sensitivity section
        assert U["spearman_viab_b"].mean() > 0.3        # viability tracks fidelity by construction
        assert U["spearman_today_err"].mean() < -0.3    # and error score is negatively related


def test_reports_no_effect_honestly():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        raw, sel = simulate(t, ["2026-11-27", "2026-11-28", "2026-11-29"], effect_b=-0.05, seed=3)
        r = run(raw, sel, t / "out")
        assert r.returncode == 0, r.stderr
        assert "H1 NOT SUPPORTED" in (t / "out/summary.txt").read_text()


def test_repeat_noise_and_median_vs_mean():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        raw, sel = simulate(t, ["2026-11-27"], effect_b=0.0)
        # break one random chain on every backend: the mean falls, the median barely moves
        df = pd.read_csv(raw / "2026-11-27_results.csv")
        m = df.roles == "random_01"
        df.loc[m, "fidelity"] = 0.12
        df.to_csv(raw / "2026-11-27_results.csv", index=False)
        run(raw, sel, t / "out")
        U = pd.read_csv(t / "out/unit_table.csv")
        assert (U["random_mean"] < U["random_median"]).all()
        assert U["repeat_diff"].abs().max() < 0.05


def test_extra_date_never_enters_the_primary_test():
    """A non-pre-registered date with a huge effect must not change H1; it appears only as sensitivity."""
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        # pre-registered dates: no effect. Extra date 2026-11-30: very large effect.
        raw, sel = simulate(t, ["2026-11-27", "2026-11-29"], effect_b=-0.05, seed=3)
        raw2, sel2 = simulate(t / "x", ["2026-11-30"], effect_b=0.15, seed=4) if (t / "x").mkdir() is None else (None, None)
        for f in raw2.glob("*.csv"):
            (raw / f.name).write_bytes(f.read_bytes())
        for f in sel2.glob("*.csv"):
            (sel / f.name).write_bytes(f.read_bytes())
        r = run(raw, sel, t / "out")
        assert r.returncode == 0, r.stderr
        txt = (t / "out/summary.txt").read_text()
        U = pd.read_csv(t / "out/unit_table.csv")
        assert len(U) == 9 and int(U["preregistered"].sum()) == 6
        assert "Pre-registered units analysed: 6" in txt and "H1 NOT SUPPORTED" in txt
        assert "SENSITIVITY, NOT PRE-REGISTERED" in txt and "2026-11-30" in txt
        # the all-units mean is pulled up by the extra date, the primary mean is not
        primary_mean = U[U.preregistered]["D_B"].mean()
        assert primary_mean < 0 < U["D_B"].mean() + 0.2 and U[~U.preregistered]["D_B"].mean() > 0.1


if __name__ == "__main__":
    for fn in (test_signflip_exact, test_detects_a_real_effect, test_reports_no_effect_honestly,
               test_repeat_noise_and_median_vs_mean, test_extra_date_never_enters_the_primary_test):
        fn()
        print("OK ", fn.__name__)
