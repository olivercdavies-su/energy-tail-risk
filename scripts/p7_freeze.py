"""Phase 7, step 1: the freeze. The selection rule (PROTOCOL 4.2 with Amendment A1) applied
once over every candidate on the 2015-18 validation window. Data after 2018-12-31 is dropped
before anything is computed.

Candidates (each built by the phase that introduced it, with that phase's own code):
  single markets, 1 day   every scale x shape and the baselines (Phase 3), plus the
                          learned models of Phase 6: linear (learn_1|t_pool), linear with
                          the early-warning overlay as an input (learn_ew_1|t_pool; rule
                          4.3 passed) and the network (nn_1|t_pool);
  single markets, 10 days every 10-day configuration (Phase 4), plus the learned linear
                          model with and without the overlay (learn_sqrt10|t_mkt,
                          learn_ew_sqrt10|t_mkt);
  books P1-P5, 1 and 10   the Phase 5 candidates (Phase 6 built no learned book models).
The rule chooses one configuration per group. The runner-up (etr.engine.runner_up: the
rule again without its first choice, same confidence set) is recorded for PROTOCOL
section 7.

Writes (results/): p7_selection_1d.csv, p7_selection_10d.csv, p7_selection_books_1d.csv,
p7_selection_books_10d.csv, p7_frozen.json.
Run:  python scripts/p7_freeze.py              (about two hours)
      python scripts/p7_freeze.py --smoke DIR  (two years, three scales, five shapes; to DIR)
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import etr
import p3_tails
import p4_ten_day
import p5_portfolios
import p6_learned
from etr import backtest as bt
from etr import engine, learned, scale
from etr import portfolio as pf

SEED = 20261024
YEARS = list(range(2012, 2019))
WINDOWS = {"2015-18": ("2015-01-01", "2018-12-31"), "2012-14": ("2012-01-01", "2014-12-31")}
B3 = {1: "ewma_1|normal", 10: "ewma_sqrt10|normal"}


def evaluate(configs: dict, h: int, windows: dict) -> tuple[pd.DataFrame, str, str]:
    """Pooled FZ0, calibration and the rule on each window (the choice is made on 2015-18).
    Returns the table, the chosen configuration and the runner-up."""
    rows, sel_val = {}, None
    lags, block = (5, 10) if h == 1 else (20, 20)
    for win, (a, b) in windows.items():
        scores = pd.DataFrame({c: engine.pooled_fz0(f, a, b) for c, f in configs.items()})
        cal = {c: engine.pooled_calibration(f, a, b, h=h, seed=SEED) for c, f in configs.items()}
        fails = pd.Series({c: v["failures"] for c, v in cal.items()})
        sel = engine.select(scores, fails, block=block, b3=B3[h], seed=SEED)
        for c in configs:
            dm = bt.diebold_mariano(scores[c] - scores[B3[h]], lags=lags) if c != B3[h] else {"mean_diff": 0.0, "t": np.nan}
            r = rows.setdefault(c, {"config": c, "complexity": engine.complexity(c)})
            r.update({f"{win}_mean_fz0": sel.loc[c, "mean_fz0"], f"{win}_gain_vs_b3": -dm["mean_diff"],
                      f"{win}_t_vs_b3": -dm["t"], f"{win}_mcs_p": sel.loc[c, "mcs_p"], f"{win}_failures": fails[c]})
            if win == "2015-18":
                r.update({k: v for k, v in cal[c].items() if k != "failures"})
                r.update({k: sel.loc[c, k] for k in ("duplicate_of", "shortlisted", "no_worse_than_b3", "passes_screen", "chosen")})
        if win == "2015-18":
            sel_val = sel
        print(f"evaluated {h}-day {win}: {len(configs)} configurations", flush=True)
    chosen = sel_val.index[sel_val["chosen"]][0]
    second = engine.runner_up(sel_val, B3[h])
    t = pd.DataFrame(rows.values()).sort_values("2015-18_mean_fz0")
    t["runner_up"] = t["config"] == second
    return t, chosen, second


def learned_candidates(R, iv, feats, preds) -> dict:
    """The Phase 6 learned models, exactly as p6_learned.py and p6_network.py build them."""
    fc, _, ins = scale.walk_forward(R, YEARS, iv=iv, keep_insample=True)
    extra = (lambda n, y: preds[y](feats[n].dropna())) if preds is not None else None      # noqa: E731
    out = {1: {}, 10: {}}
    out[1]["learn_1|t_pool"] = learned.learned_forecasts(R, fc, ins, feats, YEARS, "gjr", "t_pool", 1)[0]
    out[1]["nn_1|t_pool"] = learned.learned_forecasts(R, fc, ins, feats, YEARS, "gjr", "t_pool", 1,
                                                      model="network", seed=SEED)[0]
    out[10]["learn_sqrt10|t_mkt"] = learned.learned_forecasts(R, fc, ins, feats, YEARS, "har", "t_mkt", 10, "sqrt10")[0]
    if extra is not None:
        out[1]["learn_ew_1|t_pool"] = learned.learned_forecasts(R, fc, ins, feats, YEARS, "gjr", "t_pool", 1, extra=extra)[0]
        out[10]["learn_ew_sqrt10|t_mkt"] = learned.learned_forecasts(R, fc, ins, feats, YEARS, "har", "t_mkt", 10, "sqrt10",
                                                                     extra=extra)[0]
    print("built learned candidates", flush=True)
    return {h: {c: p6_learned.trim(f) for c, f in cfg.items()} for h, cfg in out.items()}


def smoke_settings(out: Path):
    """Small and fast: forecast years 2017-18, 2018 standing in for the validation window
    and 2017 for the secondary one, three scales and five shapes (the fhs ones are needed
    by the GJR path simulation)."""
    years = [2017, 2018]
    windows = {"2015-18": ("2018-01-01", "2018-12-31"), "2012-14": ("2017-01-01", "2017-12-31")}
    for mod in (p3_tails, p4_ten_day, p5_portfolios, p6_learned):
        mod.YEARS = years
    p6_learned.WINDOWS = windows
    scale.MODELS = ("ewma", "gjr", "har")
    engine.SHAPES = {k: engine.SHAPES[k] for k in ("normal", "t_pool", "t_mkt", "fhs_pool", "fhs_mkt")}
    p5_portfolios.BOOK_SCALES = ["ewma", "gjr", "har"]
    learned.NN_MEMBERS, learned.NN_MAX_STEPS = 1, 50
    globals()["YEARS"] = years
    return out, windows


def main() -> None:
    smoke = "--smoke" in sys.argv
    out, windows = smoke_settings(Path(sys.argv[sys.argv.index("--smoke") + 1])) if smoke else (etr.RESULTS, WINDOWS)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    frozen = {"engines": {}}

    # Single markets.
    R, iv, feats = p6_learned.load()
    ew, _, passes, preds = p6_learned.early_warning_tables(R, feats)
    print("rule 4.3 (overlay may enter):", passes, flush=True)
    extra = learned_candidates(R, iv, feats, preds if passes else None)
    cfg1, _ = p3_tails.build(R, iv)
    cfg1.update(extra[1])
    t1, c1, r1 = evaluate(cfg1, 1, windows)
    t1.round(5).to_csv(out / "p7_selection_1d.csv", index=False)
    frozen["engines"]["markets_1d"] = {"chosen": c1, "runner_up": r1}
    print("markets 1 day:", c1, "| runner-up:", r1, flush=True)
    del cfg1
    cfg10, _, _ = p4_ten_day.build(R, iv)
    cfg10.update(extra[10])
    t10, c10, r10 = evaluate(cfg10, 10, windows)
    t10.round(5).to_csv(out / "p7_selection_10d.csv", index=False)
    frozen["engines"]["markets_10d"] = {"chosen": c10, "runner_up": r10}
    print("markets 10 days:", c10, "| runner-up:", r10, flush=True)
    del cfg10, extra

    # Books P1-P5.
    Rb, ivb = p5_portfolios.load()
    U, open_ = pf.union_returns(Rb)
    W = pf.books(U, open_)
    cfgb, _ = p5_portfolios.build(Rb, ivb, W)
    for h in (1, 10):
        tb, cb, rb = evaluate(cfgb[h], h, windows)
        tb.round(5).to_csv(out / f"p7_selection_books_{h}d.csv", index=False)
        frozen["engines"][f"books_{h}d"] = {"chosen": cb, "runner_up": rb}
        print(f"books {h} day(s):", cb, "| runner-up:", rb, flush=True)

    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=etr.ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "etr", "scripts"],
                                capture_output=True, text=True, cwd=etr.ROOT).stdout.strip())
    frozen.update({
        "rule": "PROTOCOL 4.2 with Amendment A1; validation origins 2015-01-01 to 2018-12-31; data to 2018-12-31",
        "overlay_entered": bool(passes),
        "early_warning": {"events": [1.5, 2.0], "horizon_days": learned.EW_HORIZON, "inputs": learned.INPUTS,
                          "model": "pooled logistic on all inputs", "baseline": "pooled logistic on vol_state",
                          "refit": "annually, on origins whose 21-day window ended by 31 December"},
        "seed": SEED, "code_commit": head, "code_uncommitted_changes": dirty, "smoke": smoke,
    })
    (out / "p7_frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print(json.dumps(frozen, indent=2))
    for name, t in (("markets 1 day", t1), ("markets 10 days", t10)):
        show = t[t.chosen | t.runner_up | t.config.str.startswith(("learn", "nn")) | t.config.isin(B3.values())]
        print(name)
        print(show[["config", "complexity", "2015-18_mean_fz0", "2015-18_gain_vs_b3", "2015-18_mcs_p", "2015-18_failures",
                    "shortlisted", "passes_screen", "chosen", "runner_up"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
