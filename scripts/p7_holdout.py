"""Phase 7, step 2: the holdout. Runs the frozen engine (results/p7_frozen.json) ONCE on the
test window and reports every result registered in PROTOCOL.md sections 5 and 7. It is
committed unrun, after the freeze; a second run is allowed only to fix a bug, and then both
runs are reported (PROTOCOL section 8).

Test window: forecast origins from 2019-01-01 to the last origin whose target lies inside the
data (the workbook ends 2026-10-13). Models refit annually exactly as in development
(walk-forward years 2019-2026, each on data to the previous 31 December). TTF is evaluated
throughout (liquid from 2014).

What it reports (results/, all aggregates):
  p7_verdicts.json        the headline verdicts (Q1-Q5) and run metadata
  p7_q1.csv               Q1: the six pooled calibration tests of the 1-day engine, Holm
  p7_q1_supporting.csv    Q1 supporting tests per market-side (Holm across the 12 within each
                          test) and the desk-usable flag; the 1-day runner-up the same way
  p7_q2.csv               Q2: pooled FZ0 against B1-B3 (DM, Holm); FZ0 at 1% and tick loss
                          at 99% (descriptive)
  p7_q2_per_market.csv    Q2 secondary: per-market-side Diebold-Mariano against B1-B3
  p7_q2_mcs.csv           Q2 secondary: the model confidence set over all 1-day candidates
                          and baselines on the test window
  p7_q3.csv               Q3: the 10-day engine (calibration on non-overlapping windows, Holm;
                          ranking against the 10-day B1-B3)
  p7_q3_supporting.csv    Q3: per-market-side Kupiec on non-overlapping windows (descriptive)
  p7_q4.csv, p7_q4_books.csv, p7_q4_random.csv   Q4: books P1-P5 and the 50 random books
  p7_q5.csv, p7_q5_reliability.csv               Q5: stress early warning
  p7_robustness.csv       section 7: sub-periods, without European gas, rolling 5-year
                          window, 2-day roll for TTF and NBP, implied vol unfiltered (when
                          the engine uses it), levels 1% and 5%, the runner-ups
  p7_holdout.png          rolling one-year pooled 99% breach rate, 1-day engine and baselines

Details the protocol leaves open, fixed here before the run:
  - Q2/Q3 "worse": two-sided Diebold-Mariano p, Holm over the three baselines, below 0.05,
    with the engine's mean FZ0 higher.
  - Q1 supporting DQ: 4 lagged hits, the VaR and weekday dummies of the target day (as in
    Phases 3 and 5). Holm is applied over the market-sides with a result (a test that cannot
    be computed, e.g. McNeil-Frey with fewer than 3 breaches, is left out of its family).
  - Q4 at 1 day: the Q1 supporting tests per book, the three pooled tests over P1-P5 (Holm)
    and Diebold-Mariano of pooled FZ0 against each book's own B1-B3. At 10 days: per-book
    Kupiec on non-overlapping windows (descriptive), the pooled tests over books and DM with
    20 lags. P6: a book fails if exact Kupiec at 99% has p < 0.05 (1 day: daily origins;
    10 days: non-overlapping windows); the range expected under a correct model is the
    central 95% of Binomial(50, 0.05).
  - Q5: the base rate for "baseline vs base rate" comes from events whose 21-day window ended
    before the test window.
  - Rolling 5-year window: each forecast year's models see only data from 1 January five
    years before it (every model, baselines included, rebuilt that way).
  - 2-day roll: TTF and NBP returns rebuilt with roll_offset=2; everything else unchanged.
  - Runner-up: etr.engine.runner_up, reported with its group's pooled tests and ranking.
  - Blind replication: no new Bloomberg pull arrived before the freeze, so there is none.
    Forward data: the workbook ends 2026-10-13, so there is none.

Run:  python scripts/p7_holdout.py                  (once; refuses if its verdicts exist)
      python scripts/p7_holdout.py --rehearse DIR   (development data only: the same code on
                                                     2015-18 with data to 2018-12-31; checks
                                                     that it reproduces the freeze's scores)
      ... --rehearse DIR --frozen-dir SRC          (rehearsal with the freeze files in SRC,
                                                     e.g. a smoke freeze, to test code paths)
"""
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import etr
from etr import backtest as bt
from etr import engine, learned, returns, scale, tails
from etr import portfolio as pf
from etr.markets import MARKETS

SEED = 20261024
LONG = ("long",)
GAS = ("TTF", "NBP")
B3 = {1: "ewma_1|normal", 10: "ewma_sqrt10|normal"}
LAGS = {1: 5, 10: 20}
# The learned candidates of Phase 6: name -> (base scale, base shape, horizon, model, overlay)
LEARNED = {"learn_1|t_pool": ("gjr", "t_pool", 1, "linear", False),
           "learn_ew_1|t_pool": ("gjr", "t_pool", 1, "linear", True),
           "nn_1|t_pool": ("gjr", "t_pool", 1, "network", False),
           "learn_sqrt10|t_mkt": ("har", "t_mkt", 10, "linear", False),
           "learn_ew_sqrt10|t_mkt": ("har", "t_mkt", 10, "linear", True)}


@dataclass
class Setup:
    years: list
    test: tuple
    periods: dict
    data_end: str | None
    out: Path
    rehearsal: bool


def setup(argv) -> Setup:
    if "--rehearse" in argv:
        return Setup(list(range(2015, 2019)), ("2015-01-01", "2018-12-31"),
                     {"2015-16": ("2015-01-01", "2016-12-31"), "2017": ("2017-01-01", "2017-12-31"),
                      "2018": ("2018-01-01", "2018-12-31")},
                     "2018-12-31", Path(argv[argv.index("--rehearse") + 1]), True)
    return Setup(list(range(2019, 2027)), ("2019-01-01", "2026-12-31"),
                 {"2019-20": ("2019-01-01", "2020-12-31"), "2021-23": ("2021-01-01", "2023-12-31"),
                  "2024-26": ("2024-01-01", "2026-12-31")},
                 None, etr.RESULTS, False)


# ---- Data ----

def load(S: Setup, roll2: bool = False, start: str | None = None):
    """Returns, implied vol, curve panels and inputs, cut at the data end (and, for the
    rolling window, from `start`). roll2: TTF and NBP rebuilt with a 2-day roll."""
    rets = pd.read_parquet(etr.PROCESSED / "returns.parquet")
    long = returns.load_long()
    if roll2:
        alt = pd.concat([returns.market_returns(long, MARKETS[n], 2) for n in GAS])
        rets = pd.concat([rets[~rets.market.isin(GAS)], alt]).sort_index()
    ivdf = pd.read_parquet(etr.PROCESSED / "implied_vol.parquet")
    end = S.data_end or rets.index.max()
    R = {n: rets[(rets.market == n)].loc[start:end] for n in MARKETS}
    iv = {n: ivdf[n].loc[start:end] for n in ivdf.columns}
    panels = {n: returns.generic_panel(long, m).loc[start:end] for n, m in MARKETS.items()}
    feats = {n: learned.features(R[n], panels[n], iv.get(n)) for n in MARKETS}
    return R, iv, feats


# ---- Building any frozen or candidate configuration by name ----

class Markets:
    """Walk-forward context for single markets on one data set."""

    def __init__(self, R, iv, feats, years):
        self.R, self.iv, self.feats, self.years = R, iv, feats, years
        self.fc, self.diag, self.ins = scale.walk_forward(R, years, iv=iv, keep_insample=True)
        self._preds = None

    def preds(self):
        if self._preds is None:                                   # the overlay: 1.5x, full model
            self._preds = learned.early_warning(self.R, self.feats, self.years, 1.5)[1]
        return self._preds

    def build(self, name: str, h: int) -> dict:
        R, y = self.R, self.years
        if name == "hs500":
            return {(n, s): tails.historical_forecast(df, s, h) for n, df in R.items() for s in tails.SIDES}
        if name == "riskmetrics":
            return {(n, s): tails.scale_shape_forecast(df, h * scale.ewma_variance(df), s, h) for n, df in R.items()
                    for s in tails.SIDES}
        if name in LEARNED:
            m, shape, hh, model, overlay = LEARNED[name]
            assert hh == h, name
            extra = (lambda n, yy: self.preds()[yy](self.feats[n].dropna())) if overlay else None     # noqa: E731
            return learned.learned_forecasts(R, self.fc, self.ins, self.feats, y, m, shape, h, "sqrt10", extra=extra,
                                             model=model, seed=SEED)[0]
        scale_part, shape = name.split("|")
        if scale_part == "gjr_paths":
            return engine.gjr_paths(R, self.diag, y, pooled=shape == "fhs_pool", seed=SEED)[0]
        m, v = scale_part.rsplit("_", 1)
        if v == "1":
            return engine.one_day(R, self.fc, self.ins, y, scale_part, shape)[0]
        return engine.ten_day(R, self.fc, self.ins, y, m, shape, "sqrt10" if v == "sqrt10" else "term")[0]


class Books:
    """Walk-forward context for a set of books (P1-P5, or the 50 random books). walk=False
    skips the book-level walk-forward (joint filtered HS needs only the markets')."""

    def __init__(self, mk: Markets, W: dict, walk: bool = True):
        self.mk, self.W = mk, W
        U, open_ = pf.union_returns({n: mk.R[n] for n in pf.ORDER})
        self.Rb = {b: pf.book_return(U, w, open_) for b, w in W.items()}
        if walk:
            self.fcb, self.diagb, self.insb = scale.walk_forward(self.Rb, mk.years, keep_insample=True)

    def build(self, name: str, h: int) -> dict:
        Rb, y = self.Rb, self.mk.years
        if name == "hs500":
            return {(b, "long"): tails.historical_forecast(df, "long", h) for b, df in Rb.items()}
        if name == "riskmetrics":
            return {(b, "long"): tails.scale_shape_forecast(df, h * scale.ewma_variance(df), "long", h) for b, df in Rb.items()}
        scale_part, shape = name.split("|")
        if shape == "joint_fhs":
            m = scale_part.rsplit("_", 1)[0]
            return pf.joint_fhs(self.mk.R, self.mk.fc, self.mk.ins, y, m, self.W, h=h,
                                scale_col=scale_part if h > 1 else None, keep_draws=False)
        if scale_part == "gjr_paths":
            return engine.gjr_paths(Rb, self.diagb, y, pooled=shape == "fhs_pool", seed=SEED, keep_draws=False, sides=LONG)[0]
        m, v = scale_part.rsplit("_", 1)
        if v == "1":
            return engine.one_day(Rb, self.fcb, self.insb, y, scale_part, shape, sides=LONG)[0]
        return engine.ten_day(Rb, self.fcb, self.insb, y, m, shape, "sqrt10" if v == "sqrt10" else "term", sides=LONG)[0]


def book_start(w: pd.Series) -> str:
    return max(MARKETS[m].liquid_from or "2010-01-01" for m in w.index[w != 0])


def trim(f: dict, a, b, W: dict | None = None) -> dict:
    """Restrict to [a, b], each market from its liquid date (each book from its markets')."""
    start = (lambda k: book_start(W[k])) if W is not None else (lambda k: MARKETS[k].liquid_from or "2010-01-01")
    return {k: v.between(max(pd.Timestamp(a), pd.Timestamp(start(k[0]))), b) for k, v in f.items()}


def baselines(ctx, h: int) -> dict:
    return {"B1": ctx.build("hs500", h), "B2": ctx.build("riskmetrics", h), "B3": ctx.build(B3[h], h)}


# ---- Tests ----

def holm_nan(p) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    if ok.any():
        out[ok] = bt.holm(p[ok])
    return out


def calibration_verdict(cal: dict) -> dict:
    """Holm over the family of pooled tests (every "<side>_p_<test>" entry) and the verdict:
    "calibrated" if no adjusted p is below 0.05, otherwise the failures by side and test."""
    keys = [k for k in cal if "_p_" in k and not k.endswith("_holm")]
    adj = dict(zip(keys, holm_nan([cal[k] for k in keys])))
    bad = [k.replace("_p_", " ") for k in keys if adj[k] < 0.05]
    return {**{f"{k}_holm": adj[k] for k in keys},
            "calibration_verdict": "calibrated" if not bad else "not calibrated: " + ", ".join(bad)}


def calibration(f: dict, a, b, h: int) -> dict:
    """The pooled tests (Q1, or Q3 on non-overlapping windows at 10 days) and their verdict."""
    cal = {k: v for k, v in engine.pooled_calibration(f, a, b, h=h, seed=SEED).items() if k != "failures"}
    return {**cal, **calibration_verdict(cal)}


def ranking_verdicts(dms: dict) -> dict:
    """From Diebold-Mariano results (engine minus baseline) against each baseline: "better"
    if the one-sided p, Holm over the baselines, is below 0.05; "worse" if the two-sided p,
    Holm over the baselines, is below 0.05 and the engine's loss is higher; otherwise "not
    detectably better"."""
    hb = dict(zip(dms, holm_nan([d["p_less"] for d in dms.values()])))
    h2 = dict(zip(dms, holm_nan([d["p"] for d in dms.values()])))
    out = {}
    for k, d in dms.items():
        verdict = "better" if hb[k] < 0.05 else ("worse" if h2[k] < 0.05 and d["mean_diff"] > 0 else "not detectably better")
        out.update({f"gain_vs_{k}": -d["mean_diff"], f"t_vs_{k}": -d["t"], f"p_better_{k}": d["p_less"],
                    f"p_better_{k}_holm": hb[k], f"p_two_{k}_holm": h2[k], f"verdict_vs_{k}": verdict})
    return out


def ranking(f: dict, bases: dict, a, b, h: int, alpha: float = 0.025) -> dict:
    """Pooled FZ0 at alpha against each baseline (Diebold-Mariano, HAC) and the verdicts."""
    S = pd.DataFrame({"engine": engine.pooled_fz0(f, a, b, alpha),
                      **{k: engine.pooled_fz0(v, a, b, alpha) for k, v in bases.items()}}).dropna()
    dms = {k: bt.diebold_mariano(S["engine"] - S[k], lags=LAGS[h]) for k in bases}
    return {"days": len(S), "mean_fz0": S["engine"].mean(), **ranking_verdicts(dms)}


def tick_ranking(f: dict, bases: dict, a, b, h: int) -> dict:
    """Tick loss of VaR 99%, pooled per date (descriptive; in loss units)."""
    def pooled(F):
        return bt.date_mean(pd.DataFrame({k: pd.Series(bt.tick_loss(v.between(a, b).frame["loss"], v.between(a, b).frame["var99"], 0.01),
                                                       index=v.between(a, b).frame.index) for k, v in F.items()}))
    S = pd.DataFrame({"engine": pooled(f), **{k: pooled(v) for k, v in bases.items()}}).dropna()
    out = {}
    for k in bases:
        d = bt.diebold_mariano(S["engine"] - S[k], lags=LAGS[h])
        out.update({f"tick99_gain_vs_{k}": -d["mean_diff"], f"tick99_t_vs_{k}": -d["t"]})
    return out


def supporting(f: dict, series: dict, a, b) -> pd.DataFrame:
    """PROTOCOL Q1's per-series tests (1 day), Holm across series within each test, and the
    desk-usable flag."""
    rng = np.random.default_rng(SEED)
    rows = []
    for (n, side), g0 in f.items():
        g = g0.between(a, b)
        fr = g.frame
        L = fr["loss"].to_numpy()
        idx = series[n].index
        wd = idx[np.minimum(idx.get_indexer(fr.index) + 1, len(idx) - 1)].weekday
        row = {"series": n, "side": side, "days": len(fr)}
        for alpha in (0.01, 0.025):
            v = tails.col("var", alpha)
            hit = bt.hits(L, fr[v])
            row[f"rate_{v}"], row[f"kupiec_p_{v}"] = hit.mean(), bt.kupiec(hit, alpha)["p"]
            exog = np.column_stack([fr[v].to_numpy()] + [wd == k for k in range(1, 5)]).astype(float)
            row[f"dq_p_{v}"] = bt.dq_test(hit, alpha, exog=exog, seed=SEED)["p"]
        row["christoffersen_cc_p_var99"] = bt.christoffersen(bt.hits(L, fr["var99"]), 0.01, seed=SEED)["p_cc"]
        try:
            row["as_p_975"] = bt.acerbi_szekely_z2(L, fr["var975"], fr["es975"], 0.025, g.sample(rng, 1999))["p"]
        except RuntimeError:                                          # forecasts kept without draws
            row["as_p_975"] = np.nan
        row["de_p_975"] = bt.du_escanciano(fr["u"], 0.025)["p_u"]
        row["mf_p_975"] = bt.mcneil_frey(L, fr["var975"], fr["es975"], seed=SEED)["p"]
        tl = bt.traffic_light(bt.hits(L, fr["var99"]), 0.01)
        row.update(tl_green=tl["green"], tl_yellow=tl["yellow"], tl_red=tl["red"], tl_max_exceptions=tl["max_exceptions"])
        rows.append(row)
    out = pd.DataFrame(rows)
    for c in [c for c in out.columns if "_p_" in c]:
        out[f"{c}_holm"] = holm_nan(out[c])
    out["desk_usable"] = desk_usable(out)
    return out


def desk_usable(t: pd.DataFrame) -> pd.Series:
    """PROTOCOL Q1: no Holm-adjusted rejection in Kupiec 99%, Christoffersen or
    Acerbi-Szekely, and no 250-day window in the red zone."""
    return ((t["kupiec_p_var99_holm"] >= 0.05) & (t["christoffersen_cc_p_var99_holm"] >= 0.05)
            & ~(t["as_p_975_holm"] < 0.05) & (t["tl_red"] == 0))


def nonoverlapping_kupiec(f: dict, a, b, h: int) -> pd.DataFrame:
    rows = []
    for (n, side), g in f.items():
        fr = g.between(a, b).frame
        ev = bt.nonoverlapping(fr, h) if h > 1 else fr
        row = {"series": n, "side": side, "obs": len(ev)}
        for alpha in (0.01, 0.025):
            v = tails.col("var", alpha)
            k = bt.kupiec(bt.hits(ev["loss"], ev[v]), alpha)
            row[f"breaches_{v}"], row[f"rate_{v}"], row[f"kupiec_p_{v}"] = k["hits"], k["rate"], k["p"]
        rows.append(row)
    return pd.DataFrame(rows)


def per_series_dm(f: dict, bases: dict, a, b, h: int) -> pd.DataFrame:
    def series(F, k):
        fr = F[k].between(a, b).frame
        return pd.Series(bt.fz0(fr["loss"], fr["var975"], fr["es975"], 0.025), index=fr.index)
    rows = []
    for k in f:
        e = series(f, k)
        for name, F in bases.items():
            d = (e - series(F, k)).dropna()
            r = bt.diebold_mariano(d, lags=LAGS[h])
            rows.append({"series": k[0], "side": k[1], "baseline": name, "days": r["n"], "gain": -r["mean_diff"],
                         "t": -r["t"], "p_better": r["p_less"], "p_two": r["p"]})
    return pd.DataFrame(rows)


def summary(check: str, group: str, f: dict, bases: dict, a, b, h: int, alpha: float = 0.025) -> dict:
    return {"check": check, "group": group, "alpha": alpha, **calibration(f, a, b, h), **ranking(f, bases, a, b, h, alpha)}


# ---- Q5 ----

def early_warning(S: Setup, R: dict, feats: dict):
    a, b = S.test
    rows, rel = [], []
    for k in (1.5, 2.0):
        ew, _ = learned.early_warning(R, feats, S.years, k)
        ew = ew[[d >= pd.Timestamp(MARKETS[m].liquid_from or "2010-01-01") for d, m in zip(ew.index, ew.market)]]
        w = ew[(ew.index >= a) & (ew.index <= b)]
        piv = {c: w.pivot_table(index=w.index, columns="market", values=c) for c in ("y", "p_base", "p_full")}
        s = learned.brier_skill(piv["p_full"], piv["p_base"], piv["y"], seed=SEED)
        clim = pd.DataFrame(index=piv["y"].index, columns=piv["y"].columns, dtype=float)
        for m in clim.columns:                                     # base rate from before the window
            ev = learned.stress_events(R[m], k)
            end = pd.Series(R[m].index, index=R[m].index).shift(-learned.EW_HORIZON)
            clim[m] = ev[(end < pd.Timestamp(a)) & (ev.index >= (MARKETS[m].liquid_from or "2010-01-01"))].mean()
        vs = learned.brier_skill(piv["p_base"], clim, piv["y"], seed=SEED)
        rows.append({"event": f"{k}x", "dates": s["dates"], "event_rate": float(np.nanmean(piv["y"].to_numpy())),
                     "brier_base": s["brier_base"], "brier_full": s["brier_model"], "bss_full_vs_base": s["bss"],
                     "ci95_low": s["ci95"][0], "ci95_high": s["ci95"][1], "ci90_low": s["ci90"][0], "ci90_high": s["ci90"][1],
                     "bss_base_vs_base_rate": vs["bss"]})
        for model in ("p_base", "p_full"):
            rel.append(learned.reliability(w[model], w["y"]).assign(event=f"{k}x", model=model).reset_index())
    return pd.DataFrame(rows), pd.concat(rel)


# ---- Robustness helpers ----

def rolling_build(S: Setup, names: list, h: int) -> dict:
    """Each forecast year's models built on the five calendar years before it only."""
    parts = {}
    for y in S.years:
        R, iv, feats = load(S, start=f"{y - 5}-01-01")
        mk = Markets(R, iv, feats, [y])
        for name in names:
            for k, f in mk.build(name, h).items():
                parts.setdefault(name, {}).setdefault(k, []).append(f.between(f"{y}-01-01", f"{y}-12-31"))
        print("rolling window: built", y, flush=True)
    return {name: {k: tails.concat(v) for k, v in d.items()} for name, d in parts.items()}


def uses_iv(name: str) -> bool:
    return name in LEARNED or name.split("|")[0].rsplit("_", 1)[0] in ("iv", "comb_iv")


def figure(S: Setup, f1: dict, bases: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    COL = {"engine": "#2a78d6", "B1": "#eb6834", "B3": "#1baf7a"}
    LAB = {"engine": "frozen engine", "B1": "historical simulation (B1)", "B3": "calibrated EWMA-normal (B3)"}
    a, b = S.test
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURF, sharey=True)
    for ax, side in zip(axes, tails.SIDES):
        for name, F in (("engine", f1), ("B1", bases["B1"]), ("B3", bases["B3"])):
            hit = pd.DataFrame({k: (g.between(a, b).frame["loss"] > g.between(a, b).frame["var99"]).astype(float)
                                for k, g in F.items() if k[1] == side})
            roll = bt.date_mean(hit).rolling(250, min_periods=200).mean()
            ax.plot(roll.index, 100 * roll, color=COL[name], lw=1.8, label=LAB[name])
        ax.axhline(1, color=INK2, lw=1, ls="--")
        for p, (pa, pb) in S.periods.items():
            ax.axvline(pd.Timestamp(pa), color=GRID, lw=1)
        ax.set_title(f"{side} positions", loc="left", fontsize=10, color=INK)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_facecolor(SURF)
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=8)
    axes[0].set_ylabel("99% VaR breaches, % of days (rolling 250 days)", fontsize=8, color=INK2)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"1-day 99% breach rate, six markets pooled, {a[:4]}-{b[:4]} (dashed: the 1% target)", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(out / "p7_holdout.png", dpi=150)


# ---- The run ----

def preflight(S: Setup, frozen: dict, src: Path) -> str:
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=etr.ROOT).stdout.strip()
    if S.rehearsal:
        return head
    if frozen.get("smoke") or src != etr.RESULTS:
        sys.exit("The holdout runs only on the committed freeze, results/p7_frozen.json")
    if (S.out / "p7_verdicts.json").exists():
        sys.exit("The holdout has already been run (results/p7_verdicts.json exists). PROTOCOL section 8: re-run only "
                 "to fix a bug, and report both runs.")
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "etr", "scripts", "results/p7_frozen.json", "PROTOCOL.md"],
                           capture_output=True, text=True, cwd=etr.ROOT).stdout.strip()
    if dirty:
        sys.exit("Commit the code and the frozen configuration before the run:\n" + dirty)
    return head


def check_rehearsal(S: Setup, src: Path, f: dict, name: str, h: int, table: str) -> dict:
    """On development data the holdout code must reproduce the freeze's validation score."""
    t = pd.read_csv(src / table).set_index("config")
    got = engine.pooled_fz0(f, *S.test).mean()
    want = t.loc[name, "2015-18_mean_fz0"]
    print(f"rehearsal check {name} ({h}d): {got:.5f} vs freeze {want:.5f}", flush=True)
    return {"config": name, "horizon": h, "holdout_code": got, "freeze": want, "match": bool(abs(got - want) < 1e-5)}


def main() -> None:
    S = setup(sys.argv)
    S.out.mkdir(parents=True, exist_ok=True)
    src = Path(sys.argv[sys.argv.index("--frozen-dir") + 1]) if "--frozen-dir" in sys.argv else etr.RESULTS
    frozen = json.loads((src / "p7_frozen.json").read_text())
    head = preflight(S, frozen, src)
    E = {g: v["chosen"] for g, v in frozen["engines"].items()}
    RU = {g: v["runner_up"] for g, v in frozen["engines"].items()}
    a, b = S.test
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    verdicts = {"run_date": date.today().isoformat(), "code_commit": head, "rehearsal": S.rehearsal, "test_window": [a, b],
                "frozen": frozen["engines"], "blind_replication": "none (no new Bloomberg pull before the freeze)",
                "forward_data": "none (the workbook ends 2026-10-13)"}
    rehearsal_checks, robust = [], []

    R, iv, feats = load(S)
    verdicts["data_end"] = str(max(df.index.max() for df in R.values()).date())
    mk = Markets(R, iv, feats, S.years)
    print("walk-forward done", flush=True)

    # Q1 and Q2: the 1-day engine.
    f1 = trim(mk.build(E["markets_1d"], 1), a, b)
    b1 = {k: trim(v, a, b) for k, v in baselines(mk, 1).items()}
    q1 = calibration(f1, a, b, 1)
    value = lambda k: q1[k.replace("_p_es975", "_es975_ratio").replace("_p_", "_rate_")]              # noqa: E731
    pd.DataFrame([{"test": k.replace("_p_", " "), "value": value(k), "p": q1[k], "p_holm": q1[f"{k}_holm"]}
                  for k in q1 if "_p_" in k and not k.endswith("_holm")]).round(5).to_csv(S.out / "p7_q1.csv", index=False)
    sup = supporting(f1, R, a, b).assign(config=E["markets_1d"])
    r1u = trim(mk.build(RU["markets_1d"], 1), a, b)
    sup = pd.concat([sup, supporting(r1u, R, a, b).assign(config=RU["markets_1d"])])
    sup.round(5).to_csv(S.out / "p7_q1_supporting.csv", index=False)
    q2 = {**ranking(f1, b1, a, b, 1), **{f"a1_{k}": v for k, v in ranking(f1, b1, a, b, 1, alpha=0.01).items()},
          **tick_ranking(f1, b1, a, b, 1)}
    pd.DataFrame([q2]).round(5).to_csv(S.out / "p7_q2.csv", index=False)
    per_series_dm(f1, b1, a, b, 1).round(5).to_csv(S.out / "p7_q2_per_market.csv", index=False)
    verdicts["Q1"] = {"verdict": q1["calibration_verdict"],
                      "desk_usable": f"{int(sup[sup.config == E['markets_1d']]['desk_usable'].sum())} of 12 market-sides"}
    verdicts["Q2"] = {k: q2[f"verdict_vs_{k}"] for k in b1} | {"gain_vs_" + k: round(q2[f"gain_vs_{k}"], 5) for k in b1}
    robust.append(summary("main", "markets_1d", f1, b1, a, b, 1))
    robust.append(summary("runner-up: " + RU["markets_1d"], "markets_1d", r1u, b1, a, b, 1))
    for alpha in (0.01, 0.05):
        robust.append(summary(f"level alpha={alpha}", "markets_1d", f1, b1, a, b, 1, alpha))
    if S.rehearsal:
        rehearsal_checks.append(check_rehearsal(S, src, f1, E["markets_1d"], 1, "p7_selection_1d.csv"))
    print("Q1:", q1["calibration_verdict"], "| Q2:", verdicts["Q2"], flush=True)
    figure(S, f1, b1, S.out)

    # Q2 secondary: the model confidence set over every 1-day candidate and baseline.
    cand = pd.read_csv(src / "p7_selection_1d.csv")["config"].tolist()
    scores = {}
    for c in cand:
        scores[c] = engine.pooled_fz0(trim(mk.build(c, 1), a, b), a, b)
    P = pd.DataFrame(scores)
    sel = engine.select(P, pd.Series(0, index=P.columns), block=10, b3=B3[1], seed=SEED)
    mcs = sel[["mean_fz0", "mcs_p", "complexity", "duplicate_of"]].assign(
        gain_vs_b3=lambda t: t.loc[B3[1], "mean_fz0"] - t["mean_fz0"], in_mcs_10=lambda t: t["mcs_p"] >= 0.10)
    mcs.rename_axis("config").reset_index().round(5).to_csv(S.out / "p7_q2_mcs.csv", index=False)
    verdicts["Q2"]["engine_in_mcs_10"] = bool(mcs.loc[E["markets_1d"], "in_mcs_10"])
    del scores, P
    print("MCS done", flush=True)

    # Q3: the 10-day engine.
    f10 = trim(mk.build(E["markets_10d"], 10), a, b)
    b10 = {k: trim(v, a, b) for k, v in baselines(mk, 10).items()}
    q3c, q3r = calibration(f10, a, b, 10), ranking(f10, b10, a, b, 10)
    pd.DataFrame([{**q3c, **q3r}]).round(5).to_csv(S.out / "p7_q3.csv", index=False)
    nonoverlapping_kupiec(f10, a, b, 10).round(5).to_csv(S.out / "p7_q3_supporting.csv", index=False)
    verdicts["Q3"] = {"calibration": q3c["calibration_verdict"], **{k: q3r[f"verdict_vs_{k}"] for k in b10},
                      **{"gain_vs_" + k: round(q3r[f"gain_vs_{k}"], 5) for k in b10}}
    robust.append(summary("main", "markets_10d", f10, b10, a, b, 10))
    r10u = trim(mk.build(RU["markets_10d"], 10), a, b)
    robust.append(summary("runner-up: " + RU["markets_10d"], "markets_10d", r10u, b10, a, b, 10))
    for alpha in (0.01, 0.05):
        robust.append(summary(f"level alpha={alpha}", "markets_10d", f10, b10, a, b, 10, alpha))
    if S.rehearsal:
        rehearsal_checks.append(check_rehearsal(S, src, f10, E["markets_10d"], 10, "p7_selection_10d.csv"))
    print("Q3:", verdicts["Q3"], flush=True)

    # Section 7 on the market engines: sub-periods and without European gas.
    for p, (pa, pb) in S.periods.items():
        robust.append(summary(f"sub-period {p}", "markets_1d", f1, b1, pa, pb, 1))
        robust.append(summary(f"sub-period {p}", "markets_10d", f10, b10, pa, pb, 10))
    nogas = lambda F: {k: v for k, v in F.items() if k[0] not in GAS}                           # noqa: E731
    robust.append(summary("without TTF and NBP", "markets_1d", nogas(f1), {k: nogas(v) for k, v in b1.items()}, a, b, 1))
    robust.append(summary("without TTF and NBP", "markets_10d", nogas(f10), {k: nogas(v) for k, v in b10.items()}, a, b, 10))

    # Q4: books P1-P5 and the 50 random books.
    W = pf.books(*pf.union_returns({n: R[n] for n in pf.ORDER}))
    five = {k: w for k, w in W.items() if k in ("P1", "P2", "P3", "P4", "P5")}
    rand = {k: w for k, w in W.items() if k.startswith("R")}
    bk = Books(mk, five)
    q4, q4b, q4r = [], [], []
    for h in (1, 10):
        name = E[f"books_{h}d"]
        fb = trim(bk.build(name, h), a, b, W)
        bb = {k: trim(v, a, b, W) for k, v in baselines(bk, h).items()}
        row = {"horizon": h, "config": name, **calibration(fb, a, b, h), **ranking(fb, bb, a, b, h)}
        if h == 1:
            q4b.append(supporting(fb, bk.Rb, a, b).assign(horizon=1, config=name))
        else:
            q4b.append(nonoverlapping_kupiec(fb, a, b, 10).assign(horizon=10, config=name))
        q4b.append(per_series_dm(fb, bb, a, b, h).assign(horizon=h, config=name, kind="dm"))
        robust.append(summary("main", f"books_{h}d", fb, bb, a, b, h))
        rub = trim(bk.build(RU[f"books_{h}d"], h), a, b, W)
        robust.append(summary("runner-up: " + RU[f"books_{h}d"], f"books_{h}d", rub, bb, a, b, h))
        if S.rehearsal:
            rehearsal_checks.append(check_rehearsal(S, src, fb, name, h, f"p7_selection_books_{h}d.csv"))
        fr_ = trim(Books(mk, rand, walk=name.split("|")[-1] != "joint_fhs").build(name, h), a, b, W)
        kr = nonoverlapping_kupiec(fr_, a, b, h).assign(horizon=h, config=name)
        q4r.append(kr)
        lo, hi = stats.binom.ppf([0.025, 0.975], len(kr), 0.05)
        fails = int((kr["kupiec_p_var99"] < 0.05).sum())
        row.update(random_books=len(kr), random_fail_kupiec99=fails, random_expected_low=int(lo), random_expected_high=int(hi))
        q4.append(row)
        print(f"Q4 {h}d:", row["calibration_verdict"], {k: row[f"verdict_vs_{k}"] for k in bb}, f"random fails {fails}", flush=True)
    pd.DataFrame(q4).round(5).to_csv(S.out / "p7_q4.csv", index=False)
    pd.concat(q4b).round(5).to_csv(S.out / "p7_q4_books.csv", index=False)
    pd.concat(q4r).round(5).to_csv(S.out / "p7_q4_random.csv", index=False)
    verdicts["Q4"] = {f"{r['horizon']}d": {"calibration": r["calibration_verdict"],
                                           **{k: r[f"verdict_vs_{k}"] for k in ("B1", "B2", "B3")},
                                           "random_books_failing_kupiec99": f"{r['random_fail_kupiec99']} of {r['random_books']} "
                                           f"(expected {r['random_expected_low']}-{r['random_expected_high']})"} for r in q4}

    # Q5: stress early warning.
    q5, rel = early_warning(S, R, feats)
    q5.round(5).to_csv(S.out / "p7_q5.csv", index=False)
    rel.round(5).to_csv(S.out / "p7_q5_reliability.csv", index=False)
    verdicts["Q5"] = {r["event"]: {"bss": round(r["bss_full_vs_base"], 5), "ci95": [round(r["ci95_low"], 5), round(r["ci95_high"], 5)]}
                      for _, r in q5.iterrows()}
    print("Q5:", verdicts["Q5"], flush=True)

    # Section 7: rolling 5-year window, 2-day roll, implied vol unfiltered.
    for h, g in ((1, "markets_1d"), (10, "markets_10d")):
        built = rolling_build(S, [E[g], "hs500", "riskmetrics", B3[h]], h)
        fr, br = trim(built[E[g]], a, b), {"B1": trim(built["hs500"], a, b), "B2": trim(built["riskmetrics"], a, b),
                                           "B3": trim(built[B3[h]], a, b)}
        robust.append(summary("rolling 5-year window", g, fr, br, a, b, h))
    R2, iv2, feats2 = load(S, roll2=True)
    mk2 = Markets(R2, iv2, feats2, S.years)
    for h, g in ((1, "markets_1d"), (10, "markets_10d")):
        robust.append(summary("2-day roll for TTF and NBP", g, trim(mk2.build(E[g], h), a, b),
                              {k: trim(v, a, b) for k, v in baselines(mk2, h).items()}, a, b, h))
    del mk2
    iv_groups = [(h, g) for h, g in ((1, "markets_1d"), (10, "markets_10d")) if uses_iv(E[g]) or S.rehearsal]
    if iv_groups:
        band = scale.IV_BAND
        scale.IV_BAND = (0.0, np.inf)
        try:
            feats3 = {n: learned.features(R[n], None, iv.get(n)) for n in MARKETS}
            feats3 = {n: feats3[n].assign(curve_slope=feats[n]["curve_slope"]) for n in MARKETS}
            mk3 = Markets(R, iv, feats3, S.years)
            for h, g in iv_groups:
                label = "implied vol unfiltered" + ("" if uses_iv(E[g]) else " (rehearsal only: the engine uses none)")
                robust.append(summary(label, g, trim(mk3.build(E[g], h), a, b),
                                      {k: trim(v, a, b) for k, v in baselines(mk3, h).items()}, a, b, h))
        finally:
            scale.IV_BAND = band
    else:
        verdicts["implied_vol_unfiltered"] = "not applicable: neither market engine uses implied vol"
    pd.DataFrame(robust).round(5).to_csv(S.out / "p7_robustness.csv", index=False)

    if S.rehearsal:
        pd.DataFrame(rehearsal_checks).to_csv(S.out / "p7_rehearsal_checks.csv", index=False)
        verdicts["rehearsal_checks_match"] = all(r["match"] for r in rehearsal_checks)
    (S.out / "p7_verdicts.json").write_text(json.dumps(verdicts, indent=2, default=str) + "\n")
    print(json.dumps(verdicts, indent=2, default=str))
    print(pd.DataFrame(robust)[["check", "group", "calibration_verdict", "mean_fz0", "gain_vs_B1", "verdict_vs_B1", "gain_vs_B2",
                                "verdict_vs_B2", "gain_vs_B3", "verdict_vs_B3"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
