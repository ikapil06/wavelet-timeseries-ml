"""End-to-end run: wavelet analysis -> causal wavelet features -> triple-barrier labels
-> purged walk-forward training -> out-of-sample evaluation and leakage ablation.

    python run_pipeline.py                         # Brent crude, data/brent-daily.csv
    python run_pipeline.py --csv my.csv --price-col Close
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent / "src"))
from wavelet_ml.data import load_prices  # noqa: E402
from wavelet_ml.features import baseline_features  # noqa: E402
from wavelet_ml.labeling import triple_barrier_labels  # noqa: E402
from wavelet_ml.validation import purged_walk_forward  # noqa: E402
from wavelet_ml import wavelets as wv  # noqa: E402

# Chart colors (validated categorical slots 1-3, light surface) and text inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 110,
})


def parse_args() -> argparse.Namespace:
    root = Path(__file__).parent
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--csv", default=root / "data" / "brent-daily.csv")
    a.add_argument("--date-col", default="Date")
    a.add_argument("--price-col", default="Price")
    a.add_argument("--wavelet", default="db4")
    a.add_argument("--level", type=int, default=4)
    a.add_argument("--window", type=int, default=256, help="trailing window for causal wavelet features")
    a.add_argument("--horizon", type=int, default=10, help="triple-barrier vertical barrier (days)")
    a.add_argument("--barrier-mult", type=float, default=1.5)
    a.add_argument("--splits", type=int, default=8)
    a.add_argument("--min-train", type=int, default=2000)
    a.add_argument("--cost-bps", type=float, default=2.0, help="one-way cost per position change")
    a.add_argument("--out", default=root / "reports")
    return a.parse_args()


# ---------------------------------------------------------------- wavelet analysis plots
def plot_wavelet_analysis(logp: pd.Series, args, fig_dir: Path) -> dict:
    out = {}

    # 1) Multi-resolution decomposition of the last ~4 years of log price
    seg = logp.iloc[-1024:]
    comps = wv.mra(seg.to_numpy(), args.wavelet, level=5)
    recon = sum(comps.values())
    out["mra_additivity_max_abs_error"] = float(np.max(np.abs(recon - seg.to_numpy())))
    names = ["A5", "D5", "D4", "D3", "D2", "D1"]
    fig, axes = plt.subplots(len(names) + 1, 1, figsize=(10, 10), sharex=True)
    axes[0].plot(seg.index, seg.values, color=INK, lw=1.2)
    axes[0].set_title(f"Multi-resolution decomposition of log Brent price ({args.wavelet}, 5 levels)", loc="left")
    axes[0].set_ylabel("log price")
    periods = {"A5": "trend (>64d)", "D5": "32-64d", "D4": "16-32d", "D3": "8-16d", "D2": "4-8d", "D1": "2-4d"}
    for ax, name in zip(axes[1:], names):
        ax.plot(seg.index, comps[name], color=BLUE, lw=1.0)
        ax.set_ylabel(f"{name}\n{periods[name]}", rotation=0, ha="right", va="center", fontsize=9)
    axes[-1].text(0.0, -0.45, f"Components add back to the series: max error {out['mra_additivity_max_abs_error']:.1e}",
                  transform=axes[-1].transAxes, color=INK_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "01_mra_decomposition.png", bbox_inches="tight")
    plt.close(fig)

    # 2) Denoising + perfect reconstruction check
    seg2 = logp.iloc[-500:]
    raw = seg2.to_numpy()
    clean = wv.denoise(raw, args.wavelet, args.level)
    out["idwt_reconstruction_max_abs_error"] = wv.reconstruction_error(logp.to_numpy(), args.wavelet, args.level)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(seg2.index, np.exp(raw), color=INK_2, lw=0.9, alpha=0.7, label="raw price")
    ax.plot(seg2.index, np.exp(clean), color=ORANGE, lw=2.0, label="wavelet-denoised")
    ax.legend(loc="upper left")
    ax.set_title("Wavelet shrinkage denoising (VisuShrink, soft threshold) - last 500 days", loc="left")
    ax.set_ylabel("Brent, USD/bbl")
    ax.text(0.0, -0.18, f"IDWT(DWT(x)) reconstruction error on the full series: {out['idwt_reconstruction_max_abs_error']:.1e}",
            transform=ax.transAxes, color=INK_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "02_denoising.png", bbox_inches="tight")
    plt.close(fig)

    # 3) CWT scalogram of daily returns over the full history
    r = logp.diff().dropna()
    scales = np.geomspace(2, 256, 60)
    # Complex Morlet gives a smooth power envelope (the real Morlet's power oscillates with the wave)
    power, periods_d = wv.cwt_power((r - r.mean()).to_numpy(), scales, "cmor1.5-1.0")
    power = power / power.mean(axis=1, keepdims=True)  # normalize each scale so all bands are visible
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = matplotlib.dates.date2num(r.index.to_pydatetime())
    z = np.log10(power)
    im = ax.pcolormesh(x, periods_d, z, cmap="Blues", shading="auto", rasterized=True,
                       vmin=np.percentile(z, 30), vmax=np.percentile(z, 99.7))
    ax.set_yscale("log")
    ax.set_yticks([2, 5, 10, 20, 50, 100, 200])
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.invert_yaxis()
    ax.xaxis_date()
    ax.grid(False)
    ax.set_ylabel("period (trading days)")
    ax.set_title("CWT scalogram of daily Brent returns (complex Morlet) - darker = more energy at that scale", loc="left", pad=28)
    events = [("Gulf War", "1990-08-02", 0), ("2008 crash", "2008-10-01", 0), ("2014-16 glut", "2015-01-15", 0),
              ("COVID", "2020-04-01", 0), ("Ukraine", "2022-03-01", 1)]
    for label, date, row in events:
        xd = matplotlib.dates.datestr2num(date)
        ax.annotate(label, (xd, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 3 + 11 * row),
                    textcoords="offset points", color=INK, fontsize=8, ha="center", va="bottom")
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("log10 relative power", color=INK_2)
    fig.tight_layout()
    fig.savefig(fig_dir / "03_cwt_scalogram.png", bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------- modelling
def build_dataset(logp: pd.Series, args):
    base = baseline_features(logp)
    causal = wv.rolling_wavelet_features(logp, args.window, args.wavelet, args.level)
    leaky = wv.leaky_wavelet_features(logp, args.wavelet, args.level).add_suffix("_leaky")
    labels = triple_barrier_labels(logp, args.horizon, args.barrier_mult)

    df = pd.concat([base, causal, leaky, labels], axis=1)
    df["pos"] = np.arange(len(df))
    df["next_ret"] = logp.diff().shift(-1)
    df = df.dropna()
    # Rows lost to warm-up (start) and unknown labels (end) must leave one contiguous block,
    # so that row order still equals time order inside the walk-forward.
    assert (np.diff(df["pos"].to_numpy()) == 1).all(), "dataset is not contiguous"
    df["t1_rel"] = df["t1"] - df["pos"].iloc[0]
    return df, list(base.columns), list(causal.columns)


def models():
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)),
        "gbm": HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=100,
            l2_regularization=1.0, random_state=0),
    }


def walk_forward(df, cols, model, args):
    y = df["label"].to_numpy().astype(int)
    X = df[cols].to_numpy()
    proba = np.full(len(df), np.nan)
    folds = []
    for k, (tr, te) in enumerate(purged_walk_forward(df["t1_rel"].to_numpy(), args.splits, args.min_train)):
        m = clone(model).fit(X[tr], y[tr])
        proba[te] = m.predict_proba(X[te])[:, 1]
        folds.append({
            "fold": k + 1,
            "test_start": str(df.index[te[0]].date()), "test_end": str(df.index[te[-1]].date()),
            "n_train": int(len(tr)), "n_test": int(len(te)),
            "auc": float(roc_auc_score(y[te], proba[te])),
        })
    return proba, folds, m


def evaluate(df, proba, folds, cost_bps):
    mask = ~np.isnan(proba)
    y, p = df["label"].to_numpy()[mask].astype(int), proba[mask]
    pos = np.where(p > 0.5, 1.0, -1.0)
    nxt = df["next_ret"].to_numpy()[mask]
    turnover = np.abs(np.diff(pos, prepend=pos[0]))
    pnl = pos * nxt - turnover * cost_bps / 1e4
    sharpe = lambda x: float(np.sqrt(252) * x.mean() / x.std())  # noqa: E731
    aucs = np.array([f["auc"] for f in folds])
    return {
        "oos_auc": float(roc_auc_score(y, p)),
        "fold_auc_mean": float(aucs.mean()), "fold_auc_std": float(aucs.std(ddof=1)),
        "folds_auc_above_0.5": int((aucs > 0.5).sum()), "n_folds": int(len(aucs)),
        "accuracy": float(accuracy_score(y, p > 0.5)),
        "log_loss": float(log_loss(y, p)), "brier": float(brier_score_loss(y, p)),
        "strategy_sharpe": sharpe(pnl), "buy_hold_sharpe": sharpe(nxt),
        "strategy_cum_logret": float(pnl.sum()), "buy_hold_cum_logret": float(nxt.sum()),
    }, pd.Series(pnl, index=df.index[mask])


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    price = load_prices(args.csv, args.date_col, args.price_col)
    logp = np.log(price)
    print(f"Loaded {len(price):,} prices, {price.index[0].date()} to {price.index[-1].date()}")

    checks = plot_wavelet_analysis(logp, args, fig_dir)
    print(f"IDWT reconstruction error {checks['idwt_reconstruction_max_abs_error']:.2e}, "
          f"MRA additivity error {checks['mra_additivity_max_abs_error']:.2e}")

    df, base_cols, wave_cols = build_dataset(logp, args)
    print(f"Modelling rows: {len(df):,}  |  label balance: {df['label'].mean():.3f} share up")

    feature_sets = {
        "baseline": base_cols,
        "baseline + causal wavelet": base_cols + wave_cols,
        "baseline + causal wavelet (dev, slope only)": base_cols + ["wv_dev", "wv_slope"],
        "baseline + LEAKY wavelet (dev, slope only)": base_cols + ["wv_dev_leaky", "wv_slope_leaky"],
    }

    results, fold_table, pnls = [], {}, {}
    for fs_name, cols in feature_sets.items():
        for m_name, model in models().items():
            proba, folds, last_model = walk_forward(df, cols, model, args)
            metrics, pnl = evaluate(df, proba, folds, args.cost_bps)
            results.append({"features": fs_name, "model": m_name, **metrics})
            fold_table[(fs_name, m_name)] = folds
            pnls[(fs_name, m_name)] = pnl
            print(f"{fs_name:<46} {m_name:<9} AUC {metrics['oos_auc']:.3f}  "
                  f"folds {metrics['fold_auc_mean']:.3f}+/-{metrics['fold_auc_std']:.3f}  "
                  f"Sharpe {metrics['strategy_sharpe']:+.2f}")
            if fs_name == "baseline + causal wavelet" and m_name == "gbm":
                te = np.arange(len(df))[~np.isnan(proba)][-folds[-1]["n_test"]:]
                imp = permutation_importance(last_model, df[cols].to_numpy()[te], df["label"].to_numpy()[te].astype(int),
                                             scoring="roc_auc", n_repeats=10, random_state=0)
                importance = (pd.Series(imp.importances_mean, index=cols).sort_values(ascending=False))

    res = pd.DataFrame(results)

    # 4) Out-of-sample AUC by fold
    fig, ax = plt.subplots(figsize=(10, 4))
    series = [("baseline", BLUE, "baseline"), ("baseline + causal wavelet", AQUA, "+ causal wavelet"),
              ("baseline + LEAKY wavelet (dev, slope only)", ORANGE, "+ leaky wavelet (full-sample denoise)")]
    for fs, color, label in series:
        folds = fold_table[(fs, "gbm")]
        xs = [pd.Timestamp(f["test_start"]) for f in folds]
        ys = [f["auc"] for f in folds]
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=6, markeredgecolor="white", markeredgewidth=1.5, label=label)
    ax.axhline(0.5, color=INK_2, lw=1, ls="--")
    ax.set_ylim(0.3, 0.95)
    ax.text(ax.get_xlim()[0], 0.495, " AUC 0.5 = coin flip", color=INK_2, va="top", fontsize=9)
    ax.set_ylabel("out-of-sample AUC")
    ax.set_title("Walk-forward AUC per test block (gradient boosting)", loc="left")
    ax.legend(loc="upper left", ncols=3, fontsize=9, bbox_to_anchor=(0, 1.0))
    fig.tight_layout()
    fig.savefig(fig_dir / "04_walk_forward_auc.png", bbox_inches="tight")
    plt.close(fig)

    # 5) Equity curves: what leakage looks like in a backtest, and what the honest model does
    ref = pnls[("baseline", "gbm")]
    bh = df["next_ret"].reindex(ref.index).cumsum()
    honest = pnls[("baseline + causal wavelet", "logistic")].cumsum()
    honest_gbm = pnls[("baseline + causal wavelet", "gbm")].cumsum()
    leaky = pnls[("baseline + LEAKY wavelet (dev, slope only)", "gbm")].cumsum()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    a1.plot(bh.index, bh.values, color=INK_2, lw=1.4, label="buy & hold")
    a1.plot(honest_gbm.index, honest_gbm.values, color=AQUA, lw=2, label="causal wavelet model")
    a1.plot(leaky.index, leaky.values, color=ORANGE, lw=2, label="leaky wavelet model")
    a1.set_title("With full-sample denoising, the backtest looks too good", loc="left")
    a1.set_ylabel("cumulative log return")
    a1.legend(loc="upper left")
    a2.plot(bh.index, bh.values, color=INK_2, lw=1.4, label="buy & hold")
    a2.plot(honest.index, honest.values, color=BLUE, lw=2, label="causal wavelet, logistic")
    a2.plot(honest_gbm.index, honest_gbm.values, color=AQUA, lw=2, label="causal wavelet, gradient boosting")
    a2.set_title("Leak-free models: the realistic picture", loc="left")
    a2.legend(loc="upper left")
    fig.text(0.0, -0.02, f"Out-of-sample walk-forward periods only; long/short on P(up) > 0.5, "
             f"{args.cost_bps:g} bp cost per position change.", color=INK_2, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "05_backtest_equity.png", bbox_inches="tight")
    plt.close(fig)

    # Results files
    payload = {"config": {k: str(v) for k, v in vars(args).items()}, "checks": checks,
               "results": results,
               "folds": {f"{k[0]} | {k[1]}": v for k, v in fold_table.items()},
               "permutation_importance_last_fold": importance.round(5).to_dict()}
    (out / "results.json").write_text(json.dumps(payload, indent=2))

    show = res[["features", "model", "oos_auc", "fold_auc_mean", "fold_auc_std", "folds_auc_above_0.5",
                "accuracy", "log_loss", "strategy_sharpe", "buy_hold_sharpe"]].round(3)
    lines = ["# Results", "",
             f"Data: {Path(args.csv).name}, {price.index[0].date()} to {price.index[-1].date()} "
             f"({len(price):,} daily prices); {len(df):,} labelled rows after warm-up.",
             f"Wavelet {args.wavelet}, level {args.level}, trailing window {args.window}; triple barrier "
             f"{args.barrier_mult} x vol x sqrt({args.horizon}), horizon {args.horizon} days; "
             f"{args.splits} purged walk-forward folds, first training set {args.min_train} rows.", "",
             f"IDWT reconstruction max error: {checks['idwt_reconstruction_max_abs_error']:.2e}  ",
             f"MRA additivity max error: {checks['mra_additivity_max_abs_error']:.2e}", "",
             show.to_markdown(index=False), "",
             "## Permutation importance (gradient boosting, causal wavelet set, last test block)", "",
             importance.head(10).round(4).to_frame("AUC drop").to_markdown(), ""]
    (out / "results.md").write_text("\n".join(lines))
    print(f"\nWrote {out / 'results.md'} and figures to {fig_dir}")


if __name__ == "__main__":
    main()
