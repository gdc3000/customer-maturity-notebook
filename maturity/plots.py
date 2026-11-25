"""Charts for the notebook and the slides.

One look for every chart: white surface, recessive axes, thin marks, and a
footnote that says the data is synthetic. Slide titles carry the message, so
the charts have no titles of their own.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter  # noqa: E402

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
NEUTRAL = "#b5b5b5"
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
PILLAR_COLORS = {"Listen": BLUE, "Understand": ORANGE, "Act": AQUA, "MAU": NEUTRAL}

SYNTHETIC = "Synthetic data."
METHODS_NOTE = "Synthetic data with a planted effect. It shows how the methods behave, not what we found."

CHART_DIR = Path(__file__).resolve().parent.parent / "charts"


def setup_style():
    plt.rcParams.update({
        "font.family": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 15,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 1.0,
        "axes.labelcolor": INK_2,
        "axes.labelsize": 15,
        "axes.titlesize": 15,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 8,
        "ytick.major.pad": 8,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "legend.frameon": False,
        "legend.fontsize": 14,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    })


def _figure(width=11.0, height=5.8):
    setup_style()
    fig, ax = plt.subplots(figsize=(width, height))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return fig, ax


def _footnote(fig, text=SYNTHETIC):
    note = fig.text(0, 0, text, color=INK_2, fontsize=12, ha="left", va="top")
    note._is_footnote = True


def _place_footnotes(fig):
    """Move footnotes below the lowest label or legend so nothing collides."""
    notes = [t for t in fig.texts if getattr(t, "_is_footnote", False)]
    if not notes:
        return
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [ax.get_tightbbox(r) for ax in fig.axes]
    boxes += [t.get_window_extent(r) for t in fig.texts if not getattr(t, "_is_footnote", False)]
    boxes += [lg.get_window_extent(r) for lg in fig.legends]
    y0 = min(b.y0 for b in boxes)
    x0 = min(b.x0 for b in boxes)
    for t in notes:
        t.set_position((x0 / fig.bbox.width, (y0 - 14) / fig.bbox.height))


def save(fig, name: str, out_dir: Path | None = None) -> Path:
    _place_footnotes(fig)
    out = Path(out_dir or CHART_DIR)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.25)
    return path


# Slide 4 -------------------------------------------------------------------

def breadth_vs_consumption(panel: pd.DataFrame, cycle: int = 1):
    c = panel[panel.cycle == cycle]
    fig, ax = _figure(11, 6.2)
    x, y = c.maturity_score, c.interactions
    xm, ym = x.median(), np.exp(np.log(y).median())
    renewed = c.renewed == 1
    ax.scatter(x[renewed], y[renewed], s=10, color=NEUTRAL, alpha=0.45, linewidths=0, label="Renewed")
    ax.scatter(x[~renewed], y[~renewed], s=14, color=ORANGE, alpha=0.8, linewidths=0, label="Didn't renew")
    ax.set_yscale("log")
    ax.axvline(xm, color=INK_2, lw=1)
    ax.axhline(ym, color=INK_2, lw=1)
    ax.set_xlim(0, 100)
    lo, hi = y.quantile(0.002), y.quantile(0.998)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Maturity score (breadth)")
    ax.set_ylabel("Interactions (consumption, log scale)")
    ax.yaxis.set_major_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    kw = dict(color=INK, fontsize=15, fontweight="bold")
    ax.text(2, hi * 0.8, "Narrow, heavy use", ha="left", va="top", **kw)
    ax.text(98, hi * 0.8, "Broad, heavy use", ha="right", va="top", **kw)
    ax.text(2, lo * 1.25, "Early", ha="left", va="bottom", **kw)
    ax.text(98, lo * 1.25, "Broad, light use", ha="right", va="bottom", **kw)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, markerscale=2.5)
    _footnote(fig, SYNTHETIC + " Lines mark the medians.")
    return fig


# Slide 12 ------------------------------------------------------------------

def odds_ratio_forest(ors: pd.DataFrame, top: int | None = None):
    d = ors.copy()
    n_caps = int((d.pillar != "MAU").sum())
    note = SYNTHETIC + " Associations, adjusted for tenure, size, and consumption. Lines are 95% intervals."
    if top:
        note = SYNTHETIC + f" Top {top} of {n_caps} capabilities. Associations, adjusted for tenure, size, and consumption."
        keep = d.head(top)
        if "MAU" not in set(keep.pillar):
            keep = pd.concat([keep, d[d.pillar == "MAU"]])
        d = keep
    d = d.iloc[::-1].reset_index(drop=True)
    fig, ax = _figure(11, 0.36 * len(d) + 1.6)
    ypos = np.arange(len(d))
    for i, r in d.iterrows():
        color = PILLAR_COLORS[r.pillar]
        ax.plot([r.low, r.high], [i, i], color=color, lw=2)
        ax.scatter([r.odds_ratio], [i], s=70, color=color, edgecolors="white", linewidths=2, zorder=3)
    ax.axvline(1, color=INK_2, lw=1)
    ax.set_xscale("log")
    ticks = [0.8, 1, 1.5, 2, 3]
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.75, max(3.4, d.high.max() * 1.05))
    ax.set_yticks(ypos)
    ax.set_yticklabels(d.feature, color=INK)
    ax.set_ylim(-0.7, len(d) - 0.3)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel("Odds of renewing, accounts that use it vs. those that don't")
    handles = [plt.Line2D([], [], marker="o", ls="", color=PILLAR_COLORS[p], markersize=9, label=p)
               for p in ("Listen", "Understand", "Act", "MAU")]
    ax.legend(handles=handles, loc="lower right", ncol=1)
    _footnote(fig, note)
    return fig


# Slide 17 ------------------------------------------------------------------

def auc_dots(aucs: pd.DataFrame):
    d = aucs.iloc[::-1].reset_index(drop=True)
    fig, ax = _figure(11, 4.6)
    for i, r in d.iterrows():
        color = BLUE if r.model.startswith("Detailed") or r.model.startswith("Maturity") else NEUTRAL
        ax.plot([r.low, r.high], [i, i], color=color, lw=2)
        ax.scatter([r.auc], [i], s=90, color=color, edgecolors="white", linewidths=2, zorder=3)
        ax.text(r.high + 0.003, i, f"{r.auc:.2f}", va="center", ha="left", color=INK, fontsize=14)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d.model, color=INK)
    ax.set_ylim(-0.6, len(d) - 0.4)
    lo = np.floor((d.low.min() - 0.01) * 50) / 50
    hi = np.ceil((d.high.max() + 0.02) * 50) / 50
    ax.set_xlim(lo, hi)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel("AUC on a later year the model never saw")
    _footnote(fig, SYNTHETIC + " Trained on two renewal cycles, tested on the third. Lines are 95% intervals.")
    return fig


def auc_lift(lift: pd.DataFrame):
    d = lift.iloc[::-1].reset_index(drop=True)
    fig, ax = _figure(11, 3.9)
    for i, r in d.iterrows():
        color = NEUTRAL if r.model.startswith("MAU") else BLUE
        ax.plot([r.low, r.high], [i, i], color=color, lw=2)
        ax.scatter([r.lift], [i], s=90, color=color, edgecolors="white", linewidths=2, zorder=3)
        ax.text(r.high + 0.0015, i, f"{r.lift:+.3f}", va="center", ha="left", color=INK, fontsize=14)
    ax.axvline(0, color=INK_2, lw=1)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d.model, color=INK)
    ax.set_ylim(-0.6, len(d) - 0.4)
    ax.set_xlim(min(-0.01, d.low.min() - 0.005), d.high.max() + 0.012)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel("AUC added beyond tenure, size, spend, and consumption")
    _footnote(fig, SYNTHETIC + " Trained on two renewal cycles, tested on the third. Lines are 95% intervals.")
    return fig


# Slide 18 ------------------------------------------------------------------

def adjustment_ladder(ladder: pd.DataFrame):
    steps = list(dict.fromkeys(ladder.step))
    fig, ax = _figure(11, 5.8)
    ax.axhline(100, color=INK, lw=1.2)
    ax.text(-0.12, 103, "Planted effect", color=INK, fontsize=14, ha="right", va="bottom", fontweight="bold")
    series = (("Levels", ORANGE, "Levels: higher vs. lower maturity", "Levels:\nhigher vs. lower maturity"),
              ("Changes", BLUE, "Changes: gainers vs. flat accounts", "Changes:\ngainers vs. flat accounts"))
    for comp, color, label, direct in series:
        d = ladder[ladder.comparison == comp]
        xs = [steps.index(s) for s in d.step]
        ys = 100 * d.share_of_truth.to_numpy()
        ax.plot(xs, ys, color=color, lw=2.5, label=label)
        ax.scatter(xs, ys, s=70, color=color, edgecolors="white", linewidths=2, zorder=3)
        ax.text(xs[0] - 0.12, ys[0], direct, color=INK, fontsize=14, ha="right", va="center")
    ax.set_xticks(range(len(steps)))
    wrap = {"No adjustment": "No\nadjustment", "+ Size and spend": "+ Size\nand spend",
            "+ Starting maturity": "+ Starting\nmaturity"}
    ax.set_xticklabels([wrap.get(s, s) for s in steps], color=INK)
    ax.set_xlim(-1.7, len(steps) - 0.5)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ymax = max(180, 100 * ladder.share_of_truth.max() + 15)
    ax.set_ylim(0, ymax)
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_ylabel("Share of the planted effect")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    _footnote(fig, METHODS_NOTE + " Averaged over 50 simulated datasets.")
    return fig


# Slide 19 ------------------------------------------------------------------

def estimates_by_assumption(est: pd.DataFrame, truth: float, floor_label: bool = True):
    d = est.copy()
    groups = list(dict.fromkeys(d.group))
    rows, labels, headers = [], [], []
    y = 0
    for g in groups[::-1]:
        sub = d[d.group == g].iloc[::-1]
        for _, r in sub.iterrows():
            rows.append((y, r))
            y += 1
        headers.append((y - 0.1, g))
        y += 1.0
    fig, ax = _figure(11, 0.5 * y + 1.4)
    for yy, r in rows:
        if r.group.startswith("Should"):
            color = NEUTRAL
        elif r.group.startswith("Assumes"):
            color = ORANGE
        else:
            color = BLUE
        ax.plot([100 * r.low, 100 * r.high], [yy, yy], color=color, lw=2)
        ax.scatter([100 * r.estimate], [yy], s=80, color=color, edgecolors="white", linewidths=2, zorder=3)
        labels.append((yy, r.method))
        if floor_label and r.method == "Within-account":
            ax.text(100 * r.high + 0.4, yy, "floor", color=INK, fontsize=14, va="center", ha="left",
                    fontweight="bold")
    for hy, g in headers:
        ax.annotate(g, xy=(0, hy), xycoords=ax.get_yaxis_transform(), xytext=(-8, 0),
                    textcoords="offset points", color=INK_2, fontsize=13, va="bottom", ha="right",
                    fontweight="bold")
    ax.axvline(0, color=INK_2, lw=1)
    ax.axvline(100 * truth, color=INK, lw=1.2)
    top = y - 0.6
    ax.text(100 * truth, top, " Planted effect", color=INK, fontsize=14, va="top", ha="left")
    ax.set_yticks([yy for yy, _ in labels])
    ax.set_yticklabels([lab for _, lab in labels], color=INK)
    ax.set_ylim(-0.7, top + 0.1)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=9, integer=True, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}" if v else "0"))
    ax.set_xlabel("Effect of the maturity gain on renewal (percentage points)")
    _footnote(fig, METHODS_NOTE)
    return fig


def failure_cases(results: dict[str, tuple[pd.DataFrame, float]], titles: dict[str, str]):
    """Small multiples: the same estimators under each scenario, against its planted effect."""
    setup_style()
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.8), sharey=True)
    methods = None
    for ax, (key, (est, truth)) in zip(np.atleast_1d(axes), results.items()):
        d = est[~est.group.str.startswith("Should")].iloc[::-1].reset_index(drop=True)
        methods = d.method.tolist()
        for i, r in d.iterrows():
            color = ORANGE if r.method == "Within-account" else BLUE
            ax.plot([100 * r.low, 100 * r.high], [i, i], color=color, lw=2)
            ax.scatter([100 * r.estimate], [i], s=60, color=color, edgecolors="white", linewidths=2, zorder=3)
        ax.axvline(100 * truth, color=INK, lw=1.2)
        ax.axvline(0, color=INK_2, lw=1)
        ax.set_title(titles[key], color=INK, fontsize=14, loc="left")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.set_xlim(-2, 100 * max(e[0].high.max() for e in results.values()) + 1)
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(methods)))
    ax0.set_yticklabels(methods, color=INK)
    fig.supxlabel("Effect on renewal (percentage points); the black line is the planted effect",
                  color=INK_2, fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _footnote(fig, METHODS_NOTE)
    return fig


def monte_carlo(draws: pd.DataFrame):
    """Each estimator's error across many simulated datasets."""
    fig, ax = _figure(11, 4.8)
    methods = list(dict.fromkeys(draws.method))[::-1]
    rng = np.random.default_rng(0)
    for i, m in enumerate(methods):
        v = 100 * draws.loc[draws.method == m, "error"].to_numpy()
        color = NEUTRAL if m == "No adjustment" else (ORANGE if m == "Within-account" else BLUE)
        ax.scatter(v, i + rng.uniform(-0.15, 0.15, len(v)), s=22, color=color, alpha=0.7, linewidths=0)
        ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
    ax.axvline(0, color=INK, lw=1.2)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, color=INK)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel("Estimate minus planted effect (percentage points); black ticks are averages")
    _footnote(fig, METHODS_NOTE)
    return fig


def shuffled_histogram(draws: np.ndarray, observed: float):
    fig, ax = _figure(11, 4.2)
    ax.hist(100 * draws, bins=30, color=NEUTRAL, edgecolor="white", linewidth=1)
    ax.axvline(100 * observed, color=BLUE, lw=2.5)
    ax.text(100 * observed, ax.get_ylim()[1] * 0.95, "  Real labels", color=INK, va="top", ha="left")
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    ax.set_xlabel("Doubly robust estimate with shuffled labels (percentage points)")
    _footnote(fig, SYNTHETIC)
    return fig


# Slide 21 ------------------------------------------------------------------

def failed_launch(series: pd.DataFrame):
    fig, ax = _figure(11, 5.2)
    launch, revert = int(series.launch.iloc[0]), int(series.revert.iloc[0])
    ax.axvspan(launch, revert, color=GRID, alpha=0.6, lw=0)
    control = series.control.rolling(7, min_periods=7).mean()
    treatment = series.treatment.rolling(7, min_periods=7).mean()
    ax.plot(series.day, control, color=NEUTRAL, lw=2.5, label="Old design (control)")
    ax.plot(series.day, treatment, color=BLUE, lw=2.5, label="New design")
    top = max(control.max(), treatment.max()) * 1.15
    ax.set_ylim(0, top)
    ax.text(launch + 0.6, top * 0.98, "Launch", color=INK, fontsize=14, va="top")
    ax.text(revert + 0.6, top * 0.98, "Revert", color=INK, fontsize=14, va="top")
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Days")
    ax.set_ylabel("Use of the feature (7-day average)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    _footnote(fig, "Illustrative.")
    return fig


# Slide 23 ------------------------------------------------------------------

def power_curves(curves: pd.DataFrame, n_brands: int, n_users: int):
    fig, ax = _figure(11, 5.6)
    for unit, color, label in (("Users", NEUTRAL, f"Randomize {n_users:,} users"),
                               ("Brands", BLUE, f"Randomize {n_brands:,} brands")):
        d = curves[curves.unit == unit]
        ax.plot(100 * d.lift, 100 * d.power, color=color, lw=2.5, label=label)
    ax.axhline(80, color=INK_2, lw=1)
    ax.text(100 * curves.lift.max(), 81.5, "80% power", color=INK_2, fontsize=13, ha="right", va="bottom")
    ax.set_ylim(0, 102)
    ax.set_xlim(0, 100 * curves.lift.max())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_xlabel("True lift in adoption")
    ax.set_ylabel("Chance the test detects it")
    ax.legend(loc="lower right")
    _footnote(fig, SYNTHETIC + " Users in a brand behave alike (intraclass correlation 0.10).")
    return fig


def mde_funnel(funnel: pd.DataFrame):
    d = funnel.iloc[::-1].reset_index(drop=True)
    fig, ax = _figure(11, 4.8)
    ax.barh(range(len(d)), 100 * d.mde, height=0.45, color=BLUE)
    for i, r in d.iterrows():
        ax.text(100 * r.mde + 0.4, i, f"{100 * r.mde:.0f}%   ({r.brands:,} brands)", va="center", color=INK,
                fontsize=14)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d.step, color=INK)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 100 * d.mde.max() * 1.45)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel("Smallest lift a brand-level test can detect")
    _footnote(fig, SYNTHETIC + " 80% power, 5% significance.")
    return fig


# Slide 26 ------------------------------------------------------------------

def leading_indicator(series: pd.DataFrame):
    """Two stacked panels on one time axis, so the lag reads without a second y-axis."""
    setup_style()
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 5.8), sharex=True,
                                      gridspec_kw={"hspace": 0.25})
    i_m = int(series.maturity.idxmin())
    i_r = int(series.renewal.iloc[i_m:].idxmin())
    q_m, q_r = series.quarter[i_m], series.quarter[i_r]
    for ax, col, color, label in ((top, "maturity", BLUE, "Maturity"), (bottom, "renewal", ORANGE, "Renewal")):
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.axvline(q_m, color=GRID, lw=6, zorder=0)
        ax.axvline(q_r, color=GRID, lw=6, zorder=0)
        ax.plot(series.quarter, series[col], color=color, lw=2.5)
        ax.set_yticks([])
        ax.set_ylabel(label, color=INK, rotation=0, ha="right", va="center", fontsize=15)
        pad = (series[col].max() - series[col].min()) * 0.15
        ax.set_ylim(series[col].min() - pad, series[col].max() + pad)
    bottom.set_xticks([])
    bottom.set_xlabel("Quarters")
    lag = int(round(q_r - q_m))
    lo, hi = bottom.get_ylim()
    arrow_y = hi - 0.04 * (hi - lo)
    bottom.annotate("", xy=(q_r, arrow_y), xytext=(q_m, arrow_y),
                    arrowprops=dict(arrowstyle="->", color=INK, lw=1.5))
    bottom.annotate(f"{lag} quarters later", xy=((q_m + q_r) / 2, arrow_y), xytext=(0, -8),
                    textcoords="offset points", color=INK, fontsize=14, ha="center", va="top")
    bottom.set_xlim(series.quarter.min() - 0.5, series.quarter.max() + 0.5)
    _footnote(fig, "Illustrative.")
    return fig
