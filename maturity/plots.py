"""Charts for the notebook and the slides.

The style follows the talk deck: Inter text, a #FAFAFA surface, near-black
ink, and UW purple as the only accent, on whatever the audience should look
at. A comparison puts the side that matters in purple and the other in grey.
Slide charts are drawn at their size on the slide (8.8 by 3.15 inches, the
deck's content area), so text sizes are true point sizes when placed at 100%.
Slide titles carry the message, so the charts have no titles of their own.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter  # noqa: E402

SURFACE = "#FAFAFA"
INK = "#1C1F23"
INK_2 = "#5F6368"
PANEL = "#EFF0F2"
ACCENT = "#4B2E83"  # UW purple
ACCENT_TINT = "#F0ECF6"
GREY = "#8A8E94"  # the comparison side; 3:1 against the surface
LIGHT = "#C9CCD1"  # background marks
GRID = "#E4E6E9"
AXIS = "#C9CCD1"

SYNTHETIC = "Synthetic data."
METHODS_NOTE = "Synthetic data with a planted effect. It shows how the methods behave, not what we found."

ROOT = Path(__file__).resolve().parent.parent
CHART_DIR = ROOT / "charts"
FONT_DIR = ROOT / "fonts"

SLIDE_W, SLIDE_H = 8.8, 3.15  # the deck's content area, in inches


def _register_fonts():
    if FONT_DIR.exists():
        for f in sorted(FONT_DIR.glob("*.ttf")):
            font_manager.fontManager.addfont(str(f))


def setup_style():
    _register_fonts()
    plt.rcParams.update({
        "font.family": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 12,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 1.0,
        "axes.labelcolor": INK_2,
        "axes.labelsize": 12,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 6,
        "ytick.major.pad": 6,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 1.0,
        "legend.frameon": False,
        "legend.fontsize": 11.5,
        "legend.labelcolor": INK,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "figure.constrained_layout.h_pad": 0.04,
        "figure.constrained_layout.w_pad": 0.04,
    })


def _figure(width=SLIDE_W, height=SLIDE_H, nrows=1, ncols=1, **kw):
    setup_style()
    fig, ax = plt.subplots(nrows, ncols, figsize=(width, height), layout="constrained", **kw)
    for a in np.atleast_1d(ax).ravel():
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    return fig, ax


def _footnote(fig, text=SYNTHETIC):
    fig.supxlabel(text, x=0.0, ha="left", fontsize=9.5, color=INK_2)


def save(fig, name: str, out_dir: Path | None = None) -> Path:
    out = Path(out_dir or CHART_DIR)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path, dpi=250)
    return path


def _dot(ax, x, y, color, size=55):
    ax.scatter([x], [y], s=size, color=color, edgecolors=SURFACE, linewidths=1.8, zorder=3)


# Slide 4 -------------------------------------------------------------------

def breadth_vs_consumption(panel: pd.DataFrame, cycle: int = 1):
    c = panel[panel.cycle == cycle]
    fig, ax = _figure(6.6, SLIDE_H)
    x, y = c.maturity_score, c.interactions
    xm, ym = x.median(), np.exp(np.log(y).median())
    renewed = c.renewed == 1
    ax.scatter(x[renewed], y[renewed], s=5, color=LIGHT, alpha=0.7, linewidths=0, label="Renewed")
    ax.scatter(x[~renewed], y[~renewed], s=7, color=ACCENT, alpha=0.75, linewidths=0, label="Didn't renew")
    ax.set_yscale("log")
    ax.axvline(xm, color=INK_2, lw=0.9)
    ax.axhline(ym, color=INK_2, lw=0.9)
    ax.set_xlim(0, 100)
    lo, hi = y.quantile(0.002), y.quantile(0.998)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Maturity score (breadth)")
    ax.set_ylabel("Interactions\n(consumption, log scale)")
    ax.yaxis.set_major_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    kw = dict(color=INK, fontsize=11.5, fontweight="bold")
    ax.text(2, hi * 0.85, "Narrow, heavy use", ha="left", va="top", **kw)
    ax.text(98, hi * 0.85, "Broad, heavy use", ha="right", va="top", **kw)
    ax.text(2, lo * 1.2, "Early", ha="left", va="bottom", **kw)
    ax.text(98, lo * 1.2, "Broad, light use", ha="right", va="bottom", **kw)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), markerscale=3, handletextpad=0.3)
    _footnote(fig, SYNTHETIC + " Lines mark the medians.")
    return fig


# Slide 12 ------------------------------------------------------------------

def odds_ratio_forest(ors: pd.DataFrame, top: int | None = None):
    d = ors.copy()
    n_caps = int((d.pillar != "MAU").sum())
    note = SYNTHETIC + " Associations, adjusted for tenure, size, and consumption. Lines are 95% intervals."
    if top:
        keep = d.head(top)
        if "MAU" not in set(keep.pillar):
            keep = pd.concat([keep, d[d.pillar == "MAU"]])
        d = keep
        note = SYNTHETIC + f" Top {top} of {n_caps} capabilities. Associations, adjusted for tenure, size, and consumption."
    d = d.iloc[::-1].reset_index(drop=True)
    height = SLIDE_H if len(d) <= 12 else 0.24 * len(d) + 0.9
    fig, ax = _figure(SLIDE_W, height)
    xmax = max(3.4, d.high.max() * 1.12)
    for i, r in d.iterrows():
        color = GREY if r.pillar == "MAU" else ACCENT
        ax.plot([r.low, r.high], [i, i], color=color, lw=1.8)
        _dot(ax, r.odds_ratio, i, color, size=45)
        if r.pillar != "MAU":
            ax.text(r.high * 1.02, i, r.pillar, color=INK_2, fontsize=10, va="center", ha="left")
    ax.axvline(1, color=INK_2, lw=0.9)
    ax.set_xscale("log")
    ax.set_xticks([0.8, 1, 1.5, 2, 3])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}×"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.75, xmax)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d.feature, color=INK, fontsize=11)
    ax.set_ylim(-0.6, len(d) - 0.4)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel("Odds of renewing, accounts that use it vs. those that don't")
    _footnote(fig, note)
    return fig


# Slide 17 ------------------------------------------------------------------

def auc_dots(aucs: pd.DataFrame):
    d = aucs.iloc[::-1].reset_index(drop=True)
    fig, ax = _figure(SLIDE_W, 2.6)
    for i, r in d.iterrows():
        color = ACCENT if r.model.startswith(("Detailed", "Maturity")) else GREY
        ax.plot([r.low, r.high], [i, i], color=color, lw=1.8)
        _dot(ax, r.auc, i, color)
        ax.text(r.high + 0.002, i, f"{r.auc:.2f}", va="center", ha="left", color=INK, fontsize=11.5)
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
    fig, ax = _figure(SLIDE_W, 2.5)
    for i, r in d.iterrows():
        color = GREY if r.model.startswith("MAU") else ACCENT
        ax.plot([r.low, r.high], [i, i], color=color, lw=1.8)
        _dot(ax, r.lift, i, color, size=65)
        ax.text(r.high + 0.0012, i, f"{r.lift:+.3f}", va="center", ha="left", color=INK, fontsize=12)
    ax.axvline(0, color=INK_2, lw=0.9)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d.model, color=INK, fontsize=12)
    ax.set_ylim(-0.6, len(d) - 0.4)
    ax.set_xlim(min(-0.01, d.low.min() - 0.005), d.high.max() + 0.01)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel("AUC added beyond tenure, size, spend, and consumption")
    _footnote(fig, SYNTHETIC + " Trained on two renewal cycles, tested on the third. Lines are 95% intervals.")
    return fig


def spend_segments(seg: dict):
    """Renewal against maturity for low and high spend, from predict.spend_segments."""
    fig, ax = _figure()
    s = seg["summary"].set_index("segment")
    # Each label sits in empty space: high spend top left, low spend under its curve.
    style = {"High spend": (GREY, 2, 0.99), "Low spend": (ACCENT, 58, 0.63)}
    for name, (color, lx, ly) in style.items():
        cv = seg["curves"][seg["curves"].segment == name]
        b = seg["bins"][seg["bins"].segment == name]
        ax.plot(cv.score, cv.renew, color=color, lw=2.2, zorder=2)
        ax.scatter(b.score, b.renew, s=46, color=color, edgecolors=SURFACE, linewidths=1.6, zorder=3)
        r = s.loc[name]
        ax.text(lx, ly, f"{name} · {r.renewal_rate:.0%} renew", color=color, fontsize=12,
                fontweight="bold", va="top", ha="left")
        ax.text(lx, ly - 0.055, f"+{100 * r.renewal_gain_per_10:.0f} pts per 10 maturity points",
                color=color, fontsize=11.5, va="top", ha="left")
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 20))
    ax.set_ylim(0.3, 1.0)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_xlabel("Maturity score")
    ax.set_ylabel("Renewal rate")
    _footnote(fig, SYNTHETIC + " Spend thirds, one renewal cycle. Dots are equal-size bins. "
              "Gains adjust for tenure, size, and consumption.")
    return fig


# Slide 18 ------------------------------------------------------------------

def adjustment_ladder(ladder: pd.DataFrame):
    steps = list(dict.fromkeys(ladder.step))
    fig, ax = _figure()
    ax.axhline(100, color=INK, lw=1.1)
    ax.text(-0.38, 104, "Planted effect", color=INK, fontsize=11.5, ha="left", va="bottom", fontweight="bold")
    # Each label sits in open space beside its own line, in the line's color, so
    # neither reads as a y-axis tick label.
    series = (("Levels", GREY, INK_2, "Levels: higher vs. lower maturity", (-0.05, 166), "left"),
              ("Changes", ACCENT, ACCENT, "Changes: gainers vs. flat accounts", (2.75, 62), "center"))
    for comp, color, text_color, label, (tx, ty), ha in series:
        d = ladder[ladder.comparison == comp]
        xs = [steps.index(s) for s in d.step]
        ys = 100 * d.share_of_truth.to_numpy()
        ax.plot(xs, ys, color=color, lw=2.2, label=label)
        ax.scatter(xs, ys, s=45, color=color, edgecolors=SURFACE, linewidths=1.8, zorder=3)
        ax.text(tx, ty, label, color=text_color, fontsize=11.5, ha=ha, va="center", fontweight="semibold")
    wrap = {"No adjustment": "No\nadjustment", "+ Size and spend": "+ Size\nand spend",
            "+ Starting maturity": "+ Starting\nmaturity"}
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([wrap.get(s, s) for s in steps], color=INK)
    ax.set_xlim(-0.45, len(steps) - 0.55)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_yticks([0, 50, 100, 150])
    ax.set_ylim(0, max(180, 100 * ladder.share_of_truth.max() + 18))
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_ylabel("Share of the\nplanted effect")
    _footnote(fig, METHODS_NOTE + " Averaged over 50 simulated datasets.")
    return fig


# Slide 19 ------------------------------------------------------------------

def estimates_by_assumption(est: pd.DataFrame, truth: float, floor_label: bool = True):
    d = est.copy()
    groups = list(dict.fromkeys(d.group))
    rows, headers = [], []
    y = 0.0
    for g in groups[::-1]:
        sub = d[d.group == g].iloc[::-1]
        for _, r in sub.iterrows():
            rows.append((y, r))
            y += 1
        headers.append((y - 0.25, g))
        y += 0.75
    fig, ax = _figure()
    for yy, r in rows:
        color = GREY if r.group.startswith("Should") else ACCENT
        ax.plot([100 * r.low, 100 * r.high], [yy, yy], color=color, lw=1.8)
        _dot(ax, 100 * r.estimate, yy, color, size=45)
        if floor_label and r.method == "Within-account":
            ax.text(100 * r.high + 0.3, yy, "floor", color=INK, fontsize=11.5, va="center", ha="left",
                    fontweight="bold")
    for hy, g in headers:
        ax.annotate(g, xy=(0, hy), xycoords=ax.get_yaxis_transform(), xytext=(-6, 0),
                    textcoords="offset points", color=INK_2, fontsize=10.5, va="center", ha="right",
                    fontweight="bold")
    ax.axvline(0, color=INK_2, lw=0.9)
    ax.axvline(100 * truth, color=INK, lw=1.1)
    top = y - 0.5
    ax.text(100 * truth, top, " Planted effect", color=INK, fontsize=11, va="top", ha="left")
    ax.set_yticks([yy for yy, _ in rows])
    ax.set_yticklabels([r.method for _, r in rows], color=INK, fontsize=11)
    ax.set_ylim(-0.6, top + 0.1)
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
    n = len(results)
    fig, axes = _figure(3.2 * n, 3.4, 1, n, sharey=True)
    xmax = 100 * max(e[0].high.max() for e in results.values()) + 1
    methods = None
    for ax, (key, (est, truth)) in zip(np.atleast_1d(axes), results.items()):
        d = est[~est.group.str.startswith("Should")].iloc[::-1].reset_index(drop=True)
        methods = d.method.tolist()
        for i, r in d.iterrows():
            color = ACCENT if r.method == "Within-account" else GREY
            ax.plot([100 * r.low, 100 * r.high], [i, i], color=color, lw=1.8)
            _dot(ax, 100 * r.estimate, i, color, size=40)
        ax.axvline(100 * truth, color=INK, lw=1.1)
        ax.axvline(0, color=INK_2, lw=0.9)
        ax.set_title(titles[key], color=INK, fontsize=11.5, loc="left")
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.set_xlim(-2, xmax)
        ax.set_xlabel("Effect (points)")
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(methods)))
    ax0.set_yticklabels(methods, color=INK)
    _footnote(fig, METHODS_NOTE + " The black line is the planted effect.")
    return fig


def monte_carlo(draws: pd.DataFrame):
    """Each estimator's error across many simulated datasets."""
    fig, ax = _figure(SLIDE_W, 3.4)
    methods = list(dict.fromkeys(draws.method))[::-1]
    rng = np.random.default_rng(0)
    for i, m in enumerate(methods):
        v = 100 * draws.loc[draws.method == m, "error"].to_numpy()
        color = LIGHT if m == "No adjustment" else (GREY if m == "Within-account" else ACCENT)
        ax.scatter(v, i + rng.uniform(-0.15, 0.15, len(v)), s=16, color=color, alpha=0.8, linewidths=0)
        ax.plot([v.mean()] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
    ax.axvline(0, color=INK, lw=1.1)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, color=INK)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel("Estimate minus planted effect (percentage points); black ticks are averages")
    _footnote(fig, METHODS_NOTE)
    return fig


def shuffled_histogram(draws: np.ndarray, observed: float):
    fig, ax = _figure(SLIDE_W, 3.0)
    ax.hist(100 * draws, bins=30, color=LIGHT, edgecolor=SURFACE, linewidth=1)
    ax.axvline(100 * observed, color=ACCENT, lw=2.2)
    ax.text(100 * observed, ax.get_ylim()[1] * 0.95, "  Real labels", color=INK, va="top", ha="left")
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    ax.set_xlabel("Doubly robust estimate with shuffled labels (percentage points)")
    _footnote(fig, SYNTHETIC)
    return fig


# Slide 21 ------------------------------------------------------------------

def failed_launch(series: pd.DataFrame):
    fig, ax = _figure()
    launch, revert = int(series.launch.iloc[0]), int(series.revert.iloc[0])
    ax.axvspan(launch, revert, color=PANEL, lw=0)
    control = series.control.rolling(7, min_periods=7).mean()
    treatment = series.treatment.rolling(7, min_periods=7).mean()
    ax.plot(series.day, control, color=GREY, lw=2.2, label="Old design (control)")
    ax.plot(series.day, treatment, color=ACCENT, lw=2.4, label="New design")
    top = max(control.max(), treatment.max()) * 1.18
    ax.set_ylim(0, top)
    ax.text(launch + 0.6, top * 0.97, "Launch", color=INK, fontsize=11.5, va="top")
    ax.text(revert + 0.6, top * 0.97, "Revert", color=INK, fontsize=11.5, va="top")
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Days")
    ax.set_ylabel("Use of the feature\n(7-day average)")
    ax.legend(loc="lower left", ncol=2)
    _footnote(fig, "Illustrative.")
    return fig


# Slide 23 ------------------------------------------------------------------

def power_curves(curves: pd.DataFrame, n_brands: int, n_users: int):
    fig, ax = _figure()
    for unit, color, label in (("Users", GREY, f"Randomize {n_users:,} users"),
                               ("Brands", ACCENT, f"Randomize {n_brands:,} brands")):
        d = curves[curves.unit == unit]
        ax.plot(100 * d.lift, 100 * d.power, color=color, lw=2.4, label=label)
    ax.axhline(80, color=INK_2, lw=0.9)
    ax.text(100 * curves.lift.max(), 82, "80% power", color=INK_2, fontsize=11, ha="right", va="bottom")
    ax.set_ylim(0, 103)
    ax.set_xlim(0, 100 * curves.lift.max())
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_xlabel("True lift in adoption")
    ax.set_ylabel("Chance the test\ndetects it")
    ax.legend(loc="lower right")
    _footnote(fig, SYNTHETIC + " Users in a brand behave alike (intraclass correlation 0.10).")
    return fig


def mde_funnel(funnel: pd.DataFrame):
    d = funnel.iloc[::-1].reset_index(drop=True)
    fig, ax = _figure()
    last = 0  # the final step, at the bottom once the rows are reversed
    for i, r in d.iterrows():
        color = ACCENT if i == last else LIGHT
        ax.barh(i, 100 * r.mde, height=0.5, color=color)
        ax.text(100 * r.mde + 0.4, i, f"{100 * r.mde:.0f}%   ({r.brands:,} brands)", va="center", color=INK,
                fontsize=11.5)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d.step, color=INK)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 100 * d.mde.max() * 1.5)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlabel("Smallest lift a brand-level test can detect")
    _footnote(fig, SYNTHETIC + " 80% power, 5% significance.")
    return fig


# Slide 26 ------------------------------------------------------------------

def leading_indicator(series: pd.DataFrame):
    """Two stacked panels on one time axis, so the lag reads without a second y-axis."""
    fig, (top, bottom) = _figure(SLIDE_W, SLIDE_H, 2, 1, sharex=True)
    i_m = int(series.maturity.idxmin())
    i_r = int(series.renewal.iloc[i_m:].idxmin())
    q_m, q_r = series.quarter[i_m], series.quarter[i_r]
    for ax, col, color, label in ((top, "maturity", ACCENT, "Maturity"), (bottom, "renewal", GREY, "Renewal")):
        ax.spines["left"].set_visible(False)
        ax.axvline(q_m, color=PANEL, lw=8, zorder=0)
        ax.axvline(q_r, color=PANEL, lw=8, zorder=0)
        ax.plot(series.quarter, series[col], color=color, lw=2.4)
        ax.set_yticks([])
        ax.set_ylabel(label, color=INK, rotation=0, ha="right", va="center", fontsize=12)
        pad = (series[col].max() - series[col].min()) * 0.18
        ax.set_ylim(series[col].min() - pad, series[col].max() + pad)
    bottom.set_xticks([])
    bottom.set_xlabel("Quarters")
    lo, hi = bottom.get_ylim()
    arrow_y = hi - 0.06 * (hi - lo)
    bottom.annotate("", xy=(q_r, arrow_y), xytext=(q_m, arrow_y),
                    arrowprops=dict(arrowstyle="->", color=INK, lw=1.3))
    bottom.annotate("A few quarters later", xy=((q_m + q_r) / 2, arrow_y), xytext=(0, -6),
                    textcoords="offset points", color=INK, fontsize=11.5, ha="center", va="top")
    bottom.set_xlim(series.quarter.min() - 0.5, series.quarter.max() + 0.5)
    _footnote(fig, "Illustrative.")
    return fig
