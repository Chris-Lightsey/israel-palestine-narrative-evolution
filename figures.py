from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

STANCE_ORDER = ["Pro-Israel", "Pro-Palestine", "Neutral"]
COLORS = {"Pro-Israel": "#2a78d6", "Pro-Palestine": "#eb6834", "Neutral": "#8a8a86"}
MARKERS = {"Pro-Israel": "o", "Pro-Palestine": "s", "Neutral": "^"}
HATCHES = {"Pro-Israel": "", "Pro-Palestine": "////", "Neutral": "...."}
INK = "#1a1a19"
INK_SOFT = "#52514e"
GRID = "#d9d8d3"

COL_W = 3.5

def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": INK_SOFT, "axes.labelcolor": INK,
        "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
        "text.color": INK, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "hatch.linewidth": 0.5,
        "figure.dpi": 150, "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42,   # embed fonts as TrueType
    })

def _clean_axes(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)

def _save(fig, stem, fig_dir):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(fig_dir / f"{stem}.png", bbox_inches="tight", pad_inches=0.02)

def _save_table(df, name, results_dir):
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(results_dir / f"{name}.csv")

def _short(sub: str) -> str:
    return f"r/{sub}"

def plot_monthly_stance_share(labeled, fig_dir, results_dir, min_n = 100, stem = "monthly_stance_share"):
    _style()

    ct = pd.crosstab(labeled["month"], labeled["Sentiment"]).reindex(columns=STANCE_ORDER).fillna(0).astype(int)
    ct["n"] = ct[STANCE_ORDER].sum(axis=1)
    pct = ct[STANCE_ORDER].div(ct["n"], axis=0) * 100
    table = pd.concat([ct, pct.add_suffix(" %")], axis=1)
    table["plotted"] = table["n"] >= min_n
    _save_table(table, "monthly_stance_share", results_dir)

    keep = table[table["plotted"]]
    x = np.arange(len(keep))

    fig, ax = plt.subplots(figsize=(COL_W, 2.45))
    for s in STANCE_ORDER:
        ax.plot(x, keep[f"{s} %"].values, color=COLORS[s], marker=MARKERS[s], markersize=3.5, linewidth=1.3, markeredgecolor="white", markeredgewidth=0.5, label=s, clip_on=False)
    
    last = keep.iloc[-1]
    offsets = {"Pro-Israel": 0, "Pro-Palestine": 0, "Neutral": 0}
    ys = {s: last[f"{s} %"] for s in STANCE_ORDER}
    ordered = sorted(ys, key=ys.get)
    for lo, hi in zip(ordered[:-1], ordered[1:]): # adjusting labels location
        if ys[hi] + offsets[hi] - (ys[lo] + offsets[lo]) < 5:
            offsets[hi] += 2.5
            offsets[lo] -= 2.5
    for s in STANCE_ORDER:
        ax.text(x[-1] + 0.15, ys[s] + offsets[s], s, color=INK, fontsize=6.5, va="center", ha="left")

    labels = [f"{m.strftime('%b')}\n{int(n):,}"
              for m, n in zip(keep.index, keep["n"])]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.3)
    ax.set_xlim(-0.3, len(keep) - 1 + 1.9)
    ax.set_ylim(0, 70)
    ax.set_ylabel("Share of month's comments (%)")
    first, last_m = keep.index[0], keep.index[-1]
    ax.set_xlabel(f"Month, {first.strftime('%b %Y')} to {last_m.strftime('%b %Y')} (comments per month below)", labelpad=3)
    _clean_axes(ax, "y")
    fig.tight_layout()
    _save(fig, stem, fig_dir)
    plt.close(fig)
    return table

def plot_stance_by_subreddit(labeled, fig_dir, results_dir, min_n = 100, stem = "stance_by_subreddit"):
    _style()
    ct = pd.crosstab(labeled["subreddit"], labeled["Sentiment"]).reindex(columns=STANCE_ORDER).fillna(0).astype(int)
    ct["n"] = ct[STANCE_ORDER].sum(axis=1)
    pct = ct[STANCE_ORDER].div(ct["n"], axis=0) * 100
    table = pd.concat([ct, pct.add_suffix(" %")], axis=1)
    table["plotted"] = table["n"] >= min_n
    table = table.sort_values("Pro-Palestine %", ascending=False)
    _save_table(table, "stance_by_subreddit", results_dir)

    keep = table[table["plotted"]].iloc[::-1]
    y = np.arange(len(keep))

    fig, ax = plt.subplots(figsize=(3.5, 0.9 + 0.22 * len(keep)))
    left = np.zeros(len(keep))
    for s in STANCE_ORDER:
        w = keep[f"{s} %"].values
        ax.barh(y, w, left=left, height=0.7, color=COLORS[s], label=s)
        for yi, (l, wi) in enumerate(zip(left, w)):
            if wi >= 10:
                ax.text(l + wi / 2, yi, f"{wi:.0f}", ha="center", va="center", fontsize=6, color="black" if s == "Neutral" else "white")
        left += w
    ax.set_yticks(y)
    ax.set_yticklabels([f"r/{s} ({int(n):,})"
                        for s, n in zip(keep.index, keep["n"])])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of labeled comments (%)")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.35, 1.0))
    fig.tight_layout()
    _save(fig, stem, fig_dir)
    plt.close(fig)
    return table

def plot_subreddit_shift(labeled, extension, fig_dir, results_dir, top = 8, stem = "subreddit_shift"):
    _style()
    a = labeled["subreddit"].value_counts()
    b = extension["subreddit"].value_counts()
    both = pd.concat([a.rename("labeled_n"), b.rename("extension_n")], axis=1).fillna(0).astype(int)
    both["labeled %"] = 100 * both["labeled_n"] / both["labeled_n"].sum()
    both["extension %"] = 100 * both["extension_n"] / both["extension_n"].sum()
    both["max"] = both[["labeled %", "extension %"]].max(axis=1)
    both = both.sort_values("max", ascending=False).drop(columns="max")
    _save_table(both, "subreddit_shares_labeled_vs_extension", results_dir)

    head, tail = both.iloc[:top], both.iloc[top:]
    other = pd.Series({"labeled %": tail["labeled %"].sum(), "extension %": tail["extension %"].sum()}, name=f"All other ({len(tail)})")
    plot = pd.concat([head[["labeled %", "extension %"]], other.to_frame().T])
    plot = plot.iloc[::-1]
    y = np.arange(len(plot))

    fig, ax = plt.subplots(figsize=(COL_W, 0.55 + 0.30 * len(plot)))
    h = 0.36
    ax.barh(y + h / 2, plot["labeled %"], height=h, color="#2a78d6", label="Labeled period", edgecolor="white", linewidth=0.6)
    ax.barh(y - h / 2, plot["extension %"], height=h, color="#eb6834", hatch="////", label="Extension window", edgecolor="white", linewidth=0.6)
    for yi, (la, ex) in enumerate(zip(plot["labeled %"], plot["extension %"])):
        ax.text(la + 0.6, yi + h / 2, f"{la:.1f}", va="center", fontsize=6)
        ax.text(ex + 0.6, yi - h / 2, f"{ex:.1f}", va="center", fontsize=6)
    ax.set_yticks(y)
    ax.set_yticklabels([p if p.startswith("All") else _short(p)
                        for p in plot.index])
    ax.set_xlabel("Share of comments (%)")
    ax.set_xlim(0, max(plot.max()) * 1.12)
    _clean_axes(ax, "x")
    ax.legend(ncol=2, frameon=False, loc="lower center",
              bbox_to_anchor=(0.45, 1.0), handlelength=1.2, columnspacing=1.2)
    fig.tight_layout()
    _save(fig, stem, fig_dir)
    plt.close(fig)
    return both

def within_subreddit_month_tests(labeled, subreddits, min_month_n = 30):
    rows = []
    for sub in subreddits:
        d = labeled[labeled["subreddit"] == sub]
        counts = d["month"].value_counts()
        months = counts[counts >= min_month_n].index
        d = d[d["month"].isin(months)]
        ct = pd.crosstab(d["month"], d["Sentiment"]).reindex(columns=STANCE_ORDER).fillna(0)
        if ct.shape[0] < 2:
            rows.append({"subreddit": sub, "months_used": ct.shape[0]})
            continue
        chi2, p, dof, exp = stats.chi2_contingency(ct.values)
        n = ct.values.sum()
        r, k = ct.shape
        phi2 = chi2 / n
        phi2c = max(0, phi2 - (k - 1) * (r - 1) / (n - 1))
        rc = r - (r - 1) ** 2 / (n - 1)
        kc = k - (k - 1) ** 2 / (n - 1)
        v = np.sqrt(phi2c / min(kc - 1, rc - 1))
        rows.append({"subreddit": sub, "months_used": r, "N": int(n), "chi2": chi2, "dof": dof, "p": p, "cramers_v": v, "cells_expected_lt_5": int((exp < 5).sum()), "cells_total": exp.size})
    return pd.DataFrame(rows).set_index("subreddit")

def plot_within_subreddit_trend(labeled, subreddits, fig_dir, results_dir, min_month_n = 30, stem = "trend_within_subreddits"):
    _style()
    tests = within_subreddit_month_tests(labeled, subreddits, min_month_n)
    _save_table(tests, "within_subreddit_month_tests", results_dir)

    fig, axes = plt.subplots(1, len(subreddits), figsize=(COL_W, 2.2), sharey=True)
    axes = np.atleast_1d(axes)
    out = {}
    for ax, sub in zip(axes, subreddits):
        d = labeled[labeled["subreddit"] == sub]
        ct = pd.crosstab(d["month"], d["Sentiment"]).reindex(columns=STANCE_ORDER).fillna(0)
        ct = ct[ct.sum(axis=1) >= min_month_n]
        pct = ct.div(ct.sum(axis=1), axis=0) * 100
        out[sub] = pd.concat([ct, pct.add_suffix(" %")], axis=1)
        x = np.arange(len(pct))
        for s in STANCE_ORDER:
            ax.plot(x, pct[s].values, color=COLORS[s], marker="o",markersize=3, linewidth=1.2, label=s)
        ax.set_xticks(x)
        ax.set_xticklabels([str(m) for m in pct.index], rotation=60, ha="right")
        ax.set_title(f"r/{sub}")
    axes[0].set_ylabel("Share of month's comments (%)")
    axes[0].set_ylim(0, 80)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="lower center")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, stem, fig_dir)
    plt.close(fig)
    pd.concat(out, names=["subreddit"]).to_csv(Path(results_dir) / "within_subreddit_monthly_shares.csv")
    return tests


def plot_stance_pies_by_subreddit(labeled, path, results_dir = "results", min_n = 100, ncols = 4):
    _style()
    ct = pd.crosstab(labeled["subreddit"], labeled["Sentiment"]).reindex(columns=STANCE_ORDER).fillna(0).astype(int)
    ct["n"] = ct[STANCE_ORDER].sum(axis=1)
    ct = ct.sort_values("n", ascending=False)
    pct = ct[STANCE_ORDER].div(ct["n"], axis=0) * 100
    _save_table(pd.concat([ct, pct.add_suffix(" %")], axis=1), "stance_pies_by_subreddit", results_dir)

    nrows = math.ceil(len(ct) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.0, 1.9 * nrows + 0.4), squeeze=False)
    axes = axes.ravel()
    for ax, (sub, row) in zip(axes, ct.iterrows()):
        faded = row["n"] < min_n
        values = row[STANCE_ORDER].values.astype(float)
        wedges, _, autotexts = ax.pie(values, colors=[COLORS[s] for s in STANCE_ORDER], startangle=90, counterclock=False,
                                      autopct=lambda p: f"{p:.0f}%" if p >= 8 else "", pctdistance=0.68,
                                      wedgeprops={"edgecolor": "white", "linewidth": 0.8, "alpha": 0.35 if faded else 1.0},
                                      textprops={"fontsize": 6})
        for t, s in zip(autotexts, STANCE_ORDER):
            t.set_color("black" if s == "Neutral" or faded else "white")
        ax.set_title(f"r/{sub}\nn = {int(row['n']):,}", fontsize=7, color="gray" if faded else "black")
    for ax in axes[len(ct):]:
        ax.axis("off")
    handles = [plt.matplotlib.patches.Patch(color=COLORS[s], label=s) for s in STANCE_ORDER]
    fig.legend(handles=handles, frameon=False, ncol=3, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _save(fig, path)
    plt.close(fig)
    print(f"{len(ct)} subreddits plotted; {int((ct['n'] < min_n).sum())} faded (n < {min_n})")
    return ct
    
def plot_ecdf_labeled_vs_extension(labeled, extension, fig_dir, results_dir = "results", subreddits = None, stem = "ecdf_labeled_vs_extension"):
    _style()
    lab, ext = labeled, extension
    if subreddits is not None:
        lab = lab[lab["subreddit"].isin(subreddits)]
        ext = ext[ext["subreddit"].isin(subreddits)]

    measures = [("char_len", "Comment length (characters)", "log"), ("score", "Comment score", "symlog")]
    qs = [0.10, 0.25, 0.50, 0.75, 0.90, 0.99]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    cols, ks = {}, {}
    for ax, (col, xlabel, scale) in zip(axes, measures):
        a = lab[col].dropna().values
        b = ext[col].dropna().values
        for v, name, color in [(a, "Labeled", "#1f77b4"), (b, "Extension", "#ff7f0e")]:
            x = np.sort(v)
            y = np.arange(1, len(x) + 1) / len(x)
            idx = np.linspace(0, len(x) - 1, 2000).astype(int)
            ax.plot(x[idx], y[idx], color=color, linewidth=1.3, label=f"{name} (n = {len(v):,})", drawstyle="steps-post")
            cols[(col, name)] = np.quantile(v, qs)
            
        ks[col] = stats.ks_2samp(a, b).statistic
        if scale == "symlog":
            ax.set_xscale("symlog", linthresh = 1)
        else:
            ax.set_xscale("log")
            
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Share of comments at or below")
        ax.set_ylim(0, 1)
        ax.set_title(f"KS D = {ks[col]:.3f}", fontsize=7)
        ax.legend(frameon=False, loc="lower right")
        
    fig.tight_layout()
    _save(fig, stem, fig_dir)
    plt.close(fig)

    table = pd.DataFrame(cols, index=[f"p{int(q * 100)}" for q in qs])
    _save_table(table, "ecdf_labeled_vs_extension_percentiles", results_dir)
    return table, ks