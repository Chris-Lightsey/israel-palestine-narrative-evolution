import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
import matplotlib.pyplot as plt

import preprocessing as pp

STANCE_ORDER = ["Pro-Israel", "Pro-Palestine", "Neutral"]

def load_labeled_with_split(repo_dir):
    repo_dir = Path(repo_dir)
    frames = []
    for split, fname in [("train", "train_data.csv"),
                         ("test", "test_data.csv"),
                         ("val", "val_data.csv")]:
        df = pd.read_csv(repo_dir / "data" / fname)
        df = df[["self_text", "created_time", "Sentiment"]].copy()
        df["split"] = split
        frames.append(df)
    labeled = pd.concat(frames, ignore_index=True)
    labeled["text_key"] = labeled["self_text"].map(pp.normalize_text)
    return labeled


def add_time_columns(df):
    df = df.copy()
    df["created_dt"] = pd.to_datetime(df["created_time"], errors="coerce")
    bad = df["created_dt"].isna().sum()
    if bad:
        print(f"WARNING: {bad} timestamps failed to parse")
    df["month"] = df["created_dt"].dt.to_period("M")
    return df



def wilson_ci(k, n, z= 1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (centre - half, centre + half)


def class_balance(df, label= "Sentiment"):
    n = len(df)
    counts = df[label].value_counts().reindex(STANCE_ORDER)
    rows = []
    for stance, k in counts.items():
        lo, hi = wilson_ci(int(k), n)
        rows.append({"stance": stance, "count": int(k),
                     "percent": 100 * k / n,
                     "ci95_low": 100 * lo, "ci95_high": 100 * hi})
    return pd.DataFrame(rows)


def stance_by_group(df, group, label= "Sentiment"):
    ct = pd.crosstab(df[group], df[label]).reindex(columns=STANCE_ORDER)
    pct = ct.div(ct.sum(axis=1), axis=0) * 100
    out = ct.copy()
    out["n"] = ct.sum(axis=1)
    for s in STANCE_ORDER:
        out[f"{s} %"] = pct[s]
    return out

def _summ(s):
    q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
    return pd.Series({
        "n": len(s), "mean": s.mean(), "std": s.std(),
        "min": s.min(), "q1": q1, "median": med, "q3": q3,
        "iqr": q3 - q1, "max": s.max(),
        "skew": stats.skew(s), "excess_kurtosis": stats.kurtosis(s),
    })
    
def numeric_summary(df, col= "char_len", by= None):
    if by is None:
        return _summ(df[col]).to_frame().T
    return df.groupby(by)[col].apply(_summ).unstack()



def chi2_with_cramers_v(df, a, b, min_expected= 5.0):
    ct = pd.crosstab(df[a], df[b])
    chi2, p, dof, expected = stats.chi2_contingency(ct)
    n = ct.values.sum()
    r, k = ct.shape
    phi2 = chi2 / n
    phi2_corr = max(0, phi2 - (k - 1) * (r - 1) / (n - 1))
    r_corr = r - (r - 1) ** 2 / (n - 1)
    k_corr = k - (k - 1) ** 2 / (n - 1)
    v = np.sqrt(phi2_corr / min(k_corr - 1, r_corr - 1))
    return {"chi2": chi2, "dof": dof, "p": p, "n": int(n),
            "cramers_v": v,
            "cells_expected_lt_5": int((expected < min_expected).sum()),
            "cells_total": int(expected.size)}


def kruskal_with_epsilon(df, value, group):
    groups = [g[value].values for _, g in df.groupby(group)]
    h, p = stats.kruskal(*groups)
    n = sum(len(g) for g in groups)
    return {"H": h, "p": p, "n": n, "epsilon_sq": h / (n - 1),
            "groups": int(len(groups))}


def pairwise_mannwhitney(df, value, group, order=STANCE_ORDER):
    rows, pairs = [], []
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            pairs.append((order[i], order[j]))
    for a, b in pairs:
        x = df.loc[df[group] == a, value]
        y = df.loc[df[group] == b, value]
        u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
        rows.append({"group_a": a, "group_b": b, "U": u,
                     "p_raw": p, "p_bonferroni": min(1.0, p * len(pairs)),
                     "prob_a_gt_b": u / (len(x) * len(y))})
    return pd.DataFrame(rows)


def split_overlap(df, col= "post_id"):
    sets = {s: set(g[col].dropna()) for s, g in df.groupby("split")}
    rows = []
    names = list(sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            shared = sets[a] & sets[b]
            rows.append({"split_a": a, "split_b": b,"distinct_a": len(sets[a]), "distinct_b": len(sets[b]),"shared": len(shared),"pct_of_smaller": 100 * len(shared) / min(len(sets[a]), len(sets[b]))})
    return pd.DataFrame(rows)


def comments_per_post(df: pd.DataFrame, col: str = "post_id") -> pd.Series:
    return df.groupby(col).size().describe()


def token_length_coverage(texts, tokenizer_name, thresholds=(128, 256, 512)):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    lengths = np.array([len(x) for x in tok(list(texts), add_special_tokens=True, truncation=False)["input_ids"]])
    rows = [{"max_len": t, "n_truncated": int((lengths > t).sum()), "pct_truncated": 100 * (lengths > t).mean()} for t in thresholds]
    out = pd.DataFrame(rows)
    out.attrs["token_length_median"] = float(np.median(lengths))
    out.attrs["token_length_p95"] = float(np.percentile(lengths, 95))
    return out

def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)

def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "figure.dpi": 150, "savefig.dpi": 300,
    })


def plot_monthly_stance(df, path):
    _style()
    ct = pd.crosstab(df["month"], df["Sentiment"]).reindex(columns=STANCE_ORDER)
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    bottom = np.zeros(len(ct))
    colors = {"Pro-Israel": "#1f77b4", "Pro-Palestine": "#2ca02c", "Neutral": "#9e9e9e"}
    x = np.arange(len(ct))
    for s in STANCE_ORDER:
        ax.bar(x, ct[s].values, bottom=bottom, label=s, color=colors[s], width=0.8)
        bottom += ct[s].values
    for xi, tot in zip(x, bottom):
        ax.text(xi, tot + 20, f"{int(tot):,}", ha="center", va="bottom",rotation=90, fontsize=6)
    ax.set_ylim(0, bottom.max() * 1.25)
    ax.set_xticks(x)
    ax.set_xticklabels([str(m) for m in ct.index], rotation=60, ha="right")
    ax.set_ylabel("Labeled comments")
    ax.set_xlabel("Month (trusted timestamp)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    _save(fig, path)
    plt.close(fig)
    return ct


def plot_length_by_stance(df, path):
    _style()
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    data = [np.log10(df.loc[df["Sentiment"] == s, "char_len"]) for s in STANCE_ORDER]
    ax.violinplot(data, showmedians=True, showextrema=False)
    ax.set_xticks(range(1, len(STANCE_ORDER) + 1))
    ax.set_xticklabels(STANCE_ORDER)
    ticks = [1, 2, 3, 4]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{10**t:,.0f}" for t in ticks])
    ax.set_ylabel("Characters (log scale)")
    fig.tight_layout()
    _save(fig, path)
    plt.close(fig)


def plot_subreddit_shares(labeled, extension, path, top= 10):
    _style()
    a = labeled["subreddit"].value_counts(normalize=True) * 100
    b = extension["subreddit"].value_counts(normalize=True) * 100
    both = pd.concat([a.rename("labeled"), b.rename("extension")], axis=1).fillna(0)
    both["max"] = both.max(axis=1)
    both = both.sort_values("max", ascending=False).head(top).drop(columns="max")
    both = both.iloc[::-1]
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    y = np.arange(len(both))
    ax.barh(y - 0.2, both["labeled"], height=0.4, label="Labeled period", color="#1f77b4")
    ax.barh(y + 0.2, both["extension"], height=0.4, label="Extension window", color="#ff7f0e")
    ax.set_yticks(y)
    ax.set_yticklabels(both.index)
    ax.set_xlabel("Share of comments (%)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    _save(fig, path)
    plt.close(fig)
    return both