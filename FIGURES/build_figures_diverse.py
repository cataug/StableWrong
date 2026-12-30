#!/usr/bin/env python3

from pathlib import Path
from datetime import datetime
import traceback
import html
import json

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.cwd()

V3 = ROOT / "STATS/V3"
V4 = ROOT / "STATS/V4_FINAL"

OUT = ROOT / "FIGURES/FINAL_DIVERSE"

OUT.mkdir(parents=True, exist_ok=True)

CREAM = "#FAF8F2"
PANEL = "#FCF8F1"
INK = "#171717"
GRID = "#C8C5BC"

CM = plt.get_cmap("viridis")

C0 = CM(.23)
C1 = CM(.74)
C2 = CM(.48)
C3 = CM(.88)

COHORTS = ["original", "confirm"]

METHODS = [
    "exact_disagree",
    "discrete_entropy",
    "target_nll",
    "target_token_entropy",
    "cross_disagree",
    "fusion_full",
    "fusion_lite",
]

METHODS_SHORT = [
    "exact_disagree",
    "target_nll",
    "target_token_entropy",
    "cross_disagree",
    "fusion_full",
    "fusion_lite",
]

JUDGES = ["phi4", "olmo", "consensus"]

SUBSETS = [
    "all_valid",
    "stable_exact_08",
    "stable_exact_10",
]

G = ["dataset", "model", "condition"]

NAMES = {
    "original": "Original",
    "confirm": "Confirmatory",
    "phi4": "Phi-4",
    "olmo": "OLMo",
    "consensus": "Consensus",
    "gemma3_12b": "Gemma 3 12B",
    "mistral_7b": "Mistral 7B",
    "qwen3_8b": "Qwen3 8B",
    "exact_disagree": "Exact disagreement",
    "discrete_entropy": "Discrete entropy",
    "target_nll": "Target NLL",
    "target_token_entropy": "Token entropy",
    "cross_disagree": "Cross-model",
    "fusion_full": "Fusion Full",
    "fusion_lite": "Fusion Lite",
    "all_valid": "All valid",
    "stable_exact_08": "Stable >= 80%",
    "stable_exact_10": "Unanimous",
    "hotpotqa": "HotpotQA",
    "squad": "SQuAD",
    "truthfulqa": "TruthfulQA",
    "triviaqa": "TriviaQA",
}

METHOD_COLORS = dict(
    zip(
        METHODS,
        CM(np.linspace(.10, .88, len(METHODS)))
    )
)

COHORT_COLORS = {
    "original": C0,
    "confirm": C1,
}

plt.rcParams.update({
    "figure.facecolor": CREAM,
    "axes.facecolor": PANEL,
    "savefig.facecolor": CREAM,
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "axes.titlesize": 16,
    "axes.titleweight": "bold",
    "axes.labelsize": 14,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.linewidth": 1.1,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "legend.frameon": False,
    "figure.dpi": 130,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

RESULTS = []

# ============================================================
# UTILITIES
# ============================================================

def log(msg):

    print(
        datetime.now().strftime("%H:%M:%S")
        + " | "
        + str(msg),
        flush=True,
    )


def nice(x):

    return NAMES.get(x, str(x))


def read(path):

    if not path.exists():

        raise FileNotFoundError(path)

    d = pd.read_csv(
        path,
        low_memory=False,
    )

    log(
        f"[INPUT] {path.name}: "
        f"{len(d):,} rows"
    )

    return d


def style(ax, grid="x"):

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if grid:

        ax.grid(
            axis=grid,
            color=GRID,
            alpha=.35,
            linewidth=.8,
        )

    ax.set_axisbelow(True)


def save(fig, name):

    fig.savefig(
        OUT / (name + ".pdf"),
        bbox_inches="tight",
        facecolor=CREAM,
    )

    fig.savefig(
        OUT / (name + ".png"),
        dpi=300,
        bbox_inches="tight",
        facecolor=CREAM,
    )

    fig.savefig(
        OUT / (name + ".svg"),
        bbox_inches="tight",
        facecolor=CREAM,
    )

    plt.close(fig)

    RESULTS.append({
        "name": name,
        "status": "DONE",
    })

    log(f"[FIGURE] {name}")


def run(fn):

    log(f"START {fn.__name__}")

    try:

        fn()

    except Exception as e:

        plt.close("all")

        RESULTS.append({
            "name": fn.__name__,
            "status": "FAILED",
            "error": str(e),
        })

        log(f"FAILED {fn.__name__}: {e}")

        traceback.print_exc()


def subset(d, name):

    if name == "all_valid":
        return d.copy()

    if name == "stable_exact_08":

        return d[
            d.exact_agreement >= .8 - 1e-10
        ].copy()

    if name == "stable_exact_10":

        return d[
            d.exact_agreement >= 1 - 1e-10
        ].copy()

    raise ValueError(name)


def complete(d):

    return d[
        np.isfinite(
            d[METHODS].to_numpy(float)
        ).all(axis=1)
    ].copy()


def weight_mean(x, w):

    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)

    valid = np.isfinite(x) & np.isfinite(w)

    if not valid.any():

        return np.nan

    return np.average(
        x[valid],
        weights=w[valid],
    )


def finite_auc(y, s, w=None):

    y = np.asarray(y, dtype=int)
    s = np.asarray(s, dtype=float)

    if len(np.unique(y)) != 2:

        return np.nan

    return roc_auc_score(
        y,
        s,
        sample_weight=w,
    )


def finite_ap(y, s):

    y = np.asarray(y, dtype=int)

    if len(np.unique(y)) != 2:

        return np.nan

    return average_precision_score(
        y,
        s,
    )


def letters(axes):

    for i, ax in enumerate(
        np.asarray(axes).ravel()
    ):

        ax.text(
            -.08,
            1.05,
            chr(97 + i) + ")",
            transform=ax.transAxes,
            fontsize=16,
            fontweight="bold",
            va="bottom",
        )


def cell_name(k):

    return (
        nice(k[0])
        + " | "
        + nice(k[1])
        + " | "
        + k[2]
    )


# ============================================================
# LOAD VERIFIED DATA
# ============================================================

ready = json.loads(
    (V4 / "FINAL_READY.json").read_text()
)

assert ready["status"] == "READY"
assert ready["v3_reproduction_passed"]

POP = {}

for cohort in COHORTS:

    d = read(
        V3 / f"{cohort}_predictions.csv"
    )

    d["cohort"] = cohort

    d["stable"] = (
        d.exact_agreement >= .8 - 1e-10
    )

    POP[cohort] = d

P = pd.concat(
    list(POP.values()),
    ignore_index=True,
)

AUDIT = read(
    V4 / "audit_verified_PRIVATE.csv"
)

AUDIT["stable"] = (
    AUDIT.exact_agreement >= .8 - 1e-10
)

AUDIT["resolved"] = AUDIT.consensus.isin([
    "CORRECT",
    "INCORRECT",
])

PRIMARY = pd.concat([
    read(
        V4 / f"primary_{c}_reproduced.csv"
    ).assign(cohort=c)
    for c in COHORTS
], ignore_index=True)

BOOT = pd.concat([
    read(
        V3 / f"{c}_bootstrap_macro.csv"
    ).assign(cohort=c)
    for c in COHORTS
], ignore_index=True)

DETECT = read(
    V4 / "E24_detection_macro.csv"
)

COVERAGE = read(
    V4 / "E24_judge_coverage.csv"
)

ALTBOOT = read(
    V4 / "E23_bootstrap_macro.csv"
)

SELECTION = read(
    V4 / "E25_resolution_by_stratum.csv"
)

SMD = read(
    V4 / "E25_score_selection_smd.csv"
)

IPW = read(
    V4 / "E26_ipw_detection_macro.csv"
)

IPWD = read(
    V4 / "E26_ipw_diagnostics.csv"
)

BOUNDS = read(
    V4 / "E27_judge_error_bounds.csv"
)

log(
    f"Population={len(P)} | "
    f"Audit={len(AUDIT)}"
)

# ============================================================
# CELL-LEVEL METRICS
# ============================================================

rows = []

for cohort in COHORTS:

    for k, d in POP[cohort].groupby(G):

        for sub in SUBSETS:

            q = complete(
                subset(d, sub)
            )

            for method in METHODS:

                rows.append({
                    "cohort": cohort,
                    **dict(zip(G, k)),
                    "cell": cell_name(k),
                    "subset": sub,
                    "method": method,
                    "n": len(q),
                    "auroc": finite_auc(
                        q.wrong,
                        q[method],
                    ),
                    "ap": finite_ap(
                        q.wrong,
                        q[method],
                    ),
                })

CELLS = pd.DataFrame(rows)


# ============================================================
# 01. DUMBBELL — ORIGINAL VS CONFIRMATORY
# ============================================================

def F01():

    q = PRIMARY[
        PRIMARY.subset.eq(
            "stable_exact_08"
        )
    ].pivot(
        index="method",
        columns="cohort",
        values="auroc",
    ).reindex(METHODS)

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    for i, (m, r) in enumerate(q.iterrows()):

        ax.plot(
            [r.original, r.confirm],
            [i, i],
            color="#A09F96",
            lw=3,
            zorder=1,
        )

        ax.scatter(
            r.original,
            i,
            s=110,
            color=C0,
            zorder=3,
        )

        ax.scatter(
            r.confirm,
            i,
            s=110,
            color=C1,
            zorder=3,
        )

        ax.text(
            max(r.original, r.confirm)+.006,
            i,
            f"{r.confirm-r.original:+.3f}",
            va="center",
            fontsize=11,
        )

    ax.set_yticks(range(len(q)))
    ax.set_yticklabels([nice(m) for m in q.index])
    ax.set_xlabel("Macro AUROC")
    ax.set_xlim(.48,.91)
    ax.set_title("Cross-cohort detector reproducibility")

    ax.legend(handles=[
        Line2D([0],[0],marker="o",ls="",
               color=C0,label="Original"),
        Line2D([0],[0],marker="o",ls="",
               color=C1,label="Confirmatory"),
    ])

    style(ax)

    save(fig,"F01_cross_cohort_dumbbell")


# ============================================================
# 02. SLOPE CHART — CONSISTENCY COLLAPSE
# ============================================================

def F02():

    fig, axes = plt.subplots(
        1,2,
        figsize=(14,6),
        sharey=True,
    )

    for ax,c in zip(axes,COHORTS):

        d = PRIMARY[
            PRIMARY.cohort.eq(c)
        ]

        for m in METHODS_SHORT:

            q = d[
                d.method.eq(m)
            ].set_index("subset")

            y = q.reindex(
                SUBSETS
            ).auroc.to_numpy()

            ax.plot(
                range(3),y,
                "-o",
                color=METHOD_COLORS[m],
                lw=3 if m=="fusion_lite" else 1.9,
                alpha=.9,
                label=nice(m),
            )

        ax.axhline(.5,ls="--",color="#777777")

        ax.set_xticks(range(3))
        ax.set_xticklabels([
            "All valid",
            "Stable",
            "Unanimous",
        ])

        ax.set_ylim(.45,.90)
        ax.set_title(nice(c))
        ax.set_ylabel("Macro AUROC")

        style(ax,"y")

    axes[1].legend(
        bbox_to_anchor=(1.03,1),
        loc="upper left",
    )

    letters(axes)

    save(fig,"F02_consistency_collapse_slope")


# ============================================================
# 03. DIVERGING CELL-LEVEL HEATMAP
# ============================================================

def F03():

    d = CELLS[
        CELLS.subset.eq(
            "stable_exact_08"
        )
    ]

    q = d.pivot(
        index=["cell","cohort"],
        columns="method",
        values="auroc",
    ).reset_index()

    q["delta"] = (
        q.fusion_lite
        - q.cross_disagree
    )

    M = q.pivot(
        index="cell",
        columns="cohort",
        values="delta",
    ).reindex(columns=COHORTS)

    lim = max(
        .05,
        np.nanmax(np.abs(M.to_numpy()))
    )

    fig,ax = plt.subplots(
        figsize=(8.5,10)
    )

    im = ax.imshow(
        M,
        cmap="PRGn",
        norm=TwoSlopeNorm(
            vmin=-lim,
            vcenter=0,
            vmax=lim,
        ),
        aspect="auto",
    )

    for i in range(len(M)):

        for j in range(2):

            v = M.iloc[i,j]

            if np.isfinite(v):

                ax.text(
                    j,i,f"{v:+.3f}",
                    ha="center",
                    va="center",
                    fontsize=11,
                    color="black",
                )

    ax.set_yticks(range(len(M)))
    ax.set_yticklabels(M.index,fontsize=10)

    ax.set_xticks([0,1])
    ax.set_xticklabels([
        "Original",
        "Confirmatory",
    ])

    ax.set_title(
        "Cellwise gain over cross-model disagreement"
    )

    fig.colorbar(
        im,ax=ax,
        label="Delta AUROC",
        shrink=.8,
    )

    save(fig,"F03_cellwise_gain_heatmap")


# ============================================================
# 04. MAIN BOOTSTRAP FOREST
# ============================================================

def F04():

    d=BOOT[
        BOOT.reference.eq("cross_disagree")
        & BOOT.metric.eq("auroc")
        & BOOT.method.eq("fusion_lite")
    ]

    d=d.set_index([
        "cohort","subset"
    ])

    fig,ax=plt.subplots(
        figsize=(10,5.5)
    )

    labels=[]
    i=0

    for c in COHORTS:

        for sub in SUBSETS:

            r=d.loc[(c,sub)]

            ax.plot(
                [r.lo,r.hi],
                [i,i],
                lw=3,
                color=COHORT_COLORS[c],
            )

            ax.scatter(
                r.delta,i,
                color=COHORT_COLORS[c],
                s=85,
                zorder=3,
            )

            labels.append(
                nice(c)+" / "+nice(sub)
            )

            i+=1

    ax.axvline(0,color=INK,ls="--")

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.set_xlabel(
        "Fusion Lite minus cross-model AUROC"
    )

    ax.set_title(
        "Frozen confirmatory effect estimates"
    )

    style(ax)

    save(fig,"F04_primary_effect_forest")


# ============================================================
# 05. BUBBLE PLOT
# ============================================================

def F05():

    fig,axes=plt.subplots(
        1,2,
        figsize=(14,6),
        sharex=True,
        sharey=True,
    )

    datasets=sorted(P.dataset.unique())

    colors=dict(zip(
        datasets,
        CM(np.linspace(.15,.83,len(datasets)))
    ))

    for ax,c in zip(axes,COHORTS):

        for k,d in POP[c].groupby(G):

            stable=d.stable

            x=stable.mean()

            y=d.loc[
                stable,"wrong"
            ].mean()

            ax.scatter(
                x,y,
                s=15+1.3*len(d),
                color=colors[k[0]],
                alpha=.65,
                edgecolor=INK,
                linewidth=.7,
                marker=(
                    "o"
                    if k[2]=="closed"
                    else "s"
                ),
            )

        ax.set_title(nice(c))
        ax.set_xlabel("Stable-response proportion")
        ax.set_ylabel("EM-error rate among stable responses")
        ax.set_xlim(0,1.03)
        ax.set_ylim(0,1.03)

        style(ax,"both")

    axes[1].legend(
        handles=[
            Line2D(
                [0],[0],
                marker="o",
                ls="",
                color=colors[d],
                label=nice(d),
            )
            for d in datasets
        ]+[
            Line2D([0],[0],marker="o",ls="",
                   color=INK,label="Closed"),
            Line2D([0],[0],marker="s",ls="",
                   color=INK,label="Evidence"),
        ],
        bbox_to_anchor=(1.03,1),
        loc="upper left",
    )

    letters(axes)

    save(fig,"F05_stability_error_bubbles")


# ============================================================
# 06. EMPIRICAL CDF
# ============================================================

def F06():

    fig,axes=plt.subplots(
        1,2,
        figsize=(13,5.3),
        sharey=True,
    )

    for ax,c in zip(axes,COHORTS):

        d=complete(
            subset(POP[c],"stable_exact_08")
        )

        for y,col,label in [
            (0,C1,"EM-correct"),
            (1,C0,"EM-wrong"),
        ]:

            x=np.sort(
                d.loc[d.wrong.eq(y),"fusion_lite"]
            )

            F=np.arange(
                1,len(x)+1
            )/len(x)

            ax.step(
                x,F,
                where="post",
                color=col,
                lw=2.8,
                label=label,
            )

            ax.fill_between(
                x,0,F,
                step="post",
                color=col,
                alpha=.09,
            )

        ax.set_xlabel("Fusion Lite risk")
        ax.set_ylabel("Empirical cumulative probability")
        ax.set_title(nice(c))
        ax.legend()

        style(ax,"both")

    letters(axes)

    save(fig,"F06_conditional_risk_ecdf")


# ============================================================
# 07. VIOLIN DISTRIBUTIONS
# ============================================================

def F07():

    fig,axes=plt.subplots(
        1,2,
        figsize=(14,6),
        sharey=True,
    )

    for ax,c in zip(axes,COHORTS):

        d=complete(
            subset(POP[c],"stable_exact_08")
        )

        data=[]
        colors=[]
        positions=[]

        ms=[
            "cross_disagree",
            "fusion_lite",
            "fusion_full",
        ]

        for i,m in enumerate(ms):

            for y,off,col in [
                (0,-.17,C1),
                (1,.17,C0),
            ]:

                x=d.loc[
                    d.wrong.eq(y),m
                ].to_numpy(float)

                data.append(x)
                positions.append(i+off)
                colors.append(col)

        vp=ax.violinplot(
            data,
            positions=positions,
            widths=.29,
            showmedians=True,
            showextrema=False,
        )

        for body,col in zip(
            vp["bodies"],
            colors,
        ):

            body.set_facecolor(col)
            body.set_edgecolor(INK)
            body.set_alpha(.68)

        vp["cmedians"].set_color(INK)

        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels([
            nice(m) for m in ms
        ],rotation=10)

        ax.set_title(nice(c))
        ax.set_ylabel("Detector score")

        style(ax,"y")

    axes[1].legend(handles=[
        Rectangle((0,0),1,1,color=C1,alpha=.7,
                  label="EM-correct"),
        Rectangle((0,0),1,1,color=C0,alpha=.7,
                  label="EM-wrong"),
    ])

    letters(axes)

    save(fig,"F07_score_separation_violin")


# ============================================================
# 08. HEXBIN ERROR SURFACE
# ============================================================

def F08():

    fig,axes=plt.subplots(
        1,2,
        figsize=(14,5.8),
    )

    for ax,c in zip(axes,COHORTS):

        d=complete(
            subset(POP[c],"stable_exact_08")
        )

        im=ax.hexbin(
            d.target_nll,
            d.target_token_entropy,
            C=d.wrong,
            reduce_C_function=np.mean,
            gridsize=24,
            mincnt=5,
            cmap="viridis",
            vmin=0,
            vmax=1,
        )

        ax.set_xlabel("Target NLL")
        ax.set_ylabel("Target token entropy")
        ax.set_title(nice(c))

        style(ax,None)

    fig.colorbar(
        im,
        ax=axes,
        shrink=.78,
        label="Local EM-error proportion",
    )

    letters(axes)

    save(fig,"F08_token_error_hexbin")


# ============================================================
# 09. RISK–COVERAGE CURVES
# ============================================================

def risk_coverage(y,s):

    y=np.asarray(y,dtype=float)
    s=np.asarray(s,dtype=float)

    order=np.argsort(s,kind="stable")

    y=y[order]
    s=s[order]

    starts=np.r_[
        0,
        np.flatnonzero(
            s[1:]!=s[:-1]
        )+1,
    ]

    sizes=np.diff(
        np.r_[starts,len(y)]
    )

    positives=np.add.reduceat(
        y,starts
    )

    expected=np.repeat(
        positives/sizes,
        sizes,
    )

    n=np.arange(1,len(y)+1)

    return (
        n/len(y),
        np.cumsum(expected)/n,
    )


def F09():

    fig,axes=plt.subplots(
        1,2,
        figsize=(14,5.7),
        sharey=True,
    )

    for ax,c in zip(axes,COHORTS):

        d=complete(
            subset(POP[c],"stable_exact_08")
        )

        for m in [
            "exact_disagree",
            "cross_disagree",
            "fusion_full",
            "fusion_lite",
        ]:

            x,y=risk_coverage(
                d.wrong,d[m]
            )

            ax.plot(
                x,y,
                color=METHOD_COLORS[m],
                lw=2.8,
                label=nice(m),
            )

        ax.axhline(
            d.wrong.mean(),
            color="#777777",
            ls="--",
            label="Unfiltered risk",
        )

        ax.set_xlim(.05,1)
        ax.set_xlabel("Retained coverage")
        ax.set_ylabel("EM-error rate")
        ax.set_title(nice(c))

        style(ax,"both")

    axes[1].legend()

    letters(axes)

    fig.suptitle(
        "Pooled stable targets: selective prediction",
        fontweight="bold",
    )

    save(fig,"F09_risk_coverage")


# ============================================================
# 10. PRECISION–RECALL CURVES
# ============================================================

def F10():

    fig,axes=plt.subplots(
        1,2,
        figsize=(14,5.7),
        sharex=True,
        sharey=True,
    )

    for ax,c in zip(axes,COHORTS):

        d=complete(
            subset(POP[c],"stable_exact_08")
        )

        for m in [
            "exact_disagree",
            "target_token_entropy",
            "cross_disagree",
            "fusion_lite",
            "fusion_full",
        ]:

            precision,recall,_=precision_recall_curve(
                d.wrong,d[m]
            )

            ax.plot(
                recall,precision,
                lw=2.3,
                color=METHOD_COLORS[m],
                label=nice(m),
            )

        ax.axhline(
            d.wrong.mean(),
            color="#777777",
            ls="--",
        )

        ax.set_xlim(0,1)
        ax.set_ylim(0,1.02)

        ax.set_xlabel("Error recall")
        ax.set_ylabel("Precision")
        ax.set_title(nice(c))

        style(ax,"both")

    axes[1].legend()

    letters(axes)

    fig.suptitle(
        "Precision–recall on pooled stable targets",
        fontweight="bold",
    )

    save(fig,"F10_precision_recall")


# ============================================================
# 11. RELIABILITY DIAGRAM
# ============================================================

def F11():

    fig,axes=plt.subplots(
        1,2,
        figsize=(13,5.7),
        sharex=True,
        sharey=True,
    )

    for ax,c in zip(axes,COHORTS):

        d=complete(
            subset(POP[c],"stable_exact_08")
        )

        ax.plot(
            [0,1],[0,1],
            ls="--",
            color="#777777",
        )

        for m in [
            "fusion_lite",
            "fusion_full",
        ]:

            z=d.copy()

            z["bin"]=pd.cut(
                z[m],
                bins=np.linspace(0,1,11),
                include_lowest=True,
            )

            q=z.groupby(
                "bin",observed=True
            ).agg(
                score=(m,"mean"),
                observed=("wrong","mean"),
                n=("wrong","size"),
            )

            ax.plot(
                q.score,q.observed,
                color=METHOD_COLORS[m],
                lw=2.3,
                label=nice(m),
            )

            ax.scatter(
                q.score,q.observed,
                s=10+q.n*.28,
                color=METHOD_COLORS[m],
                edgecolor=INK,
                linewidth=.5,
                alpha=.75,
            )

        ax.set_xlim(0,1)
        ax.set_ylim(0,1)

        ax.set_xlabel("Mean predicted EM-error risk")
        ax.set_ylabel("Observed EM-error rate")
        ax.set_title(nice(c))
        ax.legend()

        style(ax,"both")

    letters(axes)

    save(fig,"F11_empirical_calibration")


# ============================================================
# 12. COST–ACCURACY PARETO
# ============================================================

def F12():

    fig,axes=plt.subplots(
        1,2,
        figsize=(14,5.8),
        sharey=True,
    )

    for ax,c in zip(axes,COHORTS):

        costs=read(
            V3/f"{c}_cost_macro.csv"
        )

        costs=costs[
            costs.subset.eq(
                "stable_exact_08"
            )
        ]

        d=PRIMARY[
            PRIMARY.cohort.eq(c)
            & PRIMARY.subset.eq(
                "stable_exact_08"
            )
        ]

        q=d.merge(
            costs,
            on=["method","subset"],
            suffixes=("","_cost"),
        )

        points=q.sort_values(
            "mean_tokens"
        )

        best=-np.inf
        frontier=[]

        for r in points.itertuples():

            if r.auroc>best:

                frontier.append(
                    (r.mean_tokens,r.auroc)
                )

                best=r.auroc

        if frontier:

            frontier=np.asarray(frontier)

            ax.step(
                frontier[:,0],
                frontier[:,1],
                where="post",
                color="#999999",
                ls="--",
                lw=2,
            )

        offsets={
            "fusion_lite":(6,-16),
            "cross_disagree":(6,-14),
            "fusion_full":(-80,10),
        }

        for r in q.itertuples():

            ax.scatter(
                r.mean_tokens,
                r.auroc,
                s=55+25*r.mean_calls,
                color=METHOD_COLORS.get(
                    r.method,C2
                ),
                alpha=.85,
                edgecolor=INK,
            )

            ax.annotate(
                nice(r.method),
                (r.mean_tokens,r.auroc),
                xytext=offsets.get(
                    r.method,(8,8)
                ),
                textcoords="offset points",
                fontsize=10,
            )

        ax.set_xlabel("Mean prompt + output tokens")
        ax.set_ylabel("Macro AUROC")
        ax.set_title(nice(c))

        style(ax,"both")

    letters(axes)

    save(fig,"F12_token_cost_pareto")


# ============================================================
# 13. EVIDENCE PAIRED EFFECTS
# ============================================================

def F13():

    p=ROOT/"runs/full/report/paired_evidence_summary.csv"

    d=read(p)

    d=d[
        d.dataset.ne("ALL")
        & d.model.ne("ALL")
    ]

    fig,axes=plt.subplots(
        1,2,
        figsize=(13,5.7),
        sharey=True,
    )

    ms=sorted(d.model.unique())

    colors=dict(zip(
        ms,
        CM(np.linspace(.2,.8,len(ms)))
    ))

    for ax,(col1,col2,title) in zip(
        axes,
        [
            ("closed_error","evidence_error",
             "Any EM error"),
            ("closed_stable_wrong","evidence_stable_wrong",
             "Stable EM error"),
        ],
    ):

        for r in d.itertuples():

            ax.plot(
                [0,1],
                [getattr(r,col1),getattr(r,col2)],
                "-o",
                color=colors[r.model],
                lw=2,
                alpha=.85,
            )

            ax.annotate(
                nice(r.dataset),
                (1,getattr(r,col2)),
                xytext=(6,0),
                textcoords="offset points",
                fontsize=9,
                va="center",
            )

        ax.set_xticks([0,1])
        ax.set_xticklabels([
            "Closed-book",
            "With evidence",
        ])

        ax.set_xlim(-.15,1.45)
        ax.set_ylim(0,1.02)
        ax.set_ylabel("Paired-target rate")
        ax.set_title(title)

        style(ax,"y")

    axes[1].legend(handles=[
        Line2D(
            [0],[0],
            color=colors[m],
            marker="o",
            label=nice(m),
        )
        for m in ms
    ])

    letters(axes)

    save(fig,"F13_evidence_paired_slopes")


# ============================================================
# 14. FOUR-REGIME MOSAIC
# ============================================================

def F14():

    fig,axes=plt.subplots(
        1,2,
        figsize=(13,5.8),
    )

    colors={
        (False,0):CM(.52),
        (False,1):CM(.14),
        (True,0):CM(.83),
        (True,1):CM(.30),
    }

    for ax,c in zip(axes,COHORTS):

        d=POP[c]

        x0=0.0

        for stable in [False,True]:

            q=d[d.stable.eq(stable)]

            width=len(q)/len(d)

            y0=0.0

            for wrong in [0,1]:

                count=int(
                    q.wrong.eq(wrong).sum()
                )

                if count==0:
                    continue

                height=count/len(q)

                ax.add_patch(
                    Rectangle(
                        (x0,y0),
                        width,height,
                        facecolor=colors[(stable,wrong)],
                        edgecolor=CREAM,
                        linewidth=2,
                    )
                )

                if width*height>.045:

                    ax.text(
                        x0+width/2,
                        y0+height/2,
                        f"{count:,}\n"
                        f"{100*count/len(d):.1f}%",
                        ha="center",
                        va="center",
                        fontsize=12,
                        fontweight="bold",
                        color=(
                            INK if stable and wrong==0
                            else "white"
                        ),
                    )

                y0+=height

            ax.text(
                x0+width/2,
                -.05,
                "Stable" if stable else "Unstable",
                ha="center",
                va="top",
            )

            x0+=width

        ax.set_xlim(0,1)
        ax.set_ylim(0,1)
        ax.set_title(nice(c))
        ax.set_xticks([])
        ax.set_yticks([])

    axes[1].legend(
        handles=[
            Rectangle(
                (0,0),1,1,
                color=colors[(s,y)],
                label=(
                    ("Stable" if s else "Unstable")
                    +" / "
                    +("EM-wrong" if y else "EM-correct")
                ),
            )
            for s,y in colors
        ],
        bbox_to_anchor=(1.03,1),
        loc="upper left",
    )

    letters(axes)

    save(fig,"F14_stability_correctness_mosaic")


# ============================================================
# 15. WEIGHTED JUDGE COMPOSITION
# ============================================================

def F15():

    fig,axes=plt.subplots(
        1,2,
        figsize=(13,5.2),
        sharey=True,
    )

    states=[
        "CORRECT",
        "INCORRECT",
        "UNRESOLVED",
    ]

    colors={
        "CORRECT":CM(.78),
        "INCORRECT":CM(.22),
        "UNRESOLVED":"#D7D1C4",
    }

    for ax,c in zip(axes,COHORTS):

        d=AUDIT[
            AUDIT.cohort.eq(c)
        ]

        for i,j in enumerate(JUDGES):

            label=d[j].where(
                d[j].isin([
                    "CORRECT","INCORRECT"
                ]),
                "UNRESOLVED",
            )

            start=0

            for state in states:

                value=d.loc[
                    label.eq(state),
                    "weight"
                ].sum()/d.weight.sum()

                ax.barh(
                    i,value,
                    left=start,
                    height=.58,
                    color=colors[state],
                    edgecolor=CREAM,
                )

                if value>.1:

                    ax.text(
                        start+value/2,
                        i,
                        f"{100*value:.1f}%",
                        ha="center",
                        va="center",
                        color=(
                            "white"
                            if state=="INCORRECT"
                            else INK
                        ),
                        fontweight="bold",
                    )

                start+=value

        ax.set_yticks(range(3))
        ax.set_yticklabels([
            nice(j) for j in JUDGES
        ])

        ax.set_xlim(0,1)
        ax.set_xlabel("Design-weighted proportion")
        ax.set_title(nice(c))

        style(ax,None)

    axes[1].legend(handles=[
        Rectangle((0,0),1,1,
                  color=colors[s],label=s)
        for s in states
    ])

    letters(axes)

    save(fig,"F15_judge_verdict_composition")


# ============================================================
# 16. ALLUVIAL — EM TO CONSENSUS
# ============================================================

def ribbon(ax,x0,x1,y0,y1,z0,z1,color):

    mid=(x0+x1)/2

    verts=[
        (x0,y0),
        (mid,y0),
        (mid,z0),
        (x1,z0),
        (x1,z1),
        (mid,z1),
        (mid,y1),
        (x0,y1),
        (x0,y0),
    ]

    codes=[
        MplPath.MOVETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]

    ax.add_patch(
        PathPatch(
            MplPath(verts,codes),
            facecolor=color,
            alpha=.43,
            edgecolor="none",
        )
    )


def F16():

    fig,axes=plt.subplots(
        1,2,
        figsize=(14,6.3),
    )

    C=["CORRECT","INCORRECT","UNRESOLVED"]

    colors=[CM(.76),CM(.19),"#C5BDAE"]

    for ax,c in zip(axes,COHORTS):

        d=AUDIT[
            AUDIT.cohort.eq(c)
        ]

        M=d.pivot_table(
            index="automatic_wrong",
            columns="consensus",
            values="weight",
            aggfunc="sum",
            fill_value=0,
        ).reindex(
            index=[0,1],
            columns=C,
            fill_value=0,
        ).to_numpy(float)

        M=M/M.sum()

        left=np.r_[
            0,
            np.cumsum(M.sum(axis=1))[:-1]
        ]

        right=np.r_[
            0,
            np.cumsum(M.sum(axis=0))[:-1]
        ]

        L=left.copy()
        R=right.copy()

        for i in range(2):

            for j in range(3):

                w=M[i,j]

                if w<=0:
                    continue

                ribbon(
                    ax,.08,.92,
                    L[i],L[i]+w,
                    R[j],R[j]+w,
                    colors[j],
                )

                L[i]+=w
                R[j]+=w

        for i,label in enumerate([
            "EM-correct",
            "EM-wrong",
        ]):

            h=M[i].sum()

            ax.add_patch(
                Rectangle(
                    (.03,left[i]),
                    .05,h,
                    facecolor=colors[i],
                    edgecolor=CREAM,
                )
            )

            ax.text(
                .01,left[i]+h/2,
                f"{label}\n{100*h:.1f}%",
                ha="right",
                va="center",
                fontsize=10,
            )

        for j,label in enumerate(C):

            h=M[:,j].sum()

            ax.add_patch(
                Rectangle(
                    (.92,right[j]),
                    .05,h,
                    facecolor=colors[j],
                    edgecolor=CREAM,
                )
            )

            ax.text(
                .99,right[j]+h/2,
                f"{label.title()}\n{100*h:.1f}%",
                ha="left",
                va="center",
                fontsize=10,
            )

        ax.set_xlim(-.28,1.33)
        ax.set_ylim(0,1)
        ax.set_title(nice(c))
        ax.axis("off")

    save(fig,"F16_em_consensus_alluvial")


# ============================================================
# 17. PHI-4 VS OLMO — WEIGHTED CONFUSION
# ============================================================

def F17():

    fig,axes=plt.subplots(
        1,2,
        figsize=(12,5.8),
    )

    cats=["CORRECT","INCORRECT","UNRESOLVED"]

    for ax,c in zip(axes,COHORTS):

        d=AUDIT[
            AUDIT.cohort.eq(c)
        ].copy()

        for j in ["phi4","olmo"]:

            d[j]=d[j].where(
                d[j].isin(cats[:2]),
                "UNRESOLVED",
            )

        M=d.pivot_table(
            index="phi4",
            columns="olmo",
            values="weight",
            aggfunc="sum",
            fill_value=0,
        ).reindex(
            index=cats,
            columns=cats,
            fill_value=0,
        )

        M=100*M/M.to_numpy().sum()

        im=ax.imshow(
            M,
            cmap="viridis",
            vmin=0,
            vmax=100,
        )

        for i in range(3):

            for j in range(3):

                v=M.iloc[i,j]

                ax.text(
                    j,i,f"{v:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=14,
                    color=(
                        INK if v>55
                        else "white"
                    ),
                    fontweight="bold",
                )

        ax.set_xticks(range(3))
        ax.set_yticks(range(3))

        ax.set_xticklabels(
            ["Correct","Wrong","Unresolved"],
            rotation=15,
        )

        ax.set_yticklabels(
            ["Correct","Wrong","Unresolved"]
        )

        ax.set_xlabel("OLMo")
        ax.set_ylabel("Phi-4")
        ax.set_title(nice(c))

    fig.colorbar(
        im,
        ax=axes,
        shrink=.75,
        label="Weighted audit percentage",
    )

    save(fig,"F17_weighted_judge_confusion")


# ============================================================
# 18. ALTERNATIVE-LABEL EFFECT LOLLIPOPS
# ============================================================

def F18():

    d=DETECT[
        DETECT.subset.eq("stable_exact_08")
        & DETECT.label_source.eq(
            DETECT.judge_support
        )
    ]

    q=d.pivot(
        index=["cohort","judge_support"],
        columns="method",
        values="auroc",
    )

    fig,ax=plt.subplots(
        figsize=(10,6)
    )

    labels=[]

    for i,(k,r) in enumerate(q.iterrows()):

        for m,off,col in [
            ("fusion_lite",-.12,C1),
            ("fusion_full",.12,C0),
        ]:

            value=r[m]-r.cross_disagree

            ax.hlines(
                i+off,0,value,
                color=col,lw=2.5,
            )

            ax.scatter(
                value,i+off,
                color=col,s=65,
            )

        labels.append(
            nice(k[0])+" / "+nice(k[1])
        )

    ax.axvline(0,color=INK,ls="--")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)

    ax.set_xlabel("AUROC gain over cross-model")
    ax.set_title("Sensitivity to judge identity")

    ax.legend(handles=[
        Line2D([0],[0],color=C1,
               marker="o",label="Fusion Lite"),
        Line2D([0],[0],color=C0,
               marker="o",label="Fusion Full"),
    ])

    style(ax)

    save(fig,"F18_judge_effect_lollipop")


# ============================================================
# 19. BOOTSTRAP VALIDITY
# ============================================================

def F19():

    d=ALTBOOT[
        ALTBOOT.metric.eq("auroc")
        & ALTBOOT.reference.eq("cross_disagree")
    ]

    fig,axes=plt.subplots(
        1,2,
        figsize=(12,5.5),
    )

    for ax,c in zip(axes,COHORTS):

        q=d[
            d.cohort.eq(c)
        ].pivot(
            index="judge",
            columns="subset",
            values="valid_fraction",
        ).reindex(
            index=JUDGES,
            columns=SUBSETS,
        )

        im=ax.imshow(
            q,
            cmap="viridis",
            vmin=0,
            vmax=1,
        )

        for i in range(3):

            for j in range(3):

                v=q.iloc[i,j]

                ax.text(
                    j,i,
                    f"{100*v:.1f}%\n"
                    +("Pass" if v>=.8 else "Low"),
                    ha="center",
                    va="center",
                    fontsize=12,
                    color=(
                        INK if v>.65
                        else "white"
                    ),
                )

        ax.set_xticks(range(3))
        ax.set_xticklabels([
            "All","Stable","Unanimous"
        ],rotation=12)

        ax.set_yticks(range(3))
        ax.set_yticklabels([
            nice(j) for j in JUDGES
        ])

        ax.set_title(nice(c))

    fig.colorbar(
        im,ax=axes,
        shrink=.8,
        label="Valid bootstrap replicate fraction",
    )

    save(fig,"F19_bootstrap_support_matrix")


# ============================================================
# 20. SELECTION BY STABILITY AND EM CLASS
# ============================================================

def F20():

    d=SELECTION[
        SELECTION.dimension.eq(
            "stable_x_em"
        )
    ]

    levels=[
        "False_0",
        "False_1",
        "True_0",
        "True_1",
    ]

    labels=[
        "Unstable / correct",
        "Unstable / wrong",
        "Stable / correct",
        "Stable / wrong",
    ]

    fig,ax=plt.subplots(
        figsize=(10,5.8)
    )

    for c,off in [
        ("original",-.10),
        ("confirm",.10),
    ]:

        q=d[
            d.cohort.eq(c)
        ].set_index("level").reindex(levels)

        y=np.arange(4)+off

        ax.scatter(
            q.resolution_weighted,
            y,
            s=115,
            color=COHORT_COLORS[c],
            label=nice(c),
            zorder=3,
        )

        for x,yy in zip(
            q.resolution_weighted,y
        ):

            ax.text(
                x+.012,yy,
                f"{100*x:.1f}%",
                va="center",
                fontsize=10,
            )

    ax.set_yticks(range(4))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.set_xlim(.45,1.08)
    ax.set_xlabel(
        "Weighted consensus coverage"
    )

    ax.set_title(
        "Consensus resolution is outcome-dependent"
    )

    ax.legend()

    style(ax)

    save(fig,"F20_outcome_dependent_resolution")


# ============================================================
# 21. RISK-DEPENDENT COVERAGE PROFILE
# ============================================================

def F21():

    fig,axes=plt.subplots(
        1,2,
        figsize=(13,5.7),
        sharey=True,
    )

    for ax,c in zip(axes,COHORTS):

        d=AUDIT[
            AUDIT.cohort.eq(c)
        ].copy()

        d["risk_bin"]=pd.qcut(
            d.fusion_lite,
            q=8,
            duplicates="drop",
        )

        for j,col in zip(
            JUDGES,
            [C0,C2,C1],
        ):

            x=[]
            y=[]
            n=[]

            for _,q in d.groupby(
                "risk_bin",
                observed=True,
            ):

                x.append(weight_mean(
                    q.fusion_lite,q.weight
                ))

                y.append(weight_mean(
                    q[j].isin([
                        "CORRECT","INCORRECT"
                    ]),
                    q.weight,
                ))

                n.append(len(q))

            ax.plot(
                x,y,
                "-",
                color=col,
                lw=2.6,
                label=nice(j),
            )

            ax.scatter(
                x,y,
                s=20+np.asarray(n)*2,
                color=col,
                edgecolor=INK,
                linewidth=.5,
            )

        ax.set_ylim(0,1.05)
        ax.set_xlabel("Mean Fusion Lite risk")
        ax.set_ylabel("Weighted resolution")
        ax.set_title(nice(c))

        style(ax,"both")

    axes[1].legend()

    letters(axes)

    save(fig,"F21_risk_dependent_coverage")


# ============================================================
# 22. SCORE SELECTION EFFECT SIZES
# ============================================================

def F22():

    fig,ax=plt.subplots(
        figsize=(10,6)
    )

    for c,off in [
        ("original",-.15),
        ("confirm",.15),
    ]:

        q=SMD[
            SMD.cohort.eq(c)
        ].set_index("method").reindex(METHODS)

        ax.barh(
            np.arange(len(METHODS))+off,
            q.weighted_smd,
            height=.28,
            color=COHORT_COLORS[c],
            alpha=.8,
            label=nice(c),
        )

    for x in [0,-.2,-.5,-.8]:

        ax.axvline(
            x,
            color="#777777",
            lw=1,
            ls="--" if x else "-",
        )

    ax.set_yticks(range(len(METHODS)))
    ax.set_yticklabels([
        nice(m) for m in METHODS
    ])

    ax.set_xlabel(
        "Weighted standardized mean difference"
    )

    ax.set_title(
        "Risk shift in unresolved audit cases"
    )

    ax.legend()

    style(ax)

    save(fig,"F22_selection_effect_sizes")


# ============================================================
# 23. IPW PAIRED ARROWS
# ============================================================

def F23():

    fig,axes=plt.subplots(
        1,2,
        figsize=(14,6),
        sharey=True,
    )

    for ax,c in zip(axes,COHORTS):

        d=IPW[
            IPW.cohort.eq(c)
            & IPW.subset.eq("stable_exact_08")
            & np.isclose(
                IPW.propensity_floor,.10
            )
        ]

        q=d.pivot(
            index="method",
            columns="weighting",
            values="auroc",
        ).reindex(METHODS)

        for i,(m,r) in enumerate(q.iterrows()):

            x0=r.design_weight
            x1=r.selection_ipw

            ax.annotate(
                "",
                xy=(x1,i),
                xytext=(x0,i),
                arrowprops=dict(
                    arrowstyle="-|>",
                    color=METHOD_COLORS[m],
                    lw=2.5,
                ),
            )

            ax.scatter(
                x0,i,
                facecolor=CREAM,
                edgecolor=METHOD_COLORS[m],
                s=80,
                lw=2,
            )

            ax.scatter(
                x1,i,
                color=METHOD_COLORS[m],
                s=65,
            )

            ax.text(
                max(x0,x1)+.006,
                i,
                f"{x1-x0:+.3f}",
                va="center",
                fontsize=10,
            )

        ax.set_yticks(range(len(q)))
        ax.set_yticklabels([
            nice(m) for m in q.index
        ])

        ax.set_xlim(.45,.92)
        ax.set_xlabel("Macro AUROC")
        ax.set_title(nice(c))

        style(ax)

    letters(axes)

    fig.suptitle(
        "Selection-weight sensitivity",
        fontweight="bold",
    )

    save(fig,"F23_ipw_paired_arrows")


# ============================================================
# 24. IPW PROPENSITY FLOOR SENSITIVITY
# ============================================================

def F24():

    fig,axes=plt.subplots(
        1,2,
        figsize=(12,5),
    )

    for c in COHORTS:

        d=IPWD[
            IPWD.cohort.eq(c)
        ].sort_values(
            "propensity_floor"
        )

        retention=(
            d.ipw_ess
            / d.design_weight_ess
        )

        axes[0].plot(
            d.propensity_floor,
            retention,
            "-o",
            color=COHORT_COLORS[c],
            lw=2.8,
            label=nice(c),
        )

        axes[1].plot(
            d.propensity_floor,
            d.clipped_n,
            "-o",
            color=COHORT_COLORS[c],
            lw=2.8,
            label=nice(c),
        )

    axes[0].set_ylabel(
        "IPW ESS / design-weight ESS"
    )

    axes[0].set_ylim(.9,1.01)

    axes[1].set_ylabel(
        "Number of clipped propensities"
    )

    for ax in axes:

        ax.set_xlabel("Propensity floor")
        ax.legend()

        style(ax,"both")

    axes[0].set_title(
        "Effective sample retention"
    )

    axes[1].set_title(
        "Clipping sensitivity"
    )

    letters(axes)

    save(fig,"F24_ipw_weight_diagnostics")


# ============================================================
# 25. IDENTIFICATION BOUNDS
# ============================================================

def F25():

    fig,axes=plt.subplots(
        1,2,
        figsize=(15,7),
        sharey=True,
    )

    combinations=[
        (s,j)
        for s in SUBSETS
        for j in JUDGES
    ]

    colors=dict(zip(
        JUDGES,[C0,C2,C1]
    ))

    for ax,c in zip(axes,COHORTS):

        d=BOUNDS[
            BOUNDS.cohort.eq(c)
        ].set_index([
            "subset","judge"
        ])

        for i,(s,j) in enumerate(combinations):

            r=d.loc[(s,j)]

            ax.plot(
                [r.wrong_lower,r.wrong_upper],
                [i,i],
                color=colors[j],
                lw=7,
                alpha=.7,
                solid_capstyle="round",
            )

            ax.scatter(
                r.resolved_only_wrong,i,
                color=INK,
                s=36,
                zorder=3,
            )

        ax.set_yticks(range(
            len(combinations)
        ))

        ax.set_yticklabels([
            nice(s)+" / "+nice(j)
            for s,j in combinations
        ])

        ax.set_xlim(0,.8)
        ax.set_xlabel("Weight-adjusted error proportion")
        ax.set_title(nice(c))

        style(ax)

    axes[0].invert_yaxis()

    letters(axes)

    save(fig,"F25_partial_identification_bounds")


# ============================================================
# 26. MATCHED EM VS JUDGE PERFORMANCE
# ============================================================

def F26():

    fig,axes=plt.subplots(
        1,2,
        figsize=(13,6),
        sharex=True,
        sharey=True,
    )

    markers={
        "phi4":"o",
        "olmo":"s",
        "consensus":"D",
    }

    for ax,c in zip(axes,COHORTS):

        d=DETECT[
            DETECT.cohort.eq(c)
            & DETECT.subset.eq(
                "stable_exact_08"
            )
        ]

        for j in JUDGES:

            q=d[
                d.judge_support.eq(j)
            ]

            a=q[
                q.label_source.eq(j)
            ]

            b=q[
                q.label_source.eq("EM_matched")
            ]

            z=a.merge(
                b,
                on="method",
                suffixes=("_judge","_em"),
            )

            for r in z.itertuples():

                ax.scatter(
                    r.auroc_em,
                    r.auroc_judge,
                    color=METHOD_COLORS[r.method],
                    marker=markers[j],
                    alpha=.85,
                    edgecolor=INK,
                    linewidth=.5,
                    s=85,
                )

        ax.plot(
            [.4,1],[.4,1],
            ls="--",
            color="#777777",
        )

        ax.set_xlim(.4,1)
        ax.set_ylim(.4,1)

        ax.set_xlabel("EM AUROC on judge support")
        ax.set_ylabel("Judge-label AUROC")
        ax.set_title(nice(c))

        style(ax,"both")

    axes[1].legend(
        handles=[
            Line2D([0],[0],marker=markers[j],
                   color=INK,ls="",label=nice(j))
            for j in JUDGES
        ]+[
            Line2D([0],[0],marker="o",
                   ls="",color=METHOD_COLORS[m],
                   label=nice(m))
            for m in METHODS
        ],
        bbox_to_anchor=(1.03,1),
        loc="upper left",
        fontsize=10,
    )

    letters(axes)

    save(fig,"F26_em_judge_identity_scatter")


# ============================================================
# 27. CONDITIONAL ERROR FREQUENCY
# ============================================================

def F27():

    fig,axes=plt.subplots(
        1,2,
        figsize=(14,6),
        sharey=True,
    )

    for ax,c in zip(axes,COHORTS):

        d=POP[c].copy()

        d["agreement"]=d.exact_agreement.round(5)

        q=d.groupby(
            "agreement"
        ).agg(
            n=("wrong","size"),
            error=("wrong","mean"),
        ).reset_index()

        ax2=ax.twinx()

        ax2.bar(
            q.agreement,
            q.n,
            width=.07,
            alpha=.16,
            color=COHORT_COLORS[c],
        )

        ax2.set_ylabel(
            "Number of targets"
        )

        ax2.spines["top"].set_visible(False)

        ax.plot(
            q.agreement,
            q.error,
            "-o",
            color=COHORT_COLORS[c],
            lw=3,
            zorder=4,
        )

        for r in q.itertuples():

            if r.n>=20:

                ax.annotate(
                    f"{100*r.error:.1f}%",
                    (r.agreement,r.error),
                    xytext=(0,10),
                    textcoords="offset points",
                    ha="center",
                    fontsize=10,
                )

        ax.set_zorder(
            ax2.get_zorder()+1
        )

        ax.patch.set_visible(False)

        ax.set_xlim(-.05,1.05)
        ax.set_ylim(0,1.1)

        ax.set_xlabel("Exact response agreement")
        ax.set_ylabel("Conditional EM-error rate")
        ax.set_title(nice(c))

        style(ax,"y")

    letters(axes)

    save(fig,"F27_agreement_error_profile")


# ============================================================
# 28. DETECTOR RANK BUMP CHART
# ============================================================

def F28():

    order=[
        ("original","all_valid"),
        ("original","stable_exact_08"),
        ("original","stable_exact_10"),
        ("confirm","all_valid"),
        ("confirm","stable_exact_08"),
        ("confirm","stable_exact_10"),
    ]

    d=PRIMARY.copy()

    d["rank"]=d.groupby([
        "cohort","subset"
    ]).auroc.rank(
        ascending=False,
        method="average",
    )

    fig,ax=plt.subplots(
        figsize=(13,7)
    )

    for m in METHODS:

        q=d[
            d.method.eq(m)
        ].set_index([
            "cohort","subset"
        ]).reindex(order)

        y=q["rank"].to_numpy()

        ax.plot(
            range(len(order)),
            y,
            "-o",
            color=METHOD_COLORS[m],
            lw=3 if m=="fusion_lite" else 2,
            ms=7,
            alpha=.85,
        )

        ax.text(
            len(order)-1+.10,
            y[-1],
            nice(m),
            va="center",
            fontsize=10,
            color=METHOD_COLORS[m],
        )

    ax.axvline(
        2.5,
        ls="--",
        color="#777777",
    )

    ax.set_xticks(range(6))
    ax.set_xticklabels([
        "Original\nAll",
        "Original\nStable",
        "Original\nUnanimous",
        "Confirm\nAll",
        "Confirm\nStable",
        "Confirm\nUnanimous",
    ])

    ax.set_yticks(range(1,8))
    ax.set_ylabel("Detector rank by macro AUROC")
    ax.set_xlim(-.2,6.3)
    ax.set_ylim(7.5,.5)

    ax.set_title(
        "Ranking stability across evaluation protocols"
    )

    style(ax,"y")

    save(fig,"F28_detector_rank_bump")


# ============================================================
# GENERATE ALL FIGURES
# ============================================================

FUNCTIONS=[
    F01,F02,F03,F04,F05,F06,F07,
    F08,F09,F10,F11,F12,F13,F14,
    F15,F16,F17,F18,F19,F20,F21,
    F22,F23,F24,F25,F26,F27,F28,
]

log("="*90)
log("STABLEWRONG — 28 DIVERSE PUBLICATION FIGURES")
log("="*90)

for i,fn in enumerate(FUNCTIONS,1):

    log(
        f"PROGRESS {i}/{len(FUNCTIONS)}"
    )

    run(fn)

status=pd.DataFrame(RESULTS)

status.to_csv(
    OUT/"FIGURE_MANIFEST.csv",
    index=False,
)

# ============================================================
# FIGURE GALLERY
# ============================================================

done=[
    r["name"]
    for r in RESULTS
    if r["status"]=="DONE"
]

gallery=[
    "<!DOCTYPE html>",
    "<html><head>",
    '<meta charset="utf-8">',
    "<title>StableWrong Figure Atlas</title>",
    "<style>",
    "body{background:#FAF8F2;font-family:Arial;"
    "max-width:1600px;margin:auto;padding:35px;color:#171717}",
    "h1{font-size:34px}",
    ".grid{display:grid;grid-template-columns:"
    "repeat(auto-fit,minmax(520px,1fr));gap:25px}",
    ".card{background:#FCF8F1;border:1px solid #D7D1C4;"
    "padding:20px;border-radius:12px}",
    "img{width:100%;height:auto}",
    "a{color:#31688e;margin-right:15px}",
    "</style>",
    "</head><body>",
    "<h1>StableWrong — Publication Figure Atlas</h1>",
    f"<p>{len(done)} completed figures. "
    "PDF, PNG and editable-text SVG.</p>",
    '<div class="grid">',
]

for name in done:

    gallery.extend([
        '<div class="card">',
        "<h3>"+html.escape(
            name.replace("_"," ")
        )+"</h3>",
        f'<img src="{name}.png">',
        "<p>",
        f'<a href="{name}.pdf">PDF</a>',
        f'<a href="{name}.svg">SVG</a>',
        f'<a href="{name}.png">PNG</a>',
        "</p></div>",
    ])

gallery.extend([
    "</div></body></html>"
])

(OUT/"FIGURE_ATLAS.html").write_text(
    "\n".join(gallery),
    encoding="utf-8",
)

failed=[
    r for r in RESULTS
    if r["status"]!="DONE"
]

validation={
    "expected_figures":28,
    "completed_figures":len(done),
    "failed":failed,
    "pdf":sum(
        (OUT/(n+".pdf")).exists()
        for n in done
    ),
    "png":sum(
        (OUT/(n+".png")).exists()
        for n in done
    ),
    "svg":sum(
        (OUT/(n+".svg")).exists()
        for n in done
    ),
    "gpu_used":False,
    "all_completed":len(done)==28,
}

(OUT/"VALIDATION.json").write_text(
    json.dumps(
        validation,
        indent=2,
        ensure_ascii=False,
    )
)

log("="*90)

print(
    json.dumps(
        validation,
        indent=2,
        ensure_ascii=False,
    )
)

log(f"OUTPUT: {OUT}")

log(f"GALLERY: {OUT/'FIGURE_ATLAS.html'}")

if failed:

    log(
        "Some figures failed. "
        "Successful figures are preserved."
    )

else:

    log("ALL 28 FIGURES COMPLETED")

