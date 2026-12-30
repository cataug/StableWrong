#!/usr/bin/env python3

from pathlib import Path
from datetime import datetime
import hashlib
import itertools
import json
import os
import warnings

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    cohen_kappa_score,
    brier_score_loss,
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.lines import Line2D

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
)

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path.cwd()

SRC = ROOT / "STATS/V3"
OUT = ROOT / "STATS/V4_FINAL"
FIG = ROOT / "FIGURES/V4_FINAL"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

READY = OUT / "FINAL_READY.json"

# Prevent an old READY marker from representing a new attempt.
if READY.exists():
    READY.rename(
        OUT / (
            "FINAL_READY.previous."
            + datetime.now().strftime("%Y%m%d_%H%M%S")
            + ".json"
        )
    )

REPS = int(os.environ.get("SW_BOOTSTRAP", "2000"))

assert REPS >= 1000

SEED = 20271230

G = ["dataset", "model", "condition"]

METHODS = [
    "fusion_lite",
    "fusion_full",
    "cross_disagree",
    "target_nll",
    "target_token_entropy",
    "exact_disagree",
    "discrete_entropy",
]

BASELINES = [
    "fusion_full",
    "cross_disagree",
    "target_nll",
    "target_token_entropy",
    "exact_disagree",
    "discrete_entropy",
]

SUBSETS = [
    "all_valid",
    "stable_exact_08",
    "stable_exact_10",
]

JUDGES = [
    "phi4",
    "olmo",
    "consensus",
]

COHORTS = ["original", "confirm"]

BINARY = ["CORRECT", "INCORRECT"]

LABELS = {
    "fusion_lite": "Fusion Lite",
    "fusion_full": "Fusion Full",
    "cross_disagree": "Cross-model",
    "target_nll": "Target NLL",
    "target_token_entropy": "Token entropy",
    "exact_disagree": "Exact disagreement",
    "discrete_entropy": "Discrete entropy",
    "phi4": "Phi-4",
    "olmo": "OLMo",
    "consensus": "Consensus",
    "original": "Original",
    "confirm": "Confirmatory",
    "all_valid": "All valid",
    "stable_exact_08": "Stable >= 80%",
    "stable_exact_10": "Unanimous",
}

EXPECTED = {
    "original": {
        "population": 4282,
        "audit": 511,
        "resolved": 407,
    },
    "confirm": {
        "population": 2381,
        "audit": 253,
        "resolved": 190,
    },
}

CREAM = "#FAF8F2"
PANEL = "#FCF8F1"
VIRIDIS = plt.get_cmap("viridis")

COLORS = {
    "original": VIRIDIS(0.26),
    "confirm": VIRIDIS(0.72),
    "phi4": VIRIDIS(0.22),
    "olmo": VIRIDIS(0.53),
    "consensus": VIRIDIS(0.83),
}

plt.rcParams.update({
    "figure.facecolor": CREAM,
    "axes.facecolor": PANEL,
    "savefig.facecolor": CREAM,
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#222222",
    "axes.linewidth": 1.1,
    "axes.labelcolor": "#111111",
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    "legend.fontsize": 11,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 130,
})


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


def section(title):

    print("\n" + "=" * 100, flush=True)
    log(title)
    print("=" * 100, flush=True)


def require(ok, msg):

    if not bool(ok):
        raise RuntimeError(msg)


def read_csv(path):

    return pd.read_csv(
        path,
        low_memory=False,
        keep_default_na=False,
        na_values=[""],
    )


def write_table(name, rows):

    d = (
        rows.copy()
        if isinstance(rows, pd.DataFrame)
        else pd.DataFrame(rows)
    )

    p = OUT / name
    tmp = p.with_suffix(p.suffix + ".tmp")

    d.to_csv(tmp, index=False)
    tmp.replace(p)

    log(
        f"[TABLE] {name}: "
        f"{len(d):,} rows"
    )

    return d


def write_json(name, data):

    p = OUT / name
    tmp = p.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )

    tmp.replace(p)


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:
            b = f.read(1024 * 1024)

            if not b:
                break

            h.update(b)

    return h.hexdigest()


def mean_finite(x):

    a = np.asarray(x, dtype=float)

    a = a[np.isfinite(a)]

    return (
        float(a.mean())
        if len(a)
        else np.nan
    )


def ratio(a, b):

    return (
        float(a / b)
        if b > 0
        else np.nan
    )


def wmean(x, w):

    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)

    valid = (
        np.isfinite(x)
        & np.isfinite(w)
        & (w > 0)
    )

    x = x[valid]
    w = w[valid]

    return ratio(
        np.sum(x * w),
        w.sum(),
    )


def ess(w):

    w = np.asarray(w, dtype=float)

    return ratio(
        w.sum() ** 2,
        np.square(w).sum(),
    )


def stable_bool(x):

    z = (
        x.astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "false": False,
            "1": True,
            "0": False,
            "1.0": True,
            "0.0": False,
        })
    )

    require(
        z.notna().all(),
        "Cannot parse stable column",
    )

    return z.astype(bool)


def complete(d):

    x = d[METHODS].to_numpy(float)

    return d.loc[
        np.isfinite(x).all(axis=1)
    ].copy()


def subset(d, name):

    if name == "all_valid":
        return d.copy()

    if name == "stable_exact_08":

        return d[
            d.exact_agreement >= 0.8 - 1e-10
        ].copy()

    if name == "stable_exact_10":

        return d[
            d.exact_agreement >= 1.0 - 1e-10
        ].copy()

    raise ValueError(name)


def savefig(fig, name):

    fig.savefig(
        FIG / f"{name}.pdf",
        bbox_inches="tight",
        facecolor=CREAM,
    )

    fig.savefig(
        FIG / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
        facecolor=CREAM,
    )

    plt.close(fig)

    log(f"[FIGURE] {name}.pdf / png")


def pretty(x):

    return LABELS.get(x, x)


def finish_axis(ax):

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(
        axis="x",
        alpha=0.15,
        color="#777777",
    )

    ax.set_axisbelow(True)


# ============================================================
# 00. INPUT INTEGRITY
# ============================================================

section("00. INPUT INTEGRITY")

input_names = [
    "CPU_READY.json",
    "CONFIRM_READY.json",
    "AUDIT_READY.json",
    "frozen_policy.json",
    "audit_judgments_joined_PRIVATE.csv",
    "audit_detection_resolved_cells.csv",
    "audit_detection_resolved_macro.csv",
    "original_predictions.csv",
    "confirm_predictions.csv",
    "original_detection_macro.csv",
    "confirm_detection_macro.csv",
]

manifest = {}

for name in input_names:

    p = SRC / name

    require(
        p.exists(),
        f"Missing required file: {p}",
    )

    manifest[name] = sha256(p)

    log(
        f"[INPUT] {name} | "
        f"{p.stat().st_size / 1024:.1f} KB"
    )

policy = json.loads(
    (SRC / "frozen_policy.json").read_text()
)

require(
    not policy.get("mock", True),
    "Mock policy is forbidden",
)

require(
    len(policy["cells"]) == 18,
    "Unexpected number of frozen calibration cells",
)

write_json("INPUT_SHA256.json", manifest)

raw_audit = read_csv(
    SRC / "audit_judgments_joined_PRIVATE.csv"
)

require(
    len(raw_audit) == 764,
    f"Expected 764 audit targets, got {len(raw_audit)}",
)

require(
    not raw_audit.audit_id.duplicated().any(),
    "Duplicated audit IDs",
)

expected_cols = [
    "audit_id",
    "target_id",
    "item_id",
    "group_id",
    "dataset",
    "model",
    "condition",
    "stable",
    "automatic_wrong",
    "population_n",
    "sample_n",
    "weight",
    "cohort",
] + JUDGES

missing = set(expected_cols) - set(raw_audit.columns)

require(
    not missing,
    f"Missing audit fields: {sorted(missing)}",
)

raw_audit["stable"] = stable_bool(
    raw_audit["stable"]
)

for col in [
    "population_n",
    "sample_n",
    "automatic_wrong",
    "weight",
]:

    raw_audit[col] = pd.to_numeric(
        raw_audit[col],
        errors="raise",
    )

for col in JUDGES:

    raw_audit[col] = (
        raw_audit[col]
        .fillna("INVALID")
        .astype(str)
        .str.strip()
        .str.upper()
    )

require(
    set(raw_audit.automatic_wrong.unique())
    <= {0, 1},
    "Non-binary EM labels",
)

require(
    (
        raw_audit.weight > 0
    ).all(),
    "Non-positive audit weights",
)

require(
    np.allclose(
        raw_audit.weight,
        raw_audit.population_n
        / raw_audit.sample_n,
        atol=1e-10,
        rtol=0,
    ),
    "Sampling weights do not match population_n / sample_n",
)

cons_expected = np.where(
    raw_audit.phi4.eq("CORRECT")
    & raw_audit.olmo.eq("CORRECT"),
    "CORRECT",
    np.where(
        raw_audit.phi4.eq("INCORRECT")
        & raw_audit.olmo.eq("INCORRECT"),
        "INCORRECT",
        "UNRESOLVED",
    ),
)

require(
    np.array_equal(
        cons_expected,
        raw_audit.consensus.to_numpy(),
    ),
    "Stored consensus differs from strict two-judge consensus",
)

log("Frozen policy verified")
log("Audit weights verified")
log("Strict consensus verified")


# ============================================================
# 01. VERIFIED JOIN
# ============================================================

section("01. VERIFIED JOIN WITH FROZEN PREDICTIONS")

audit_parts = []
populations = {}

for cohort in COHORTS:

    p = read_csv(
        SRC / f"{cohort}_predictions.csv"
    )

    needed = [
        "target_id",
        "item_id",
        "group_id",
        "dataset",
        "model",
        "condition",
        "wrong",
        "exact_agreement",
    ] + METHODS

    missing = set(needed) - set(p.columns)

    require(
        not missing,
        f"{cohort}: missing prediction fields {missing}",
    )

    if "scope" in p:

        require(
            set(p.scope) == {"direct@0.7"},
            f"Unexpected scopes in {cohort}",
        )

    require(
        len(p) == EXPECTED[cohort]["population"],
        f"{cohort}: unexpected population size {len(p)}",
    )

    require(
        not p.target_id.duplicated().any(),
        f"{cohort}: duplicated target_id",
    )

    for col in METHODS + [
        "wrong",
        "exact_agreement",
    ]:

        p[col] = pd.to_numeric(
            p[col],
            errors="raise",
        )

    require(
        set(p.wrong.unique()) <= {0, 1},
        f"{cohort}: invalid prediction labels",
    )

    require(
        p.exact_agreement.between(
            0, 1
        ).all(),
        f"{cohort}: invalid agreement values",
    )

    p["cohort"] = cohort

    p["_stable"] = (
        p.exact_agreement >= 0.8 - 1e-10
    )

    populations[cohort] = p

    a = raw_audit[
        raw_audit.cohort == cohort
    ].copy()

    require(
        len(a) == EXPECTED[cohort]["audit"],
        f"{cohort}: audit size changed",
    )

    require(
        not a.target_id.duplicated().any(),
        f"{cohort}: duplicated audited target",
    )

    # Verify original sampling strata against the population.
    pg = (
        p.groupby(
            G + ["_stable", "wrong"],
            dropna=False,
        )
        .size()
        .to_dict()
    )

    ag = G + [
        "stable",
        "automatic_wrong",
    ]

    for k, z in a.groupby(ag):

        require(
            z.sample_n.nunique() == 1,
            f"Invalid sample_n: {k}",
        )

        require(
            z.population_n.nunique() == 1,
            f"Invalid population_n: {k}",
        )

        require(
            len(z) == int(z.sample_n.iloc[0]),
            f"Audit stratum sample mismatch: {k}",
        )

        require(
            pg.get(k, 0)
            == int(z.population_n.iloc[0]),
            f"Audit stratum population mismatch: {k}",
        )

    require(
        np.isclose(
            a.weight.sum(),
            len(p),
            atol=1e-7,
        ),
        f"{cohort}: population weights do not sum to N",
    )

    z = a.merge(
        p[needed],
        on="target_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_pred"),
        indicator=True,
    )

    require(
        z._merge.eq("both").all(),
        f"{cohort}: unmatched targets",
    )

    z = z.drop(columns="_merge")

    for col in ["item_id", "group_id"] + G:

        require(
            z[col].eq(z[col + "_pred"]).all(),
            f"{cohort}: identity mismatch in {col}",
        )

        z = z.drop(columns=col + "_pred")

    require(
        z.automatic_wrong.eq(z.wrong).all(),
        f"{cohort}: EM labels changed",
    )

    require(
        z.stable.eq(
            z.exact_agreement >= 0.8 - 1e-10
        ).all(),
        f"{cohort}: stable labels changed",
    )

    resolved = z.consensus.isin(BINARY)

    require(
        resolved.sum()
        == EXPECTED[cohort]["resolved"],
        f"{cohort}: consensus count changed",
    )

    z["cluster"] = (
        z.dataset.astype(str)
        + "|"
        + z.group_id.astype(str)
    )

    audit_parts.append(z)

    log(
        f"{cohort}: "
        f"{len(z)}/{len(a)} matched | "
        f"population={len(p)} | "
        f"resolved={resolved.sum()} | "
        f"weight sum={z.weight.sum():.3f}"
    )

audit = pd.concat(
    audit_parts,
    ignore_index=True,
)

write_table(
    "audit_verified_PRIVATE.csv",
    audit,
)

log("All identity and label checks passed")


# ============================================================
# METRIC FUNCTIONS
# ============================================================

def get_metrics(y, score, weight):

    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    weight = np.asarray(weight, dtype=float)

    require(
        np.isfinite(score).all(),
        "Non-finite score in metric input",
    )

    if len(y) == 0 or len(np.unique(y)) < 2:

        return {
            "auroc": np.nan,
            "ap": np.nan,
        }

    return {
        "auroc": float(
            roc_auc_score(
                y,
                score,
                sample_weight=weight,
            )
        ),
        "ap": float(
            average_precision_score(
                y,
                score,
                sample_weight=weight,
            )
        ),
    }


def macro_table(d, keys):

    return (
        d.groupby(keys, dropna=False)
        .agg(
            cells=("n", "size"),
            n_total=("n", "sum"),
            auroc=("auroc", "mean"),
            auroc_cells=("auroc", "count"),
            ap=("ap", "mean"),
            ap_cells=("ap", "count"),
        )
        .reset_index()
    )


def reproduce_table(
    actual,
    reference,
    keys,
    fields,
    name,
):

    z = actual.merge(
        reference,
        on=keys,
        how="outer",
        suffixes=("_new", "_v3"),
        validate="one_to_one",
        indicator=True,
    )

    passed = z._merge.eq("both").all()

    for field in fields:

        x = z[field + "_new"].to_numpy(float)
        y = z[field + "_v3"].to_numpy(float)

        z[field + "_abs_delta"] = np.abs(x - y)

        good = np.isclose(
            x,
            y,
            atol=1e-8,
            rtol=0,
            equal_nan=True,
        )

        z[field + "_pass"] = good

        passed &= bool(good.all())

        finite = np.abs(x - y)

        finite = finite[
            np.isfinite(finite)
        ]

        log(
            f"{name} / {field}: "
            f"max delta="
            f"{finite.max() if len(finite) else np.nan:.12g}"
        )

    write_table(name + ".csv", z)

    require(
        passed,
        f"{name}: reproduction failed; "
        "inspect diagnostic CSV before continuing",
    )

    log(f"{name}: PASS")


# ============================================================
# 02. REPRODUCE ORIGINAL AND CONFIRMATORY PRIMARY METRICS
# ============================================================

section("02. REPRODUCE V3 PRIMARY DETECTION")

for cohort in COHORTS:

    rows = []

    for k, z in populations[cohort].groupby(G):

        for sub in SUBSETS:

            q = complete(
                subset(z, sub)
            )

            y = q.wrong.to_numpy(int)

            w = np.ones(len(q))

            for method in METHODS:

                rows.append({
                    **dict(zip(G, k)),
                    "subset": sub,
                    "method": method,
                    "n": len(q),
                    **get_metrics(
                        y,
                        q[method],
                        w,
                    ),
                })

    cells = pd.DataFrame(rows)

    macro = macro_table(
        cells,
        ["subset", "method"],
    )

    write_table(
        f"primary_{cohort}_reproduced.csv",
        macro,
    )

    reference = read_csv(
        SRC / f"{cohort}_detection_macro.csv"
    )

    reproduce_table(
        macro,
        reference,
        ["subset", "method"],
        [
            "n_total",
            "auroc",
            "auroc_cells",
            "ap",
            "ap_cells",
        ],
        f"VALIDATION_primary_{cohort}",
    )


# ============================================================
# 03. EXACT V3 AUDIT REPRODUCTION
# ============================================================

section("03. EXACT V3 AUDIT REPRODUCTION")

audit_v3_rows = []

for cohort in COHORTS:

    a = audit[audit.cohort == cohort]

    for k, z in a.groupby(G):

        for sub in [
            "all_valid",
            "stable_exact_08",
        ]:

            q = subset(z, sub)

            q = q[
                q.consensus.isin(BINARY)
            ]

            # Critical: precisely the common-method support
            # used in sw_final/main.py V3 audit_analysis().
            q = complete(q)

            y = q.consensus.eq(
                "INCORRECT"
            ).to_numpy(int)

            w = q.weight.to_numpy(float)

            for method in METHODS:

                audit_v3_rows.append({
                    "cohort": cohort,
                    **dict(zip(G, k)),
                    "subset": sub,
                    "method": method,
                    "n": len(q),
                    "population_resolved_weight": float(
                        w.sum()
                    ),
                    **get_metrics(
                        y,
                        q[method],
                        w,
                    ),
                })

audit_cells = pd.DataFrame(audit_v3_rows)

audit_macro = macro_table(
    audit_cells,
    [
        "cohort",
        "subset",
        "method",
    ],
)

write_table(
    "E24_V3_cells_reproduced.csv",
    audit_cells,
)

write_table(
    "E24_V3_macro_reproduced.csv",
    audit_macro,
)

reproduce_table(
    audit_cells,
    read_csv(
        SRC / "audit_detection_resolved_cells.csv"
    ),
    [
        "cohort",
        *G,
        "subset",
        "method",
    ],
    [
        "n",
        "population_resolved_weight",
        "auroc",
        "ap",
    ],
    "VALIDATION_audit_cells",
)

reproduce_table(
    audit_macro,
    read_csv(
        SRC / "audit_detection_resolved_macro.csv"
    ),
    [
        "cohort",
        "subset",
        "method",
    ],
    [
        "n_total",
        "auroc",
        "auroc_cells",
        "ap",
        "ap_cells",
    ],
    "VALIDATION_audit_macro",
)

log(
    "ALL V3 REPRODUCTION GATES PASSED"
)


# ============================================================
# E24. JUDGE-SPECIFIC ROBUSTNESS
# ============================================================

section("E24. JUDGE-SPECIFIC ROBUSTNESS")

detection = []
coverage = []
reliability = []
bounds = []

for cohort in COHORTS:

    a = audit[
        audit.cohort == cohort
    ]

    for sub in SUBSETS:

        z = subset(a, sub)

        for judge in JUDGES:

            binary = z[judge].isin(BINARY)

            wrong = z[judge].eq(
                "INCORRECT"
            )

            correct = z[judge].eq(
                "CORRECT"
            )

            w = z.weight.to_numpy(float)

            resolved_weight = w[binary].sum()

            coverage.append({
                "cohort": cohort,
                "subset": sub,
                "judge": judge,
                "n": len(z),
                "resolved_n": int(binary.sum()),
                "correct_n": int(correct.sum()),
                "incorrect_n": int(wrong.sum()),
                "unresolved_n": int(
                    (~binary).sum()
                ),
                "population_weight": float(w.sum()),
                "resolved_weight": float(
                    resolved_weight
                ),
                "raw_resolution": ratio(
                    binary.sum(),
                    len(z),
                ),
                "weighted_resolution": ratio(
                    resolved_weight,
                    w.sum(),
                ),
            })

            bounds.append({
                "cohort": cohort,
                "subset": sub,
                "judge": judge,
                "n": len(z),
                "wrong_lower": ratio(
                    w[wrong].sum(),
                    w.sum(),
                ),
                "wrong_upper": ratio(
                    w[wrong | ~binary].sum(),
                    w.sum(),
                ),
                "resolved_only_wrong": ratio(
                    w[wrong].sum(),
                    resolved_weight,
                ),
            })

            q = z[binary].copy()

            y_j = q[judge].eq(
                "INCORRECT"
            ).astype(int)

            y_em = q.automatic_wrong.astype(int)

            wr = q.weight.to_numpy(float)

            kappa = (
                cohen_kappa_score(
                    y_em,
                    y_j,
                    sample_weight=wr,
                )
                if len(q)
                and len(
                    set(y_em) | set(y_j)
                ) > 1
                else np.nan
            )

            reliability.append({
                "cohort": cohort,
                "subset": sub,
                "judge": judge,
                "n": len(q),
                "weighted_kappa_em": kappa,
                "weighted_agreement_em": wmean(
                    y_em.eq(y_j),
                    wr,
                ),
            })

            for k, cell in z.groupby(G):

                q = complete(
                    cell[
                        cell[judge].isin(BINARY)
                    ]
                )

                w = q.weight.to_numpy(float)

                for label_source in [
                    judge,
                    "EM_matched",
                ]:

                    if label_source == judge:

                        y = q[judge].eq(
                            "INCORRECT"
                        ).to_numpy(int)

                    else:

                        y = q.automatic_wrong.to_numpy(
                            int
                        )

                    for method in METHODS:

                        detection.append({
                            "cohort": cohort,
                            **dict(zip(G, k)),
                            "subset": sub,
                            "judge_support": judge,
                            "label_source": label_source,
                            "method": method,
                            "n": len(q),
                            "population_weight": float(
                                w.sum()
                            ),
                            **get_metrics(
                                y,
                                q[method],
                                w,
                            ),
                        })

    log(f"{cohort}: judge analysis complete")

detection = write_table(
    "E24_detection_cells.csv",
    detection,
)

detection_macro = write_table(
    "E24_detection_macro.csv",
    macro_table(
        detection,
        [
            "cohort",
            "subset",
            "judge_support",
            "label_source",
            "method",
        ],
    ),
)

coverage = write_table(
    "E24_judge_coverage.csv",
    coverage,
)

reliability = write_table(
    "E24_em_judge_agreement.csv",
    reliability,
)

bounds = write_table(
    "E27_judge_error_bounds.csv",
    bounds,
)

pair_rows = []

for cohort in COHORTS:

    for sub in SUBSETS:

        z = subset(
            audit[audit.cohort == cohort],
            sub,
        )

        q = z[
            z.phi4.isin(BINARY)
            & z.olmo.isin(BINARY)
        ]

        y1 = q.phi4.eq(
            "INCORRECT"
        ).astype(int)

        y2 = q.olmo.eq(
            "INCORRECT"
        ).astype(int)

        w = q.weight.to_numpy(float)

        pair_rows.append({
            "cohort": cohort,
            "subset": sub,
            "n_binary": len(q),
            "weighted_agreement": wmean(
                y1.eq(y2),
                w,
            ),
            "kappa_unweighted": (
                cohen_kappa_score(y1, y2)
                if len(q)
                and len(set(y1) | set(y2)) > 1
                else np.nan
            ),
            "kappa_weighted": (
                cohen_kappa_score(
                    y1,
                    y2,
                    sample_weight=w,
                )
                if len(q)
                and len(set(y1) | set(y2)) > 1
                else np.nan
            ),
        })

write_table(
    "E24_phi4_olmo_agreement.csv",
    pair_rows,
)


# ============================================================
# E23. WEIGHTED PAIRED CLUSTER BOOTSTRAP
# ============================================================

section("E23. WEIGHTED PAIRED CLUSTER BOOTSTRAP")

# Fixed inverse-sampling weights.
# Question clusters are resampled within datasets.
# Same cluster multiplicities across models and conditions.
# Sparse cells are not silently dropped across replicates.
#
# This is an exploratory cluster-bootstrap sensitivity
# analysis, conditional on observed audit and design weights.
# It is not a full survey-design variance estimator.


def make_cluster_draws(a, seed):

    rng = np.random.default_rng(seed)

    result = {}

    for dataset, z in a.groupby("dataset"):

        groups = sorted(
            z.group_id.astype(str).unique()
        )

        n = len(groups)

        lookup = {
            g: i
            for i, g in enumerate(groups)
        }

        counts = rng.multinomial(
            n,
            np.full(n, 1.0 / n),
            size=REPS,
        ).astype(np.int32)

        result[dataset] = (
            lookup,
            counts,
        )

    return result


def vector_metric(y, scores, weights):

    y = np.asarray(y, dtype=float)

    scores = np.asarray(
        scores,
        dtype=float,
    )

    weights = np.asarray(
        weights,
        dtype=float,
    )

    if weights.ndim == 1:
        weights = weights[None, :]

    order = np.argsort(
        scores,
        kind="stable",
    )

    s = scores[order]

    y = y[order]

    w = weights[:, order]

    starts = np.r_[
        0,
        np.flatnonzero(
            s[1:] != s[:-1]
        ) + 1,
    ]

    n = np.add.reduceat(
        w,
        starts,
        axis=1,
    )

    p = np.add.reduceat(
        w * y[None, :],
        starts,
        axis=1,
    )

    neg = n - p

    P = p.sum(axis=1)
    Q = neg.sum(axis=1)

    nrep = weights.shape[0]

    auc = np.full(
        nrep,
        np.nan,
    )

    ap = np.full(
        nrep,
        np.nan,
    )

    valid = (P > 0) & (Q > 0)

    num = np.sum(
        p * (
            np.cumsum(
                neg,
                axis=1,
            ) - 0.5 * neg
        ),
        axis=1,
    )

    auc[valid] = (
        num[valid]
        / (P[valid] * Q[valid])
    )

    p_desc = p[:, ::-1]
    n_desc = n[:, ::-1]

    cumul_p = np.cumsum(
        p_desc,
        axis=1,
    )

    cumul_n = np.cumsum(
        n_desc,
        axis=1,
    )

    precision = np.divide(
        cumul_p,
        cumul_n,
        out=np.zeros_like(cumul_p),
        where=cumul_n > 0,
    )

    ap_num = np.sum(
        p_desc * precision,
        axis=1,
    )

    ap[valid] = (
        ap_num[valid]
        / P[valid]
    )

    return {
        "auroc": auc,
        "ap": ap,
    }


def interval(x):

    x = np.asarray(x, dtype=float)

    x = x[np.isfinite(x)]

    n = len(x)

    rate = n / REPS

    # Conservative reporting gate.
    enough = (
        n >= 800
        and rate >= 0.8
    )

    if enough:

        lo, hi = np.quantile(
            x,
            [0.025, 0.975],
        )

    else:

        lo = np.nan
        hi = np.nan

    return {
        "bootstrap_n": n,
        "bootstrap_requested": REPS,
        "valid_fraction": rate,
        "ci_low": lo,
        "ci_high": hi,
        "ci_status": (
            "REPORTABLE"
            if enough
            else "INSUFFICIENT_VALID_REPLICATES"
        ),
    }


boot_cells = []
boot_macro = []
boot_support = []

for cohort_index, cohort in enumerate(COHORTS):

    a = audit[
        audit.cohort == cohort
    ].copy()

    draws = make_cluster_draws(
        a,
        SEED + cohort_index,
    )

    for judge, sub in itertools.product(
        JUDGES,
        SUBSETS,
    ):

        z = subset(a, sub)

        eligible = []

        all_cells = list(z.groupby(G))

        for k, cell in all_cells:

            q = complete(
                cell[
                    cell[judge].isin(BINARY)
                ]
            )

            y = q[judge].eq(
                "INCORRECT"
            ).to_numpy(int)

            can_use = (
                len(q) > 0
                and len(np.unique(y)) == 2
            )

            boot_support.append({
                "cohort": cohort,
                "judge": judge,
                "subset": sub,
                **dict(zip(G, k)),
                "resolved_n": len(q),
                "incorrect_n": int(y.sum()),
                "correct_n": int(
                    len(y) - y.sum()
                ),
                "eligible": can_use,
            })

            if not can_use:
                continue

            lookup, counts = draws[k[0]]

            ix = np.array([
                lookup[str(g)]
                for g in q.group_id
            ])

            base_weight = q.weight.to_numpy(
                float
            )

            W = (
                counts[:, ix]
                * base_weight[None, :]
            )

            metric_cache = {}
            point_cache = {}

            for method in METHODS:

                score = q[method].to_numpy(
                    float
                )

                point = get_metrics(
                    y,
                    score,
                    base_weight,
                )

                point_vector = vector_metric(
                    y,
                    score,
                    base_weight,
                )

                # Check vectorized implementation against
                # sklearn before the bootstrap.
                for metric in [
                    "auroc",
                    "ap",
                ]:

                    require(
                        np.isclose(
                            point[metric],
                            point_vector[metric][0],
                            atol=1e-10,
                            rtol=0,
                        ),
                        "Weighted metric implementation mismatch",
                    )

                point_cache[method] = point

                metric_cache[method] = (
                    vector_metric(
                        y,
                        score,
                        W,
                    )
                )

            eligible.append({
                "key": k,
                "n": len(q),
                "points": point_cache,
                "bootstrap": metric_cache,
            })

        log(
            f"{cohort:8s} | "
            f"{judge:10s} | "
            f"{sub:16s} | "
            f"eligible cells={len(eligible)}/{len(all_cells)}"
        )

        for reference in BASELINES:

            for metric in [
                "auroc",
                "ap",
            ]:

                points = []
                samples = []

                for c in eligible:

                    point = (
                        c["points"]["fusion_lite"][metric]
                        - c["points"][reference][metric]
                    )

                    delta = (
                        c["bootstrap"]["fusion_lite"][metric]
                        - c["bootstrap"][reference][metric]
                    )

                    points.append(point)
                    samples.append(delta)

                    boot_cells.append({
                        "cohort": cohort,
                        "judge": judge,
                        "subset": sub,
                        **dict(zip(G, c["key"])),
                        "method": "fusion_lite",
                        "reference": reference,
                        "metric": metric,
                        "n": c["n"],
                        "delta": point,
                        **interval(delta),
                    })

                if not samples:

                    macro_samples = np.array([])

                else:

                    A = np.column_stack(
                        samples
                    )

                    # Fixed common set of cells.
                    valid = np.isfinite(
                        A
                    ).all(axis=1)

                    macro_samples = (
                        A[valid].mean(axis=1)
                    )

                boot_macro.append({
                    "cohort": cohort,
                    "judge": judge,
                    "subset": sub,
                    "method": "fusion_lite",
                    "reference": reference,
                    "metric": metric,
                    "eligible_cells": len(eligible),
                    "total_cells": len(all_cells),
                    "n": sum(
                        c["n"]
                        for c in eligible
                    ),
                    "delta": mean_finite(points),
                    **interval(macro_samples),
                })

boot_cells = write_table(
    "E23_bootstrap_cells.csv",
    boot_cells,
)

boot_macro = write_table(
    "E23_bootstrap_macro.csv",
    boot_macro,
)

write_table(
    "E23_bootstrap_support.csv",
    boot_support,
)

log("Alternative-label bootstrap complete")


# ============================================================
# E25. CONSENSUS SELECTIVITY
# ============================================================

section("E25. CONSENSUS SELECTIVITY")

select_rows = []
score_rows = []


def coverage_row(cohort, dimension, level, q):

    r = q.consensus.isin(BINARY)

    w = q.weight.to_numpy(float)

    return {
        "cohort": cohort,
        "dimension": dimension,
        "level": str(level),
        "n": len(q),
        "resolved_n": int(r.sum()),
        "population_weight": float(w.sum()),
        "resolution_unweighted": ratio(
            r.sum(),
            len(q),
        ),
        "resolution_weighted": ratio(
            w[r].sum(),
            w.sum(),
        ),
        "weighted_em_error": wmean(
            q.automatic_wrong,
            w,
        ),
    }


for cohort in COHORTS:

    a = audit[
        audit.cohort == cohort
    ].copy()

    select_rows.append(
        coverage_row(
            cohort,
            "overall",
            "all",
            a,
        )
    )

    for dimension in [
        "dataset",
        "model",
        "condition",
        "stable",
        "automatic_wrong",
    ]:

        for level, q in a.groupby(dimension):

            select_rows.append(
                coverage_row(
                    cohort,
                    dimension,
                    level,
                    q,
                )
            )

    a["stable_em"] = (
        a.stable.astype(str)
        + "_"
        + a.automatic_wrong.astype(str)
    )

    for level, q in a.groupby("stable_em"):

        select_rows.append(
            coverage_row(
                cohort,
                "stable_x_em",
                level,
                q,
            )
        )

    for method in METHODS:

        q = a[
            np.isfinite(a[method])
        ].copy()

        q["score_bin"] = pd.qcut(
            q[method],
            q=4,
            duplicates="drop",
        )

        if q.score_bin.notna().any():

            for level, b in q.groupby(
                "score_bin",
                observed=True,
            ):

                select_rows.append(
                    coverage_row(
                        cohort,
                        "score_bin:" + method,
                        level,
                        b,
                    )
                )

        r = q.consensus.isin(BINARY)

        x1 = q.loc[r, method].to_numpy(float)
        x0 = q.loc[~r, method].to_numpy(float)

        w1 = q.loc[r, "weight"].to_numpy(float)
        w0 = q.loc[~r, "weight"].to_numpy(float)

        m1 = wmean(x1, w1)
        m0 = wmean(x0, w0)

        v1 = wmean(
            (x1 - m1) ** 2,
            w1,
        )

        v0 = wmean(
            (x0 - m0) ** 2,
            w0,
        )

        pooled = np.sqrt(
            (v1 + v0) / 2
        )

        score_rows.append({
            "cohort": cohort,
            "method": method,
            "resolved_n": len(x1),
            "unresolved_n": len(x0),
            "resolved_mean": m1,
            "unresolved_mean": m0,
            "weighted_smd": (
                (m1 - m0) / pooled
                if pooled > 0
                else np.nan
            ),
        })

selection = write_table(
    "E25_resolution_by_stratum.csv",
    select_rows,
)

smd = write_table(
    "E25_score_selection_smd.csv",
    score_rows,
)


# ============================================================
# E26. IPW SENSITIVITY ANALYSIS
# ============================================================

section("E26. CROSS-FITTED IPW SENSITIVITY")

# This is an explicitly exploratory missing-at-random
# sensitivity analysis.
# It does not establish that unresolved cases are MAR.
# No policy is refitted.
# Only resolution propensity is estimated.
# Grouped folds prevent same-question overlap.

ipw_diagnostics = []
ipw_detection = []

NUMERIC = [
    "target_nll",
    "target_token_entropy",
    "cross_disagree",
    "fusion_lite",
    "exact_agreement",
    "automatic_wrong",
]

CATEGORICAL = [
    "dataset",
    "model",
    "condition",
]

for cohort in COHORTS:

    a = complete(
        audit[
            audit.cohort == cohort
        ].copy()
    ).reset_index(drop=True)

    X = a[
        NUMERIC + CATEGORICAL
    ]

    y = a.consensus.isin(
        BINARY
    ).to_numpy(int)

    groups = a.cluster.to_numpy()

    w = a.weight.to_numpy(float)

    prop = np.full(
        len(a),
        np.nan,
    )

    cv = GroupKFold(
        n_splits=5
    )

    for fold, (train, test) in enumerate(
        cv.split(
            X,
            y,
            groups=groups,
        )
    ):

        require(
            len(np.unique(y[train])) == 2,
            "Degenerate resolution training fold",
        )

        transformer = ColumnTransformer([
            (
                "num",
                StandardScaler(),
                NUMERIC,
            ),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL,
            ),
        ])

        model = Pipeline([
            ("features", transformer),
            (
                "lr",
                LogisticRegression(
                    C=1.0,
                    max_iter=2000,
                    random_state=SEED,
                ),
            ),
        ])

        train_w = (
            w[train]
            / w[train].mean()
        )

        model.fit(
            X.iloc[train],
            y[train],
            lr__sample_weight=train_w,
        )

        prop[test] = (
            model.predict_proba(
                X.iloc[test]
            )[:, 1]
        )

    require(
        np.isfinite(prop).all(),
        "Missing cross-fitted propensities",
    )

    a["resolution_probability"] = prop

    resolution_auc = roc_auc_score(
        y,
        prop,
        sample_weight=w,
    )

    resolution_brier = brier_score_loss(
        y,
        prop,
        sample_weight=w,
    )

    for lower in [
        0.05,
        0.10,
        0.20,
    ]:

        clipped = np.clip(
            prop,
            lower,
            1.0,
        )

        a["ipw"] = (
            a.weight / clipped
        )

        q = a[
            a.consensus.isin(BINARY)
        ]

        ipw_diagnostics.append({
            "cohort": cohort,
            "propensity_floor": lower,
            "n": len(a),
            "resolved_n": len(q),
            "resolution_auc_oof": resolution_auc,
            "resolution_brier_oof": resolution_brier,
            "min_propensity": float(prop.min()),
            "p05": float(
                np.quantile(prop, .05)
            ),
            "median": float(
                np.median(prop)
            ),
            "p95": float(
                np.quantile(prop, .95)
            ),
            "clipped_n": int(
                (prop < lower).sum()
            ),
            "max_ipw": float(q.ipw.max()),
            "design_weight_ess": ess(
                q.weight
            ),
            "ipw_ess": ess(
                q.ipw
            ),
        })

        for k, cell in a.groupby(G):

            for sub in SUBSETS:

                z = subset(cell, sub)

                z = z[
                    z.consensus.isin(BINARY)
                ]

                yj = z.consensus.eq(
                    "INCORRECT"
                ).to_numpy(int)

                for method in METHODS:

                    for weighting, weight in [
                        ("design_weight", z.weight),
                        ("selection_ipw", z.ipw),
                    ]:

                        ipw_detection.append({
                            "cohort": cohort,
                            **dict(zip(G, k)),
                            "subset": sub,
                            "method": method,
                            "propensity_floor": lower,
                            "weighting": weighting,
                            "n": len(z),
                            **get_metrics(
                                yj,
                                z[method],
                                weight,
                            ),
                        })

    log(
        f"{cohort}: "
        f"resolution OOF AUROC={resolution_auc:.4f}"
    )

ipw_diagnostics = write_table(
    "E26_ipw_diagnostics.csv",
    ipw_diagnostics,
)

ipw_cells = write_table(
    "E26_ipw_detection_cells.csv",
    ipw_detection,
)

ipw_macro = write_table(
    "E26_ipw_detection_macro.csv",
    macro_table(
        ipw_cells,
        [
            "cohort",
            "subset",
            "method",
            "propensity_floor",
            "weighting",
        ],
    ),
)


# ============================================================
# E28. PUBLICATION FIGURES
# ============================================================

section("E28. PUBLICATION FIGURES")


# ------------------------------------------------------------
# F01. Main confirmatory result
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    2,
    figsize=(15, 6),
    sharey=True,
)

for ax, cohort in zip(
    axes,
    COHORTS,
):

    d = read_csv(
        OUT / f"primary_{cohort}_reproduced.csv"
    )

    d = d[
        d.subset == "stable_exact_08"
    ].set_index("method")

    methods = [
        "exact_disagree",
        "discrete_entropy",
        "target_nll",
        "target_token_entropy",
        "cross_disagree",
        "fusion_full",
        "fusion_lite",
    ]

    vals = d.loc[
        methods,
        "auroc",
    ].to_numpy(float)

    y = np.arange(len(methods))

    colors = VIRIDIS(
        np.linspace(.13, .86, len(methods))
    )

    ax.barh(
        y,
        vals,
        color=colors,
        alpha=.85,
        edgecolor="#333333",
        linewidth=.6,
    )

    for yi, v in zip(y, vals):

        ax.text(
            v + .008,
            yi,
            f"{v:.3f}",
            va="center",
            fontsize=12,
            fontweight="bold",
        )

    ax.set_yticks(y)

    ax.set_yticklabels([
        pretty(m)
        for m in methods
    ])

    ax.set_xlim(0, 1)

    ax.axvline(
        .5,
        ls="--",
        color="#555555",
        lw=1,
    )

    ax.set_xlabel(
        "Macro AUROC"
    )

    ax.set_title(
        pretty(cohort)
    )

    finish_axis(ax)

fig.suptitle(
    "Detecting errors among stable responses",
    fontsize=18,
    fontweight="bold",
)

fig.tight_layout()

savefig(
    fig,
    "F01_primary_stable_detection",
)


# ------------------------------------------------------------
# F02. Stability and detector failure
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5.7),
    sharey=True,
)

methods = [
    "exact_disagree",
    "target_token_entropy",
    "cross_disagree",
    "fusion_lite",
    "fusion_full",
]

colors = VIRIDIS(
    np.linspace(.10, .86, len(methods))
)

for ax, cohort in zip(
    axes,
    COHORTS,
):

    d = read_csv(
        OUT / f"primary_{cohort}_reproduced.csv"
    )

    for method, color in zip(
        methods,
        colors,
    ):

        q = d[
            d.method == method
        ].set_index("subset")

        values = q.loc[
            SUBSETS,
            "auroc",
        ].to_numpy(float)

        ax.plot(
            range(3),
            values,
            "-o",
            label=pretty(method),
            color=color,
            lw=2.8,
            ms=7,
        )

    ax.axhline(
        .5,
        ls="--",
        color="#555555",
    )

    ax.set_xticks(
        range(3)
    )

    ax.set_xticklabels([
        "All valid",
        "Stable >= 80%",
        "Unanimous",
    ])

    ax.set_ylim(.45, .90)

    ax.set_ylabel("Macro AUROC")

    ax.set_title(
        pretty(cohort)
    )

    ax.grid(alpha=.15)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[1].legend(
    loc="lower left",
    fontsize=10,
)

fig.tight_layout()

savefig(
    fig,
    "F02_stability_detection_collapse",
)


# ------------------------------------------------------------
# F03. Judge-specific robustness heatmaps
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 6.5),
)

for ax, cohort in zip(
    axes,
    COHORTS,
):

    d = detection_macro[
        detection_macro.cohort.eq(cohort)
        & detection_macro.subset.eq(
            "stable_exact_08"
        )
        & detection_macro.label_source.eq(
            detection_macro.judge_support
        )
    ]

    mat = d.pivot(
        index="method",
        columns="judge_support",
        values="auroc",
    ).reindex(
        index=METHODS,
        columns=JUDGES,
    )

    mat_cells = d.pivot(
        index="method",
        columns="judge_support",
        values="auroc_cells",
    ).reindex(
        index=METHODS,
        columns=JUDGES,
    )

    M = mat.to_numpy(float)

    im = ax.imshow(
        M,
        cmap="viridis",
        vmin=.45,
        vmax=1.0,
        aspect="auto",
    )

    for i, j in itertools.product(
        range(M.shape[0]),
        range(M.shape[1]),
    ):

        v = M[i, j]

        if not np.isfinite(v):
            continue

        cells = mat_cells.iloc[i, j]

        ax.text(
            j,
            i,
            f"{v:.3f}\n({int(cells)} cells)",
            ha="center",
            va="center",
            color=(
                "white"
                if v < .73
                else "black"
            ),
            fontsize=10,
            fontweight="bold",
        )

    ax.set_xticks(
        range(len(JUDGES))
    )

    ax.set_xticklabels([
        pretty(j)
        for j in JUDGES
    ])

    ax.set_yticks(
        range(len(METHODS))
    )

    ax.set_yticklabels([
        pretty(m)
        for m in METHODS
    ])

    ax.set_title(
        pretty(cohort)
    )

fig.colorbar(
    im,
    ax=axes,
    shrink=.75,
    label="Weighted, resolved-only macro AUROC",
)

fig.subplots_adjust(
    left=.15,
    right=.90,
    wspace=.55,
)

savefig(
    fig,
    "F03_judge_robustness_heatmaps",
)


# ------------------------------------------------------------
# F04. Bootstrap forest plot
# ------------------------------------------------------------

d = boot_macro[
    boot_macro.subset.eq(
        "stable_exact_08"
    )
    & boot_macro.metric.eq(
        "auroc"
    )
    & boot_macro.reference.eq(
        "cross_disagree"
    )
].copy()

d = d.reset_index(drop=True)

fig, ax = plt.subplots(
    figsize=(11, 6.2),
)

for i, r in d.iterrows():

    color = COLORS[r.cohort]

    if np.isfinite(r.delta):

        ax.scatter(
            r.delta,
            i,
            color=color,
            s=80,
            zorder=3,
        )

    if (
        np.isfinite(r.ci_low)
        and np.isfinite(r.ci_high)
    ):

        ax.plot(
            [r.ci_low, r.ci_high],
            [i, i],
            lw=2.6,
            color=color,
        )

    else:

        ax.text(
            .98,
            i,
            "CI unavailable",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=10,
            color="#666666",
        )

ax.axvline(
    0,
    color="#222222",
    ls="--",
)

ax.set_yticks(
    range(len(d))
)

ax.set_yticklabels([
    f"{pretty(r.cohort)} / {pretty(r.judge)}"
    f" ({r.eligible_cells} cells)"
    for r in d.itertuples()
])

ax.invert_yaxis()

ax.set_xlabel(
    "Fusion Lite minus cross-model AUROC"
)

ax.set_title(
    "Alternative-label paired bootstrap"
)

finish_axis(ax)

fig.tight_layout()

savefig(
    fig,
    "F04_alternative_label_bootstrap",
)


# ------------------------------------------------------------
# F05. Judge coverage
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    2,
    figsize=(13, 5.5),
    sharey=True,
)

for ax, cohort in zip(
    axes,
    COHORTS,
):

    q = coverage[
        coverage.cohort.eq(cohort)
        & coverage.subset.eq("all_valid")
    ].set_index("judge")

    y = np.arange(len(JUDGES))

    vals = q.loc[
        JUDGES,
        "weighted_resolution",
    ].to_numpy(float)

    ax.barh(
        y,
        1 - vals,
        left=vals,
        color="#D9D4C9",
        alpha=.85,
        label="Unresolved",
    )

    ax.barh(
        y,
        vals,
        color=[
            COLORS[j]
            for j in JUDGES
        ],
        alpha=.92,
        label="Resolved",
    )

    for i, v in enumerate(vals):

        ax.text(
            v / 2,
            i,
            f"{100*v:.1f}%",
            va="center",
            ha="center",
            color="white" if i < 2 else "black",
            fontweight="bold",
        )

    ax.set_yticks(y)

    ax.set_yticklabels([
        pretty(j)
        for j in JUDGES
    ])

    ax.set_xlim(0, 1)

    ax.set_xlabel(
        "Design-weighted proportion"
    )

    ax.set_title(
        pretty(cohort)
    )

    finish_axis(ax)

axes[1].legend(
    loc="lower right",
)

fig.tight_layout()

savefig(
    fig,
    "F05_judge_resolution_coverage",
)


# ------------------------------------------------------------
# F06. Stable-error partial identification bounds
# ------------------------------------------------------------

d = bounds[
    bounds.subset.eq(
        "stable_exact_08"
    )
].reset_index(drop=True)

fig, ax = plt.subplots(
    figsize=(11, 6),
)

for i, r in d.iterrows():

    color = COLORS[r.cohort]

    ax.plot(
        [r.wrong_lower, r.wrong_upper],
        [i, i],
        color=color,
        alpha=.75,
        lw=8,
        solid_capstyle="round",
    )

    ax.scatter(
        r.resolved_only_wrong,
        i,
        color="#111111",
        s=42,
        zorder=3,
    )

    ax.text(
        r.wrong_upper + .014,
        i,
        f"{100*r.wrong_lower:.1f}–"
        f"{100*r.wrong_upper:.1f}%",
        va="center",
        fontsize=10,
    )

ax.set_yticks(
    range(len(d))
)

ax.set_yticklabels([
    f"{pretty(r.cohort)} / {pretty(r.judge)}"
    for r in d.itertuples()
])

ax.set_xlim(0, 1)

ax.invert_yaxis()

ax.set_xlabel(
    "Wrong among stable responses"
)

ax.set_title(
    "Identification bounds under unresolved labels"
)

ax.legend(
    handles=[
        Line2D(
            [0], [0],
            color="#555555",
            lw=7,
            label="Unresolved-case bounds",
        ),
        Line2D(
            [0], [0],
            color="#111111",
            marker="o",
            ls="",
            label="Resolved-only estimate",
        ),
    ],
    loc="lower right",
)

finish_axis(ax)

fig.tight_layout()

savefig(
    fig,
    "F06_stable_error_bounds",
)


# ------------------------------------------------------------
# F07. Consensus selectivity
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    2,
    figsize=(15, 6),
    sharey=True,
)

for ax, cohort in zip(
    axes,
    COHORTS,
):

    q = smd[
        smd.cohort.eq(cohort)
    ].set_index("method").reindex(
        METHODS
    )

    v = q.weighted_smd.to_numpy(float)

    y = np.arange(len(v))

    ax.barh(
        y,
        v,
        color=[
            VIRIDIS(.74)
            if x >= 0
            else VIRIDIS(.25)
            for x in v
        ],
        alpha=.85,
    )

    ax.axvline(
        0,
        color="#333333",
    )

    ax.axvline(
        .2,
        ls="--",
        color="#777777",
    )

    ax.axvline(
        -.2,
        ls="--",
        color="#777777",
    )

    ax.set_yticks(y)

    ax.set_yticklabels([
        pretty(m)
        for m in METHODS
    ])

    ax.set_xlabel(
        "Weighted standardized mean difference"
    )

    ax.set_title(
        pretty(cohort)
    )

    finish_axis(ax)

fig.suptitle(
    "Score-dependent consensus resolution",
    fontsize=17,
    fontweight="bold",
)

fig.tight_layout()

savefig(
    fig,
    "F07_consensus_selectivity",
)


# ------------------------------------------------------------
# F08. IPW sensitivity
# ------------------------------------------------------------

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5.4),
    sharey=True,
)

for ax, cohort in zip(
    axes,
    COHORTS,
):

    d = ipw_macro[
        ipw_macro.cohort.eq(cohort)
        & ipw_macro.subset.eq(
            "stable_exact_08"
        )
        & ipw_macro.propensity_floor.eq(.10)
    ]

    methods = [
        "target_nll",
        "target_token_entropy",
        "cross_disagree",
        "fusion_full",
        "fusion_lite",
    ]

    y = np.arange(len(methods))

    for weighting, offset, color in [
        (
            "design_weight",
            -.18,
            VIRIDIS(.26),
        ),
        (
            "selection_ipw",
            .18,
            VIRIDIS(.75),
        ),
    ]:

        q = d[
            d.weighting == weighting
        ].set_index("method")

        vals = q.reindex(
            methods
        ).auroc.to_numpy(float)

        ax.barh(
            y + offset,
            vals,
            height=.32,
            color=color,
            alpha=.86,
            label=weighting.replace(
                "_", " "
            ),
        )

    ax.set_yticks(y)

    ax.set_yticklabels([
        pretty(m)
        for m in methods
    ])

    ax.set_xlim(0, 1)

    ax.axvline(
        .5,
        ls="--",
        color="#777777",
    )

    ax.set_xlabel(
        "Macro AUROC"
    )

    ax.set_title(
        pretty(cohort)
    )

    finish_axis(ax)

axes[1].legend(
    loc="lower right",
)

fig.tight_layout()

savefig(
    fig,
    "F08_ipw_sensitivity",
)


# ============================================================
# 09. PUBLICATION REPORT
# ============================================================

section("09. FINAL REPORT")

report = [
    "# StableWrong — final publication CPU analysis",
    "",
    "## Validation",
    "",
    "- Original primary metrics reproduced.",
    "- Confirmatory primary metrics reproduced.",
    "- V3 weighted audit cell metrics reproduced.",
    "- V3 weighted audit macro metrics reproduced.",
    "- Audit weights and target identities verified.",
    "- Frozen policy unchanged.",
    "- No GPU computation.",
    "",
    "## Interpretation",
    "",
    "- Primary detection labels are exact-match proxies.",
    "- Automatic judges are reference-conditioned.",
    "- Neither judge nor consensus constitutes human gold.",
    "- Judge robustness comparisons are exploratory.",
    "- Bootstrap uses fixed design weights and question-cluster resampling within datasets.",
    "- Bootstrap intervals are suppressed below 80% valid replicates.",
    "- Judge-specific AUROC is conditional on resolved cases and eligible cells.",
    "- IPW is a missing-at-random sensitivity analysis, not a proof of unbiased population performance.",
    "- IPW estimates are descriptive point estimates.",
    "- Unresolved-case bounds are identification bounds, not confidence intervals.",
    "",
    "## Primary endpoint",
    "",
]

for cohort in COHORTS:

    d = read_csv(
        OUT / f"primary_{cohort}_reproduced.csv"
    )

    q = d[
        d.subset.eq("stable_exact_08")
    ]

    report += [
        f"### {cohort}",
        "",
        "```",
        q[
            [
                "method",
                "n_total",
                "auroc",
                "auroc_cells",
                "ap",
            ]
        ].to_string(index=False),
        "```",
        "",
    ]

report += [
    "## Judge-specific robustness",
    "",
    "```",
    detection_macro[
        detection_macro.subset.eq(
            "stable_exact_08"
        )
        & detection_macro.label_source.eq(
            detection_macro.judge_support
        )
    ][
        [
            "cohort",
            "judge_support",
            "method",
            "n_total",
            "auroc",
            "auroc_cells",
            "ap",
        ]
    ].to_string(index=False),
    "```",
    "",
    "## Alternative-label paired bootstrap",
    "",
    "```",
    boot_macro[
        boot_macro.subset.eq(
            "stable_exact_08"
        )
        & boot_macro.metric.eq("auroc")
        & boot_macro.reference.eq(
            "cross_disagree"
        )
    ].to_string(index=False),
    "```",
    "",
    "## Unresolved-case identification bounds",
    "",
    "```",
    bounds[
        bounds.subset.eq(
            "stable_exact_08"
        )
    ].to_string(index=False),
    "```",
    "",
    "## Selection-adjustment diagnostics",
    "",
    "```",
    ipw_diagnostics.to_string(index=False),
    "```",
]

(OUT / "REPORT.md").write_text(
    "\n".join(report)
    + "\n"
)

# ============================================================
# FINAL VALIDATION
# ============================================================

section("10. FINAL VALIDATION")

for name, original_hash in manifest.items():

    require(
        sha256(SRC / name) == original_hash,
        f"Source V3 file changed: {name}",
    )

pdfs = sorted(
    FIG.glob("F*.pdf")
)

pngs = sorted(
    FIG.glob("F*.png")
)

require(
    len(pdfs) == 8,
    f"Expected 8 PDF figures, got {len(pdfs)}",
)

require(
    len(pngs) == 8,
    f"Expected 8 PNG figures, got {len(pngs)}",
)

for p in pdfs + pngs:

    require(
        p.stat().st_size > 1000,
        f"Invalid figure: {p}",
    )

write_json(
    "FINAL_READY.json",
    {
        "status": "READY",
        "timestamp": datetime.now().isoformat(),
        "gpu_used": False,
        "bootstrap_reps": REPS,
        "audit_targets": len(audit),
        "population_targets": sum(
            len(p)
            for p in populations.values()
        ),
        "v3_reproduction_passed": True,
        "v3_source_unchanged": True,
        "pdf_figures": len(pdfs),
        "png_figures": len(pngs),
        "bootstrap_reportable_rows": int(
            boot_macro.ci_status.eq(
                "REPORTABLE"
            ).sum()
        ),
        "bootstrap_total_rows": len(
            boot_macro
        ),
        "ipw_interpretation": (
            "Exploratory sensitivity analysis"
        ),
    },
)

section("STABLEWRONG V4 FINAL COMPLETED")

log(
    f"Tables: {len(list(OUT.glob('*.csv')))}"
)

log(
    f"Figures: {len(pdfs)} PDF + {len(pngs)} PNG"
)

log(f"Report: {OUT / 'REPORT.md'}")

log(f"READY: {READY}")

log("All V3 source files unchanged")

