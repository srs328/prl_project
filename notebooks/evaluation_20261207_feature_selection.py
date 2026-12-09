# %% [markdown]
# # Split-lesion PRL classification at 90% sensitivity
# Run as a percent-format notebook or pass the CSV path as PRL_FEATURES.
# Each training fold must recover at least ceil(0.9 × PRLs), capped at the
# number passing the screen. Inner OOF predictions use the supplied folds.
# Choose one common cutoff across those folds, maximizing pooled precision.
# Evaluate the locked recipe and cutoff on the untouched outer fold.
# The separate retrospective calculation shows the achievable operating point
# if that outer fold's outcomes were known. It is useful only descriptively.

# %%
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from packaging.version import Version
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prl.core.dataset import Dataset
from prl.core.experiment import Experiment
from prl.core.inference import uncrop_predictions
from prl.helpers import assign_prl_folds
from prl.helpers.parallel import BetterPool
from prl.helpers.shell_interface import open_itksnap_workspace_cmd
from prl.helpers.utils import cached, dice_score, get_prl_indices

# TODO put EXPERIMENT_KEYS in a more sensible place
from prl.scripts.compile_run_metrics import EXPERIMENT_KEYS

cache_dir = Path("cache")
dataset_name = "roi_train3_t1"
dataset = Dataset(dataset_name)

experiment_key, run_name = "stage8", "run1"
experiment_name = f"{EXPERIMENT_KEYS[experiment_key]}/{run_name}"

experiment = Experiment.from_run_dir(experiment_name, dataset)
experiment.show_input_config()

inference_dataset = Dataset("inference_dataset")

train_df = pd.read_csv(inference_dataset.data_root / f"features_{experiment.id}.csv")

def compute_derived_features(df):
    for stat in ["Mean", "Median", "10Percentile", "90Percentile"]:
        col = "rim_minus_core_" + stat
        df[col] = df["phase_rim_firstOrder_" + stat] - df["phase_firstOrder_" + stat]
    return df.copy()


train_df = compute_derived_features(train_df)

def SCREEN_FUNC(data):
    return data["n_rim_voxels"] > 0


SCREEN_COL = "has_inferred_rim"

LESION_IDX_COL = "label"
SUBJECT_COL = "subid"
TARGET = "isPRL"
SEED = 42

train_df["y_true"] = train_df[TARGET]
train_df[SCREEN_COL] = SCREEN_FUNC(train_df)
train_df[SCREEN_COL] = train_df[SCREEN_COL].fillna(False).astype(bool)
train_df.loc[train_df["isLesion"], "fold"] = assign_prl_folds(
    train_df[train_df["isLesion"]],
    n_splits=5,
    target_col="y_true",
    positive_label=1,
    random_state=SEED,
)
for subid, rows in train_df.groupby("subid"):
    train_df.loc[rows.index, "fold"] = rows.iloc[0].fold
train_df["fold"] = train_df["fold"].astype(int)

# Inspect the achieved balance.
summary = (
    train_df.assign(is_prl=train_df[TARGET].eq(1))
    .groupby("fold")
    .agg(
        subjects=("subid", "nunique"),
        lesions=(LESION_IDX_COL, "size"),
        prls=("is_prl", "sum"),
        prl_prevalence=("is_prl", "mean"),
    )
)
print(summary.round(3))

# train_df = train_df.set_index(["subid", "label"])

df = train_df.copy()
assert not df.duplicated(["subid", "label"]).any()
assert df[["subid", "fold", "has_inferred_rim"]].notna().all().all()
assert df.groupby("subid").fold.nunique().eq(1).all()
assert df.y_true.isin([0, 1]).all()
y = df.y_true.to_numpy(dtype=int)
fold = df.fold.to_numpy()
screen = df.n_rim_voxels.gt(0).to_numpy()
assert np.array_equal(screen, df.has_inferred_rim)
folds = np.unique(fold)
TARGET_PERCENT = 90

# %% [markdown]
# The candidate blocks ask whether core intensity and shape improve rim
# geometry, whether measuring phase in the rim or relative to the core adds
# information, and whether rim texture adds anything beyond these summaries.
# L1 logistic regression selects individual descriptors within each block.
# Evaluate two strengths of shrinkage. All preprocessing is training-only.
# %%
geometry = ["rim_volume", "lesion_volume", "convex_hull_volume", "pca_size",
            "pca_sphericity", "pca_planarity", "pca_linearity", "mean_radius",
            "std_radius", "min_radius", "max_radius", "radial_cv",
            "voxel_surface_ratio", "area_surface_ratio_mm2", "rim_outer_voxels"]


def family(prefix):
    cols = [c for c in df if c.startswith(prefix + "_")]
    if not cols:
        raise ValueError(f"Missing feature family {prefix}")
    return cols


core = geometry + family("t1_firstOrder") + family("phase_firstOrder") + family("t1_shape")
contrasts = family("rim_minus_core")
rim = family("phase_rim_firstOrder")
blocks = {"geometry": geometry, "core": core, "core+contrast": core + contrasts,
          "core+rim intensity": core + rim, "core+rim intensity+contrast": core + rim + contrasts}
for texture in ["glcm", "glrlm", "glszm"]:
    blocks["core+rim intensity+contrast+" + texture] = core + rim + contrasts + family("phase_rim_" + texture)
X = df[list(dict.fromkeys(c for block in blocks.values() for c in block))].replace([np.inf, -np.inf], np.nan)
sparse = {"l1_ratio": 1.0} if Version(sklearn_version) >= Version("1.8") else {"penalty": "l1"}
recipes = [(name, C) for name in blocks for C in [.075, .15]]


def fit(recipe, training):
    name, C = recipe
    use = training & screen
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=C, solver="liblinear", class_weight="balanced",
                                             random_state=42, max_iter=3000, **sparse))
    return model.fit(X.loc[use, blocks[name]], y[use])


def score(model, recipe, subset):
    out = np.full(len(df), -np.inf)
    eligible = subset & screen
    if eligible.any():
        out[eligible] = model.predict_proba(X.loc[eligible, blocks[recipe[0]]])[:, 1]
    return out


def best_cutoff(scores, subset):
    # Tied scores are called together. The minimum of the fold-specific
    # upper bounds is the highest cutoff satisfying every fold requirement.
    bounds = []
    for f in np.unique(fold[subset]):
        positives = subset & (fold == f) & (y == 1)
        passed = np.sort(scores[positives & screen])[::-1]
        needed = min((TARGET_PERCENT * positives.sum() + 99) // 100, len(passed))
        if needed:
            bounds.append(passed[needed - 1])
    counts = pd.DataFrame({"score": scores[subset & screen], "y": y[subset & screen]})
    sweep = counts.groupby("score").y.agg(["sum", "size"]).sort_index(ascending=False).cumsum()
    if bounds:
        sweep = sweep.loc[sweep.index <= min(bounds)]
    if sweep.empty:
        return np.inf, 0., 0
    sweep["precision"] = sweep["sum"] / sweep["size"]
    best = sweep.sort_values(["precision", "sum"], ascending=False, kind="stable").iloc[0]
    return float(best.name), best.precision, int(best["sum"])


def tune(training):
    ranking = []
    for recipe in recipes:
        scores = np.full(len(df), -np.inf)
        for f in np.unique(fold[training]):
            val = training & (fold == f)
            model = fit(recipe, training & ~val)
            scores[val] = score(model, recipe, val)[val]
        cutoff, ppv, tp = best_cutoff(scores, training)
        ranking.append(dict(recipe=recipe, cutoff=cutoff, precision=ppv, TP=tp))
    return pd.DataFrame(ranking).sort_values(["precision", "TP"], ascending=False, kind="stable")


def metrics(subset, calls):
    positives = y[subset].sum()
    passed = y[subset & screen].sum()
    tp = y[subset & calls].sum()
    fp = (subset & calls).sum() - tp
    return dict(PRLs=positives, passed=passed, required=min((TARGET_PERCENT * positives + 99)//100, passed),
                TP=tp, FP=fp, sensitivity=tp/positives if positives else np.nan,
                precision=tp/(tp+fp) if tp+fp else np.nan)


# %%
predicted = np.zeros(len(df), dtype=bool)
oof = df[["subid", "label", "fold", "y_true"]].copy()
reports, descriptive = [], []
for f in folds:
    test = fold == f
    w = tune(~test).iloc[0]
    model = fit(w.recipe, ~test)
    scores = score(model, w.recipe, test)
    calls = screen & (scores >= w.cutoff)
    predicted[test] = calls[test]
    oof.loc[test, "score"] = scores[test]
    reports.append(dict(fold=f, recipe=w.recipe, cutoff=w.cutoff, **metrics(test, calls)))
    diagnostic_cutoff, _, _ = best_cutoff(scores, test)
    descriptive.append(dict(fold=f, cutoff=diagnostic_cutoff,
                            **metrics(test, screen & (scores >= diagnostic_cutoff))))

oof["prediction"] = predicted
print("Locked outer-fold performance")
print(pd.DataFrame(reports).to_string(index=False))
all_rows = np.ones(len(df), dtype=bool)
print("Pooled", metrics(all_rows, predicted))
print("Retrospective per-fold cutoffs using outer labels (descriptive only)")
print(pd.DataFrame(descriptive).to_string(index=False))

# %%
ranking = tune(all_rows)
winner = ranking.iloc[0]
final_model = fit(winner.recipe, all_rows)
feature_columns = blocks[winner.recipe[0]]
retained = final_model[0].get_feature_names_out(feature_columns)[final_model[-1].coef_[0] != 0]
print("Full-development recipe and cutoff", winner.recipe, winner.cutoff)
print("Retained features\n", retained.tolist())
# On independent subjects, use feature_columns in this order and classify a
# lesion only if it passes the rim screen and predict_proba >= winner.cutoff.
