import os
import pickle
from pathlib import Path

from typing import TYPE_CHECKING, Any

import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.model_selection import BaseCrossValidator

if TYPE_CHECKING:
    import numpy.typing as npt

def dice_score(seg1: os.PathLike | np.ndarray, seg2: os.PathLike | np.ndarray,
               seg1_val: int = 1, seg2_val: int = 1):
    """Compute Dice coefficient between two segmentations for specified label indices"""
    if isinstance(seg1, (str, os.PathLike)):
        seg1 = nib.load(seg1).get_fdata()
        seg2 = nib.load(seg2).get_fdata()
    intersection = np.sum((seg1 == seg1_val) & (seg2 == seg2_val))
    volume_sum = np.sum(seg1 == seg1_val) + np.sum(seg2 == seg2_val)
    if volume_sum == 0:
        # ? Why did I originally make this 1.0? Was there good reason, or mistake?
        # return 1.0
        return None
    return 2.0 * intersection / volume_sum


def get_prl_indices(prl_df, subid, possible=False):
    confidence_labels = ["definite", "probable"]
    if possible:
        confidence_labels.append("possible")
    prl_labels = {
        
            int(prl_df.loc[subid, f"PRL{i}_label"])
            for i in range(1, 21)
            if prl_df.loc[subid, f"confidence.{i-1}"] in confidence_labels
    }

    return prl_labels


def cached(path, compute, *args, rebuild=False, **kwargs):
    path = Path(path)
    if path.exists() and not rebuild:
        with path.open("rb") as f:
            return pickle.load(f)
    result = compute(*args, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)
    return result


def assign_monai_splits_evenly(
    lesion_count_table: list[tuple[int, int, int]],
    test_frac: float,
    n_folds: int
) -> dict[int, list[int]]:
    """
    Lesion count table should have columns ("subid", "PRL Count", "Lesion Count")
    Return: fold assignments as {fold: subid_list}
    """
    from itertools import combinations
    rng = np.random.default_rng(42)

    # --------------------------------------------------
    # Stage 1: Select test subjects
    # --------------------------------------------------

    n_subjects = len(lesion_count_table)
    n_test_subjects = round(n_subjects * test_frac)

    total_prls = sum(s[1] for s in lesion_count_table)
    total_lesions = sum(s[2] for s in lesion_count_table)

    target_test_prls = total_prls * test_frac
    target_test_lesions = total_lesions * test_frac

    # Exhaustive search is feasible for ~24 subjects.
    best_score = float("inf")
    best_indices = None

    for indices in combinations(range(n_subjects), n_test_subjects):
        test_prls = sum(lesion_count_table[i][1] for i in indices)
        test_lesions = sum(lesion_count_table[i][2] for i in indices)

        score = (
            3.0 * ((test_prls - target_test_prls) / max(target_test_prls, 1))**2
            + 1.0 * ((test_lesions - target_test_lesions) / max(target_test_lesions, 1))**2
        )

        if score < best_score:
            best_score = score
            best_indices = set(indices)

    test_subjects = [
        s[0] for i, s in enumerate(lesion_count_table)
        if i in best_indices
    ]

    train_subject_count_table = [
        s for i, s in enumerate(lesion_count_table)
        if i not in best_indices
    ]

    # --------------------------------------------------
    # Stage 2: Assign training folds
    # --------------------------------------------------
    def subject_counts(subject):
        """Return counts in order: PRLs, subjects, non-PRL lesions."""
        return np.array([
            subject[1],
            1,
            subject[2],
        ], dtype=float)


    def imbalance_score(loads, targets, weights):
        """
        Weighted sum of squared relative deviations from targets.
        loads is nFold x 3 with running (nPRL, nSub, nLesion) counts for each fold
        targets is 3 x 1 with total (nPRL, nSub, nLesion) / nFold
        weights is 3 x 1
        """
        return np.sum(
            weights * ((loads - targets) / targets)**2,
            axis=1
        )

    def assign_folds(
        subjects,
        n_folds,
        rng,
        weights=(3.0, 2.0, 1.0),
        n_restarts=200,
    ) -> dict[int, list[int]]:
        weights = np.asarray(weights, dtype=float)

        counts = np.array([
            subject_counts(s) for s in subjects
        ])

        targets = np.maximum(counts.sum(axis=0) / n_folds, 1.0)

        best_score = np.inf
        best_folds = None

        for _ in range(n_restarts):

            ordered_subjects = list(subjects)
            rng.shuffle(ordered_subjects)
            ordered_subjects.sort(
                key=lambda s: s[1],
                reverse=True,
            )

            folds = [[] for _ in range(n_folds)]
            loads = np.zeros((n_folds, 3))

            for subject in ordered_subjects:
                contribution = subject_counts(subject)
                scores = (
                    imbalance_score(loads+contribution, targets, weights)
                    - imbalance_score(loads, targets, weights)
                )

                k = int(np.argmin(scores))

                folds[k].append(subject[0])
                loads[k] += contribution

            score = np.sum(imbalance_score(loads, targets, weights))

            if score < best_score:
                best_score = score
                best_folds = folds

        return {
            k: group for k, group in enumerate(best_folds)
        }


    weights = (3.0, 2.0, 1.0)

    train_fold_subjects = assign_folds(
        train_subject_count_table,
        n_folds,
        rng,
        weights=weights,
    )

    return {-1: test_subjects, **train_fold_subjects}


def assign_prl_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    *,
    subject_col: str = "subid",
    target_col: str = "case_type",
    positive_label: Any = "PRL",
    random_state: int = 42,
) -> pd.Series:
    """Return a 1-based fold ID per row, balancing PRL counts across folds."""
    if df[[subject_col, target_col]].isna().any().any():
        raise ValueError("Subject IDs and case labels must be nonmissing.")

    subjects = (
        df[target_col].eq(positive_label)
        .groupby(df[subject_col], observed=True, sort=False)
        .agg(n_prl="sum", n_lesions="size")
    )
    if not 2 <= n_splits <= len(subjects):
        raise ValueError(f"n_splits must be between 2 and {len(subjects)}.")

    # Randomize ties reproducibly, then place the hardest subjects first.
    subjects = subjects.sample(frac=1, random_state=random_state).sort_values(
        ["n_prl", "n_lesions"], ascending=False
    )

    # Each tuple tracks (PRLs, lesions, subjects) in that fold.
    loads = [(0, 0, 0) for _ in range(n_splits)]
    subject_fold = {}

    for subject, row in subjects.iterrows():
        fold = min(range(n_splits), key=loads.__getitem__)
        n_prl, n_subjects, n_lesions  = loads[fold]
        loads[fold] = (n_prl + row.n_prl, n_subjects + 1, n_lesions + row.n_lesions)
        subject_fold[subject] = fold + 1

    return df[subject_col].map(subject_fold).astype(int).rename("fold")




class PrlKFold(BaseCrossValidator):

    def __init__(
        self,
        n_splits: int = 5,
        *,
        positive_label=1,
        random_state: int = 42,
    ):
        self.n_splits = n_splits
        self.positive_label = positive_label
        self.random_state = random_state

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        return self.n_splits

    def _assign_folds(self, y, groups) -> np.ndarray:
        if groups is None:
            raise ValueError(
                "The 'groups' parameter (subject IDs) must be provided."
            )
        if y is None:
            raise ValueError(
                "The 'y' parameter (target labels) must be provided."
            )

        meta = pd.DataFrame({"subid": np.asarray(groups), "target": np.asarray(y)})
        if meta.isna().any().any():
            raise ValueError(
                "Subject IDs and target labels must be non-missing."
            )

        subjects = (
            meta["target"]
            .eq(self.positive_label)
            .groupby(meta["subid"], observed=True, sort=False)
            .agg(n_prl="sum", n_lesions="size")
        )

        if not 2 <= self.n_splits <= len(subjects):
            raise ValueError(
                f"n_splits must be between 2 and {len(subjects)} subjects."
            )

        # Randomize ties reproducibly, then place largest PRL/lesion counts first
        subjects = subjects.sample(
            frac=1, random_state=self.random_state
        ).sort_values(["n_prl", "n_lesions"], ascending=False)

        # Greedy load balancing: each tuple tracks (PRLs, lesions, subjects)
        loads = [(0, 0, 0) for _ in range(self.n_splits)]
        subject_fold = {}

        for subject, row in subjects.iterrows():
            fold = min(range(self.n_splits), key=loads.__getitem__)
            n_prl, n_lesions, n_subjects = loads[fold]
            loads[fold] = (
                n_prl + row.n_prl,
                n_lesions + row.n_lesions,
                n_subjects + 1,
            )
            subject_fold[subject] = fold

        return meta["subid"].map(subject_fold).to_numpy(dtype=int)

    def split(self, X, y=None, groups=None):
        folds = self._assign_folds(y, groups)
        all_inds = np.arange(len(folds))

        for fold_idx in range(self.n_splits):
            test_inds = np.where(folds == fold_idx)[0]
            train_inds = np.setdiff1d(all_inds, test_inds, assume_unique=True)
            yield train_inds, test_inds