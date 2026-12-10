# %%
import json
import os
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import numpy.typing as npt
import pandas as pd
from loguru import logger
from tqdm import tqdm

from prl.classification.geometry import (
    extract_all_rim_features,
    get_rim_units2,
)
from prl.core.dataset import Dataset
from prl.core.experiment import Experiment
from prl.helpers.parallel import BetterPool

"""Hard coded things that need to match up
- PRL_DF index
- lesion_index_path

"""
# TODO figure out how to package these
WORKER_SCRIPT = (
    "/home/srs-9/Projects/prl_project/src/prl/classification/pyradiomics_worker.py"
)
PYTHON_39 = "/home/srs-9/Projects/prl_project/.venv-radiomics/bin/python"

PRL_DF = pd.read_csv(
    "/home/srs-9/Projects/prl_project/resources/PRL_spreadsheet-lstai_hessian_split_update_label_reference.csv",
    index_col="subid",
)

CACHE_DIR = Path("/home/srs-9/Projects/prl_project/cache")


def get_subject_prls(a: pd.Series | int) -> npt.NDArray:
    if not isinstance(a, pd.Series):
        a = PRL_DF.loc[a]
    prl_inds = []
    for i in range(1, 21):
        ind = a[f"PRL{i}_label"]
        confidence = a[f"confidence.{i - 1}"]
        if pd.isna(ind) or confidence == "possible":
            continue
        prl_inds.append(int(ind))
    return np.asanyarray(prl_inds)


def radiomics_wrapper(cmd):
    try:
        process = subprocess.run(
            cmd,
            capture_output=True,
            check=True,
            text=True,
        )
    except subprocess.CalledProcessError as e:
        print(e.stdout)
        print(" ".join([str(c) for c in cmd]))
        print(e.stderr)
        return None

    return process


def extract_subject(
    subid: int,
    subject_dir: Path,
    experiment_id: str,
    split: str,
    dataset_type: str = "indexed",
    rater_suffix: str = ""
) -> dict:
    inf_proc_dir = subject_dir / "inference_processed"
    inf_proc_dir.mkdir(exist_ok=True)

    filestem = f"prl_inference_{experiment_id}"
    if split != "testing":
        filestem += "_val"
    inferred_seg_path = subject_dir / f"{filestem}.nii.gz"
    seg_img = nib.load(inferred_seg_path)
    voxel_sizes = seg_img.header.get_zooms()
    seg_arr = np.asanyarray(seg_img.dataobj, dtype=np.uint8)

    lesion_index_path = subject_dir / "lst-ai/lstai_lesion_index_hessian_split.nii.gz"
    prob_map_path = (
        subject_dir / "lst-ai/processing/sub-X_ses-Y_space-FLAIR_seg-lst_prob.nii.gz"
    )

    # === ASSIGN ALL SEGMENTED VOXELS TO LESION INSTANCES ===
    # --- Assign the inferred rim and core segmentations to lesion instances ---
    rim_units, inferred_lesion_units, valid_lesion_ids = get_rim_units2(
        seg_arr, lesion_index_path, prob_map_path
    )

    # --- Save the rim and core unit images ---
    rim_unit_savepath = inf_proc_dir / f"{filestem}_rim_units.nii.gz"
    if not rim_unit_savepath.exists():
        rim_units_img = nib.Nifti1Image(rim_units, affine=seg_img.affine)
        nib.save(rim_units_img, rim_unit_savepath)
    lesion_unit_savepath = inf_proc_dir / f"{filestem}_lesion_units.nii.gz"
    if not lesion_unit_savepath.exists():
        lesion_units_img = nib.Nifti1Image(inferred_lesion_units, affine=seg_img.affine)
        nib.save(lesion_units_img, lesion_unit_savepath)

    # --- Assign the ground truth rim segmentation to lesion instances ---
    groundtruth_rim_units_path = subject_dir / f"prl_seg_def_prob{rater_suffix}_rim_units.nii.gz"
    if dataset_type == "segmented" and not groundtruth_rim_units_path.exists():
        groundtruth_path = subject_dir / f"prl_seg_def_prob{rater_suffix}.nii.gz"
        if not groundtruth_path.exists():
            raise FileNotFoundError(groundtruth_path)
        groundtruth_img = nib.load(groundtruth_path)
        groundtruth_arr = np.asanyarray(groundtruth_img.dataobj, dtype=np.uint8)
        groundtruth_rim_units, _, _ = get_rim_units2(
            groundtruth_arr, lesion_index_path, prob_map_path
        )
        groundtruth_rim_units_img = nib.Nifti1Image(groundtruth_rim_units, affine=groundtruth_img.affine)
        nib.save(groundtruth_rim_units_img, groundtruth_rim_units_path)


    # === FEATURE EXTRACTION ===
    geometry_result = extract_all_rim_features(
        rim_units, inferred_lesion_units, voxel_sizes
    )

    present_rim_ids = {row["label"] for row in geometry_result}
    prl_inds = get_subject_prls(subid)
    all_sub_ids = sorted(set(valid_lesion_ids) | present_rim_ids | set(prl_inds))

    brainmask = subject_dir / "t1.strip_b0_mask.nii.gz"

    with tempfile.TemporaryDirectory() as tmpdirname:
        labels_file = os.path.join(tmpdirname, "labels.txt")
        with open(labels_file, "w") as f:
            f.writelines([str(lab) + "\n" for lab in all_sub_ids])

        outfile = os.path.join(tmpdirname, "t1_rad_out.json")

        t1_image_path = subject_dir / "t1.strip_b0_n4.nii.gz"
        t1_prefix = "t1"

        cmd = [
            PYTHON_39,
            WORKER_SCRIPT,
            "--labels",
            labels_file,
            "--prefix",
            t1_prefix,
            "--brainmask",
            brainmask,
            "--out",
            outfile,
            t1_image_path,
            lesion_unit_savepath,
        ]
        radiomics_wrapper(cmd)
        with open(outfile, "r") as f:
            t1_radiomic_result = json.load(f)

        phase_image_path = subject_dir / "phase.nii.gz"
        phase_prefix = "phase"
        cmd = [
            PYTHON_39,
            WORKER_SCRIPT,
            "--labels",
            labels_file,
            "--prefix",
            phase_prefix,
            "--brainmask",
            brainmask,
            "--out",
            outfile,
            phase_image_path,
            lesion_unit_savepath,
        ]
        radiomics_wrapper(cmd)
        with open(outfile, "r") as f:
            phase_radiomic_result = json.load(f)

        phase_rim_prefix = "phase_rim"
        cmd = [
            PYTHON_39,
            WORKER_SCRIPT,
            "--labels",
            labels_file,
            "--prefix",
            phase_rim_prefix,
            "--brainmask",
            brainmask,
            "--out",
            outfile,
            phase_image_path,
            rim_unit_savepath,
        ]
        radiomics_wrapper(cmd)
        with open(outfile, "r") as f:
            phase_rim_radiomic_result = json.load(f)

    merged = defaultdict(dict)

    for d in [
        *geometry_result,
        *t1_radiomic_result,
        *phase_radiomic_result,
        *phase_rim_radiomic_result,
    ]:
        merged[d["label"]].update(d)

    df = pd.DataFrame.from_records(list(merged.values()), index="label")
    df["isPRL"] = False
    df.loc[prl_inds, "isPRL"] = True
    df["isLesion"] = False
    df.loc[valid_lesion_ids, "isLesion"] = True
    df.insert(0, "subid", subid)
    return df.reset_index()


def extract_subject_wrapper(args):
    return extract_subject(*args)


def extract_all(run_dir, dataset_name=None):
    experiment = Experiment.from_run_dir(run_dir)
    logger.info(f"Experiment: {experiment.id}")
    if dataset_name is None:
        dataset_name = experiment.dataset.name
        dataset = experiment.dataset
    else:
        dataset = Dataset(dataset_name)
    logger.info(f"Dataset: {dataset.name}")

    print(experiment.show_input_config())

    tasks = []
    for subid, rows in dataset.cases.groupby(level="subid"):
        tasks.append(
            (subid, dataset.get_subject(subid).dir, experiment.id, rows.iloc[0].split, dataset.type, dataset.get_rater_suffix(subid))
        )

    all_features = []
    with BetterPool(8) as pool:
        results_iterator = pool.imap_unordered(extract_subject_wrapper, tasks)
        for result in tqdm(results_iterator, total=len(tasks)):
            all_features.append(result)

    full_df = pd.concat(all_features, axis=0).set_index(["subid", "label"]).sort_index()

    savepath = dataset.data_root / f"features_{experiment.id}.csv"
    logger.info(f"Saving to {savepath}")
    full_df.to_csv(savepath)


def main():
    pass


if __name__ == "__main__":
    main()
