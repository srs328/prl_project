#%%
from __future__ import annotations

"""Resolved preprocessing settings, independent of input/output directories."""

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Self
import hashlib


import attrs
from loguru import logger
import nibabel as nib
import numpy as np
from nibabel import data
from tqdm import tqdm

import pandas as pd

from prl.core.dataset import Dataset
from prl.helpers.paths import PACKAGE_ROOT, PROJECT_ROOT

dataroot = Path("/media/smbshare/srs-9/prl_datasets/3Tpioneer_bids")

spreadsheet = "/home/srs-9/Projects/prl_project/resources/PRL_spreadsheet-lstai_update_label_reference.csv"
prl_data = pd.read_csv(spreadsheet, index_col="subid")

# dataset_name = "roi_train3"
dataset = Dataset("roi_train3")
inference_dataset = Dataset("inference_dataset")
# work_home = Path("/media/smbshare/srs-9/fastsurfer")
# dataroot = Path("/media/smbshare/3Tpioneer_bids")
# dataroot = Path("")
#%%
# for subid in subject_sessions:
warnings = []
for subid, row in tqdm(prl_data.iterrows(), total=len(prl_data), desc="Processing subjects", unit="subject"):
    logger.info(f"Starting subject {subid}")

    subject_root = dataroot / f"sub-ms{subid}/ses-{prl_data.loc[subid, "date_mri"]}"

    orig_index_map = subject_root / "lst-ai/lstai_lesion_index.nii.gz"
    orig_index_image = nib.load(orig_index_map)
    orig_index_arr = np.asarray(orig_index_image.dataobj, dtype=np.int32)

    new_index_map = subject_root / "prl_index.nii.gz"
    new_index_image_arr = np.zeros_like(orig_index_arr)
    prl_labels = []
    for i in range(1, 21):
        orig_prl_index = row[f"PRL{i}_label"]
        confidence = row[f"confidence.{i-1}"]
        if np.isnan(orig_prl_index):
            continue
        new_index_image_arr[orig_index_arr==orig_prl_index] = i

    new_index_image = nib.Nifti1Image(
        new_index_image_arr,
        affine=orig_index_image.affine,
        header=orig_index_image.header.copy(),
    )
    nib.save(new_index_image, new_index_map)
