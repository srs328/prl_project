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

sigma = 1
thresh_exp = -5
NEW_INDEX_FILE = f"lst-ai/lstai_lesion_index_hessian_split.nii.gz"
NEW_SPREADSHEET = f"/home/srs-9/Projects/prl_project/resources/PRL_spreadsheet-lstai_hessian_split_update_label_reference.csv"

# orig_dataroot = Path("/media/smbshare/3Tpioneer_bids")
# orig_index_files = [
#     "lesion.t3m20/mlesion_index.t3m20.nii.gz",
#     "lesion.t3m20/centerlesion_analysis/mlesion_index.t3m20.nii.gz"
#     "lesion.t3m20/lesion_index.t3m20.nii.gz",
#     "lesion_index.t3m20.nii.gz"
# ]
orig_spreadsheet = "/home/srs-9/Projects/prl_project/resources/PRL_spreadsheet_label_reference.csv"
prl_data_orig = pd.read_csv(orig_spreadsheet, index_col="subid")

new_index_df = prl_data_orig.copy()

dataroot = Path("/media/smbshare/srs-9/prl_datasets/3Tpioneer_bids")



#%%
# for subid in subject_sessions:
warnings = []
for subid, row in tqdm(prl_data_orig.iterrows(), total=len(prl_data_orig), desc="Processing subjects", unit="subject"):
    logger.info(f"Starting subject {subid}")

    sesid = prl_data_orig.loc[subid, "date_mri"]
    ses_rel = f"sub-ms{subid}/ses-{sesid}"
    subject_root = dataroot / ses_rel

    # for file in orig_index_files:
    #     orig_index_map = subject_root / file
    #     if orig_index_map.exists():
    #         break
    # else:
    #     print(f"Could not find original index map for sub{subid}")
    #     continue

    orig_index_map = subject_root / "lesion.t3m20/orig_lesion_index.nii.gz"
    print(f"Using {orig_index_map} as original lesion index")
    orig_index_image = np.asarray(nib.load(orig_index_map).dataobj, dtype=np.int32)
    orig_max_index = orig_index_image.max()

    new_index_map = subject_root / NEW_INDEX_FILE

    new_index_image = np.asarray(nib.load(new_index_map).dataobj, dtype=np.int32)
    new_max_index = new_index_image.max()

    new_indices = []
    for i in range(1, 21):
        orig_prl_index = row[f"PRL{i}_label"]
        confidence = row[f"confidence.{i-1}"]
        if np.isnan(orig_prl_index):
            continue
        if orig_prl_index > orig_max_index:
            warnings.append(f"Index {orig_prl_index!r} for subject {subid!r} PRL {i!r} not found in original map")
            new_index_df.loc[subid, f"PRL{i}_label"] = 0
            continue

        orig_prl_mask = (orig_index_image == orig_prl_index).astype(np.uint8)
        overlapping_new_indices = np.bincount((orig_prl_mask * new_index_image).ravel())[1:]
        if len(overlapping_new_indices) == 0:
            warnings.append(f"No overlap for {subid!r} PRL {i!r}")
            new_index_df.loc[subid, f"PRL{i}_label"] = 0
            continue

        # assuming that most of the voxels of the original lesion index cover the PRL
        new_prl_index = (
            np.argmax(overlapping_new_indices) + 1
        )
        new_index_df.loc[subid, f"PRL{i}_label"] = int(new_prl_index)
        new_indices.append(new_prl_index)
    if len(new_indices) > len(set(new_indices)):
        warnings.append(f"Subject {subid!r} has non-unique PRL indices")

new_index_df.to_csv(NEW_SPREADSHEET)
with open("convert_lesion_warnings.log", 'w') as f:
    f.writelines([line + "\n" for line in warnings])

# %%
