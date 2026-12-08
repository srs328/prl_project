#%%
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Protocol, overload

import nibabel as nib
import numpy as np
from loguru import logger
from scipy import ndimage as ndi
from skimage.feature import hessian_matrix, hessian_matrix_eigvals
from skimage.segmentation import watershed
from tqdm import tqdm

from prl.core.dataset import Dataset
from prl.helpers.paths import PACKAGE_ROOT, PROJECT_ROOT


# Custom sink that uses tqdm.write
class TqdmLoguruStream:
    def write(self, message):
        tqdm.write(message, end='')
    
    def flush(self):
        pass

logger.remove()  # Remove the default handler
logger.add(TqdmLoguruStream(), level="INFO", format="{time:YYYY-MM-DD HH:MM:SS} | {level} | {message}")
# logger.add(sys.stderr, level="INFO")  # Add a new handler with WARNING level
logger.add(PROJECT_ROOT / "scripts" / "lst_ai_pipeline_run.log", level="DEBUG")
lstai_script = PACKAGE_ROOT / "scripts" / "lst_ai.sh"


if TYPE_CHECKING:
    import numpy.typing as npt

LESION_INDEX = "lesion_index.nii.gz"


#%%

import pandas as pd


# dataroot = Path("/media/smbshare/srs-9/thalamus_project/data")
dataroot = Path("/media/smbshare/srs-9/prl_datasets/3Tpioneer_bids")
other_dataroot = [
    Path("/media/smbshare/srs-9/prl_project/inference_data"),
    Path("/media/smbshare/srs-9/prl_project/data")
]

spreadsheet = "/home/srs-9/Projects/prl_project/resources/PRL_spreadsheet-lstai_update_label_reference.csv"
prl_data = pd.read_csv(spreadsheet, index_col="subid")
import shutil
src_file = "lesion.t3m20/orig_lesion_index.nii.gz"
dst_file = "orig_lesion_index.nii.gz"
for subid, row in prl_data.iterrows():
    logger.info(f"Starting subject {subid}")
    sesid = row['date_mri']
    src_dir = dataroot / f"sub-ms{subid}/ses-{sesid}"
    
    for d in other_dataroot:
        dst_dir = d / f"sub{subid}-{sesid}"
        if dst_dir.exists():
            break
    else:
        print(dst_dir)
        raise

    

    src = src_dir / src_file

    if not src.exists():
        # SH = "/home/srs-9/Projects/prl_project/scripts/binarize.sh"
        # in_file = src_dir / "t1.strip_b0.nii.gz"
        # if not in_file.exists():
        #     raise FileNotFoundError()
        # subprocess.run(["bash", SH, str(in_file), str(src)], check=True)
        raise

    dst = dst_dir / dst_file

    if not dst.exists():
        shutil.copy2(src, dst)
# %%
