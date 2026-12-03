#%%
from __future__ import annotations

import json
import shutil
import subprocess
import sys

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

class LesionSplitter(Protocol):
    """Allows passing splitting function with optional kwargs using partial"""
    def __call__(
        self,
        *,
        binary_mask: Path,
        prob_map: Path,
    ) -> npt.NDArray[np.int32]: ...


def reindex_lesions(
    lesion_index: np.ndarray,
    num_features: int
) -> np.ndarray:
    """Reindex from greatest to smallest size"""
    if num_features > 0:
        counts = np.bincount(lesion_index.ravel())

        sorted_labels = np.argsort(counts[1:])[::-1] + 1

        lut = np.zeros(num_features + 1, dtype=lesion_index.dtype)
        lut[sorted_labels] = np.arange(1, num_features + 1, dtype=lesion_index.dtype)

        relabeled_array = lut[lesion_index]
    else:
        return lesion_index
    return relabeled_array



def split_hessian_approach(
    prob_map: Path,
    binary_mask: Path | None = None,
    prob_thresh: float = 0.5,
    sigma_mm: float = 2.0,
    min_center_voxels: int = 3,
    l1_threshold: float = -1e-4,
    connectivity: Literal[6, 18, 26] = 6,
    return_intermediates: bool = False,
) -> npt.NDArray[np.int32] | tuple[npt.NDArray[np.int32], dict[str, Any]]:
    """
    Split confluent lesions using Hessian-based center detection
    and marker-controlled watershed segmentation.

    Gaussian smoothing is applied to accommodate saturated
    lesion probability maps.
    """
    logger.info("Doing hessian splitting")    
    connectivity_args = {6: 1, 18: 2, 26: 3}

    prob_img = nib.load(prob_map)
    prob = prob_img.get_fdata(dtype=np.float32)
    zooms = prob_img.header.get_zooms()[:3]

    if prob.ndim != 3:
        raise ValueError("Expected a 3D probability map.")

    # Define original lesion tissue
    if binary_mask is not None:
        mask_img = nib.load(binary_mask)

        if mask_img.shape != prob_img.shape:
            raise ValueError("Mask and probability map shapes differ.")

        if not np.allclose(mask_img.affine, prob_img.affine):
            raise ValueError("Mask and probability map affines differ.")

        mask = np.asarray(mask_img.dataobj) > 0

    else:
        mask = prob >= prob_thresh

    conn_structure = ndi.generate_binary_structure(3, connectivity_args[connectivity])

    # Convert physical smoothing scale to voxel units
    sigma_vox = tuple(sigma_mm / z for z in zooms)

    # Smooth probability map for watershed and fallback seeds
    smoothed_prob = ndi.gaussian_filter(
        prob,
        sigma=sigma_vox,
        mode="nearest",
    )

    # Compute Hessian of Gaussian-smoothed probability map
    H_elems = hessian_matrix(
        prob,
        sigma=sigma_vox,
        mode="nearest",
        use_gaussian_derivatives=False,
    )

    # Convert Hessian derivatives to physical units
    # Assumes orthogonal image axes
    sx, sy, sz = zooms

    H_elems = [
        H_elems[0] / sx**2,
        H_elems[1] / (sx * sy),
        H_elems[2] / (sx * sz),
        H_elems[3] / sy**2,
        H_elems[4] / (sy * sz),
        H_elems[5] / sz**2,
    ]

    # Eigenvalues sorted in descending numerical order
    eigvals = hessian_matrix_eigvals(H_elems)
    l1 = eigvals[0]

    del H_elems

    # Detect negative definite Hessian regions
    centers_mask = mask & (l1 < l1_threshold)

    # Identify distinct lesion centers
    center_labels, _ = ndi.label(
        centers_mask,
        structure=conn_structure,
    )

    # Remove small candidate centers
    if min_center_voxels > 1:
        counts = np.bincount(center_labels.ravel())

        valid_ids = counts >= min_center_voxels
        valid_ids[0] = False

        filtered_centers = valid_ids[center_labels]

        center_labels, _ = ndi.label(
            filtered_centers,
            structure=conn_structure,
        )

    # Identify original connected lesions
    orig_labels, num_orig = ndi.label(
        mask,
        structure=conn_structure,
    )

    # Determine which original lesions contain a center
    seeded_components = np.unique(
        orig_labels[center_labels > 0]
    )

    unseeded_components = np.setdiff1d(
        np.arange(1, num_orig + 1),
        seeded_components,
    )

    next_id = int(center_labels.max()) + 1

    # Add fallback centers where Hessian detection failed
    if unseeded_components.size:
        peak_coords = ndi.maximum_position(
            smoothed_prob,
            labels=orig_labels,
            index=unseeded_components,
        )

        for peak_coord in peak_coords:
            center_labels[peak_coord] = next_id
            next_id += 1

    # Partition lesion tissue using marker-controlled watershed
    split_labels = watershed(
        -smoothed_prob,
        markers=center_labels,
        mask=mask,
        connectivity=conn_structure,
    )

    # Verify preservation of original lesion tissue
    if not np.array_equal(split_labels > 0, mask):
        raise RuntimeError(
            "Watershed did not preserve the original lesion mask."
        )

    
    

    if return_intermediates:
        intermediates = {
            "prob": prob,
            "smoothed_prob": smoothed_prob,
            "mask": mask,
            "eigvals": eigvals,
            "l1": l1,
            "centers_mask": centers_mask,
            "center_labels": center_labels,
            "orig_labels": orig_labels,
            "unseeded_components": unseeded_components,
        }

        return split_labels, intermediates
    
    relabeled_array = reindex_lesions(split_labels, split_labels.max())
    return relabeled_array.astype(np.int32)




#%%

import pandas as pd


dataroot = Path("/media/smbshare/srs-9/prl_datasets/3Tpioneer_bids")
other_dataroot = [
    Path("/media/smbshare/srs-9/prl_project/inference_data"),
    Path("/media/smbshare/srs-9/prl_project/data")
]

spreadsheet = "/home/srs-9/Projects/prl_project/resources/PRL_spreadsheet-lstai_update_label_reference.csv"
prl_data = pd.read_csv(spreadsheet, index_col="subid")
import shutil
sigma = 1
thresh_exp = 0
svname = f"lst-ai/lstai_lesion_index_hessian_split.nii.gz"

for subid, row in prl_data.iterrows():
    
    logger.info(f"Starting subject {subid}")
    sesid = row['date_mri']
    work_dir = dataroot / f"sub-ms{subid}/ses-{sesid}"
    lesion_mask = work_dir / "lst-ai/space-flair_seg-lst.nii.gz"
    lesion_pmap = work_dir / "lst-ai/processing/sub-X_ses-Y_space-FLAIR_seg-lst_prob.nii.gz"
    for d in other_dataroot:
        other_work_dir = d / f"sub{subid}-{sesid}"
        if other_work_dir.exists():
            break
    else:
        print(other_work_dir)
        raise

    split_lesions = split_hessian_approach(
        prob_map=lesion_pmap,
        binary_mask=lesion_mask,
        sigma_mm=sigma,
        l1_threshold=0
    )

    mask_img = nib.load(lesion_mask)

    split_img = nib.Nifti1Image(
        split_lesions,
        affine=mask_img.affine,
        header=mask_img.header.copy(),
    )
    split_index_path = work_dir / svname
    copy_path = other_work_dir / svname
    shutil.copy2(split_index_path, copy_path)
    # nib.save(split_img, split_index_path)
# %%
