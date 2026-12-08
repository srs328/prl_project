#!/usr/bin/env python
from __future__ import annotations

import sys

import numpy as np
import SimpleITK as sitk

from radiomics import (
    firstorder,
    getTestCase,
    glcm,
    glrlm,
    glszm,
    imageoperations,
    shape,
)
from tqdm import tqdm
import json

# testBinWidth = 25 this is the default bin size
# testResampledPixelSpacing = [3,3,3] no resampling for now.

def normalize_within_brain(image: sitk.Image, brain_mask: sitk.Image | None = None, scale: float = 100.0) -> sitk.Image:
    """Z-score normalize image using only voxels inside brain_mask (or non-zero voxels if None)."""
    arr = sitk.GetArrayFromImage(image).astype(np.float64)
    
    if brain_mask is not None:
        m = sitk.GetArrayFromImage(brain_mask) > 0
    else:
        # Since image is already skull-stripped and N4-corrected, non-zero voxels are brain tissue
        m = arr > 0

    brain_voxels = arr[m]
    mean = np.mean(brain_voxels)
    std = np.std(brain_voxels)

    if std > 0:
        arr = ((arr - mean) / std) * scale

    norm_img = sitk.GetImageFromArray(arr)
    norm_img.CopyInformation(image)
    return norm_img

def main(imageName, maskName, labels, subid, prefix, brainmask):
    if (
        imageName is None or maskName is None
    ):  # Something went wrong, in this case PyRadiomics will also log an error
        print("Error getting testcase!")
        sys.exit()
    subid = int(subid)
    orig_image = sitk.ReadImage(imageName)
    orig_mask = sitk.ReadImage(maskName)
    brainmask = sitk.ReadImage(brainmask)

    applyLog = False
    applyWavelet = False
    settings = {
        "interpolator": sitk.sitkBSpline,
        "resampledPixelSpacing": None,
        "geometryTolerance": 0.001,
        "normalize": False,
        "normalizeScale": 100,  # This allows you to use more or less the same bin width.,
        "binWidth": 5
        }

    #
    # If enabled, resample image (resampled image is automatically cropped.
    #
    interpolator = settings.get("interpolator")
    resampledPixelSpacing = settings.get("resampledPixelSpacing")
    if interpolator is not None and resampledPixelSpacing is not None:
        orig_image, orig_mask = imageoperations.resampleImage(orig_image, orig_mask, **settings)

    if settings.get("normalize"):
        orig_image = imageoperations.normalizeImage(orig_image, **settings)
    orig_image = normalize_within_brain(orig_image, brain_mask=brainmask)
    all_results = []    
    for label in tqdm(labels, total=len(labels)):
        # Setting for the feature calculation.
        # Currently, resampling is disabled.
        # Can be enabled by setting 'resampledPixelSpacing' to a list of 3 floats (new voxel size in mm for x, y and z)
        settings['label'] = label

        try:
            bb, correctedMask = imageoperations.checkMask(orig_image, orig_mask, correctMask=True, **settings)
        except ValueError as e:
            all_results.append({"subid": subid, "label": label})
            if "mask has too few dimensions" in str(e) or "mask only contains 1 segmented voxel" in str(e) or "not present in mask" in str(e):
                continue
            else:
                raise
        if correctedMask is not None:
            mask = correctedMask
        else:
            mask = orig_mask
        image, mask = imageoperations.cropToTumorMask(orig_image, mask, bb)


        # Show the first order feature calculations
        firstOrderFeatures = firstorder.RadiomicsFirstOrder(image, mask, **settings)
        # firstOrderFeatures.enableFeatureByName("Mean", True)
        firstOrderFeatures.enableAllFeatures()
        first_order_results = firstOrderFeatures.execute()

        #
        # Show Shape features
        shapeFeatures = shape.RadiomicsShape(image, mask, **settings)
        shapeFeatures.enableAllFeatures()
        shape_results = shapeFeatures.execute()

        #
        # Show GLCM features
        glcmFeatures = glcm.RadiomicsGLCM(image, mask, **settings)
        glcmFeatures.enableAllFeatures()
        glcm_results = glcmFeatures.execute()

        #
        # Show GLRLM features
        #
        glrlmFeatures = glrlm.RadiomicsGLRLM(image, mask, **settings)
        glrlmFeatures.enableAllFeatures()

        glrlm_results = glrlmFeatures.execute()

        #
        # Show GLSZM features
        #
        glszmFeatures = glszm.RadiomicsGLSZM(image, mask, **settings)
        glszmFeatures.enableAllFeatures()

        glszm_results = glszmFeatures.execute()

        results = {
            "subid": subid,
            "label": label,
            **{f"{prefix}_firstOrder_{k}": float(v) for k,v in first_order_results.items()},
            **{f"{prefix}_shape_{k}": float(v) for k,v in shape_results.items()},
            **{f"{prefix}_glcm_{k}": float(v) for k,v in glcm_results.items()},
            **{f"{prefix}_glrlm_{k}": float(v) for k,v in glrlm_results.items()},
            **{f"{prefix}_glszm_{k}": float(v) for k,v in glszm_results.items()}
        }
        all_results.append(results)

    return all_results

    
if __name__ == "__main__":
    imageName, maskName = sys.argv[1:3]

    labels_list = sys.argv[3]
    subid = int(sys.argv[4])
    prefix = sys.argv[5]
    brainmask = sys.argv[6]
    output = sys.argv[7]
    with open(labels_list, 'r') as f:
        labels = [int(line.strip()) for line in f.readlines()]
    all_results = main(imageName, maskName, labels, subid, prefix, brainmask)
    with open(output, 'w') as f:
        json.dump(all_results, f)
