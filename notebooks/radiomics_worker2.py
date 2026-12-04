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

def main(imageName, maskName, labels):
    if (
        imageName is None or maskName is None
    ):  # Something went wrong, in this case PyRadiomics will also log an error
        print("Error getting testcase!")
        sys.exit()

    orig_image = sitk.ReadImage(imageName)
    orig_mask = sitk.ReadImage(maskName)

    applyLog = False
    applyWavelet = False
    settings = {
        "interpolator": sitk.sitkBSpline,
        "resampledPixelSpacing": None,
        "geometryTolerance": 0.001,
        "normalize": True,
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

    all_results = []    
    for label in tqdm(labels, total=len(labels)):
        # Setting for the feature calculation.
        # Currently, resampling is disabled.
        # Can be enabled by setting 'resampledPixelSpacing' to a list of 3 floats (new voxel size in mm for x, y and z)
        settings['label'] = label

        try:
            bb, correctedMask = imageoperations.checkMask(orig_image, orig_mask, **settings)
        except ValueError:
            all_results.append({"label": label})
            continue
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
        #
        shapeFeatures = shape.RadiomicsShape(image, mask, **settings)
        shapeFeatures.enableAllFeatures()

        shape_results = shapeFeatures.execute()

        #
        # Show GLCM features
        #
        glcmFeatures = glcm.RadiomicsGLCM(image, mask, **settings)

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
            "label": label,
            **{f"firstOrder_{k}": float(v) for k,v in first_order_results.items()},
            **{f"shape_{k}": float(v) for k,v in shape_results.items()},
            **{f"glcm_{k}": float(v) for k,v in glcm_results.items()},
            **{f"glrlm_{k}": float(v) for k,v in glrlm_results.items()},
            **{f"glszm_{k}": float(v) for k,v in glszm_results.items()}
        }
        all_results.append(results)

    return all_results

    
if __name__ == "__main__":
    imageName, maskName = sys.argv[1:3]

    labels_list = sys.argv[3]
    output = sys.argv[4]
    with open(labels_list, 'r') as f:
        labels = [int(line.strip()) for line in f.readlines()]
    all_results = main(imageName, maskName, labels)
    with open(output, 'w') as f:
        json.dump(all_results, f)
