import pyperclip
from pathlib import Path
import os
import subprocess
import sys
import pandas as pd

from prl.helpers.shell_interface import open_itksnap_workspace_cmd
from prl.helpers.paths import RESOURCES_DIR

new_label_ref = pd.read_csv(RESOURCES_DIR / "PRL_spreadsheet-lstai_update_label_reference.csv",
                        index_col="subid")
old_label_ref = pd.read_csv(RESOURCES_DIR / "PRL_spreadsheet_label_reference.csv",
                        index_col="subid")

other_dataroots = [
    Path("/media/smbshare/srs-9/prl_project/inference_data"),
    Path("/media/smbshare/srs-9/prl_project/data")
]

dataroot = Path("/media/smbshare/3Tpioneer_bids")
new_dataroot = Path("/media/smbshare/srs-9/prl_datasets/3Tpioneer_bids")
# dataroot = Path(os.environ['PRL_DATA_ROOT'])
subid = int(sys.argv[1])
sesid = new_label_ref.loc[subid, "date_mri"]

prl_labels = [
    "lesion.t3m20/prl_mask_def_prob_CH.nii.gz",
    "lesion.t3m20/prl_mask_def_prob_SRS.nii.gz",
    "lesion.t3m20/prl_mask_def_prob_LR.nii.gz",
    "lesion.t3m20/prl_mask_def_prob_SRS_CH.nii.gz",
    "lst-ai/lstai_lesion_index.nii.gz"
]
images = ["flair.nii.gz", "phase.nii.gz"]

# subject_root = dataroot / f"sub{subid}-{sesid}"
subject_root = dataroot / f"sub-ms{subid}/ses-{sesid}"
for lab in prl_labels.copy():
    if not (subject_root / lab).exists():
        prl_labels.remove(lab)

for root in other_dataroots:
    other_subject_root = root / f"sub{subid}-{sesid}"
    if other_subject_root.exists():
        break
else:
    raise FileNotFoundError("Couldnt find other root")

print("Existing labels:")
print("\n".join(prl_labels))
print("\n")

print(f"Total PRL: {new_label_ref.loc[subid, "Total PRL"]}")
for i in range(20):
    lab_col = f"PRL{i+1}_label"
    conf_col = f"confidence.{i}"
    
    if not pd.isna(new_label_ref.loc[subid, lab_col]):
        print(f"{lab_col}: {old_label_ref.loc[subid, lab_col]}, {new_label_ref.loc[subid, lab_col]}, "
              f"confidence: {new_label_ref.loc[subid, conf_col]}")
        
image_paths = [subject_root / im for im in images]
label_paths = [subject_root / lab for lab in prl_labels+["lstai_lesion_index.nii.gz"]]
label_paths += [
    # other_subject_root / "lstai_lesion_index_hessian_sigma2mm_thresh5_split.nii.gz",
    # other_subject_root / "lstai_lesion_index_hessian_sigma2mm_split.nii.gz"
    new_dataroot / f"sub-ms{subid}/ses-{sesid}" / "lst-ai/lstai_lesion_index_hessian_split.nii.gz",
    new_dataroot / f"sub-ms{subid}/ses-{sesid}" / "lesion.t3m20/orig_lesion_index.nii.gz"
]
# label_paths += [new_dataroot / f"sub-ms{subid}/ses-{sesid}" / "prl_index.nii.gz"]

rename_root=("/media/smbshare", "Z:/")
# rename_root = None
cmd = open_itksnap_workspace_cmd(image_paths, labels=label_paths, rename_root=rename_root)
# cmd = open_itksnap_workspace_cmd(image_paths, labels=label_paths)
print(cmd)
print(rf"Z:\3Tpioneer_bids\sub-ms{subid}\ses-{sesid}")
# subprocess.run(cmd, shell=True)
