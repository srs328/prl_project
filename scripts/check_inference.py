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
split_label_ref = pd.read_csv(RESOURCES_DIR / "PRL_spreadsheet-lstai_hessian_split_update_label_reference.csv",
                        index_col="subid")

other_dataroots = [
    Path("/media/smbshare/srs-9/prl_project/inference_data"),
    Path("/media/smbshare/srs-9/prl_project/data")
]

# dataroot = Path(os.environ['PRL_DATA_ROOT'])
subid = int(sys.argv[1])
sesid = split_label_ref.loc[subid, "date_mri"]

prl_labels = [
    "prl_inference_roi_train3_t1_stage8_push_epochs_run1.nii.gz",
    "inference_processed/prl_inference_roi_train3_t1_stage8_push_epochs_run1_clean.nii.gz",
    "inference_processed/prl_inference_roi_train3_t1_stage8_push_epochs_run1_rim_units.nii.gz",
]
images = ["flair.nii.gz", "phase.nii.gz"]

for root in other_dataroots:
    subject_root = root / f"sub{subid}-{sesid}"
    if subject_root.exists():
        break
else:
    raise FileNotFoundError("Couldnt find other root")
for lab in prl_labels.copy():
    if not (subject_root / lab).exists():
        prl_labels.remove(lab)


print("Existing labels:")
print("\n".join(prl_labels))
print("\n")

print(f"Total PRL: {split_label_ref.loc[subid, "Total PRL"]}")
for i in range(20):
    lab_col = f"PRL{i+1}_label"
    conf_col = f"confidence.{i}"
    
    if not pd.isna(split_label_ref.loc[subid, lab_col]):
        print(f"{lab_col}: {split_label_ref.loc[subid, lab_col]}, "
              f"confidence: {split_label_ref.loc[subid, conf_col]}")
        
image_paths = [subject_root / im for im in images]
label_paths = [subject_root / lab for lab in prl_labels+["lst-ai/lstai_lesion_index_hessian_split.nii.gz"]]

rename_root=("/media/smbshare", "Z:/")
# rename_root = None
cmd = open_itksnap_workspace_cmd(image_paths, labels=label_paths, rename_root=rename_root)
# cmd = open_itksnap_workspace_cmd(image_paths, labels=label_paths)
print(cmd)
print(rf"Z:\3Tpioneer_bids\sub-ms{subid}\ses-{sesid}")
# subprocess.run(cmd, shell=True)
