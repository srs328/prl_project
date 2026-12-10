"""Dataset class — owns data identity, fold assignments, and resolved case paths.

A Dataset is identified by name (e.g. "roi_train2"). All paths, configs,
and defaults are derived from that name. The ``cases`` property provides
a DataFrame of all cases with fully resolved paths — no Experiment needed
for path lookups.
"""

from __future__ import annotations

import json
import os
import random
import re
from collections import defaultdict
from functools import cached_property
from math import floor
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from loguru import logger

from ..helpers import assign_monai_splits_evenly
from ..helpers.paths import (
    DATA_ROOT,
    PROJECT_ROOT,
    TRAIN_ROOT,
    load_config,
)
from .configs import AlgoConfig, PreprocessingConfig

# TODO: this isnt set up for subjects with multiple sessions since Dataset assumes one sesid per subid

random.seed(42)

DEFAULT_EXPAND_XY = 20
DEFAULT_EXPAND_Z = 2
DEFAULT_IMAGES = ["flair", "phase"]


# TODO this class is representative of what i want to do in the next refactor
# this model can represent a real case or a template case since for now Im using templates
#   So labels and images dont need to be real paths
#   Later I could do away with this template approach, once I have more robust manifest tracking
#  /Projects/prl_pipeline-v2/src/prl_pipeline contains a starting point for a refatored approach
class DatalistAbstractEntry(BaseModel):
    model_config = ConfigDict(extra="allow")

    subid: int
    lesion_index: int
    label: os.PathLike
    image: os.PathLike
    case_type: str
    fold: int


class Subject:
    """Lightweight handle for a single subject's paths and data.

    Provides easy access to subject-level files and filtered cases
    without loading everything upfront.
    """

    def __init__(self, data_root: Path, subid: int, sesid: int, bb_suffix: str):
        self.subid = subid
        self.sesid = sesid
        self.session = f"sub{subid}-{sesid}"
        self.dir = data_root / self.session
        self.data_root = data_root
        self.bb_suffix = bb_suffix

    @property
    def bids_path(self) -> Path:
        return Path(f"sub-ms{self.subid}/ses-{self.sesid}")


    @cached_property
    def bounding_boxes(self) -> list[tuple[int, list[int]]]:
        """Parse bounding boxes for this subject at the dataset's expansion params."""
        bbox_file = (
            self.dir / f"lstai_bounding_boxes_{self.bb_suffix}.txt"
        )
        bounding_boxes = []
        with open(bbox_file) as f:
            for line in f:
                parts = line.split()
                index = int(parts[0])
                coords = list(map(int, parts[1:]))
                bounding_boxes.append((index, coords))
        return bounding_boxes


    def load_nifti(self, name: str):
        """Load a top-level NIfTI from the subject directory.

        Args:
            name: Filename stem (e.g. 'flair', 'phase', 'lstai_lesion_index').
                  '.nii.gz' is appended if not present.
        """
        import nibabel as nib

        if not name.endswith(".nii.gz"):
            name = f"{name}.nii.gz"
        return nib.load(str(self.dir / name))

    def __repr__(self) -> str:
        return f"Subject({self.subid}, dir='{self.dir.name}')"


# TODO Remove PreprocessingConfig and AlgoConfig as necessary attributes
#   These should be the purview of Experiment only
#   
#   TODO Remove default images and expand; only default will be prl and lesion prefixes
#       prl and lesion prefix defaults can be overridable

class Dataset:
    """Represents a named dataset with fixed subjects and fold assignments.

    All paths are derived from the dataset name:
      - train_home:    PROJECT_ROOT/training (parent of all datasets)
      - dataset_home:  PROJECT_ROOT/training/{name} (templates, dataset.yaml)
      - work_home:     TRAIN_ROOT/{name} (run directories with model outputs)
      - data_root:     DATA_ROOT (subject imaging data)

    Pass ``preprocess`` to override the default preprocessing config for
    path resolution. When omitted, ``default_preprocess`` from dataset.yaml
    is used.
    """

    def __init__(self, name: str, preprocess: PreprocessingConfig | None = None):
        self.name = name
        config = Dataset.load_config(name)
        self.train_home = config.get("train_home", PROJECT_ROOT / "training")
        self.dataset_home = config.get("dataset_home", PROJECT_ROOT / "training" / name)
        self.work_home = config.get("work_home", TRAIN_ROOT / name)
        self.data_root = Path(config.get("data_root", DATA_ROOT))
        self.type = config.get("type", "segmented")
        self._config = config

        self.n_folds = config["n_folds"]
        self.test_split = config["test_split"]
        self.prl_df_path = Path(config.get("prl_df", None))
        self.subjects_path = Path(config["subjects"])

        self.rater_initials_file = config.get("rater_initials")

        # Parse defaults
        defaults = config.get("defaults", {})
        self.prl_label_prefix = defaults.get("prl_label_prefix", "prl_label")
        self.label_prefix = defaults.get("label_prefix", "lesion")
        preprocess_defaults = defaults.get("preprocessing", {})
        self.default_preprocess = PreprocessingConfig(
            images=preprocess_defaults.get("images", DEFAULT_IMAGES),
            expand_xy=preprocess_defaults.get("expand_xy", DEFAULT_EXPAND_XY),
            expand_z=preprocess_defaults.get("expand_z", DEFAULT_EXPAND_Z),
        )
        training_defaults = defaults.get("training", {})
        if training_defaults is None:
            training_defaults = {}
        self.default_training = AlgoConfig.from_dict(training_defaults)

        self._preprocess = preprocess

    # --- Preprocessing config ---

    @property
    def preprocess(self) -> PreprocessingConfig:
        """Active preprocessing config (explicit override or dataset default)."""
        return self._preprocess or self.default_preprocess

    # --- Lazy-loaded data ---

    @cached_property
    def prl_df(self) -> pd.DataFrame | None:
        if self.prl_df_path is None:
            return None
        prl_df = pd.read_csv(self.prl_df_path, index_col="subid")
        prl_df["date_mri"] = prl_df["date_mri"].astype("Int64")
        return prl_df

    @cached_property
    def subjects(self) -> list[int]:
        with open(self.subjects_path, "r") as f:
            return [int(line.strip()) for line in f.readlines()]

    @cached_property
    def rater_initials(self) -> dict[int, str]:
        result = {}
        if self.rater_initials_file is None:
            return result
        with open(self.rater_initials_file, "r") as f:
            lines = f.readlines()
            for line in lines[1:]:
                subid, initials = line.strip().split(",")
                result[int(subid)] = initials
        return result

    # --- Datalist ---

    @property
    def datalist_template_path(self) -> Path:
        return self.dataset_home / "datalist_template.json"

    @cached_property
    def datalist_template(self) -> dict:
        if not self.datalist_template_path.exists():
            logger.debug(
                f"Datalist template {self.datalist_template_path!r} does not yet exist"
            )
            self.create_datalist_template(rebuild=False)

        with open(self.datalist_template_path, "r") as f:
            datalist_template = json.load(f)

        return datalist_template

    # --- Cases DataFrame ---

    @cached_property
    def cases(self) -> pd.DataFrame:
        """DataFrame of all cases with fully resolved absolute paths.

        Columns: subid, lesion_index, split, case_type, image, label, subject_dir
        Index: (subid, lesion_index)

        Paths are constructed from the datalist template using the active
        preprocessing config (image prefix + expansion suffix). The prepared
        datalist doesn't need to exist on disk — paths are derived from the
        template's directory structure.
        """
        return self._build_cases_df()

    def get_rater_suffix(self, subid) -> str:
        initials = self.rater_initials.get(subid, "")
        if len(initials) > 1 and initials[0] != "_":
            initials = "_" + initials
        return initials


    # this should be updated to use the DatalistEntry basemodel. then it can add the additional columns, maybe
    # using another pydatic model like `DatalistCase`
    def _build_cases_df(self) -> pd.DataFrame:
        template = self.datalist_template
        cfg = self.preprocess
        image_prefix = ".".join(sorted(cfg.images)) + "_"
        bbox_suffix = f"xy{cfg.expand_xy}_z{cfg.expand_z}"

        rows = []

        # Testing cases
        for item in template.get("testing", []):
            case_dir = self.data_root / item["image"]
            item_label = item['label'].rstrip("_") + "_"
            case_type = item.get("case_type", None)
            if case_type is None:
                case_type = _resolve_case_type(item["label"])
            rows.append(
                {
                    "subid": item["subid"],
                    "lesion_index": item["lesion_index"],
                    "split": "testing",
                    "case_type": case_type,
                    "image": case_dir / f"{image_prefix}{bbox_suffix}.nii.gz",
                    "label": self.data_root / f"{item_label}{bbox_suffix}.nii.gz",
                    "subject_dir": case_dir.parent,
                }
            )

        # Training cases (have a fold number)
        for item in template.get("training", []):
            case_dir = self.data_root / item["image"]
            item_label = item['label'].rstrip("_") + "_"
            case_type = item.get("case_type", None)
            if case_type is None:
                case_type = _resolve_case_type(item["label"])
            rows.append(
                {
                    "subid": item["subid"],
                    "lesion_index": item["lesion_index"],
                    "split": f"fold{item['fold']}",
                    "case_type": case_type,
                    "image": case_dir / f"{image_prefix}{bbox_suffix}.nii.gz",
                    "label": self.data_root / f"{item_label}{bbox_suffix}.nii.gz",
                    "subject_dir": case_dir.parent,
                }
            )

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.set_index(["subid", "lesion_index"])
        return df

    # --- Subject lookup ---

    def get_subject_session(self, subid) -> str:
        return f"sub{subid}-{self.prl_df.loc[subid, 'date_mri']}"
    

    def get_subject(self, subid) -> Subject:
        """Get a Subject handle for a given subject ID."""
        return Subject(
            data_root = self.data_root,
            subid=subid, 
            sesid=int(self.prl_df.loc[subid, 'date_mri']), 
            bb_suffix=self.preprocess.suffix
        )

    def _make_template_datalist_entry(
        self, lesion_folder: str, subid: int, lesion_index: int, case_type: str, fold: int
    ) -> DatalistAbstractEntry:
        """If I want to add extra metadata for each entry, I can edit this"""
        label_prefix = self.label_prefix
        if case_type == "PRL":
            label_prefix = self.prl_label_prefix + self.get_rater_suffix(subid)
        rel = lesion_folder.relative_to(self.data_root)
        label = rel / label_prefix
        image = f"{rel}/"

        return DatalistAbstractEntry(
            subid=subid,
            lesion_index=lesion_index,
            label=label,
            image=image,
            case_type=case_type,
            fold=fold,
        )

    # --- Datalist creation ---
    # TODO Refactor this so it takes an assignment function as argument, and I can define mine in helpers
    #   The current implementation can be the default. Refactor the logic so this can use
    #   a common interface and expect e.g a list of test subids and a dict with fold keys and subid lists
    #   or similar
    def create_datalist_template(
            self, assignment_func=assign_monai_splits_evenly, rebuild: bool = False
        ) -> Path | None:
        """Create datalist_template.json with stratified fold assignments.

        Idempotent unless rebuild=True. The template is image-agnostic —
        it stores directory paths, not stacked-image prefixes. Image stack
        composition is determined later by Experiment.prepare_data().

        Returns:
            Path to the written datalist_template.json, or None if skipped.
        """
        output_path = self.datalist_template_path
        label_info_path = output_path.with_name("label_info.json")

        if output_path.exists() and not rebuild:
            logger.info(f"{output_path} exists; use rebuild=True to replace it")
            return None
        elif output_path.exists():
            logger.info(f"Rebuilding datalist template at {output_path!r}")
        else:
            logger.info(f"Creating new datalist template at {output_path!r}")

        # Scan subject directories and categorize PRL vs lesion-only
        subject_folders = {}
        lesion_count_tables = []
        for subid in self.subjects:
            prl_folders = []
            lesion_folders = []
            subid = int(subid)
            sesid = self.prl_df.loc[subid, "date_mri"]
            subject_root = self.data_root / f"sub{subid}-{sesid}"
            prl_labels = {
                int(self.prl_df.loc[subid, f"PRL{i}_label"])
                for i in range(1, 21)
                if self.prl_df.loc[subid, f"confidence.{i - 1}"]
                in ["definite", "probable"]
            }

            folders = [
                Path(item.path)
                for item in os.scandir(subject_root)
                if item.is_dir() and re.match(r"^\d+", item.name)
            ]
            for folder in folders:
                index = int(folder.name)
                if index < 1:
                    continue
                if index in prl_labels:
                    # prl_folders.append((folder, subid, index))
                    prl_folders.append((folder, index))
                else:
                    # lesion_folders.append((folder, subid, index))
                    lesion_folders.append((folder, index))

            subject_folders[subid] = (prl_folders, lesion_folders)
            lesion_count_tables.append((subid, len(prl_folders), len(lesion_folders)))

        fold_assignments = assignment_func(
            lesion_count_tables, self.test_split, self.n_folds
        )

        datalist: dict[str, list] = {"training": [], "testing": []}
        label_types: dict[str, list] = {"prl_labels": [], "lesion_labels": []}

        for fold, subid_list in fold_assignments.items():
            split = "testing" if fold < 0 else "training"
            for subid in subid_list:
                prl_folders, lesion_folders = subject_folders[subid]
                for folder, index in prl_folders:
                    entry = self._make_template_datalist_entry(
                        lesion_folder=folder,
                        subid=subid,
                        lesion_index=index,
                        case_type="PRL",
                        fold=fold,
                    ).model_dump(mode="json")
                    datalist[split].append(entry)
                    label_types["prl_labels"].append(entry["label"])

                for folder, index in lesion_folders:
                    entry = self._make_template_datalist_entry(
                        lesion_folder=folder,
                        subid=subid,
                        lesion_index=index,
                        case_type="Lesion",
                        fold=fold,
                    ).model_dump(mode="json")
                    datalist[split].append(entry)
                    label_types["lesion_labels"].append(entry["label"])

        with open(output_path, "w") as f:
            json.dump(datalist, f, indent=4)

        with open(label_info_path, "w") as f:
            json.dump(label_types, f, indent=4)

        return output_path

    def create_datalist(
        self,
        data_root: Path | str,
        preprocess_cfg: PreprocessingConfig,
        save_name: str | None = None,
        overwrite: bool = False,
    ) -> Path | None:

        pass

    def __repr__(self) -> str:
        pp = self.preprocess
        return (
            f"Dataset('{self.name}', "
            f"images={list(pp.images)}, "
            f"expand_xy={pp.expand_xy}, expand_z={pp.expand_z})"
        )

    @staticmethod
    def load_config(name):
        """Load dataset.yaml by dataset name.

        Looks up PROJECT_ROOT/training/{name}/dataset.yaml, expands tokens,
        and resolves relative paths against the dataset's source_home directory.
        """
        dataset_home = PROJECT_ROOT / "training" / name
        config_path = dataset_home / "dataset.yaml"
        if not config_path.exists():
            raise FileNotFoundError(
                f"Dataset '{name}' not found: {config_path} does not exist"
            )
        config = load_config(config_path, pwd=config_path.parent)

        # Resolve relative paths against dataset_home
        # TODO added this block before I added the ${PWD} token expansion to paths.py
        #   consider maybe just keeping this little block here for backwards compatibility but
        #   making sure to always use ${PWD} to be explicit. OR I could update this block to
        #   go through every key looking for values that look like they are relative path parts
        #   (e.g. anything with a file extension or anything with slashes), and resolving those
        for key in ("subjects", "suffix_to_use"):
            if (
                key in config
                and config[key] is not None
                and not Path(config[key]).is_absolute()
            ):
                config[key] = str(dataset_home / config[key])
            else:
                config[key] = None

        return config


def _make_datalist_entry(
    image_path: os.PathLike,
    label_path: os.PathLike,
    subid: int | None = None,
    lesion_index: int | None = None,
    case_type: str | None = None,
    **kwargs,
):
    return {
        "subid": subid,
        "lesion_index": lesion_index,
        "case_type": case_type,
        "image": str(image_path),
        "label": str(label_path),
        **kwargs,
    }


def _resolve_case_type(label_path: str) -> str:
    """Determine case type from the label filename."""
    if "prl" in Path(label_path).name:
        return "PRL"
    return "Lesion"


# old version which depended on dataset. keep it in case something breaks without it
class Subject2:
    """Lightweight handle for a single subject's paths and data.

    Provides easy access to subject-level files and filtered cases
    without loading everything upfront.
    """

    def __init__(self, subid: int, dataset: Dataset):
        self.subid = subid
        self.dataset = dataset
        self.session = dataset.get_subject_session(subid)
        self.dir = dataset.data_root / self.session

    @cached_property
    def bounding_boxes(self) -> list[tuple[int, list[int]]]:
        """Parse bounding boxes for this subject at the dataset's expansion params."""
        bbox_file = (
            self.dir / f"lstai_bounding_boxes_{self.dataset.preprocess.suffix}.txt"
        )
        bounding_boxes = []
        with open(bbox_file) as f:
            for line in f:
                parts = line.split()
                index = int(parts[0])
                coords = list(map(int, parts[1:]))
                bounding_boxes.append((index, coords))
        return bounding_boxes

    @property
    def cases(self) -> pd.DataFrame:
        """All cases for this subject from the dataset."""
        return self.dataset.cases.loc[self.subid]

    def load_nifti(self, name: str):
        """Load a top-level NIfTI from the subject directory.

        Args:
            name: Filename stem (e.g. 'flair', 'phase', 'lstai_lesion_index').
                  '.nii.gz' is appended if not present.
        """
        import nibabel as nib

        if not name.endswith(".nii.gz"):
            name = f"{name}.nii.gz"
        return nib.load(str(self.dir / name))

    def __repr__(self) -> str:
        return f"Subject({self.subid}, dir='{self.dir.name}')"