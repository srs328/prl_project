"""Pure geometry functions for 3D mask analysis.

Functions:
    get_convex_hull: ConvexHull of binary mask voxels.
    rim_convex_hull_volume: Convex hull volume in mm^3.
    rim_enclosing_sphere_radius: Radius of smallest enclosing sphere in mm.
    compute_pca_features: PCA-based shape descriptors (sphericity, planarity, linearity).
    compute_radial_metrics: Radial distance statistics from mask centroid.
    
Some considerations:
- How expensive is the computation of convex hull? Should I be careful about only computing it once and making
    sure that it is simply passed to other functions?
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull
from scipy import ndimage
from skimage.segmentation import watershed
from pathlib import Path

import numpy.typing as npt
import nibabel as nib

def get_convex_hull(
    mask: np.ndarray, voxel_sizes: tuple[float, ...] | None = None
) -> ConvexHull | None:
    """Convex hull of binary mask voxels.

    Args:
        mask: 3D boolean/binary array.
        voxel_sizes: If provided, scale voxel coords to mm before computing hull.

    Returns:
        ConvexHull object, or None if fewer than 4 non-coplanar points.
    """
    coords = np.argwhere(mask)
    if len(coords) < 4:
        return None

    if voxel_sizes is not None:
        coords = coords * np.array(voxel_sizes)
    try:
        return ConvexHull(coords)
    except Exception:
        return None


def rim_convex_hull_volume(
    rim_mask: np.ndarray, voxel_sizes: tuple[float, ...]
) -> float | None:
    """Convex hull volume of rim voxels in mm^3.

    Returns None if fewer than 4 non-coplanar rim voxels.
    """
    coords = np.argwhere(rim_mask)
    if len(coords) < 4:
        return None
    coords_mm = coords * np.array(voxel_sizes)
    try:
        hull = ConvexHull(coords_mm)
        return float(hull.volume)
    except Exception:
        return None


def rim_enclosing_sphere_radius(
    rim_mask: np.ndarray, voxel_sizes: tuple[float, ...]
) -> float | None:
    """Radius (mm) of the smallest sphere enclosing all rim voxels.

    Uses convex hull vertices + centroid approach (guaranteed enclosing,
    not mathematically minimal but close for typical rim shapes).
    Returns None if no rim voxels.
    """
    coords = np.argwhere(rim_mask)
    if len(coords) == 0:
        return None
    coords_mm = coords * np.array(voxel_sizes)
    if len(coords) < 4:
        center = coords_mm.mean(axis=0)
        return float(np.max(np.linalg.norm(coords_mm - center, axis=1)))
    try:
        hull = ConvexHull(coords_mm)
        vertices = coords_mm[hull.vertices]
    except Exception:
        vertices = coords_mm
    center = vertices.mean(axis=0)
    return float(np.max(np.linalg.norm(vertices - center, axis=1)))


def compute_pca_features(rim_mask: np.ndarray) -> dict[str, float]:
    """PCA-based shape descriptors for a binary rim mask.

    Fits PCA on voxel coordinates and derives shape ratios from the
    three singular values (largest to smallest: λ1, λ2, λ3):

    - **pca_size**: sum of singular values (overall spread).
    - **pca_sphericity**: λ3/λ1 — 1.0 for a perfect sphere, 0 for flat/linear.
    - **pca_planarity**: (λ2−λ3)/λ1 — high when the shape is disc-like.
    - **pca_linearity**: (λ1−λ2)/λ1 — high when the shape is elongated.

    Returns NaN values if fewer than 3 rim voxels.
    """
    from sklearn.decomposition import PCA
    coords = np.argwhere(rim_mask > 0)
    if len(coords) < 3:
        return {
            "pca_size": np.nan,
            "pca_sphericity": np.nan,
            "pca_planarity": np.nan,
            "pca_linearity": np.nan,
        }

    pca = PCA(n_components=3)
    pca.fit(coords)

    comps = sorted(pca.singular_values_, reverse=True)

    features = {}
    features["pca_size"] = np.sum(comps)
    features["pca_sphericity"] = comps[2] / comps[0] if comps[0] > 0 else np.nan
    features["pca_planarity"] = (comps[1] - comps[2]) / comps[0] if comps[0] > 0 else np.nan
    features["pca_linearity"] = (comps[0] - comps[1]) / comps[0] if comps[0] > 0 else np.nan
    return features


def compute_radial_metrics(rim_mask: np.ndarray) -> dict[str, float]:
    """Radial distance statistics of rim voxels from the mask centroid.

    Computes the Euclidean distance of each rim voxel to the center of
    mass and returns summary statistics:

    - **mean_radius**, **std_radius**, **min_radius**, **max_radius**
    - **radial_cv**: coefficient of variation (std/mean) — low values
      indicate a uniform shell, high values indicate irregular spread.

    Distances are in voxel units. Returns NaN values if no rim voxels.
    """

    coords = np.argwhere(rim_mask > 0)

    if len(coords) == 0:
        return {
            "mean_radius": np.nan,
            "std_radius": np.nan,
            "min_radius": np.nan,
            "max_radius": np.nan,
            "radial_cv": np.nan,
        }

    centroid = ndimage.center_of_mass(rim_mask)
    dists = np.linalg.norm(coords - centroid, axis=1)

    features = {}
    features["mean_radius"] = dists.mean()
    features["std_radius"] = dists.std()
    features["min_radius"] = dists.min()
    features["max_radius"] = dists.max()
    features["radial_cv"] = (
        features["std_radius"] / features["mean_radius"]
        if features["mean_radius"] > 0 else np.nan
    )
    return features


def lesion_pmap_features(rim_mask: np.ndarray, lesion_pmap: np.ndarray) -> dict:
    """Extract features based on the lesion probability map for classification
    This is a function I could add more features to as I think of them. First thoughts:
    - Some cumulative measure of probability within the iron rim (e.g. within the convex hull)
    - Probability at the centroid of the rim_mask
    """
    centroid = ndimage.center_of_mass(rim_mask)
    
    hull = get_convex_hull(rim_mask)
    features = {}
    return features


import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError


def extract_all_rim_features(
    rim_units: np.ndarray,
    lesion_units: np.ndarray,
    voxel_sizes: tuple[float, float, float],
) -> list[dict]:
    """
    Extract PCA, radial, convex hull, and surface coverage features
    for all labeled lesion instances.

    Rim and lesion labels must refer to the same instances.

    Surface coverage is computed as the exposed surface area belonging
    to rim voxels divided by the surface area of the lesion core.

    PCA and radial features use voxel coordinates, while convex hull
    volume and surface areas use physical coordinates (mm).
    """

    STRUCT_6 = ndimage.generate_binary_structure(3, 1)
    voxel_scale = np.asarray(voxel_sizes, dtype=np.float64)

    # Surface area of a voxel face perpendicular to each axis
    face_areas = np.array([
        voxel_scale[1] * voxel_scale[2],
        voxel_scale[0] * voxel_scale[2],
        voxel_scale[0] * voxel_scale[1],
    ])

    def surface_area(mask: np.ndarray, selected: np.ndarray) -> float:
        """
        Sum exposed face areas of selected voxels on the outer
        boundary of mask.
        """
        area = 0.0

        for axis, face_area in enumerate(face_areas):
            # Neighboring voxels along the current axis
            a = [slice(None)] * 3
            b = [slice(None)] * 3
            a[axis] = slice(None, -1)
            b[axis] = slice(1, None)

            a, b = tuple(a), tuple(b)

            # Exposed faces in either direction
            area += face_area * (
                np.count_nonzero(selected[a] & ~mask[b])
                + np.count_nonzero(selected[b] & ~mask[a])
            )

        return float(area)

    # Find bounding boxes for each label
    lesion_slices = ndimage.find_objects(lesion_units)
    rim_slices = ndimage.find_objects(rim_units)

    max_label = max(len(lesion_slices), len(rim_slices))
    results = []

    for label_id in range(1, max_label + 1):
        slc_l = lesion_slices[label_id - 1] if label_id <= len(lesion_slices) else None
        slc_r = rim_slices[label_id - 1] if label_id <= len(rim_slices) else None

        if slc_l is None and slc_r is None:
            continue

        # Combined bounding box
        if slc_l is not None and slc_r is not None:
            slc = tuple(
                slice(min(a.start, b.start), max(a.stop, b.stop))
                for a, b in zip(slc_l, slc_r)
            )
        else:
            slc = slc_l if slc_l is not None else slc_r

        lesion_sub = np.pad(lesion_units[slc] == label_id, 1)
        rim_sub = np.pad(rim_units[slc] == label_id, 1)

        # --------------------------------------------------
        # 1. Rim geometric features
        # --------------------------------------------------

        pts = np.argwhere(rim_sub)
        n_pts = len(pts)
        n_lesion_pts = len(np.argwhere(lesion_sub))
        radial = {
            "mean_radius": np.nan,
            "std_radius": np.nan,
            "min_radius": np.nan,
            "max_radius": np.nan,
            "radial_cv": np.nan,
        }
        pca_feats = {
            "pca_size": np.nan,
            "pca_sphericity": np.nan,
            "pca_planarity": np.nan,
            "pca_linearity": np.nan,
        }
        hull_vol = np.nan

        if n_pts > 0:
            pts_float = pts.astype(np.float64, copy=False)

            centroid = pts_float.mean(axis=0)
            centered = pts_float - centroid
            dists = np.linalg.norm(centered, axis=1)

            mean_r = float(dists.mean())
            std_r = float(dists.std())

            radial = {
                "mean_radius": mean_r,
                "std_radius": std_r,
                "min_radius": float(dists.min()),
                "max_radius": float(dists.max()),
                "radial_cv": std_r / mean_r if mean_r > 0 else np.nan,
            }

            if n_pts >= 3:
                s = np.linalg.svd(centered, compute_uv=False)
                s0 = s[0]

                pca_feats = {
                    "pca_size": float(s.sum()),
                    "pca_sphericity": float(s[2] / s0) if s0 > 0 else np.nan,
                    "pca_planarity": float((s[1] - s[2]) / s0) if s0 > 0 else np.nan,
                    "pca_linearity": float((s0 - s[1]) / s0) if s0 > 0 else np.nan,
                }

            if n_pts >= 4:
                try:
                    hull_vol = float(
                        ConvexHull(pts_float * voxel_scale).volume
                    )
                except QhullError:
                    pass

        # --------------------------------------------------
        # 2. Surface coverage features
        # --------------------------------------------------

        combined = lesion_sub | rim_sub

        lesion_outer = lesion_sub & ~ndimage.binary_erosion(
            lesion_sub, structure=STRUCT_6
        )
        combined_outer = combined & ~ndimage.binary_erosion(
            combined, structure=STRUCT_6
        )
        rim_outer = combined_outer & rim_sub

        n_lesion_outer = int(np.count_nonzero(lesion_outer))
        n_rim_outer = int(np.count_nonzero(rim_outer))

        area_lesion = surface_area(lesion_sub, lesion_sub)
        area_rim = surface_area(combined, rim_sub)

        surface_feats = {
            "lesion_outer_voxels": n_lesion_outer,
            "rim_outer_voxels": n_rim_outer,
            "voxel_surface_ratio": (
                n_rim_outer / n_lesion_outer
                if n_lesion_outer > 0 else np.nan
            ),
            "area_surface_ratio_mm2": (
                area_rim / area_lesion
                if area_lesion > 0 else np.nan
            ),
        }

        # --------------------------------------------------
        # 3. Combine all features
        # --------------------------------------------------

        results.append({
            "label": label_id,
            **pca_feats,
            **radial,
            "convex_hull_volume": hull_vol,
            "n_rim_voxels": n_pts,
            "rim_volume": n_pts*np.prod(voxel_scale),
            "n_lesion_voxels": n_lesion_pts,
            "lesion_volume": n_lesion_pts*np.prod(voxel_scale),
            **surface_feats,
        })

    return results


def extract_rim_features(
    rim_units: np.ndarray, lesion_units: np.ndarray, voxel_sizes: tuple[float, float, float]
) -> list[dict[str, float | None]]:
    """Extracts PCA, radial, and convex hull features for all labels in one pass."""
    # 1. Extract all foreground coordinates and labels in one O(N) pass
    coords = np.argwhere(rim_units > 0)
    if len(coords) == 0:
        return {}

    labels = rim_units[coords[:, 0], coords[:, 1], coords[:, 2]]

    # 2. Group coordinates by label
    order = np.argsort(labels)
    sorted_labels = labels[order]
    sorted_coords = coords[order]

    unique_labels, split_indices = np.unique(sorted_labels, return_index=True)
    coord_groups = np.split(sorted_coords, split_indices[1:])

    voxel_scale = np.asarray(voxel_sizes, dtype=np.float64)
    results = []

    for label_id, pts in zip(unique_labels, coord_groups):
        n_pts = len(pts)
        pts_float = pts.astype(np.float64, copy=False)

        # --- Radial Metrics (replaces ndimage.center_of_mass) ---
        # For a binary mask, center_of_mass is simply pts.mean(axis=0)
        centroid = pts_float.mean(axis=0)
        centered = pts_float - centroid
        dists = np.linalg.norm(centered, axis=1)

        mean_r = float(dists.mean())
        std_r = float(dists.std())
        radial = {
            "mean_radius": mean_r,
            "std_radius": std_r,
            "min_radius": float(dists.min()),
            "max_radius": float(dists.max()),
            "radial_cv": std_r / mean_r if mean_r > 0 else np.nan,
        }

        # --- PCA Features (replaces sklearn.decomposition.PCA) ---
        # np.linalg.svd on centered coords produces the exact same singular values
        if n_pts < 3:
            pca_feats = {
                "pca_size": np.nan,
                "pca_sphericity": np.nan,
                "pca_planarity": np.nan,
                "pca_linearity": np.nan,
            }
        else:
            # svd returns singular values sorted descending automatically
            s = np.linalg.svd(centered, compute_uv=False)
            s0 = s[0]
            pca_feats = {
                "pca_size": float(s.sum()),
                "pca_sphericity": float(s[2] / s0) if s0 > 0 else np.nan,
                "pca_planarity": float((s[1] - s[2]) / s0) if s0 > 0 else np.nan,
                "pca_linearity": float((s0 - s[1]) / s0) if s0 > 0 else np.nan,
            }

        # --- Convex Hull Volume ---
        if n_pts < 4:
            hull_vol = None
        else:
            try:
                hull_vol = float(ConvexHull(pts_float * voxel_scale).volume)
            except Exception:
                hull_vol = None

        results.append({
            "label": int(label_id),
            **pca_feats,
            **radial,
            "convex_hull_volume": hull_vol,
            "n_rim_voxels": n_pts
        })

        #TODO Check the gemini suggested for rim surface area

    return results


def get_rim_units2(
    inferred_seg: Path | np.ndarray,
    lesion_index: Path | np.ndarray,
    prob_map: Path | np.ndarray,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    if isinstance(inferred_seg, Path):
        seg_img = nib.load(inferred_seg)
        inferred_seg = np.asanyarray(seg_img.dataobj, dtype=np.int32)
    if isinstance(lesion_index, Path):
        lesion_index_img = nib.load(lesion_index)
        lesion_index = np.asanyarray(lesion_index_img.dataobj, dtype=np.int32)
    if isinstance(prob_map, Path):
        prob_map = np.asanyarray(nib.load(prob_map).dataobj)

    rim_mask = inferred_seg == 2
    inferred_lesion_mask = inferred_seg == 1
    lesion_mask = lesion_index > 0

    struc_26 = ndimage.generate_binary_structure(3, 3)
    struc_6 = ndimage.generate_binary_structure(3, 1)

    rim_units = np.zeros_like(rim_mask, dtype=np.int32)
    inferred_lesion_units = np.zeros_like(inferred_lesion_mask, dtype=np.int32)
    max_lst_id = int(lesion_index.max())

    # --- PASS 1: Assign rim and inferred core voxels to LST-AI lesion instances ---
    active_p1 = lesion_mask | inferred_lesion_mask | rim_mask
    if np.any(active_p1):
        bbox = ndimage.find_objects(active_p1.astype(np.uint8))[0]
        padded = tuple(
            slice(max(0, s.start - 1), min(dim, s.stop + 1))
            for s, dim in zip(bbox, rim_mask.shape)
        )

        sub_combined = (
            ndimage.binary_dilation(lesion_mask[padded], structure=struc_26)
            | inferred_lesion_mask[padded]
            | rim_mask[padded]
        )
        sub_units = watershed(
            -prob_map[padded],
            markers=lesion_index[padded],
            mask=sub_combined,
            connectivity=struc_26,
        )
        rim_units[padded] = np.where(rim_mask[padded], sub_units, 0)
        inferred_lesion_units[padded] = np.where(
            inferred_lesion_mask[padded], sub_units, 0
        )

    # --- PASS 2: Assign remaining unassigned inferred cores & rims ---
    unassigned_rim = rim_mask & (rim_units == 0)
    unassigned_cores = inferred_lesion_mask & (inferred_lesion_units == 0)
    next_id = max_lst_id + 1

    if np.any(unassigned_rim) or np.any(unassigned_cores):
        active_p2 = unassigned_cores | unassigned_rim

        bbox2 = ndimage.find_objects(active_p2.astype(np.uint8))[0]
        padded2 = tuple(
            slice(max(0, s.start - 1), min(dim, s.stop + 1))
            for s, dim in zip(bbox2, rim_mask.shape)
        )

        sub_cores = unassigned_cores[padded2]
        sub_unassigned_rim = unassigned_rim[padded2]

        # Connected components of novel inferred lesion cores become new markers
        core_labels, n_cores = ndimage.label(sub_cores, structure=struc_6)
        if n_cores > 0:
            core_markers = np.where(core_labels > 0, core_labels + max_lst_id, 0)

            # Assign novel core voxels their new unit IDs directly
            inferred_lesion_units[padded2] += core_markers

            if np.any(sub_unassigned_rim):
                # Elevation: 0 inside cores, increasing outward by Euclidean distance
                dist_surface = ndimage.distance_transform_edt(~sub_cores)
                sub_mask_p2 = (
                    ndimage.binary_dilation(sub_cores, structure=struc_26)
                    | sub_unassigned_rim
                )

                sub_units_p2 = watershed(
                    dist_surface,
                    markers=core_markers,
                    mask=sub_mask_p2,
                    connectivity=struc_26,
                )
                assigned_p2 = np.where(sub_unassigned_rim, sub_units_p2, 0)
                rim_units[padded2] += assigned_p2

            next_id = max_lst_id + n_cores + 1

        # --- PASS 3: Catch pure orphan rim islands with no core at all ---
        still_unassigned = rim_mask & (rim_units == 0)
        if np.any(still_unassigned):
            orphan_labels, n_orphans = ndimage.label(
                still_unassigned, structure=struc_26
            )
            rim_units[still_unassigned] = orphan_labels[still_unassigned] + (
                next_id - 1
            )

    if not np.array_equal((rim_units > 0), rim_mask):
        raise ValueError("Rim units missing voxels from predicted rim mask")
    if not np.array_equal((inferred_lesion_units > 0), inferred_lesion_mask):
        raise ValueError(
            "Inferred lesion units missing voxels from predicted lesion mask"
        )

    expected_indices = np.unique(lesion_index)
    expected_indices = expected_indices[expected_indices > 0]

    return rim_units, inferred_lesion_units, expected_indices


def get_rim_units(
    inferred_seg: Path | np.ndarray,
    lesion_index: Path | np.ndarray,
    prob_map: Path | np.ndarray
) -> tuple[npt.NDArray[np.int32], npt.NDArray]:
    if isinstance(inferred_seg, Path):
        seg_img = nib.load(inferred_seg)
        inferred_seg = np.asanyarray(seg_img.dataobj, dtype=np.int32)
    if isinstance(lesion_index, Path):
        lesion_index_img = nib.load(lesion_index)
        lesion_index = np.asanyarray(lesion_index_img.dataobj, dtype=np.int32)
    if isinstance(prob_map, Path):
        prob_map = np.asanyarray(nib.load(prob_map).dataobj)
    
    rim_mask = inferred_seg == 2
    inferred_lesion_mask = inferred_seg == 1

    lesion_mask = lesion_index > 0

    struc_26 = ndimage.generate_binary_structure(3, 3)
    struc_6 = ndimage.generate_binary_structure(3, 1)

    rim_units = np.zeros_like(rim_mask, dtype=np.int32)
    max_lst_id = int(lesion_index.max())

    # --- PASS 1: Assign rim voxels to LST-AI ground-truth lesion instances ---
    active_p1 = lesion_mask | rim_mask
    if np.any(active_p1):
        bbox = ndimage.find_objects(active_p1.astype(np.uint8))[0]
        padded = tuple(
            slice(max(0, s.start - 1), min(dim, s.stop + 1))
            for s, dim in zip(bbox, rim_mask.shape)
        )

        sub_combined = ndimage.binary_dilation(lesion_mask[padded], structure=struc_26) | rim_mask[padded]
        sub_units = watershed(
            -prob_map[padded],
            markers=lesion_index[padded],
            mask=sub_combined,
            connectivity=struc_26,
        )
        rim_units[padded] = np.where(rim_mask[padded], sub_units, 0)

    # --- PASS 2: Assign remaining unassigned rim voxels via inferred_lesion_mask ---
    unassigned_rim = rim_mask & (rim_units == 0)
    next_id = max_lst_id + 1

    if np.any(unassigned_rim):
        # Exclude LST-AI lesions so inferred cores cannot bridge into LST-AI territory
        novel_inferred_cores = inferred_lesion_mask & ~lesion_mask
        active_p2 = novel_inferred_cores | unassigned_rim

        bbox2 = ndimage.find_objects(active_p2.astype(np.uint8))[0]
        padded2 = tuple(
            slice(max(0, s.start - 1), min(dim, s.stop + 1))
            for s, dim in zip(bbox2, rim_mask.shape)
        )

        sub_cores = novel_inferred_cores[padded2]
        sub_unassigned = unassigned_rim[padded2]

        # Connected components of novel inferred lesion cores become new markers
        core_labels, n_cores = ndimage.label(sub_cores, structure=struc_6)
        if n_cores > 0:
            core_markers = np.where(core_labels > 0, core_labels + max_lst_id, 0)
            # Elevation: 0 inside cores, increasing outward by Euclidean distance
            dist_surface = ndimage.distance_transform_edt(~sub_cores)
            sub_mask_p2 = ndimage.binary_dilation(sub_cores, structure=struc_26) | sub_unassigned

            sub_units_p2 = watershed(
                dist_surface,
                markers=core_markers,
                mask=sub_mask_p2,
                connectivity=struc_26,
            )
            assigned_p2 = np.where(sub_unassigned, sub_units_p2, 0)
            rim_units[padded2] += assigned_p2
            next_id = max_lst_id + n_cores + 1

        # --- PASS 3 (Optional): Catch pure orphan rim islands with no core at all ---
        still_unassigned = rim_mask & (rim_units == 0)
        if np.any(still_unassigned):
            orphan_labels, n_orphans = ndimage.label(still_unassigned, structure=struc_26)
            rim_units[still_unassigned] = orphan_labels[still_unassigned] + (next_id - 1)

    if not np.array_equal((rim_units > 0), (rim_mask > 0)):
        raise ValueError("Rim units missing voxels from predicted rim mask")
    return rim_units, np.unique(lesion_index)[1:]


