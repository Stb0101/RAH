#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ROI utilities for Region-Aware Hierarchical Brain Encoder (v2).

5+1 brain region partition aligned with NSD official functional localizers
and OTAlignment (ICCV 2025) Table 2.

NSD ROI sources (ppdata/subjXX/func1pt8mm/roi/):
  - prf-visualrois: V1v(1), V1d(2), V2v(3), V2d(4), V3v(5), V3d(6), hV4(7)
  - floc-faces: OFA(1), FFA-1(2), FFA-2(3), mTL-faces(4), aTL-faces(5)
  - floc-places: OPA(1), PPA(2), RSC(3)
  - floc-bodies: EBA(1), FBA-1(2), FBA-2(3), mTL-bodies(4)
  - floc-words: OWFA(1), VWFA-1(2), VWFA-2(3), mfs-words(4), mTL-words(5)

Overlap policy: regions are allowed to overlap (a voxel can belong to
multiple regions, e.g. vision & face). This matches the OT paper's
counting convention. Only the 'other' region is strictly the remainder.
"""

import os
import numpy as np
import torch

try:
    import nibabel as nib
    HAS_NIBABEL = True
except ImportError:
    HAS_NIBABEL = False


# ============================================================
# Region definitions (5+1, NSD-aligned)
# ============================================================

# Specialized regions FIRST (get priority in dedup), then vision, then other.
# OrderedDict behavior guaranteed in Python 3.7+.
REGION_CONFIG = {
    'face': {
        'rois': {'floc-faces': [1, 2, 3, 4, 5]},  # OFA, FFA-1, FFA-2, mTL-faces, aTL-faces
        'num_tokens': 16,
    },
    'place': {
        'rois': {'floc-places': [1, 2, 3]},  # OPA, PPA, RSC
        'num_tokens': 32,
    },
    'body': {
        'rois': {'floc-bodies': [1, 2, 3, 4]},  # EBA, FBA-1, FBA-2, mTL-bodies
        'num_tokens': 48,
    },
    'word': {
        'rois': {'floc-words': [1, 2, 3, 4, 5]},  # OWFA, VWFA-1/2, mfs-words, mTL-words
        'num_tokens': 24,
    },
    'vision': {
        'rois': {'prf-visualrois': [1, 2, 3, 4, 5, 6, 7]},  # V1v-V3d, hV4
        'num_tokens': 80,
    },
    'other': {
        'rois': {},  # remainder voxels
        'num_tokens': 56,
    },
}
# Total tokens: 16+32+48+24+80+56 = 256


def get_region_config():
    """Return the 5+1 region grouping configuration."""
    return REGION_CONFIG


# ============================================================
# ROI mask loading
# ============================================================

def _load_volume(filepath):
    """Load a 3D volume from .npy or .nii.gz format."""
    if filepath.endswith('.npy'):
        return np.load(filepath)
    elif filepath.endswith('.nii.gz') or filepath.endswith('.nii'):
        if not HAS_NIBABEL:
            raise ImportError("nibabel is required to load NIfTI files: pip install nibabel")
        return nib.load(filepath).get_fdata()
    return None


def load_roi_masks(nsd_path, subj):
    """Load a complete set of subject-specific ROI masks.

    Missing masks are fatal because replacing the measured functional
    partition would instantiate a different model.
    """
    roi_names = ['prf-visualrois', 'floc-faces', 'floc-places', 'floc-bodies', 'floc-words']
    required_names = ['nsdgeneral', *roi_names]

    search_paths = [
        os.path.join(nsd_path, f'nsddata/ppdata/subj{subj:02d}/func1pt8mm/roi'),
        os.path.join(nsd_path, f'ppdata/subj{subj:02d}/func1pt8mm/roi'),
        os.path.join(nsd_path, f'roi/subj{subj:02d}'),
    ]
    incomplete = []
    for roi_dir in search_paths:
        if not os.path.isdir(roi_dir):
            continue

        masks = {}
        for mask_name in required_names:
            for ext in ['.nii.gz', '.npy']:
                path = os.path.join(roi_dir, f'{mask_name}{ext}')
                if os.path.isfile(path):
                    masks[mask_name] = _load_volume(path)
                    break

        missing = [name for name in required_names if name not in masks]
        if not missing:
            return masks
        incomplete.append(f"{roi_dir}: missing {', '.join(missing)}")

    searched = "\n  ".join(search_paths)
    details = "\n  ".join(incomplete) if incomplete else "no candidate directory exists"
    raise FileNotFoundError(
        f"Complete functional ROI maps are required for subject {subj}. "
        "RAH will not substitute a synthetic partition.\n"
        f"Searched:\n  {searched}\nFound:\n  {details}"
    )


def build_region_indices(nsd_path, subj, region_config=None):
    """
    Build index tensors mapping each brain region to voxel indices
    within the flattened nsdgeneral vector.

    Overlap policy: regions can share voxels (matching OT paper convention).
    Only 'other' is the strict remainder (voxels not in any named region).
    """
    if region_config is None:
        region_config = REGION_CONFIG

    return _build_from_masks(load_roi_masks(nsd_path, subj), region_config)


def _build_from_masks(masks, region_config):
    """Build region indices from actual ROI masks (allows overlap)."""
    nsdgeneral_mask = masks.get('nsdgeneral')
    if nsdgeneral_mask is None:
        raise ValueError("nsdgeneral mask not found")

    expected_shape = nsdgeneral_mask.shape
    for roi_name in ('prf-visualrois', 'floc-faces', 'floc-places',
                     'floc-bodies', 'floc-words'):
        if masks[roi_name].shape != expected_shape:
            raise ValueError(
                f"ROI shape mismatch for {roi_name}: {masks[roi_name].shape} "
                f"!= nsdgeneral {expected_shape}"
            )

    nsd_binary = (nsdgeneral_mask >= 1).astype(np.int32)
    nsd_flat = nsd_binary.flatten()
    nsd_indices = np.where(nsd_flat > 0)[0]
    num_voxels = len(nsd_indices)
    print(f"[roi_utils] nsdgeneral: {num_voxels} voxels")

    # Reverse mapping: volume_index -> nsdgeneral_index
    vol_to_nsd = {}
    for nsd_idx, vol_idx in enumerate(nsd_indices):
        vol_to_nsd[vol_idx] = nsd_idx

    all_assigned = set()  # track for computing 'other'
    region_indices = {}

    for region_name, config in region_config.items():
        if region_name == 'other':
            continue  # handle last as remainder

        indices = set()
        for roi_name, roi_values in config['rois'].items():
            if roi_name not in masks:
                continue
            roi_mask = masks[roi_name].flatten()
            for val in roi_values:
                vol_indices = np.where(roi_mask == val)[0]
                for vi in vol_indices:
                    if vi in vol_to_nsd:
                        indices.add(vol_to_nsd[vi])

        region_indices[region_name] = torch.tensor(sorted(indices), dtype=torch.long)
        if not indices:
            raise ValueError(
                f"Functional factor '{region_name}' contains no nsdgeneral voxels; "
                "check the subject-specific ROI labels and spatial alignment."
            )
        all_assigned |= indices

    # Other = voxels not in ANY named region
    remaining = sorted(set(range(num_voxels)) - all_assigned)
    region_indices['other'] = torch.tensor(remaining, dtype=torch.long)

    # Print region stats
    named_total = sum(len(v) for k, v in region_indices.items() if k != 'other')
    print(f"[roi_utils] Region voxel distribution (total={num_voxels}, "
          f"named={named_total}, other={len(remaining)}, overlap={named_total - (num_voxels - len(remaining))}):")
    for name, idx in region_indices.items():
        print(f"  {name:15s}: {len(idx):5d} voxels, {region_config[name]['num_tokens']:3d} tokens")

    return region_indices


class ROIIndexer:
    """Efficiently slices per-region sub-tensors from flat voxel tensor."""
    def __init__(self, region_indices, device='cpu'):
        self.region_names = list(region_indices.keys())
        self.indices = {k: v.to(device) for k, v in region_indices.items()}

    def split(self, voxels):
        return {name: voxels[:, idx] for name, idx in self.indices.items()}

    def to(self, device):
        self.indices = {k: v.to(device) for k, v in self.indices.items()}
        return self

    def region_sizes(self):
        return {name: len(idx) for name, idx in self.indices.items()}
