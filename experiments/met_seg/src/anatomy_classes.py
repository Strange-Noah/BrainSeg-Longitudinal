"""Grouping of FastSurfer v2.6.1 aparc.DKTatlas+aseg labels into anatomy pretraining classes.

Left and right are merged because training uses random 90-degree rotations and flips, which make
the hemisphere ambiguous inside a 224 x 224 crop. DKT cortical parcels are merged into lobes.
Every FastSurfer label must map to a class; an unknown ID raises instead of being dropped silently.

Class 0 is outside the brain (zero T1c), class UNLABELLED_BRAIN is brain signal that FastSurfer left
unlabelled (extra-axial CSF, vessels, dura remnants). IGNORE marks voxels excluded from the loss
(annotated tumour compartments 1-4, dilated).
"""
import numpy as np

CLASS_NAMES = (
    "outside_brain",            # 0
    "cerebral_white_matter",    # 1
    "frontal_cortex",           # 2
    "parietal_cortex",          # 3
    "temporal_cortex",          # 4
    "occipital_cortex",         # 5
    "cingulate_cortex",         # 6
    "insula",                   # 7
    "lateral_ventricles",       # 8
    "third_fourth_ventricles",  # 9
    "thalamus",                 # 10
    "caudate",                  # 11
    "putamen",                  # 12
    "pallidum",                 # 13
    "hippocampus",              # 14
    "amygdala",                 # 15
    "accumbens",                # 16
    "ventral_dc",               # 17
    "brainstem",                # 18
    "cerebellum_cortex",        # 19
    "cerebellum_white_matter",  # 20
    "choroid_plexus",           # 21
    "csf",                      # 22
    "wm_hypointensities",       # 23
    "unlabelled_brain",         # 24
)
NUM_CLASSES = len(CLASS_NAMES)
UNLABELLED_BRAIN = CLASS_NAMES.index("unlabelled_brain")
IGNORE = 255

# aseg IDs (left, right or midline) -> class name
_ASEG = {
    2: "cerebral_white_matter", 41: "cerebral_white_matter",
    4: "lateral_ventricles", 43: "lateral_ventricles",
    5: "lateral_ventricles", 44: "lateral_ventricles",  # inferior lateral ventricle
    14: "third_fourth_ventricles", 15: "third_fourth_ventricles",
    10: "thalamus", 49: "thalamus",
    11: "caudate", 50: "caudate",
    12: "putamen", 51: "putamen",
    13: "pallidum", 52: "pallidum",
    17: "hippocampus", 53: "hippocampus",
    18: "amygdala", 54: "amygdala",
    26: "accumbens", 58: "accumbens",
    28: "ventral_dc", 60: "ventral_dc",
    16: "brainstem",
    8: "cerebellum_cortex", 47: "cerebellum_cortex",
    7: "cerebellum_white_matter", 46: "cerebellum_white_matter",
    31: "choroid_plexus", 63: "choroid_plexus",
    24: "csf",
    77: "wm_hypointensities",
}

# DKT parcels (left-hemisphere ID; right = ID + 1000) -> lobe, checked against FreeSurferColorLUT names
_DKT = {
    1003: ("caudalmiddlefrontal", "frontal_cortex"),
    1012: ("lateralorbitofrontal", "frontal_cortex"),
    1014: ("medialorbitofrontal", "frontal_cortex"),
    1017: ("paracentral", "frontal_cortex"),
    1018: ("parsopercularis", "frontal_cortex"),
    1019: ("parsorbitalis", "frontal_cortex"),
    1020: ("parstriangularis", "frontal_cortex"),
    1024: ("precentral", "frontal_cortex"),
    1027: ("rostralmiddlefrontal", "frontal_cortex"),
    1028: ("superiorfrontal", "frontal_cortex"),
    1008: ("inferiorparietal", "parietal_cortex"),
    1022: ("postcentral", "parietal_cortex"),
    1025: ("precuneus", "parietal_cortex"),
    1029: ("superiorparietal", "parietal_cortex"),
    1031: ("supramarginal", "parietal_cortex"),
    1006: ("entorhinal", "temporal_cortex"),
    1007: ("fusiform", "temporal_cortex"),
    1009: ("inferiortemporal", "temporal_cortex"),
    1015: ("middletemporal", "temporal_cortex"),
    1016: ("parahippocampal", "temporal_cortex"),
    1030: ("superiortemporal", "temporal_cortex"),
    1034: ("transversetemporal", "temporal_cortex"),
    1005: ("cuneus", "occipital_cortex"),
    1011: ("lateraloccipital", "occipital_cortex"),
    1013: ("lingual", "occipital_cortex"),
    1021: ("pericalcarine", "occipital_cortex"),
    1002: ("caudalanteriorcingulate", "cingulate_cortex"),
    1010: ("isthmuscingulate", "cingulate_cortex"),
    1023: ("posteriorcingulate", "cingulate_cortex"),
    1026: ("rostralanteriorcingulate", "cingulate_cortex"),
    1035: ("insula", "insula"),
}

FASTSURFER_TO_CLASS = {label: CLASS_NAMES.index(name) for label, name in _ASEG.items()}
for _left, (_parcel, _lobe) in _DKT.items():
    FASTSURFER_TO_CLASS[_left] = FASTSURFER_TO_CLASS[_left + 1000] = CLASS_NAMES.index(_lobe)

_LOOKUP = np.full(max(FASTSURFER_TO_CLASS) + 1, -1, dtype=np.int16)
for _label, _cls in FASTSURFER_TO_CLASS.items():
    _LOOKUP[_label] = _cls


def map_fastsurfer(labels, brain):
    """FastSurfer label volume plus brain mask (nonzero T1c) -> uint8 class volume."""
    labels = np.asarray(labels)
    present = np.unique(labels)
    unknown = [int(v) for v in present if v != 0 and (v >= len(_LOOKUP) or _LOOKUP[v] < 0)]
    if unknown:
        raise ValueError(f"FastSurfer labels without an anatomy class: {unknown}")
    classes = np.zeros(labels.shape, dtype=np.uint8)
    labelled = labels > 0
    classes[labelled] = _LOOKUP[labels[labelled]].astype(np.uint8)
    classes[brain & ~labelled] = UNLABELLED_BRAIN
    return classes


def check_against_lut(lut_path):
    """Confirm the hard-coded IDs carry the expected names in a FreeSurferColorLUT file."""
    names = {}
    for line in open(lut_path, encoding="utf-8-sig"):
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit():
            names[int(parts[0])] = parts[1]
    for left, (parcel, _) in _DKT.items():
        if names.get(left) != f"ctx-lh-{parcel}" or names.get(left + 1000) != f"ctx-rh-{parcel}":
            raise ValueError(f"DKT ID {left} is not {parcel} in {lut_path}")
    for label in _ASEG:
        if label not in names:
            raise ValueError(f"aseg ID {label} missing from {lut_path}")
    return {label: names[label] for label in sorted(FASTSURFER_TO_CLASS)}
