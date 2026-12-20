"""Study paths, study metadata and the settings shared by every analysis.

Paths are set with ``set_paths()`` (the scripts call it from their command-line
arguments, see ``gsc_invasion.cli``). Every other value can be changed here or
overridden at run time (``config.NAME = value``) before an analysis runs.

Expected layout of the study folder::

    <study_dir>/
        ivis/ivis.txt                               BLI total flux per week
        confocal/<mouse>/statistics/**/*detailed.csv    Imaris statistics per slice
        confocal/<IMS_EXPORT_SUBDIR>/<mouse>/*.ims       Imaris images per slice
        confocal/brain_masks/                        written by 02_brain_masks.py
        confocal/reference-orientation/rot_slices.csv  angle / mirror per slice
"""

import os

# ----------------------------------------------------------------------------
# PATHS (set by set_paths)
# ----------------------------------------------------------------------------
STUDY_DIR = None
IVIS_FILE = None          # BLI per week (tab separated: Animal, Condition, <weeks>)
CONFOCAL_DIR = None       # <mouse>/<subdir>/... statistics CSVs
IMS_EXPORT_DIR = None     # <mouse>/*.ims
BRAIN_MASK_DIR = None     # brain masks (.npz), one per slice
ORIENTATION_CSV = None    # mouse, position, angle_deg, mirror
OUTPUT_DIR = None         # figures and tables

IMS_EXPORT_SUBDIR = "ims-export"      # sub-folder of confocal/ holding the .ims exports


def set_paths(study_dir, output_dir=None):
    """Derive every input path from the study folder; outputs go to output_dir."""
    global STUDY_DIR, IVIS_FILE, CONFOCAL_DIR, IMS_EXPORT_DIR, BRAIN_MASK_DIR
    global ORIENTATION_CSV, OUTPUT_DIR
    STUDY_DIR = study_dir
    IVIS_FILE = os.path.join(study_dir, "ivis", "ivis.txt")
    CONFOCAL_DIR = os.path.join(study_dir, "confocal")
    IMS_EXPORT_DIR = os.path.join(CONFOCAL_DIR, IMS_EXPORT_SUBDIR)
    BRAIN_MASK_DIR = os.path.join(CONFOCAL_DIR, "brain_masks")
    ORIENTATION_CSV = os.path.join(CONFOCAL_DIR, "reference-orientation", "rot_slices.csv")
    OUTPUT_DIR = output_dir or os.path.join(os.getcwd(), "output")


def out_dir(*parts):
    """<OUTPUT_DIR>/<parts>, created if needed."""
    if OUTPUT_DIR is None:
        raise RuntimeError("paths not set: call config.set_paths(study_dir) first")
    path = os.path.join(OUTPUT_DIR, *parts)
    os.makedirs(path, exist_ok=True)
    return path


# ----------------------------------------------------------------------------
# STUDY METADATA
# ----------------------------------------------------------------------------
# PLACEHOLDER VALUES: replace them with the study's own, here or in a local
# settings file passed with --config (see README).

# mouse -> condition
CONDITIONS = {
    "1001": "WT", "1002": "WT", "1003": "WT",
    "2001": "KO", "2002": "KO", "2003": "KO",
}
GROUPS = ("WT", "KO")
CONDITION_COLORS = {"WT": "#4C72B0", "KO": "#C44E52"}

# per mouse: plate well -> brain slice position along the anterior-posterior axis
MOUSE_ORDER = {
    "1001": {"A1": 5, "A2": 4, "A3": 3, "A4": 2, "A5": 1},
    "1002": {"B1": 5, "B2": 4, "B3": 3, "B4": 2, "B5": 1},
    "1003": {"C1": 1, "C2": 2, "C3": 3, "C4": 4, "C5": 5},
    "2001": {"A1": 5, "A2": 4, "A3": 3, "A4": 2, "A5": 1},
    "2002": {"B1": 5, "B2": 4, "B3": 3, "B4": 2},
    "2003": {"D6": 2, "C6": 3, "B6": 4, "A6": 5},
}

# sub-folder of <CONFOCAL_DIR>/<mouse> that holds the statistics CSVs
DEFAULT_SUBDIR = "statistics"
MOUSE_SUBDIR = {}                # per-mouse exceptions, e.g. {"1001": "2024-01-31"}

# ----------------------------------------------------------------------------
# IMARIS STATISTICS CSVs
# ----------------------------------------------------------------------------
TARGET_SURFACE = "GSC"                 # "Component Name" of the tumour cells
BRAIN_SURFACE = "Brain"
FN1_SURFACE = "FN1"
PH3_SURFACE = "pH3"
FILE_SUFFIX = "detailed.csv"
FOLDER_MUST_CONTAIN = ("onepage", "detailed_statistics")
SLICE_REGEX = r"[\\/]([A-Za-z]+\d+)[\\/]"   # well from the folder name
PREFER_PATH_CONTAINS = "-split"            # preferred file when a well has several
POSITION_KEY = "number"                    # "number" or "well"
BRAIN_AREA_METHOD = "area_over_2"          # or "volume_over_thickness"
SLICE_THICKNESS_UM = 500.0                 # only for "volume_over_thickness"

# ----------------------------------------------------------------------------
# VOXEL GRID
# ----------------------------------------------------------------------------
VOXEL_UM = 175.0                 # x-y voxel edge for cellularity / occupancy
DEPTH_UM = "cache"               # imaged depth H: "cache" (median p1-p99 GSC z span over
                                 # every slice, computed once) or a number in um
FALLBACK_DEPTH_UM = 100.0        # used when no slice has enough objects

# ----------------------------------------------------------------------------
# BRAIN MASKS from the .ims Hoechst channel. Changing one of these makes
# 02_brain_masks.py redo every mask.
# ----------------------------------------------------------------------------
IMS_CHANNEL = None                                      # channel index; None -> by name
IMS_CHANNEL_NAMES = ["hoechst", "dapi", "405", "nuc"]   # first name match wins
IMS_TARGET_PIXEL_UM = 10.0     # resolution level with the pixel size closest to this
IMS_SMOOTH_UM = 20.0           # Gaussian smoothing before the cut
IMS_THRESHOLD_SCALE = 1.0      # x the Otsu cut on log intensity
IMS_CLOSE_UM = 100.0           # closes gaps narrower than ~this, then fills holes
IMS_MIN_PIECE_FRAC = 0.05      # drop pieces smaller than this x the largest one

# per-slice mask settings, (mouse, position) -> options of ims.brain_mask().
# Preview with 03_preview_mask_tweaks.py; applied by 02_brain_masks.py.
MASK_TWEAKS = {
    ("1002", 3): {"threshold": 150},
}

# how masks are drawn on the voxel grid
MASK_FLIP_Y = False
MASK_DOWNSAMPLE = 1              # integer stride for very large masks
MIN_CONTOUR_UM = 500.0           # drop outline fragments shorter than this

# ----------------------------------------------------------------------------
# REPRESENTATIVE SLICES (panels): mouse, position, angle_deg, mirror.
# Mirror (x -> -x) first, then rotate about the volume-weighted GSC centroid.
# ----------------------------------------------------------------------------
PANEL_SLICES = """
1001, 2, -5.0, True
1002, 2, 10.0, False
2001, 2, 0.0, True
2002, 2, -175.0, False
"""
PANEL_ORDER = [1002, 1001, 2001, 2002]    # top -> bottom; None = as listed above

PANEL_NCOLS = 3                  # grid layout: panels per row
PANEL_WIDTH_IN = 4.0             # grid layout: width per panel
PANEL_PADDING = 1.05             # margin around the brain outline
STACK_PANEL_WIDTH_IN = 1.6       # stacked layout: width of each panel
STACK_FRAME_LW = 1.2             # stacked layout: WT/KO frame line width (pt)
STACK_LABELS = False             # small "mouse pos" label inside each stacked panel

CELLULARITY_CMAP = "viridis"
CELLULARITY_VMIN, CELLULARITY_VMAX = 0.0, 1.0
BRAIN_CONTOUR_COLOR = "0.15"
BRAIN_CONTOUR_LW = 0.9
BRAIN_FILL_COLOR = "0.85"

# ----------------------------------------------------------------------------
# FN1
# ----------------------------------------------------------------------------
FN_SOURCE = "ims"              # "ims": FN1 pixels from the .ims FN1 channel, seeded by
                               # the FN1 surfaces; "surfaces": one voxel per surface
FN_CHANNEL = 3                 # intensity column of the CSV (Ch=3)
FN_INTENSITY_STAT = "mean"     # "mean", "max" or "sum" ("surfaces" only)
FN_INTENSITY_DROP_ABOVE = None # drop FN1 objects brighter than this (artefacts)
FN_NEAR_GSC_UM = 175.0         # keep only FN1 within this distance of a GSC centroid
FN_ONLY_IN_BRAIN = True        # drop FN1 objects outside the brain mask

FN_IMS_CHANNEL = 2             # .ims channel index (0-based): Imaris "Ch=3" = 2
FN_IMS_THRESHOLD = "auto"      # "auto": 5th percentile of the surfaces' Intensity Min
                               # (Otsu if missing), or a number
FN_IMS_SEEDED = True           # keep only bright regions that contain an FN1 surface
FN_IMS_SEED_RADIUS_UM = 20.0   # a centroid counts for a region within this distance
FN_IMS_BG_K = 4.0              # cut >= background median + K x MAD (inside the brain)
FN_IMS_MAX_SPREAD = None       # FN1 may extend at most this x a surface's footprint
                               # radius sqrt(V / (pi H)) from its centroid; None = off
FN_IMS_MIN_SPREAD_UM = 30.0    # ... but always at least this far
FN_IMS_SLICE_THRESHOLD = {}    # per-slice cut, e.g. {("1001", 3): 900}
FN_IMS_SMOOTH_UM = 0.0         # optional smoothing of the projection before the cut
FN_IMS_VOXEL_STAT = "mean"     # "mean" or "max" intensity of the FN1 pixels per voxel

FN_MAGENTA = ["#f6c1ee", "#e040c8", "#a0008c", "#4d0044"]   # low -> high
FN_ALPHA = 0.95
FN_GSC_CMAP = "Greys"          # muted GSC cellularity under the FN1 ...
FN_GSC_CMAP_RANGE = (0.35, 0.8)
FN_GSC_ALPHA = 0.9
FN_BRAIN_COLOR = "0.9"

# ----------------------------------------------------------------------------
# pHH3
# ----------------------------------------------------------------------------
PH3_FILTERS = [                # "below X" -> max, "above X" -> min
    {"column": "Volume", "max": 1.45e4},
    {"column": "Shortest Distance to Surfaces Surfaces=GSC", "max": 105.0},
    {"column": "Intensity Median Ch=4 Img=1", "min": 195.0},
]
PH3_GSC_FILTERS = []           # e.g. {"column": "Volume", "min": 200.0}
PH3_PROX_MIN_UM = 0.0          # keep pHH3 at this distance range from GSC
PH3_PROX_MAX_UM = 105.0
PH3_DERIVE = True              # derive a missing GSC distance from positions + volumes
PH3_DERIVE_METHOD = "gap_both" # "gap_both" | "gap_gsc" | "centroid"
PH3_DERIVE_K = 20              # nearest GSC objects considered
PH3_DERIVE_CALIBRATION = None  # (a, b) -> native ~= a + b * derived

# ----------------------------------------------------------------------------
# OUTPUT
# ----------------------------------------------------------------------------
FORMATS = ("png", "pdf")
