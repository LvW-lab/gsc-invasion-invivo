# gsc-invasion-invivo

Image analysis pipeline for in vivo glioma stem cell (GSC) invasion in the mouse
brain: tumour growth from bioluminescence imaging (BLI), the diffuseness of GSC
invasion on whole brain slices, and the relation of invasion to fibronectin (FN1)
and to mitosis (phospho-histone H3, pHH3).

This repository holds the analysis code only. It contains no imaging data, no
statistics exports and no results; the mouse identifiers, group assignments and
slice orientations in `gsc_invasion/config.py` are placeholders.

## Input

The pipeline reads two kinds of file produced upstream in Imaris:

* **object statistics**, one "detailed" CSV per brain slice, with a row per
  segmented object and a `Component Name` column naming the surface it belongs to
  (`GSC`, `Brain`, `FN1`, `pH3`);
* **images**, one `.ims` file per brain slice, used for the brain mask (Hoechst
  channel) and for the FN1 signal.

Expected layout of the study folder:

```
<study_dir>/
    ivis/ivis.txt                                    BLI total flux per week
    confocal/<mouse>/statistics/**/*detailed.csv     object statistics per slice
    confocal/<ims export>/<mouse>/*.ims              images per slice
    confocal/brain_masks/                            written by 02_brain_masks.py
    confocal/reference-orientation/rot_slices.csv    angle + mirror per slice
```

Slices are identified by mouse and by position along the anterior-posterior axis;
the plate well of each position is given per mouse in `config.MOUSE_ORDER`.

## Measures

On a grid of 175 µm columns through the imaged depth *H* (the median 1st-to-99th
percentile GSC z span over all slices), per slice:

| | |
|---|---|
| local cellularity | GSC volume in a voxel / voxel volume |
| occupancy | area of the voxels containing GSC / brain area |
| cellularity | total GSC volume / (occupied area × *H*) |
| **diffuseness** | occupancy / cellularity |

Diffuseness separates how widely the tumour is spread from how densely it is packed:
a diffusely infiltrating tumour occupies much of the brain at low local density.

FN1 is taken from the FN1 channel of the image rather than from the segmented
objects alone: the channel is max-projected and thresholded, and only bright regions
that contain an FN1 object are kept, inside the brain mask. The objects therefore
decide *what* counts as FN1 and the image decides *where* it extends. Because FN1
occurs only where there is tumour, it is always normalised to the "GSC region" (brain
within 175 µm of a GSC object) rather than to brain area.

Throughout, the **mouse** is the unit of comparison: slices are averaged or pooled per
mouse before WT and KO are compared (Welch t-test and Mann-Whitney U; log-rank for
the BLI threshold).

## Running

```bash
pip install -r requirements.txt
export PYTHONPATH=.                     # or: pip install -e .
python scripts/01_bli.py --study-dir /path/to/study --out-dir ./output
```

`--study-dir` and `--out-dir` can also be given as `GSC_STUDY_DIR` and
`GSC_OUTPUT_DIR`. `--config my_settings.py` overrides any setting in
`gsc_invasion/config.py` from a local file that stays out of the repository, which is
where the study's own mouse identifiers and group assignments belong.

| script | what it does |
|---|---|
| `01_bli.py` | BLI growth curves; cumulative incidence of reaching a BLI threshold |
| `02_brain_masks.py` | brain mask per slice from the Hoechst channel, with QC figures |
| `03_preview_mask_tweaks.py` | preview per-slice mask settings before applying them |
| `04_diffuseness.py` | diffuseness per slice and per mouse, WT vs KO |
| `05_cellularity_panels.py` | whole-slice cellularity panels and per-slice bars |
| `06_fn1_overlay.py` | FN1 over the cellularity panels |
| `07_fn1_groups.py` | FN1 per mouse, WT vs KO |
| `08_fn1_vs_cellularity.py` | does FN1 follow local cellularity, and differently per group |
| `09_fn1_edge.py` | is FN1 higher near the meninges, and in which compartment |
| `10_ph3_panels.py` | pHH3 panels; pHH3 against local cellularity |
| `11_ph3_vs_fn1.py` | is pHH3 more frequent in FN1-rich voxels |
| `12_ph3_index.py` | overall pHH3 per mm³ GSC, WT vs KO |

Run `02_brain_masks.py` before any script that needs a brain mask (05–11); the masks
are written once and reused. Each script is otherwise independent and prints the
tables behind its figures. The imaged depth *H* and the per-slice terms are cached in
the output folder, so only the first run reads every statistics CSV.

Settings live in two places: per-study values in `gsc_invasion/config.py`, and the
settings of a single analysis in a block at the top of its script.

## Layout

```
gsc_invasion/      config, .ims reader, slice loading, voxel grid, FN1, pHH3,
                   panel drawing, plotting and statistics helpers
scripts/           one script per analysis, numbered in running order
```

Requires Python 3.9 or newer; see `requirements.txt` for the versions used.

## License

MIT, see [LICENSE](LICENSE).
