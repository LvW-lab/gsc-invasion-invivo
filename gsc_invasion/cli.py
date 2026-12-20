"""Command-line arguments shared by the scripts."""

import argparse
import os
import runpy

from . import config as C


def load_settings(path):
    """Run a Python settings file and copy its UPPER_CASE names onto config."""
    values = runpy.run_path(path)
    n = 0
    for k, v in values.items():
        if k.isupper():
            if not hasattr(C, k):
                print(f"[warn] {path}: unknown setting {k}")
            setattr(C, k, v)
            n += 1
    print(f"[info] {n} settings from {path}")


def setup(description):
    """Parse --study-dir / --out-dir / --config, set the paths and return the arguments.

    Defaults: --study-dir $GSC_STUDY_DIR, --out-dir $GSC_OUTPUT_DIR or ./output,
    --config $GSC_CONFIG (optional).
    """
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--study-dir", default=os.environ.get("GSC_STUDY_DIR"),
                    help="study folder (default: $GSC_STUDY_DIR)")
    ap.add_argument("--out-dir", default=os.environ.get("GSC_OUTPUT_DIR"),
                    help="output folder (default: $GSC_OUTPUT_DIR or ./output)")
    ap.add_argument("--config", default=os.environ.get("GSC_CONFIG"),
                    help="Python file with settings that override gsc_invasion/config.py "
                         "(default: $GSC_CONFIG)")
    args = ap.parse_args()
    if not args.study_dir:
        ap.error("give --study-dir or set GSC_STUDY_DIR")
    if not os.path.isdir(args.study_dir):
        ap.error(f"study folder not found: {args.study_dir}")
    if args.config:
        load_settings(args.config)
    C.set_paths(args.study_dir, args.out_dir)
    print(f"[info] study:  {C.STUDY_DIR}\n[info] output: {C.OUTPUT_DIR}")
    return args
