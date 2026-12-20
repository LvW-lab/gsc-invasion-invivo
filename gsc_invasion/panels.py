"""Drawing of whole-slice panels on the voxel grid: GSC local cellularity, brain
fill + outline, FN1 overlay; grid and stacked layouts."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from . import config as C
from .grid import bbox, payload
from .errors import PipelineError
from .slices import load_slice, parse_specs


def load_panel_slices(depth, specs=None):
    """-> (specs, slices, payloads) for the representative slices (PANEL_SLICES)."""
    specs = parse_specs(specs)
    picked = [load_slice(s["mouse"], s["position"]) for s in specs]
    payloads = [payload(sl, depth, s["angle"], s["mirror"]) for sl, s in zip(picked, specs)]
    return specs, picked, payloads


def in_panel_order(items, specs):
    """Reorder items (one per spec) to PANEL_ORDER (mouse numbers, top -> bottom);
    mice not listed are left out. PANEL_ORDER None keeps the PANEL_SLICES order."""
    pairs = list(zip(items, specs))
    if C.PANEL_ORDER is None:
        return pairs
    out = []
    for m in C.PANEL_ORDER:
        hit = [ps for ps in pairs if str(ps[1]["mouse"]) == str(m).strip()]
        if not hit:
            raise PipelineError(f"PANEL_ORDER: mouse {m} is not in PANEL_SLICES "
                                f"(have: {', '.join(s['mouse'] for s in specs)})")
        out += hit
    return out


def panel_size(boxes):
    """One shared panel size (um) so every slice is drawn at the same scale."""
    boxes = [bb for bb in boxes if bb]
    if not boxes:
        raise PipelineError("nothing to draw (no GSC objects or brain outline).")
    width = max(bb[1] - bb[0] for bb in boxes) * C.PANEL_PADDING
    height = max(bb[3] - bb[2] for bb in boxes) * C.PANEL_PADDING
    return width, height


def stack_axes(n, width, height):
    """Figure with n panels in one column, touching, so the WT/KO frames of
    neighbouring panels overlap. Exact size. -> (fig, axes top -> bottom)."""
    pw = C.STACK_PANEL_WIDTH_IN
    ph = pw * height / width
    m = C.STACK_FRAME_LW / 72.0                 # margin: half a frame line + a bit
    fw, fh = pw + 2 * m, n * ph + 2 * m
    fig = plt.figure(figsize=(fw, fh))
    axes = [fig.add_axes([m / fw, (m + (n - 1 - k) * ph) / fh, pw / fw, ph / fh])
            for k in range(n)]
    return fig, axes


def voxel_image(keys, vals, b, c):
    """Voxel keys + values -> (image, extent) relative to the centroid c."""
    i0, j0 = keys[:, 0].min(), keys[:, 1].min()
    g = np.full((keys[:, 1].max() - j0 + 1, keys[:, 0].max() - i0 + 1), np.nan)
    g[keys[:, 1] - j0, keys[:, 0] - i0] = vals
    ext = [i0 * b - c[0], (keys[:, 0].max() + 1) * b - c[0],
           j0 * b - c[1], (keys[:, 1].max() + 1) * b - c[1]]
    return g, ext


def _frame(ax, condition, lw):
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_color(C.CONDITION_COLORS.get(condition, "0.5"))
        sp.set_linewidth(lw)


def _center(bb):
    return (0.5 * (bb[0] + bb[1]), 0.5 * (bb[2] + bb[3])) if bb else (0.0, 0.0)


def cellularity_panel(ax, p, spec, width, height):
    """GSC local cellularity (viridis) over the grey brain, with the outline."""
    _frame(ax, p["condition"], 1.2)
    cx, cy = _center(bbox(p))
    bk = p.get("brain_keys")
    if bk is not None and len(bk):
        if p["usable"]:              # grey only where there is no GSC voxel
            gsc = {tuple(k) for k in p["keys"]}
            bk = np.array([k for k in bk if tuple(k) not in gsc]).reshape(-1, 2)
        if len(bk):
            g, ext = voxel_image(bk, 1.0, p["bin_um"], p["centroid"])
            ax.imshow(g, origin="lower", cmap=ListedColormap([C.BRAIN_FILL_COLOR]),
                      vmin=0, vmax=1, interpolation="nearest", zorder=0.5, extent=ext)
    if p["usable"]:
        g, ext = voxel_image(p["keys"], p["vox_dens"], p["bin_um"], p["centroid"])
        ax.imshow(g, origin="lower", cmap=C.CELLULARITY_CMAP, vmin=C.CELLULARITY_VMIN,
                  vmax=C.CELLULARITY_VMAX, extent=ext, interpolation="nearest", zorder=1)
    else:
        ax.text(0.5, 0.5, "no GSC", ha="center", va="center",
                transform=ax.transAxes, fontsize=7, color="0.5")
    for cont in p["contours"]:
        ax.plot(cont[:, 0], cont[:, 1], color=C.BRAIN_CONTOUR_COLOR,
                lw=C.BRAIN_CONTOUR_LW, zorder=2)
    ax.set_xlim(cx - width / 2, cx + width / 2)
    ax.set_ylim(cy - height / 2, cy + height / 2)

    tag = "  MIRRORED" if p["mirror"] else ""
    head = (f"{p['mouse']} ({p['condition']}) pos {spec['position']} "
            f"well {p['well']}\n{p['angle']:+.1f}°{tag}")
    if p["usable"]:
        head += (f"\nD={p['diffuseness']:.3f} c={p['cellularity']:.3f} "
                 f"o={p['occupancy']:.3f}")
    ax.set_title(head, fontsize=7, color="crimson" if p["mirror"] else "black")


def fn1_colormaps():
    """-> (muted GSC cellularity colormap, FN1 magenta colormap)."""
    base = plt.get_cmap(C.FN_GSC_CMAP)
    gsc_cmap = ListedColormap(base(np.linspace(*C.FN_GSC_CMAP_RANGE, 256)))
    return gsc_cmap, LinearSegmentedColormap.from_list("fn1", C.FN_MAGENTA)


def fn1_bbox(p, v):
    """bbox() of the payload, extended by the FN1 voxels v."""
    bb = bbox(p)
    if v is None:
        return bb
    lo = v["keys"] * p["bin_um"] - p["centroid"]
    a = np.vstack([lo, lo + p["bin_um"]])
    box = (a[:, 0].min(), a[:, 0].max(), a[:, 1].min(), a[:, 1].max())
    if bb is None:
        return box
    return (min(bb[0], box[0]), max(bb[1], box[1]), min(bb[2], box[2]), max(bb[3], box[3]))


def fn1_panel(ax, p, v, spec, mode, norm, width, height, gsc_cmap, fn_cmap,
              title=True, frame_lw=1.2):
    """Light grey brain, muted GSC cellularity, FN1 voxels (v) in magenta.
    v None -> no FN1 layer (used for the pHH3 panels)."""
    _frame(ax, p["condition"], frame_lw)
    cx, cy = _center(fn1_bbox(p, v))
    b, c = p.get("bin_um", C.VOXEL_UM), p.get("centroid", np.zeros(2))
    bk = p.get("brain_keys")
    if bk is not None and len(bk):
        g, ext = voxel_image(bk, 1.0, b, c)
        ax.imshow(g, origin="lower", cmap=ListedColormap([C.FN_BRAIN_COLOR]), vmin=0,
                  vmax=1, interpolation="nearest", extent=ext, zorder=0.5)
    if p["usable"]:
        g, ext = voxel_image(p["keys"], p["vox_dens"], b, c)
        ax.imshow(g, origin="lower", cmap=gsc_cmap, vmin=C.CELLULARITY_VMIN,
                  vmax=C.CELLULARITY_VMAX, alpha=C.FN_GSC_ALPHA,
                  interpolation="nearest", extent=ext, zorder=1)
    if v is not None:
        vals = np.where(np.isfinite(v[mode]), v[mode], norm.vmin)   # present = at least light
        g, ext = voxel_image(v["keys"], np.clip(vals, norm.vmin, norm.vmax), b, c)
        ax.imshow(g, origin="lower", cmap=fn_cmap, norm=norm, alpha=C.FN_ALPHA,
                  interpolation="nearest", extent=ext, zorder=1.5)
    for cont in p["contours"]:
        ax.plot(cont[:, 0], cont[:, 1], color=C.BRAIN_CONTOUR_COLOR,
                lw=C.BRAIN_CONTOUR_LW, zorder=2)
    ax.set_xlim(cx - width / 2, cx + width / 2)
    ax.set_ylim(cy - height / 2, cy + height / 2)
    if not title:
        if C.STACK_LABELS:
            ax.text(0.02, 0.97, f"{p['mouse']} pos {spec['position']}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=5, color="0.3")
        return
    tag = "  MIRRORED" if p["mirror"] else ""
    nfn = 0 if v is None else len(v["keys"])
    ax.set_title(f"{p['mouse']} ({p['condition']}) pos {spec['position']} well {p['well']}"
                 f"\n{p['angle']:+.1f}°{tag}   FN1 voxels: {nfn}", fontsize=7,
                 color="crimson" if p["mirror"] else "black")
