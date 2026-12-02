"""Editing operations offered by the GUI and the glue that calls :mod:`lib`."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

import lib


@dataclass(frozen=True)
class Param:
    """A numeric/boolean parameter shown in the side panel."""

    key: str
    label: str
    kind: str  # "float" | "int" | "bool"
    default: Any
    minimum: float = 0.0
    maximum: float = 1.0
    step: float = 0.1
    decimals: int = 2
    tooltip: str = ""


@dataclass(frozen=True)
class Operation:
    key: str
    label: str
    group: str  # "Cloning" | "Selection editing"
    needs_source: bool
    reference: str  # where it is described in the paper
    help: str
    params: tuple[Param, ...] = field(default_factory=tuple)
    gradient_guidance: bool = True  # v = grad g, so mean-value coordinates apply


SCALE = Param("scale", "Source scale", "float", 1.0, 0.1, 4.0, 0.05, 2,
              "Resample the source before cloning (also: drag a corner of the patch, "
              "Ctrl+wheel over it, or + / -)")

OPERATIONS: dict[str, Operation] = {op.key: op for op in [
    Operation(
        "seamless", "Seamless cloning", "Cloning", True, "§3, eq. (9)-(11)",
        "Imports the source gradients v = ∇g; the colours at the border of the selection "
        "come from the destination.",
    ),
    Operation(
        "mixed", "Mixed seamless cloning", "Cloning", True, "§3, eq. (12)-(13)",
        "Keeps, edge by edge, the stronger of the source and destination gradients. Use it for "
        "objects with holes, transparent objects or objects next to destination structure.",
        (Param("per_channel", "Choose per channel", "bool", True,
               tooltip="Unchecked: choose by colour-vector magnitude (avoids hue shifts)"),
         Param("soft", "Soft choice", "bool", False,
               tooltip="Poisson solvers: weight the two gradients by their magnitudes "
                       "instead of keeping the stronger one"),
         Param("soft_sharpness", "Soft choice sharpness", "float", 1.0, 0.0, 8.0, 0.5, 1,
               "Poisson solvers, soft choice: 1 weights by magnitude, higher values approach "
               "the hard choice, 0 averages"),
         Param("sharpness", "MVC choice sharpness", "float", 2.0, 0.5, 8.0, 0.5, 1,
               "MVC only: how hard the per-pixel choice between source and destination is"),
         Param("sigma", "MVC choice smoothing", "float", 2.0, 0.0, 10.0, 0.5, 1,
               "MVC only: Gaussian width (pixels) smoothing the per-pixel choice"),
         Param("detail_sigma", "MVC detail scale", "float", 8.0, 0.0, 32.0, 1.0, 1,
               "MVC only: scale (pixels) separating base colour from detail; "
               "0 blends the raw images")),
    ),
    Operation(
        "monochrome", "Monochrome transfer", "Cloning", True, "§3, Fig. 5",
        "Seamless cloning of the source's luminance only: textures and patterns are "
        "transferred without their colour.",
    ),
    Operation(
        "blended", "Averaged gradients", "Cloning", True, "§3, Fig. 6(c)",
        "Linear mix v = w∇g + (1-w)∇f*. Shown in the paper to wash out textures; included "
        "for comparison.",
        (Param("weight", "Source weight w", "float", 0.5, 0.0, 1.0, 0.05, 2),),
    ),
    Operation(
        "flatten", "Texture flattening", "Selection editing", False, "§4, eq. (14)-(15)",
        "Keeps gradients only across Canny edges, washing out fine texture while preserving "
        "the main structure.",
        (Param("low_threshold", "Canny low threshold", "int", 30, 0, 500, 5, 0),
         Param("high_threshold", "Canny high threshold", "int", 90, 0, 500, 5, 0),
         Param("edge_dilation", "Edge dilation (px)", "int", 0, 0, 5, 1, 0)),
        gradient_guidance=False,
    ),
    Operation(
        "illumination", "Local illumination change", "Selection editing", False, "§4, eq. (16)",
        "Compresses large and boosts small log-gradients: brightens under-exposed objects and "
        "tames specular highlights.",
        (Param("alpha", "α (× mean gradient)", "float", 0.2, 0.01, 2.0, 0.05, 2),
         Param("beta", "β", "float", 0.2, 0.0, 1.0, 0.05, 2)),
        gradient_guidance=False,
    ),
    Operation(
        "color", "Local colour change", "Selection editing", False, "§4, Fig. 11 (right)",
        "Imports the gradients of a recoloured copy (RGB channels multiplied by the factors). "
        "Works best when the object differs strongly from its surroundings.",
        (Param("red", "Red factor", "float", 1.5, 0.0, 4.0, 0.1, 2),
         Param("green", "Green factor", "float", 0.5, 0.0, 4.0, 0.1, 2),
         Param("blue", "Blue factor", "float", 0.5, 0.0, 4.0, 0.1, 2)),
    ),
    Operation(
        "decolorize", "Background decolourisation", "Selection editing", False,
        "§4, Fig. 11 (centre)",
        "Keeps the loosely selected object in colour and turns everything else grey.",
    ),
    Operation(
        "tile", "Seamless tiling", "Selection editing", False, "§4, Fig. 12",
        "Makes a rectangular region tileable with periodic boundary conditions. Use the "
        "rectangle tool (no selection = whole image).",
        (Param("repeat", "Preview repetitions", "int", 3, 2, 6, 1, 0),),
    ),
]}


def selection_rect(mask: np.ndarray | None, shape) -> tuple[int, int, int, int]:
    """``(y, x, h, w)`` of the bounding box of ``mask`` (whole image if empty)."""
    if mask is None or not mask.any():
        return 0, 0, int(shape[0]), int(shape[1])
    ys, xs = np.nonzero(mask)
    return int(ys.min()), int(xs.min()), int(np.ptp(ys)) + 1, int(np.ptp(xs)) + 1


def run_operation(
    key: str,
    *,
    target: np.ndarray,
    target_mask: np.ndarray | None = None,
    source: np.ndarray | None = None,
    source_mask: np.ndarray | None = None,
    offset: tuple[int, int] = (0, 0),
    params: dict[str, Any] | None = None,
    solver: str = "direct",
    solver_options: dict[str, Any] | None = None,
) -> lib.EditResult:
    """Run the operation ``key`` and return the :class:`lib.EditResult`."""
    p = dict(params or {})
    kw = {"solver": solver, "solver_options": solver_options}
    op = OPERATIONS[key]
    if op.needs_source:
        if source is None or source_mask is None or not source_mask.any():
            raise ValueError("select a region of the source image first")
        if key == "seamless":
            return lib.seamless_clone(source, target, source_mask, offset, **kw)
        if key == "mixed":
            return lib.mixed_clone(source, target, source_mask, offset,
                                   per_channel=bool(p.get("per_channel", True)),
                                   soft=bool(p.get("soft", False)),
                                   soft_sharpness=float(p.get("soft_sharpness", 1.0)),
                                   sharpness=float(p.get("sharpness", 2.0)),
                                   sigma=float(p.get("sigma", 2.0)),
                                   detail_sigma=float(p.get("detail_sigma", 8.0)), **kw)
        if key == "monochrome":
            return lib.monochrome_transfer(source, target, source_mask, offset, **kw)
        if key == "blended":
            return lib.blended_clone(source, target, source_mask, offset,
                                     weight=float(p.get("weight", 0.5)), **kw)
    if key == "tile":
        return lib.seamless_tile(target, selection_rect(target_mask, target.shape),
                                 solver=solver if solver != "direct" else "auto",
                                 solver_options=solver_options)
    if target_mask is None or not target_mask.any():
        raise ValueError("select a region of the destination image first")
    if key == "flatten":
        return lib.texture_flatten(target, target_mask, low_threshold=p["low_threshold"],
                                   high_threshold=p["high_threshold"],
                                   edge_dilation=int(p["edge_dilation"]), **kw)
    if key == "illumination":
        return lib.illumination_change(target, target_mask, alpha=p["alpha"], beta=p["beta"], **kw)
    if key == "color":
        return lib.color_change(target, target_mask, (p["red"], p["green"], p["blue"]), **kw)
    if key == "decolorize":
        return lib.decolorize_background(target, target_mask, **kw)
    raise KeyError(key)


def comparisons(
    key: str,
    *,
    target: np.ndarray,
    target_mask: np.ndarray | None,
    source: np.ndarray | None,
    source_mask: np.ndarray | None,
    offset: tuple[int, int],
    params: dict[str, Any],
) -> list[tuple[str, Callable[[], np.ndarray]]]:
    """Alternative results to show side by side in the comparison dialog."""
    op = OPERATIONS[key]
    if op.needs_source:
        s, m = source, source_mask
        return [
            ("Cut and paste", lambda: lib.naive_paste(s, target, m, offset)),
            ("Feathering", lambda: lib.feathered_paste(s, target, m, offset)),
            ("Laplacian pyramid", lambda: lib.pyramid_blend(s, target, m, offset)),
            ("OpenCV seamlessClone", lambda: lib.opencv_seamless_clone(s, target, m, offset)),
            ("Seamless cloning", lambda: lib.seamless_clone(s, target, m, offset).image),
            ("Mean-value coordinates", lambda: lib.seamless_clone(
                s, target, m, offset, solver="mvc").image),
            ("Mixed cloning", lambda: lib.mixed_clone(s, target, m, offset).image),
            ("Averaged gradients", lambda: lib.blended_clone(s, target, m, offset).image),
            ("Monochrome transfer", lambda: lib.monochrome_transfer(s, target, m, offset).image),
        ]
    m = target_mask
    ours = ("Poisson (ours)", lambda: run_operation(
        key, target=target, target_mask=m, params=params).image)
    items = [("Original", lambda: target)]
    if key == "flatten":
        items += [ours, ("OpenCV textureFlattening", lambda: lib.opencv_texture_flattening(
            target, m, params["low_threshold"], params["high_threshold"]))]
    elif key == "illumination":
        items += [ours, ("OpenCV illuminationChange", lambda: lib.opencv_illumination_change(
            target, m, params["alpha"], params["beta"]))]
    elif key == "color":
        factors = (params["red"], params["green"], params["blue"])
        items += [ours, ("Direct multiplication", lambda: np.where(
            m[..., None], np.clip(target * np.array(factors), 0, 255), target).astype(np.uint8)),
            ("OpenCV colorChange", lambda: lib.opencv_color_change(target, m, factors))]
    elif key == "decolorize":
        items += [ours, ("Hard mask", lambda: np.where(
            m[..., None], target, lib.image.gray3(target)).astype(np.uint8))]
    else:
        items.append(ours)
    return items
