"""Poisson image editing (Pérez, Gangnet and Blake, SIGGRAPH 2003).

The package is organised along the paper:

=========================  =====================================================
:mod:`lib.domain`          discrete domain Ω, its boundary ∂Ω, unknown numbering
:mod:`lib.guidance`        guidance vector fields (eq. 9-16)
:mod:`lib.system`          sparse linear system of eq. (7)
:mod:`lib.solvers`         direct, Jacobi, SOR, CG, multigrid and DST solvers
:mod:`lib.mvc`             mean-value coordinates cloning (Farbman et al. 2009)
:mod:`lib.editing`         seamless/mixed cloning, monochrome transfer, texture
                           flattening, illumination and colour changes, tiling
:mod:`lib.baselines`       cut-and-paste, feathering, pyramid blending, OpenCV
:mod:`lib.metrics`         energy of eq. (6) split into seam / interior terms
:mod:`lib.timing`          per-stage timing of the pipeline
:mod:`lib.video`           video clips: reading and writing
:mod:`lib.tracking`        following a selected subject through a video
:mod:`lib.video_editing`   cloning into video with temporal coherence
=========================  =====================================================

Quick start::

    from lib import load_image, load_mask, seamless_clone, save_image

    src, dst = load_image("source.jpg"), load_image("target.jpg")
    mask = load_mask("mask.png")              # selection in source coordinates
    result = seamless_clone(src, dst, mask, offset=(40, -25))
    save_image("out.png", result.image)
    print(result.timings)                     # seconds per pipeline stage
"""

from .baselines import (
    feathered_paste,
    naive_paste,
    opencv_color_change,
    opencv_illumination_change,
    opencv_seamless_clone,
    opencv_texture_flattening,
    pyramid_blend,
)
from .domain import Domain, boundary_of, bounding_box
from .editing import (
    EditResult,
    align_source,
    blended_clone,
    color_change,
    decolorize_background,
    guided_interpolation,
    illumination_change,
    membrane_fill,
    mixed_clone,
    monochrome_transfer,
    seamless_clone,
    seamless_tile,
    texture_flatten,
)
from .guidance import GuidanceField
from .image import load_image, load_mask, luminance, save_image, save_mask, tile_image, to_uint8
from .masks import disk_mask, ellipse_mask, polygon_mask, rectangle_mask, stroke_mask
from .metrics import guidance_energy
from .solvers import SOLVER_LABELS, FactorCache, SolveInfo, solve
from .system import assemble, laplacian_matrix, right_hand_side
from .timing import STAGES, StageTimer
from . import mvc, tracking, video, video_editing

__all__ = [
    "Domain", "EditResult", "FactorCache", "GuidanceField", "SOLVER_LABELS", "STAGES",
    "SolveInfo", "StageTimer", "align_source", "assemble", "blended_clone", "boundary_of",
    "bounding_box", "color_change", "decolorize_background", "disk_mask", "ellipse_mask",
    "feathered_paste", "guidance_energy", "guided_interpolation", "illumination_change",
    "laplacian_matrix", "load_image", "load_mask", "luminance", "membrane_fill",
    "mixed_clone", "monochrome_transfer", "naive_paste", "opencv_color_change",
    "opencv_illumination_change", "opencv_seamless_clone", "opencv_texture_flattening",
    "polygon_mask", "pyramid_blend", "rectangle_mask", "right_hand_side", "save_image",
    "save_mask", "seamless_clone", "seamless_tile", "solve", "stroke_mask",
    "texture_flatten", "tile_image", "to_uint8", "mvc", "tracking", "video", "video_editing",
]
