"""Demo scenes shared by the report figures and the GUI's *Examples* menu.

Running ``python -m experiments.scenes`` regenerates

* ``samples/derived/*``  - images derived from the originals (a crop of the
  Hubble deep field and tinted versions of the grey brick / handwriting images);
* ``samples/masks/*``    - the selections, as black/white PNGs;
* ``samples/presets.json`` - one entry per scene, read by the GUI.

Offsets follow the library convention: source pixel ``(y, x)`` lands on
destination pixel ``(y + dy, x + dx)``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import lib
from lib.masks import ellipse_mask, polygon_mask, rectangle_mask

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
DERIVED = SAMPLES / "derived"
MASKS = SAMPLES / "masks"


@dataclass
class Scene:
    """One demo: an operation with its inputs and parameters."""

    key: str
    title: str
    operation: str  # GUI operation key (see gui/operations.py)
    target: str  # path relative to samples/
    source: str | None = None
    source_mask: str | None = None  # mask in source coordinates (cloning)
    target_mask: str | None = None  # mask in target coordinates (selection editing)
    offset: tuple[int, int] = (0, 0)
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""

    def load(self) -> dict[str, np.ndarray]:
        out = {"target": lib.load_image(SAMPLES / self.target)}
        if self.source:
            out["source"] = lib.load_image(SAMPLES / self.source)
        if self.source_mask:
            out["source_mask"] = lib.load_mask(SAMPLES / self.source_mask)
        if self.target_mask:
            out["target_mask"] = lib.load_mask(SAMPLES / self.target_mask)
        return out


# --------------------------------------------------------------------------- derived images


def make_derived() -> None:
    DERIVED.mkdir(parents=True, exist_ok=True)
    hubble = lib.load_image(SAMPLES / "hubble_deep_field.jpg")
    # a face-on spiral galaxy, enlarged 1.6x
    galaxy = cv2.resize(hubble[340:460, 60:180], None, fx=1.6, fy=1.6,
                        interpolation=cv2.INTER_CUBIC)
    lib.save_image(DERIVED / "galaxy.png", galaxy)

    cat = lib.load_image(SAMPLES / "chelsea.png")
    # the cat's face, shrunk to fit inside the coffee cup
    face = cv2.resize(cat[40:300, 60:380], None, fx=0.43, fy=0.43, interpolation=cv2.INTER_AREA)
    lib.save_image(DERIVED / "cat_face.png", face)

    brick = lib.load_image(SAMPLES / "brick.png").astype(np.float64)[..., 0]
    tinted = np.stack([0.95 * brick + 30, 0.55 * brick + 15, 0.35 * brick + 10], axis=-1)
    lib.save_image(DERIVED / "brick_orange.png", tinted)

    text = lib.load_image(SAMPLES / "text.png").astype(np.float64)[..., :1] / 255.0
    paper, ink = np.array([246.0, 244.0, 236.0]), np.array([25.0, 45.0, 160.0])
    lib.save_image(DERIVED / "handwriting_blue.png", text * paper + (1.0 - text) * ink)


# --------------------------------------------------------------------------- scenes


def _shape(name: str) -> tuple[int, ...]:
    return lib.load_image(SAMPLES / name).shape


def build_scenes() -> tuple[list[Scene], dict[str, np.ndarray]]:
    """Scene definitions together with the masks they use (not yet saved)."""
    masks: dict[str, np.ndarray] = {}
    scenes: list[Scene] = []

    rocket = _shape("rocket.jpg")
    galaxy = _shape("derived/galaxy.png")
    gc = galaxy[0] // 2  # the galaxy sits in the middle of its crop

    face = _shape("derived/cat_face.png")
    fy, fx = face[0] // 2, face[1] // 2
    masks["cat_face"] = ellipse_mask(face, (fx, fy), (60, 47))
    scenes.append(Scene(
        "cat_coffee", "A cat in the coffee", "seamless",
        target="coffee.png", source="derived/cat_face.png", source_mask="masks/cat_face.png",
        offset=(139 - fy, 294 - fx),
        description="Seamless cloning (§3, eq. 9-11): a cat's face is inserted into a cup of "
                    "espresso and takes on the colour of the crema, like latte art.",
    ))

    masks["galaxy"] = ellipse_mask(galaxy, (gc, gc), (62, 56))
    scenes.append(Scene(
        "galaxy_sky", "Galaxy over the launch pad", "seamless",
        target="rocket.jpg", source="derived/galaxy.png", source_mask="masks/galaxy.png",
        offset=(62 - gc, 255 - gc),
        description="Seamless cloning (§3, eq. 9-11): a galaxy from the Hubble deep field "
                    "is inserted into the night sky; its black background adopts the "
                    "colour of the sky.",
    ))
    scenes.append(Scene(
        "galaxy_tower", "Galaxy next to a launch tower", "mixed",
        target="rocket.jpg", source="derived/galaxy.png", source_mask="masks/galaxy.png",
        offset=(150 - gc, 447 - gc),
        description="Mixed seamless cloning (eq. 12-13, Fig. 8 of the paper): the tower that "
                    "crosses the selection survives because its gradients are stronger.",
    ))

    masks["sky_patch"] = polygon_mask(rocket, [(224, 18), (268, 18), (268, 258), (224, 258)])
    scenes.append(Scene(
        "remove_tower", "Concealing a launch tower", "seamless",
        target="rocket.jpg", source="rocket.jpg", source_mask="masks/sky_patch.png",
        offset=(90, -52),
        description="Concealment (Fig. 2): a darker patch of sky from higher up is cloned "
                    "over the tower; the guidance hides the brightness difference.",
    ))

    text = _shape("derived/handwriting_blue.png")
    masks["handwriting"] = rectangle_mask(text, (2, 20), (300, 95))
    scenes.append(Scene(
        "wall_writing", "Writing on a brick wall", "mixed",
        target="derived/brick_orange.png", source="derived/handwriting_blue.png",
        source_mask="masks/handwriting.png", offset=(180, 98),
        description="Mixed cloning of handwriting with a loose rectangular selection "
                    "(Fig. 6): the paper's blank texture is dropped, the ink and the bricks stay.",
    ))

    # the inputs of the paper's Fig. 6, extracted from the published PDF
    ink = _shape("paper/fig6_ink.jpg")
    masks["fig6_ink"] = rectangle_mask(ink, (8, 8), (340, 314))
    scenes.append(Scene(
        "paper_fig6", "Writing on a wall (the paper's Fig. 6)", "mixed",
        target="paper/fig6_wall.jpg", source="paper/fig6_ink.jpg",
        source_mask="masks/fig6_ink.png", offset=(25, 45),
        description="The inputs of Fig. 6 of Pérez et al.: seamless cloning brings the "
                    "white background's flat colour along, mixed cloning keeps the ink and "
                    "the wall.",
    ))

    glass = _shape("glass_water.jpg")
    masks["glass"] = polygon_mask(glass, [(256, 370), (439, 370), (437, 470), (418, 580),
                                          (404, 590), (282, 590), (270, 580), (259, 470)])
    scenes.append(Scene(
        "glass_gravel", "A glass of water on gravel", "mixed",
        target="gravel.png", source="glass_water.jpg", source_mask="masks/glass.png",
        offset=(300 - 483, 256 - 348), params={"soft": True},
        description="Soft mixed cloning of a transparent object: the gravel shows through the "
                    "glass, while its rim, flutes and highlights are kept.",
    ))

    cat = _shape("chelsea.png")
    masks["fur"] = ellipse_mask(cat, (230, 45), (55, 32))
    scenes.append(Scene(
        "fur_suit", "Fur texture on the space suit", "monochrome",
        target="astronaut.png", source="chelsea.png", source_mask="masks/fur.png",
        offset=(300 - 45, 95 - 230),
        description="Monochrome transfer (Fig. 5): only the luminance pattern of the fur is "
                    "imported, so the suit keeps its orange.",
    ))

    astronaut = _shape("astronaut.png")
    masks["emblem"] = ellipse_mask(astronaut, (175, 385), (47, 45))
    scenes.append(Scene(
        "emblem_shoulder", "Embossing the mission patch", "monochrome",
        target="astronaut.png", source="astronaut.png", source_mask="masks/emblem.png",
        offset=(300 - 385, 85 - 175),
        description="Monochrome transfer (Fig. 5): the emblem's colours are dropped and only "
                    "its luminance pattern is imported, giving a tone-on-tone emblem.",
    ))
    masks["face"] = ellipse_mask(astronaut, (225, 112), (62, 82))
    scenes.append(Scene(
        "flatten_face", "Flattening the texture of a face", "flatten",
        target="astronaut.png", target_mask="masks/face.png",
        params={"low_threshold": 30, "high_threshold": 90, "edge_dilation": 0},
        description="Texture flattening (eq. 14-15, Fig. 9): only gradients across Canny edges "
                    "are kept.",
    ))

    masks["helmet_glare"] = ellipse_mask(astronaut, (362, 440), (34, 40))
    scenes.append(Scene(
        "helmet_glare", "Reducing a specular highlight", "illumination",
        target="astronaut.png", target_mask="masks/helmet_glare.png",
        params={"alpha": 0.2, "beta": 0.2},
        description="Local illumination change (eq. 16, Fig. 10) in the log domain.",
    ))
    coffee = _shape("coffee.png")
    masks["spoon"] = ellipse_mask(coffee, (366, 288), (46, 42))
    scenes.append(Scene(
        "spoon_glare", "Taming the reflections on a spoon", "illumination",
        target="coffee.png", target_mask="masks/spoon.png",
        params={"alpha": 0.2, "beta": 0.2},
        description="Local illumination change (eq. 16) on a metallic spoon.",
    ))

    masks["rocket_body"] = polygon_mask(
        rocket, [(300, 118), (345, 118), (352, 250), (352, 345), (298, 345), (296, 250)])
    scenes.append(Scene(
        "red_rocket", "Repainting the rocket", "color",
        target="rocket.jpg", target_mask="masks/rocket_body.png",
        params={"red": 1.5, "green": 0.5, "blue": 0.5},
        description="Local colour change (Fig. 11 right) with the paper's factors "
                    "(1.5, 0.5, 0.5) and a loose selection.",
    ))

    masks["cat_eyes"] = (ellipse_mask(cat, (172, 115), (34, 30))
                         | ellipse_mask(cat, (320, 135), (30, 27)))
    scenes.append(Scene(
        "cat_eyes", "Colour only in the eyes", "decolorize",
        target="chelsea.png", target_mask="masks/cat_eyes.png",
        description="Background decolourisation (Fig. 11 centre): f* is the luminance, "
                    "g the colour image.",
    ))
    masks["cup"] = ellipse_mask(coffee, (280, 222), (215, 168))
    scenes.append(Scene(
        "coffee_cup", "Colour only on the cup", "decolorize",
        target="coffee.png", target_mask="masks/cup.png",
        description="Background decolourisation with a loose elliptical selection.",
    ))

    masks["fur_tile"] = rectangle_mask(cat, (175, 0), (110, 70))
    scenes.append(Scene(
        "tile_fur", "Tileable fur", "tile",
        target="chelsea.png", target_mask="masks/fur_tile.png", params={"repeat": 3},
        description="Seamless tiling (Fig. 12) of a fur swatch.",
    ))
    masks["wood_tile"] = rectangle_mask(coffee, (470, 0), (130, 125))
    scenes.append(Scene(
        "tile_wood", "Tileable wood", "tile",
        target="coffee.png", target_mask="masks/wood_tile.png", params={"repeat": 3},
        description="Seamless tiling of a wood swatch.",
    ))

    masks["fabric"] = ellipse_mask(astronaut, (85, 455), (46, 44))
    masks["mission_patch"] = ellipse_mask(astronaut, (175, 385), (46, 44))
    scenes.append(Scene(
        "remove_patch", "Hiding the mission patch", "seamless",
        target="astronaut.png", source="astronaut.png", source_mask="masks/fabric.png",
        offset=(385 - 455, 175 - 85),
        description="Concealment with suit fabric copied from the sleeve.",
    ))

    masks["rocket_with_sky"] = polygon_mask(rocket, [(290, 110), (355, 110), (362, 350),
                                                     (285, 350)])
    scenes.append(Scene(
        "rocket_in_space", "A rocket in deep space (limitation)", "seamless",
        target="hubble_deep_field.jpg", source="rocket.jpg",
        source_mask="masks/rocket_with_sky.png", offset=(300 - 110, 470 - 290),
        description="A failure case: the colour mismatch along ∂Ω is spread over the whole "
                    "rocket, which turns dim and golden.",
    ))
    return scenes, masks


def write_presets() -> list[Scene]:
    make_derived()
    scenes, masks = build_scenes()
    MASKS.mkdir(parents=True, exist_ok=True)
    for name, mask in masks.items():
        lib.save_mask(MASKS / f"{name}.png", mask)
    payload = {s.key: {k: v for k, v in asdict(s).items() if k != "key"} for s in scenes}
    (SAMPLES / "presets.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return scenes


def load_scenes() -> dict[str, Scene]:
    """Read ``samples/presets.json`` (regenerating it if missing)."""
    path = SAMPLES / "presets.json"
    if not path.exists():
        write_presets()
    data = json.loads(path.read_text())
    return {k: Scene(key=k, **{**v, "offset": tuple(v["offset"])}) for k, v in data.items()}


if __name__ == "__main__":
    for scene in write_presets():
        print(f"{scene.key:16s} {scene.operation:12s} {scene.title}")
