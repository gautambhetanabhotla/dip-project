"""Discrete domains for guided interpolation (Pérez et al. 2003, §2).

On the pixel grid ``S`` the selection ``Ω`` is a finite set of pixels.  Every
pixel ``p`` has the set ``N_p`` of its 4-connected neighbours that lie in ``S``
and the boundary of the selection is

    ∂Ω = { p ∈ S \\ Ω : N_p ∩ Ω ≠ ∅ }.

The pixels of ``Ω`` are the unknowns of the linear system; :class:`Domain`
numbers them in row-major order so that solution vectors can be scattered
back into images.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

#: 4-connected neighbourhood as (dy, dx) offsets: right, left, down, up.
OFFSETS = ((0, 1), (0, -1), (1, 0), (-1, 0))


def neighbour_count(shape: tuple[int, int]) -> np.ndarray:
    """``|N_p|`` for every pixel of an ``(H, W)`` grid (4 inside, fewer on the border)."""
    h, w = shape
    count = np.full((h, w), 4, dtype=np.int64)
    count[0, :] -= 1
    count[-1, :] -= 1
    count[:, 0] -= 1
    count[:, -1] -= 1
    return count


def boundary_of(mask: np.ndarray) -> np.ndarray:
    """Pixels outside ``mask`` that have a 4-neighbour inside it (``∂Ω``)."""
    m = np.asarray(mask, dtype=bool)
    near = np.zeros_like(m)
    near[:, :-1] |= m[:, 1:]
    near[:, 1:] |= m[:, :-1]
    near[:-1, :] |= m[1:, :]
    near[1:, :] |= m[:-1, :]
    return near & ~m


def bounding_box(mask: np.ndarray, margin: int = 0) -> tuple[slice, slice]:
    """Slices of the bounding box of ``mask`` grown by ``margin`` (clipped to the grid)."""
    m = np.asarray(mask, dtype=bool)
    rows = np.flatnonzero(m.any(axis=1))
    cols = np.flatnonzero(m.any(axis=0))
    if rows.size == 0:
        raise ValueError("the selection is empty")
    h, w = m.shape
    return (
        slice(max(rows[0] - margin, 0), min(rows[-1] + margin + 1, h)),
        slice(max(cols[0] - margin, 0), min(cols[-1] + margin + 1, w)),
    )


@dataclass(eq=False)
class Domain:
    """The discrete domain ``Ω`` on a rectangular grid ``S``.

    Attributes
    ----------
    mask:
        ``(H, W)`` boolean array, ``True`` for pixels of ``Ω``.
    index:
        ``(H, W)`` int array holding the position of each pixel of ``Ω`` in the
        unknown vector, ``-1`` elsewhere.
    ys, xs:
        Row/column of every unknown (row-major order).
    """

    mask: np.ndarray
    index: np.ndarray
    ys: np.ndarray
    xs: np.ndarray
    _key: str | None = field(default=None, repr=False)

    @classmethod
    def from_mask(cls, mask: np.ndarray) -> "Domain":
        mask = np.asarray(mask, dtype=bool)
        if mask.ndim != 2:
            raise ValueError(f"mask must be 2-D, got shape {mask.shape}")
        ys, xs = np.nonzero(mask)
        if ys.size == 0:
            raise ValueError("the selection Ω is empty")
        if ys.size == mask.size:
            raise ValueError(
                "Ω covers the whole grid, so ∂Ω is empty and the Dirichlet problem "
                "has no unique solution; leave at least one pixel unselected"
            )
        index = np.full(mask.shape, -1, dtype=np.int64)
        index[ys, xs] = np.arange(ys.size)
        return cls(mask=mask, index=index, ys=ys, xs=xs)

    @property
    def n(self) -> int:
        """Number of unknowns ``|Ω|``."""
        return int(self.ys.size)

    @property
    def shape(self) -> tuple[int, int]:
        return self.mask.shape  # type: ignore[return-value]

    @property
    def boundary(self) -> np.ndarray:
        """Boolean image of ``∂Ω``."""
        return boundary_of(self.mask)

    @property
    def key(self) -> str:
        """Hash identifying the system matrix (depends only on Ω and the grid)."""
        if self._key is None:
            digest = hashlib.blake2b(np.packbits(self.mask).tobytes(), digest_size=16)
            digest.update(np.asarray(self.mask.shape, dtype=np.int64).tobytes())
            self._key = digest.hexdigest()
        return self._key

    def is_rectangle(self) -> bool:
        """True if Ω is a full axis-aligned rectangle of pixels."""
        h = self.ys.max() - self.ys.min() + 1
        w = self.xs.max() - self.xs.min() + 1
        return bool(h * w == self.n)

    def gather(self, image: np.ndarray) -> np.ndarray:
        """Values of ``image`` at the unknowns, shape ``(n, ...)``."""
        return image[self.ys, self.xs]

    def scatter(self, values: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Write per-unknown ``values`` into ``out`` (in place) and return it."""
        out[self.ys, self.xs] = values
        return out
