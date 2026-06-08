"""
Synthetic bag-world simulator for Conditional Flow Matching.

Hidden state x = (c_x, c_y) is the bag center in pixel coordinates (origin top-left).
Image is grayscale H x W; bag is a fixed-size white rectangle on a darker background.

Mirrors the Diffusion Project simulator so we can compare conditional posterior
estimation under Flow Matching against the diffusion baseline on the same task.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

IMG_SIZE = 64
BAG_W = 22
BAG_H = 16
BG_BASE = 52
BG_JITTER = 10

CATEGORIES: tuple[str, ...] = ("centered", "edge", "partial_out", "fully_out")


def bag_intersects_frame(
    cx: float,
    cy: float,
    width: int = IMG_SIZE,
    height: int = IMG_SIZE,
    bag_w: float = BAG_W,
    bag_h: float = BAG_H,
) -> bool:
    hw, hh = bag_w / 2.0, bag_h / 2.0
    return (
        cx - hw < width
        and cx + hw > 0
        and cy - hh < height
        and cy + hh > 0
    )


def render_clean(
    cx: float,
    cy: float,
    rng: np.random.Generator | None = None,
) -> Image.Image:
    rng = rng or np.random.default_rng()
    bg = int(np.clip(BG_BASE + rng.integers(-BG_JITTER, BG_JITTER + 1), 20, 120))
    img = Image.new("L", (IMG_SIZE, IMG_SIZE), color=bg)
    draw = ImageDraw.Draw(img)
    hw, hh = BAG_W / 2.0, BAG_H / 2.0
    x0, y0 = cx - hw, cy - hh
    x1, y1 = cx + hw, cy + hh
    draw.rectangle([x0, y0, x1, y1], fill=255, outline=255)
    return img


def augment_image(
    img: Image.Image,
    rng: np.random.Generator,
    noise_std: float | None = None,
    brightness_scale_range: tuple[float, float] = (0.90, 1.10),
    blur_radius_range: tuple[float, float] = (0.5, 1.2),
) -> np.ndarray:
    if noise_std is None:
        noise_std = float(rng.uniform(4.0, 10.0))
    scale = float(rng.uniform(*brightness_scale_range))
    blur_r = float(rng.uniform(*blur_radius_range))

    arr = np.asarray(img, dtype=np.float32) * scale
    arr = np.clip(arr, 0.0, 255.0)

    pil = Image.fromarray(arr.round().astype(np.uint8), mode="L")
    pil = pil.filter(ImageFilter.GaussianBlur(radius=blur_r))
    arr = np.asarray(pil, dtype=np.float32)
    arr = arr + rng.normal(0.0, noise_std, size=arr.shape)
    return np.clip(arr, 0.0, 255.0)


def render_observation(
    cx: float,
    cy: float,
    rng: np.random.Generator | None = None,
    *,
    apply_augmentations: bool = True,
) -> np.ndarray:
    """Hidden center -> clean render -> (optional) blur / brightness / noise. (H, W) float32."""
    rng = rng or np.random.default_rng()
    clean = render_clean(cx, cy, rng=rng)
    if not apply_augmentations:
        return np.asarray(clean, dtype=np.float32)
    return augment_image(clean, rng)


def sample_center(rng: np.random.Generator, category: str) -> tuple[float, float]:
    """Sample (c_x, c_y) for a scenario type."""
    w, h = float(IMG_SIZE), float(IMG_SIZE)
    hw, hh = BAG_W / 2.0, BAG_H / 2.0
    pad = 4.0

    if category == "centered":
        cx = rng.uniform(hw + pad, w - hw - pad)
        cy = rng.uniform(hh + pad, h - hh - pad)
        return cx, cy

    if category == "edge":
        # Near a border but bag fully inside the frame: cx in [hw, w - hw], cy in [hh, h - hh].
        edge_band = 8.0
        side = rng.integers(0, 4)
        if side == 0:  # left
            cx = rng.uniform(hw, hw + edge_band)
            cy = rng.uniform(hh, h - hh)
        elif side == 1:  # right
            cx = rng.uniform(w - hw - edge_band, w - hw)
            cy = rng.uniform(hh, h - hh)
        elif side == 2:  # top
            cx = rng.uniform(hw, w - hw)
            cy = rng.uniform(hh, hh + edge_band)
        else:  # bottom
            cx = rng.uniform(hw, w - hw)
            cy = rng.uniform(h - hh - edge_band, h - hh)
        return cx, cy

    if category == "partial_out":
        side = rng.integers(0, 4)
        if side == 0:
            cx = rng.uniform(-hw * 0.85, hw * 0.35)
            cy = rng.uniform(hh * 0.5, h - hh * 0.5)
        elif side == 1:
            cx = rng.uniform(w - hw * 0.35, w + hw * 0.85)
            cy = rng.uniform(hh * 0.5, h - hh * 0.5)
        elif side == 2:
            cx = rng.uniform(hw * 0.5, w - hw * 0.5)
            cy = rng.uniform(-hh * 0.85, hh * 0.35)
        else:
            cx = rng.uniform(hw * 0.5, w - hw * 0.5)
            cy = rng.uniform(h - hh * 0.35, h + hh * 0.85)
        return cx, cy

    if category == "fully_out":
        for _ in range(256):
            margin = 8.0
            cx = rng.uniform(-w - hw, 2 * w + hw)
            cy = rng.uniform(-h - hh, 2 * h + hh)
            if not bag_intersects_frame(cx, cy) and (
                cx < -margin or cx > w + margin or cy < -margin or cy > h + margin
            ):
                return cx, cy
        u = rng.uniform(0, 1)
        if u < 0.25:
            return -(hw + 15 + rng.uniform(0, w)), rng.uniform(0, h)
        if u < 0.5:
            return w + hw + 15 + rng.uniform(0, w), rng.uniform(0, h)
        if u < 0.75:
            return rng.uniform(0, w), -(hh + 15 + rng.uniform(0, h))
        return rng.uniform(0, w), h + hh + 15 + rng.uniform(0, h)

    raise ValueError(f"Unknown category: {category}")


def default_category_weights() -> dict[str, float]:
    return {"centered": 0.28, "edge": 0.22, "partial_out": 0.22, "fully_out": 0.12}


def generate_batch(
    n: int,
    seed: int | None = None,
    category_weights: dict[str, float] | None = None,
    *,
    apply_augmentations: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return (images (n, H, W) float32, centers (n, 2) float32, categories list)."""
    rng = np.random.default_rng(seed)
    cw = category_weights or default_category_weights()
    cats = list(cw.keys())
    weights = np.array([cw[c] for c in cats], dtype=np.float64)
    weights /= weights.sum()
    choices = rng.choice(cats, size=n, p=weights)

    images = np.empty((n, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    centers = np.empty((n, 2), dtype=np.float32)
    for i in range(n):
        cx, cy = sample_center(rng, choices[i])
        centers[i, 0] = cx
        centers[i, 1] = cy
        images[i] = render_observation(cx, cy, rng=rng, apply_augmentations=apply_augmentations)
    return images, centers, list(choices)


def save_npz(
    path: str | Path,
    images: np.ndarray,
    centers: np.ndarray,
    categories: Iterable[str] | None = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if categories is not None:
        np.savez_compressed(
            path,
            images=images,
            centers=centers,
            categories=np.array(list(categories), dtype=object),
        )
    else:
        np.savez_compressed(path, images=images, centers=centers)
