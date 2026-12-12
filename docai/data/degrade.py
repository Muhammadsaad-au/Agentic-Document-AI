"""Capture-realism degradation.

Turns a pristine render into something that looks like it came off a phone
camera or a cheap flatbed. Without this the OCR eval is meaningless - every
engine scores ~0 CER on clean synthetic text.
"""
from __future__ import annotations

import io
import random

import cv2
import numpy as np
from PIL import Image

PROFILES = ("clean", "scan", "photo", "fax")
PROFILE_WEIGHTS = (0.18, 0.34, 0.34, 0.14)


def _to_cv(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def _to_pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def crop_to_content(img: Image.Image, margin: int = 60) -> Image.Image:
    """Trim the dead space our fixed-height page templates leave behind."""
    arr = np.asarray(img.convert("L"))
    ink = arr < 230
    rows = np.flatnonzero(ink.any(axis=1))
    cols = np.flatnonzero(ink.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return img
    y0 = max(0, int(rows[0]) - margin)
    y1 = min(img.height, int(rows[-1]) + margin)
    x0 = max(0, int(cols[0]) - margin)
    x1 = min(img.width, int(cols[-1]) + margin)
    return img.crop((x0, y0, x1, y1))


def rotate(img: Image.Image, deg: float) -> Image.Image:
    return img.rotate(deg, resample=Image.BICUBIC, expand=True, fillcolor=(250, 250, 247))


def perspective(arr: np.ndarray, rng: random.Random, strength: float) -> np.ndarray:
    h, w = arr.shape[:2]
    d = strength * min(h, w)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[rng.uniform(0, d), rng.uniform(0, d)],
                      [w - rng.uniform(0, d), rng.uniform(0, d)],
                      [w - rng.uniform(0, d), h - rng.uniform(0, d)],
                      [rng.uniform(0, d), h - rng.uniform(0, d)]])
    m = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(arr, m, (w, h), borderValue=(250, 250, 247))


def illumination(arr: np.ndarray, rng: random.Random, strength: float) -> np.ndarray:
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    grad = 1.0 - strength * (dist / dist.max())
    return np.clip(arr.astype(np.float32) * grad[..., None], 0, 255).astype(np.uint8)


def sensor_noise(arr: np.ndarray, rng: random.Random, sigma: float) -> np.ndarray:
    noise = np.random.default_rng(rng.randint(0, 2**31)).normal(0, sigma, arr.shape)
    return np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def jpeg_roundtrip(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality, subsampling=1)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def apply_profile(img: Image.Image, profile: str, rng: random.Random) -> tuple[Image.Image, dict]:
    """Apply a named capture profile. Returns the image and what was done to it."""
    meta: dict = {"profile": profile}
    img = crop_to_content(img)

    if profile == "clean":
        meta["jpeg_quality"] = 95
        return jpeg_roundtrip(img, 95), meta

    if profile == "scan":
        angle = rng.uniform(-2.6, 2.6)
        img = rotate(img, angle)
        arr = _to_cv(img)
        arr = illumination(arr, rng, rng.uniform(0.05, 0.14))
        arr = sensor_noise(arr, rng, rng.uniform(2.0, 5.0))
        arr = cv2.GaussianBlur(arr, (3, 3), rng.uniform(0.3, 0.8))
        q = rng.randint(72, 88)
        meta.update(rotation_deg=round(angle, 2), jpeg_quality=q)
        return jpeg_roundtrip(_to_pil(arr), q), meta

    if profile == "photo":
        angle = rng.uniform(-4.5, 4.5)
        img = rotate(img, angle)
        arr = _to_cv(img)
        arr = perspective(arr, rng, rng.uniform(0.004, 0.016))
        arr = illumination(arr, rng, rng.uniform(0.12, 0.30))
        arr = sensor_noise(arr, rng, rng.uniform(3.5, 8.0))
        k = rng.choice([3, 3, 5])
        arr = cv2.GaussianBlur(arr, (k, k), rng.uniform(0.5, 1.3))
        q = rng.randint(62, 82)
        meta.update(rotation_deg=round(angle, 2), jpeg_quality=q, perspective=True)
        return jpeg_roundtrip(_to_pil(arr), q), meta

    # fax: hard threshold, aggressive downsample, heavy artefacts
    angle = rng.uniform(-1.8, 1.8)
    img = rotate(img, angle)
    scale = rng.uniform(0.55, 0.72)
    small = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.BILINEAR)
    arr = _to_cv(small)
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 31, 12)
    arr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    arr = sensor_noise(arr, rng, rng.uniform(4.0, 9.0))
    q = rng.randint(55, 72)
    meta.update(rotation_deg=round(angle, 2), jpeg_quality=q, downscale=round(scale, 2), binarised=True)
    return jpeg_roundtrip(_to_pil(arr), q), meta


def pick_profile(rng: random.Random) -> str:
    return rng.choices(PROFILES, weights=PROFILE_WEIGHTS, k=1)[0]
