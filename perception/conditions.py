"""Simulated bad conditions. The same input always gives the same output."""
import cv2
import numpy as np


def night(img):
    dark = 255 * (img / 255.0) ** 1.8 * 0.35
    noise = np.random.default_rng(1).normal(0, 4, img.shape)
    return np.clip(dark + noise, 0, 255).astype(np.uint8)


def fog(img):
    depth = np.linspace(0.75, 0.35, img.shape[0])[:, None, None]  # thicker near the horizon and above
    return np.clip(img * (1 - depth) + 200 * depth, 0, 255).astype(np.uint8)


def rain(img):
    h, w = img.shape[:2]
    rng, drops = np.random.default_rng(2), np.zeros((h, w), np.uint8)
    for _ in range(h * w // 700):
        x, y, n = int(rng.integers(w)), int(rng.integers(h)), int(rng.integers(8, 22))
        cv2.line(drops, (x, y), (x + n // 4, y + n), 200, 1)
    wet = cv2.GaussianBlur(img, (3, 3), 0) * 0.8
    return np.clip(wet + cv2.blur(drops, (2, 3))[:, :, None] * 0.6, 0, 255).astype(np.uint8)


def motion_blur(img):
    n = max(3, img.shape[1] // 50) | 1
    kernel = np.zeros((n, n), np.float32)
    kernel[n // 2] = 1 / n
    return cv2.filter2D(img, -1, kernel)


def noise(img):
    return np.clip(img + np.random.default_rng(3).normal(0, 25, img.shape), 0, 255).astype(np.uint8)


def low_sun(img):
    h, w = img.shape[:2]
    y, x = np.mgrid[0:h, 0:w]
    dist = np.hypot(x - w * 0.5, y - h * 0.25) / max(h, w)
    return np.clip(img + (230 * np.exp(-(dist / 0.22) ** 2))[:, :, None], 0, 255).astype(np.uint8)

def dirty_lens(img):
    h, w = img.shape[:2]
    rng = np.random.default_rng(4)
    mask = np.zeros((h, w), np.uint8)
    for _ in range(12):
        x = int(rng.integers(0, w))
        y = int(rng.integers(0, h))
        radius = int(rng.integers(w // 40, w // 12))
        cv2.circle(mask, (x, y), radius, 255, -1)
    soft = cv2.GaussianBlur(mask, (0, 0), w / 80) / 255.0
    dirty = img * (1 - 0.8 * soft[:, :, None])
    return np.clip(dirty, 0, 255).astype(np.uint8)
CONDITIONS = {f.__name__: f for f in (night, fog, rain, motion_blur, noise, low_sun, dirty_lens)}
