"""Make tilted test photos from flat receipt scans.

The Kaggle receipts are flat scans, so they have no tilt and no desk. This
helper puts a receipt in front of a virtual 3-D camera (random tilt, rotation
and distance), draws a desk behind it (plain dark, wood, cluttered or light)
and adds shadows, a finger on one edge, blur, noise and JPEG compression.
Because we place the page ourselves, we know its real four corners, so we can
check if the scanner found the right page.

Everything depends on a seed, so the same seed always gives the same photo.

References:
  - Pinhole camera and homography: R. Hartley and A. Zisserman,
    "Multiple View Geometry in Computer Vision", 2nd ed., 2004.
  - Kaggle invoice and receipt images dataset (the receipts we photograph).
  - OpenCV documentation (warpPerspective, GaussianBlur, imencode).
  Parts of this code were written with help from Claude (Anthropic AI assistant).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT2 = cv2.FONT_HERSHEY_DUPLEX
WORDS = ("ITEM COFFEE LATTE BREAD MILK EGGS RICE WATER JUICE SUGAR TEA CHICKEN "
         "APPLE SOAP BOOK PEN NOTEBOOK BAG CHEESE TOTAL VAT CASH CARD").split()


# --------------------------------------------------------------------------
# page rendering
# --------------------------------------------------------------------------
def render_receipt(rng, width=520):
    height = int(width * rng.uniform(2.0, 2.8))
    paper = np.full((height, width, 3), 255, np.uint8)
    tint = rng.integers(235, 256, 3)
    paper[:] = tint
    y = 60
    cv2.putText(paper, "SUPER MARKET", (width // 2 - 150, y), FONT2, 1.1, (20, 20, 20), 2, cv2.LINE_AA)
    y += 40
    cv2.putText(paper, "Al Khobar  -  Tel 013 000 0000", (40, y), FONT, 0.55, (40, 40, 40), 1, cv2.LINE_AA)
    y += 30
    cv2.line(paper, (30, y), (width - 30, y), (60, 60, 60), 1)
    y += 35
    total = 0.0
    while y < height - 200:
        w = rng.choice(WORDS)
        qty = int(rng.integers(1, 5))
        price = float(rng.integers(100, 5000)) / 100
        total += qty * price
        cv2.putText(paper, f"{w:<10} x{qty}", (40, y), FONT, 0.6, (25, 25, 25), 1, cv2.LINE_AA)
        cv2.putText(paper, f"{qty * price:8.2f}", (width - 150, y), FONT, 0.6, (25, 25, 25), 1, cv2.LINE_AA)
        y += int(rng.integers(26, 34))
    cv2.line(paper, (30, y), (width - 30, y), (60, 60, 60), 1)
    y += 40
    cv2.putText(paper, f"TOTAL  SAR {total:9.2f}", (40, y), FONT2, 0.8, (10, 10, 10), 2, cv2.LINE_AA)
    # barcode
    y += 40
    x = 60
    while x < width - 60 and y + 70 < height:
        bw = int(rng.integers(1, 5))
        if rng.random() < 0.6:
            cv2.rectangle(paper, (x, y), (x + bw, y + 60), (15, 15, 15), -1)
        x += bw + int(rng.integers(1, 4))
    return paper


def render_page(rng, width=760):
    height = int(round(width * np.sqrt(2)))      # A4 aspect ratio
    paper = np.full((height, width, 3), 255, np.uint8)
    paper[:] = rng.integers(238, 256, 3)
    m = 60
    cv2.putText(paper, "Project Report", (m, 90), FONT2, 1.4, (20, 20, 20), 2, cv2.LINE_AA)
    y = 150
    while y < height - m:
        r = rng.random()
        if r < 0.08 and y < height - 260:      # a table
            rows, cols = int(rng.integers(3, 6)), int(rng.integers(3, 5))
            th = rows * 32
            for i in range(rows + 1):
                cv2.line(paper, (m, y + i * 32), (width - m, y + i * 32), (40, 40, 40), 1)
            for j in range(cols + 1):
                x = m + j * (width - 2 * m) // cols
                cv2.line(paper, (x, y), (x, y + th), (40, 40, 40), 1)
            y += th + 40
        elif r < 0.14 and y < height - 220:    # a figure
            cv2.rectangle(paper, (m + 80, y), (width - m - 80, y + 150), (90, 90, 90), 2)
            pts = np.array([[m + 100 + i * 30, y + 130 - int(rng.integers(0, 110))] for i in range(15)])
            cv2.polylines(paper, [pts.reshape(-1, 1, 2)], False, (30, 30, 30), 2, cv2.LINE_AA)
            y += 190
        else:                                   # a text line
            n = int(rng.integers(5, 10))
            line = " ".join(rng.choice(WORDS, n)).lower()
            cv2.putText(paper, line[:58], (m, y), FONT, 0.62, (30, 30, 30), 1, cv2.LINE_AA)
            y += 30
    return paper


# --------------------------------------------------------------------------
# backgrounds
# --------------------------------------------------------------------------
def _smooth_noise(rng, h, w, scale):
    small = rng.random((max(2, h // scale), max(2, w // scale))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def render_background(rng, h, w, kind, hard=False):
    if kind == "plain_dark":
        bg = np.zeros((h, w, 3), np.float32) + rng.uniform(30, 110, 3)
        bg += (_smooth_noise(rng, h, w, 40)[..., None] - 0.5) * 30
    elif kind == "wood":
        base = rng.uniform([40, 70, 110], [80, 110, 170])
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        grain = np.sin(xx / rng.uniform(6, 15) + 6 * _smooth_noise(rng, h, w, 80)) * 0.5 + 0.5
        bg = base[None, None, :] * (0.7 + 0.4 * grain[..., None])
    elif kind == "light_low_contrast":       # white page on a light desk: hard case
        lo, hi = (205, 235) if hard else (170, 215)
        bg = np.zeros((h, w, 3), np.float32) + rng.uniform(lo, hi, 3)
        bg += (_smooth_noise(rng, h, w, 60)[..., None] - 0.5) * 25
    else:                                    # "cluttered"
        bg = np.zeros((h, w, 3), np.float32) + rng.uniform(50, 160, 3)
        for _ in range(int(rng.integers(15, 35))):
            col = tuple(float(c) for c in rng.uniform(0, 255, 3))
            t = rng.random()
            x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
            if t < 0.4:
                cv2.rectangle(bg, (x, y), (x + int(rng.integers(20, 250)), y + int(rng.integers(20, 250))), col, -1)
            elif t < 0.7:
                cv2.circle(bg, (x, y), int(rng.integers(10, 120)), col, -1)
            else:
                cv2.line(bg, (x, y), (int(rng.integers(0, w)), int(rng.integers(0, h))), col, int(rng.integers(2, 10)))
        # some text-like clutter (other papers, labels); putText needs uint8
        bg = np.clip(bg, 0, 255).astype(np.uint8)
        for _ in range(6):
            cv2.putText(bg, " ".join(rng.choice(WORDS, 3)), (int(rng.integers(0, w)), int(rng.integers(0, h))),
                        FONT, float(rng.uniform(0.6, 1.5)), (20, 20, 20), 2)
        bg = cv2.GaussianBlur(bg.astype(np.float32), (0, 0), 1.0)
    return np.clip(bg, 0, 255)


# --------------------------------------------------------------------------
# 3-D camera model
# --------------------------------------------------------------------------
def rotation(rx, ry, rz):
    rx, ry, rz = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def project_page(rng, page_w, page_h, img_w, img_h, tilt_max, rot_max, allow_cut=False):
    """Place the page in front of a pinhole camera and return the image corners.
    Retries until the page is fully visible and covers a sensible area."""
    diag = np.hypot(img_w, img_h)
    for _ in range(200):
        f = rng.uniform(0.7, 1.3) * diag / 1.4
        rx, ry = rng.uniform(-tilt_max, tilt_max, 2)
        rz = rng.uniform(-rot_max, rot_max)
        R = rotation(rx, ry, rz)
        aspect = page_h / page_w
        half = np.array([[-0.5, -0.5 * aspect, 0], [0.5, -0.5 * aspect, 0],
                         [0.5, 0.5 * aspect, 0], [-0.5, 0.5 * aspect, 0]])
        target_frac = rng.uniform(0.25, 0.65)
        # distance so the page roughly covers target_frac of the frame
        z = f * np.sqrt(aspect / (target_frac * img_w * img_h))
        # ...but never so close that a tall receipt cannot fit in the frame
        z = max(z, f * aspect / (0.8 * img_h), f / (0.8 * img_w))
        t = np.array([rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15) * aspect, z])
        P = (half @ R.T) + t
        if np.any(P[:, 2] <= 0.05):
            continue
        u = f * P[:, 0] / P[:, 2] + img_w / 2
        v = f * P[:, 1] / P[:, 2] + img_h / 2
        corners = np.column_stack([u, v]).astype(np.float32)
        margin = 0.03 * min(img_w, img_h)
        if allow_cut:      # stress set: page may run off the frame
            margin = -0.08 * min(img_w, img_h)
        if (corners[:, 0].min() < margin or corners[:, 1].min() < margin or
                corners[:, 0].max() > img_w - margin or corners[:, 1].max() > img_h - margin):
            continue
        area = cv2.contourArea(corners) / (img_w * img_h)
        if 0.10 < area < 0.8:
            return corners, dict(focal=float(f), rx=float(rx), ry=float(ry), rz=float(rz),
                                 tilt=float(np.hypot(rx, ry)), area_frac=float(area))
    raise RuntimeError("could not place page")


# --------------------------------------------------------------------------
# full sample
# --------------------------------------------------------------------------
@dataclass
class SampleMeta:
    name: str
    doc_type: str
    background: str
    shadow: bool
    occlusion: bool
    cut_off: bool
    tilt: float
    rz: float
    focal: float
    area_frac: float
    aspect_true: float          # width / height of the real page
    corners: list               # ground-truth TL, TR, BR, BL in the photo


def make_sample(seed, name=None, img_size=(1200, 1600), hard=False, page=None):
    """hard=True builds the stress set: whiter desks, steeper tilt, more and
    larger occluders (also over corners) and pages that may leave the frame.
    page: a real scanned document (e.g. a Kaggle receipt) to photograph instead
    of a rendered one."""
    rng = np.random.default_rng(seed)
    if page is not None:
        doc_type = "real_scan"
        page = page.copy()
    else:
        doc_type = "receipt" if rng.random() < 0.5 else "page"
        page = render_receipt(rng) if doc_type == "receipt" else render_page(rng)
    ph, pw = page.shape[:2]

    portrait = rng.random() < 0.75
    img_w, img_h = img_size if portrait else img_size[::-1]
    probs = [0.1, 0.15, 0.25, 0.5] if hard else [0.25, 0.25, 0.3, 0.2]
    background = rng.choice(["plain_dark", "wood", "cluttered", "light_low_contrast"], p=probs)
    bg = render_background(rng, img_h, img_w, background, hard)

    cut = bool(hard and rng.random() < 0.2)
    gt, cam = project_page(rng, pw, ph, img_w, img_h, tilt_max=55 if hard else 40, rot_max=25,
                           allow_cut=cut)
    h_, w_ = img_h, img_w
    cut = bool((gt[:, 0] < 0).any() or (gt[:, 1] < 0).any() or (gt[:, 0] > w_ - 1).any() or (gt[:, 1] > h_ - 1).any())
    src = np.array([[0, 0], [pw - 1, 0], [pw - 1, ph - 1], [0, ph - 1]], np.float32)
    H = cv2.getPerspectiveTransform(src, gt)
    warped = cv2.warpPerspective(page.astype(np.float32), H, (img_w, img_h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.ones((ph, pw), np.float32), H, (img_w, img_h))
    # soft drop shadow under the page so the edge looks like a real photo
    drop = cv2.GaussianBlur(mask, (0, 0), 8)
    img = bg * (1 - 0.35 * drop[..., None])
    img = img * (1 - mask[..., None]) + warped * mask[..., None]

    # illumination: global gradient and an optional cast shadow
    yy, xx = np.mgrid[0:img_h, 0:img_w].astype(np.float32)
    ang = rng.uniform(0, 2 * np.pi)
    grad = (np.cos(ang) * xx / img_w + np.sin(ang) * yy / img_h)
    grad = 1.0 - rng.uniform(0.05, 0.35) * (grad - grad.min()) / (np.ptp(grad) + 1e-6)
    img *= grad[..., None]

    shadow = bool(rng.random() < 0.4)
    if shadow:
        sm = np.zeros((img_h, img_w), np.float32)
        cx, cy = rng.uniform(0, img_w), rng.uniform(0, img_h)
        poly = np.array([[cx + rng.uniform(-1, 1) * img_w * 0.6, cy + rng.uniform(-1, 1) * img_h * 0.6]
                         for _ in range(5)], np.int32)
        cv2.fillPoly(sm, [cv2.convexHull(poly)], 1.0)
        sm = cv2.GaussianBlur(sm, (0, 0), rng.uniform(15, 40))
        img *= (1 - rng.uniform(0.3, 0.55) * sm)[..., None]

    occlusion = bool(rng.random() < (0.5 if hard else 0.15))
    if occlusion:                          # a "thumb" covering part of one side
        i = int(rng.integers(0, 4))
        t = rng.uniform(0.0, 1.0) if hard else rng.uniform(0.3, 0.7)
        p = gt[i] + t * (gt[(i + 1) % 4] - gt[i])
        big = 1.8 if hard else 1.0
        axes = (int(rng.uniform(30, 60) * big), int(rng.uniform(60, 110) * big))
        cv2.ellipse(img, (int(p[0]), int(p[1])), axes, float(rng.uniform(0, 180)), 0, 360,
                    tuple(float(c) for c in rng.uniform([90, 120, 170], [130, 160, 220])), -1)

    sigma = rng.uniform(0.0, 2.5 if hard else 1.4)
    if sigma > 0.3:
        img = cv2.GaussianBlur(img, (0, 0), sigma)
    img += rng.normal(0, rng.uniform(1, 6), img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    q = int(rng.integers(60, 95))
    img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)

    meta = SampleMeta(name or f"{'hard' if hard else 'synth'}_{seed:04d}", doc_type, str(background), shadow, occlusion, cut,
                      cam["tilt"], cam["rz"], cam["focal"], cam["area_frac"], pw / ph,
                      gt.tolist())
    return img, page, meta

