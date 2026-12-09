"""Minimal projection + drawing + video helpers (ported from AnyData's
geometry/camera_utils + utils/viz, trimmed to numpy + cv2 only)."""
from __future__ import annotations

import cv2
import numpy as np


def project_to_image(points_cam: np.ndarray, intrinsics: np.ndarray):
    """(N,3) camera-frame points + (3,3)|(3,4) intrinsics -> ((N,2) pixels, (N,) depth Z).

    Depth is returned so callers can cull points behind the camera (Z <= 0).
    """
    pts = np.asarray(points_cam, np.float64).reshape(-1, 3)
    K = np.asarray(intrinsics, np.float64)
    if K.shape == (3, 3):
        K = np.hstack([K, np.zeros((3, 1))])
    homo = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    px = K @ homo.T                     # (3, N)
    z = px[2].copy()
    z[np.abs(z) < 1e-6] = 1e-6
    return np.stack([px[0] / z, px[1] / z], axis=1), pts[:, 2]


def points_to_camera_frame(points: np.ndarray, extrinsics: np.ndarray) -> np.ndarray:
    """(N,3) world points + (4,4) camera-to-world extrinsics -> (N,3) camera frame."""
    pts = np.asarray(points, np.float64).reshape(-1, 3)
    homo = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    return (np.linalg.inv(np.asarray(extrinsics, np.float64)) @ homo.T).T[:, :3]


def draw_points(img: np.ndarray, px: np.ndarray, color, dot: int = 4,
                connect: bool = False) -> np.ndarray:
    """Draw (N,2) pixel coords as filled circles; optionally connect as a polyline.
    ``color`` is RGB (the image is RGB). Off-image / non-finite points are skipped."""
    img = np.ascontiguousarray(img)
    H, W = img.shape[:2]
    drawn = []
    for x, y in px:
        if not (np.isfinite(x) and np.isfinite(y)) or abs(x) > 1e5 or abs(y) > 1e5:
            drawn.append(None)
            continue
        xi, yi = int(round(x)), int(round(y))
        drawn.append((xi, yi))
        if -dot <= xi < W + dot and -dot <= yi < H + dot:
            cv2.circle(img, (xi, yi), dot, color, -1, lineType=cv2.LINE_AA)
    if connect:
        chain = [p for p in drawn if p is not None]
        for a, b in zip(chain, chain[1:]):
            cv2.line(img, a, b, color, 1, cv2.LINE_AA)
    return img


def quat_wxyz_to_R(q) -> np.ndarray:
    """Unit (or near-unit) quaternion [w,x,y,z] -> 3x3 rotation matrix."""
    w, x, y, z = np.asarray(q, np.float64)
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    wx, wy, wz = s * w * x, s * w * y, s * w * z
    xx, xy, xz = s * x * x, s * x * y, s * x * z
    yy, yz, zz = s * y * y, s * y * z, s * z * z
    return np.array([[1 - (yy + zz), xy - wz, xz + wy],
                     [xy + wz, 1 - (xx + zz), yz - wx],
                     [xz - wy, yz + wx, 1 - (xx + yy)]])


def draw_pose_axes(img, pos_cam, R_cam, intrinsics, length=0.05, thick=2) -> np.ndarray:
    """Draw a camera-frame 6-DoF pose as a projected XYZ axis triad (X=red, Y=green,
    Z=blue, RGB) of side ``length`` (metres) at ``pos_cam``. Origin behind the
    camera -> nothing drawn; per-axis endpoints behind the camera are skipped."""
    origin = np.asarray(pos_cam, np.float64).reshape(3)
    R = np.asarray(R_cam, np.float64)
    pts = np.vstack([origin, origin + length * R[:, 0],
                     origin + length * R[:, 1], origin + length * R[:, 2]])
    px, depth = project_to_image(pts, intrinsics)
    if depth[0] <= 1e-4:
        return img
    img = np.ascontiguousarray(img)
    o = (int(round(px[0][0])), int(round(px[0][1])))
    for i, color in enumerate(((255, 0, 0), (0, 255, 0), (0, 0, 255))):  # X, Y, Z (RGB)
        if depth[i + 1] > 1e-4:
            e = (int(round(px[i + 1][0])), int(round(px[i + 1][1])))
            cv2.line(img, o, e, color, thick, cv2.LINE_AA)
    return img


def rot6d_to_R(col0, col1) -> np.ndarray:
    """Zhou et al. 6-D rotation (the first two COLUMNS of R) -> 3x3, via Gram-Schmidt."""
    a0 = np.asarray(col0, np.float64)
    a1 = np.asarray(col1, np.float64)
    b0 = a0 / (np.linalg.norm(a0) + 1e-9)
    a1 = a1 - (b0 @ a1) * b0
    b1 = a1 / (np.linalg.norm(a1) + 1e-9)
    b2 = np.cross(b0, b1)
    return np.stack([b0, b1, b2], axis=1)  # columns = R's basis


def draw_skeleton_indexed(img, pts_cam, edges, intrinsics, color, dot=3, thick=2) -> np.ndarray:
    """Like draw_skeleton but the point set can be a SUPERSET of the skeleton (e.g. a
    full 68-joint body): project all, draw ``edges`` [(i,j)] as bones, and dot ONLY the
    joints that appear in ``edges`` (not the whole point cloud). Joints behind the
    camera (and bones touching one) are skipped."""
    px, depth = project_to_image(np.asarray(pts_cam, np.float64).reshape(-1, 3), intrinsics)
    img = np.ascontiguousarray(img)
    valid = depth > 1e-4
    joints = set()
    for a, b in edges:
        joints.update((a, b))
        if a < len(px) and b < len(px) and valid[a] and valid[b]:
            cv2.line(img, (int(round(px[a][0])), int(round(px[a][1]))),
                     (int(round(px[b][0])), int(round(px[b][1]))), color, thick, cv2.LINE_AA)
    sel = [j for j in joints if j < len(px) and valid[j]]
    return draw_points(img, px[sel], color, dot)


def draw_skeleton(img, pts_cam, edges, intrinsics, color, dot=3, thick=2) -> np.ndarray:
    """Draw a hand skeleton: project (K,3) camera-frame joints, connect ``edges``
    [(i,j),...] as bones, and dot the joints. Joints behind the camera (and any
    bone touching one) are skipped."""
    px, depth = project_to_image(np.asarray(pts_cam, np.float64).reshape(-1, 3), intrinsics)
    img = np.ascontiguousarray(img)
    valid = depth > 1e-4
    for a, b in edges:
        if a < len(px) and b < len(px) and valid[a] and valid[b]:
            cv2.line(img, (int(round(px[a][0])), int(round(px[a][1]))),
                     (int(round(px[b][0])), int(round(px[b][1]))), color, thick, cv2.LINE_AA)
    return draw_points(img, px[valid], color, dot)


def put_text(img: np.ndarray, text: str, org, color=(255, 255, 255), scale=0.5, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def paste_inset(img, inset, x, y, w, label=None, border=(255, 255, 255)):
    """Paste ``inset`` (H,W,3 RGB) into ``img`` at (x, y), scaled to width ``w``
    (aspect preserved), clipped to the image, with a 1px border + optional label.
    Returns the pasted height."""
    ih, iw = inset.shape[:2]
    h = max(1, int(round(ih * w / iw)))
    small = cv2.resize(inset, (w, h))
    H, W = img.shape[:2]
    x, y = max(0, x), max(0, y)
    w, h = min(w, W - x), min(h, H - y)
    if w <= 0 or h <= 0:
        return 0
    img[y:y + h, x:x + w] = small[:h, :w]
    cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), border, 1)
    if label:
        cv2.putText(img, label, (x + 3, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, border, 1, cv2.LINE_AA)
    return h


def draw_gaze_arrow(img, gaze_cam, intrinsics, color=(255, 255, 0), length=0.4, thick=2):
    """Draw eye-gaze as an arrow from the principal point toward the gaze direction.

    ``gaze_cam`` is a 3-D gaze vector in the camera frame; we place its (normalised)
    endpoint at ``length`` metres and project it. Gaze pointing behind the camera
    (Z<=0) or degenerate is skipped. Returns the (in-place) image."""
    g = np.asarray(gaze_cam, np.float64).reshape(3)
    n = np.linalg.norm(g)
    if n < 1e-6:
        return img
    ep = (g / n) * length
    if ep[2] <= 1e-3:                       # gaze endpoint behind the camera
        return img
    K = np.asarray(intrinsics, np.float64)
    px, _ = project_to_image(ep[None], K)
    img = np.ascontiguousarray(img)
    start = (int(round(K[0, 2])), int(round(K[1, 2])))   # principal point (cx, cy)
    end = (int(round(px[0][0])), int(round(px[0][1])))
    cv2.arrowedLine(img, start, end, color, thick, cv2.LINE_AA, tipLength=0.25)
    return img


def font_scale(img: np.ndarray, base: float = 1.0) -> float:
    """Resolution-aware font scale: ``base`` at 640-wide, growing linearly with width
    (so overlays stay legible on 1080p+ frames like EgoDex's 1920-wide ego cam)."""
    return base * max(1.0, img.shape[1] / 640.0)


def draw_text_panel(img: np.ndarray, lines, anchor="bl", scale=0.42,
                    pad=6, line_h=16, alpha=0.55) -> np.ndarray:
    """Draw ``lines`` [(text, rgb_color), ...] over a translucent black box.

    ``anchor`` places the box: "tl"/"tr"/"bl"/"br" (top/bottom-left/right). Font size,
    padding, line height and stroke all scale with image width so text stays legible
    on high-res frames. Long lines are truncated to fit the width. Returns the image."""
    img = np.ascontiguousarray(img)
    H, W = img.shape[:2]
    f = max(1.0, W / 640.0)                     # resolution scale
    scale *= f
    pad, line_h, thick = int(pad * f), int(line_h * f), max(1, round(f))
    font = cv2.FONT_HERSHEY_SIMPLEX
    max_w = 0
    fitted = []
    for text, color in lines:
        t = text
        while t and cv2.getTextSize(t, font, scale, thick)[0][0] > W - 2 * pad:
            t = t[:-1]
        if t != text and len(t) > 1:
            t = t[:-1] + "…"  # ellipsis
        fitted.append((t, color))
        max_w = max(max_w, cv2.getTextSize(t, font, scale, thick)[0][0])
    box_w = min(W, max_w + 2 * pad)
    box_h = line_h * len(fitted) + pad
    x0 = pad if anchor.endswith("l") else max(0, W - box_w - pad)
    y0 = pad if anchor.startswith("t") else max(0, H - box_h - pad)
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    y = y0 + line_h
    for t, color in fitted:
        cv2.putText(img, t, (x0 + pad, y), font, scale, color, thick, cv2.LINE_AA)
        y += line_h
    return img


def write_video(path, frames_rgb: list[np.ndarray], fps: float) -> None:
    """List of (H,W,3) uint8 RGB frames -> mp4 (H.264 via imageio-ffmpeg) at ``path``."""
    if not frames_rgb:
        raise RuntimeError("no frames to write")
    import imageio.v2 as imageio

    # macro_block_size=1 avoids silent resizing when H/W aren't multiples of 16.
    writer = imageio.get_writer(str(path), fps=float(fps), codec="libx264",
                                quality=8, macro_block_size=1)
    try:
        for f in frames_rgb:
            writer.append_data(np.ascontiguousarray(f))
    finally:
        writer.close()
