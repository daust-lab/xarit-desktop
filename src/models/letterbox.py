from __future__ import annotations

import numpy as np
import cv2


def letterbox(
    image: np.ndarray,
    target_size: tuple[int, int],
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """
    Resize image with unchanged aspect ratio using padding.

    Returns:
        padded_image: Image resized and padded to target_size (h, w).
        scale: Scale factor applied to the original image.
        pad: (pad_left, pad_top) pixel offsets of the content area.
    """
    src_h, src_w = image.shape[:2]
    tgt_h, tgt_w = target_size

    scale = min(tgt_w / src_w, tgt_h / src_h)
    new_w = int(round(src_w * scale))
    new_h = int(round(src_h * scale))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_left = (tgt_w - new_w) // 2
    pad_top = (tgt_h - new_h) // 2
    pad_right = tgt_w - new_w - pad_left
    pad_bottom = tgt_h - new_h - pad_top

    padded = cv2.copyMakeBorder(
        resized, pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, (pad_left, pad_top)


def unletterbox_boxes(
    boxes_xyxy: np.ndarray,
    scale: float,
    pad: tuple[int, int],
    clip_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """
    Map boxes from letterboxed coordinates back to original image coordinates.

    boxes_xyxy: shape (N, 4) in [x1,y1,x2,y2] letterbox coords.
    clip_shape: (h, w) of the original image for clipping.
    Returns boxes in original image coordinates.
    """
    pad_x, pad_y = pad
    out = boxes_xyxy.copy().astype(np.float32)
    out[:, [0, 2]] -= pad_x
    out[:, [1, 3]] -= pad_y
    out /= scale
    if clip_shape is not None:
        h, w = clip_shape
        out[:, [0, 2]] = out[:, [0, 2]].clip(0, w)
        out[:, [1, 3]] = out[:, [1, 3]].clip(0, h)
    return out
