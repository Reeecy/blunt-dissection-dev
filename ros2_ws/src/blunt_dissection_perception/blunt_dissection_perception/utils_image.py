import cv2
import numpy as np
import torch

IMG_SIZE = 320
DEPTH_MAX_MM = 1000.0

CLASS_COLORS = {
    0: (0, 0, 0),       # background
    1: (255, 0, 0),     # flesh
    2: (0, 255, 0),     # dissection
    3: (0, 0, 255),     # tool
}


def build_rgbd_tensor(rgb_bgr: np.ndarray, depth_img: np.ndarray, device: torch.device) -> torch.Tensor:
    """
    Build model input exactly like the training preprocess.
    """

    # 1) BGR -> RGB + normalize
    rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    # 2) Depth normalizálás
    depth = depth_img.astype(np.float32)

    if np.nanmax(depth) < 20:
        depth_mm = depth * 1000.0
    else:
        depth_mm = depth

    depth_mm = np.clip(depth_mm, 0, DEPTH_MAX_MM)
    depth_norm = (depth_mm / DEPTH_MAX_MM)[..., None]

    # 3) Stack → (H,W,4)
    rgbd = np.concatenate([rgb, depth_norm], axis=-1).astype(np.float32)

    # 4) Resize → 320x320
    rgbd = cv2.resize(rgbd, (IMG_SIZE, IMG_SIZE))

    # 5) CHW + batch dim
    rgbd_chw = np.transpose(rgbd, (2, 0, 1))
    return torch.from_numpy(rgbd_chw).unsqueeze(0).float().to(device)


def logits_to_mask(logits: torch.Tensor) -> np.ndarray:
    preds = torch.argmax(logits, dim=1)
    return preds.squeeze(0).cpu().numpy().astype(np.uint8)


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    overlay = np.zeros((h, w, 3), dtype=np.uint8)

    for cls_id, color in CLASS_COLORS.items():
        overlay[mask == cls_id] = color

    return overlay
