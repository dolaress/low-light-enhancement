import os
import glob
import cv2
import numpy as np
from pathlib import Path


def ensure_dir(p: str) -> None:
    Path(p).mkdir(parents=True, exist_ok=True)


def imread_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def save_bgr(path: str, img: np.ndarray) -> None:
    ensure_dir(str(Path(path).parent))
    ok = cv2.imwrite(path, img)
    if not ok:
        raise IOError(f"Failed to write image: {path}")


def clahe_lab(bgr: np.ndarray, clip_limit: float = 2.0, tile_grid_size=(8, 8)) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    out = cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)
    return out


def gamma_correction(bgr: np.ndarray, gamma: float = 1.5) -> np.ndarray:
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    inv = 1.0 / gamma
    table = (np.array([((i / 255.0) ** inv) * 255 for i in range(256)])
             .clip(0, 255).astype("uint8"))
    return cv2.LUT(bgr, table)


def make_grid(images_bgr, labels, out_w: int = 1800) -> np.ndarray:
    # Simple horizontal grid: resize each to same height, concat
    assert len(images_bgr) == len(labels)

    h0, w0 = images_bgr[0].shape[:2]
    target_h = 360
    resized = []
    for img in images_bgr:
        h, w = img.shape[:2]
        scale = target_h / h
        new_w = int(w * scale)
        resized.append(cv2.resize(img, (new_w, target_h), interpolation=cv2.INTER_AREA))

    grid = cv2.hconcat(resized)

    # Optional: add label bar on top
    bar_h = 40
    bar = np.ones((bar_h, grid.shape[1], 3), dtype=np.uint8) * 255
    x = 0
    for img, label in zip(resized, labels):
        cv2.putText(bar, label, (x + 10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
        x += img.shape[1]
    grid = cv2.vconcat([bar, grid])

    # Resize to desired width if needed
    if grid.shape[1] != out_w:
        scale = out_w / grid.shape[1]
        out_h = int(grid.shape[0] * scale)
        grid = cv2.resize(grid, (out_w, out_h), interpolation=cv2.INTER_AREA)

    return grid


def run_zero_dce(input_path: str, output_path: str) -> None:
    # Placeholder:
    # You will replace this with a subprocess call to the repo inference script
    raise NotImplementedError("Zero-DCE inference wrapper not wired yet.")


def run_enlightengan(input_path: str, output_path: str) -> None:
    # Placeholder:
    # You will replace this with a subprocess call to the repo inference script
    raise NotImplementedError("EnlightenGAN inference wrapper not wired yet.")


def main():
    in_dir = "data/low"
    out_dirs = {
        "clahe": "outputs/clahe",
        "gamma": "outputs/gamma",
        "zero_dce": "outputs/zero_dce",
        "enlightengan": "outputs/enlightengan",
        "grids": "outputs/grids",
    }
    for p in out_dirs.values():
        ensure_dir(p)

    image_paths = sorted(glob.glob(os.path.join(in_dir, "*.*")))
    if not image_paths:
        raise RuntimeError(f"No images found in {in_dir}")

    for path in image_paths:
        name = Path(path).stem
        ext = ".png"

        bgr = imread_bgr(path)

        clahe_img = clahe_lab(bgr, clip_limit=2.0, tile_grid_size=(8, 8))
        gamma_img = gamma_correction(bgr, gamma=1.7)

        save_bgr(os.path.join(out_dirs["clahe"], name + ext), clahe_img)
        save_bgr(os.path.join(out_dirs["gamma"], name + ext), gamma_img)

        # For now, keep original for missing DL outputs
        zero_img = bgr.copy()
        enlight_img = bgr.copy()

        grid = make_grid(
            [bgr, clahe_img, gamma_img, zero_img, enlight_img],
            ["Original", "CLAHE", "Gamma", "Zero-DCE", "EnlightenGAN"]
        )
        save_bgr(os.path.join(out_dirs["grids"], name + ext), grid)

        print(f"Processed: {Path(path).name}")

    print("Done.")

import cv2
import numpy as np
import os

def show_comparison(image_name):
    original = cv2.imread(f"data/low/{image_name}")
    he = cv2.equalizeHist(cv2.cvtColor(original, cv2.COLOR_BGR2GRAY))
    he = cv2.cvtColor(he, cv2.COLOR_GRAY2BGR)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(cv2.cvtColor(original, cv2.COLOR_BGR2GRAY))
    cl = cv2.cvtColor(cl, cv2.COLOR_GRAY2BGR)

    gamma = np.power(original / 255.0, 0.6)
    gamma = np.uint8(gamma * 255)

    zero_dce = cv2.imread(f"outputs/zero_dce/{image_name}")

    top = np.hstack((original, he, cl))
    bottom = np.hstack((gamma, zero_dce, zero_dce))
    grid = np.vstack((top, bottom))

    cv2.imwrite(f"outputs/comparison_{image_name}", grid)


if __name__ == "__main__":
    main()
