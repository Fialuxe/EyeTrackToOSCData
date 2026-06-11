"""train_appearance.py — Offline training for GazeResidualNet (v15 F6).

Supports two dataset layouts (auto-detected):
  * MPIIGaze normalized .mat   (Data/Normalized/pXX/dayYY.mat)   <- v16, preferred
  * MPIIFaceGaze .label/.jpg   (pXX/pXX.label + Normalized/*.jpg)

Usage:
    python train_appearance.py \\
        --dataset C:/Users/takum/datasets/MPIIGaze \\
        --output  models/appearance_v15.pth \\
        --epochs  20

After training, export to ONNX for CPU inference (no PyTorch needed at runtime):
    python train_appearance.py --export models/appearance_v15.pth \\
        --onnx models/appearance_v15.onnx

Deploy: copy appearance_v15.onnx to ~/.gaze_v15/appearance.onnx
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
import time

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------

def _iter_mpii_facegaze(root: pathlib.Path):
    """Yield (norm_left_eye_jpg, norm_right_eye_jpg, gt_gaze_3d) from MPIIFaceGaze.

    MPIIFaceGaze layout (after normalization):
        root/
          p00/
            p00.label          # tab-separated: img left_eye_crop right_eye_crop gaze_x gaze_y gaze_z ...
            Normalized/
              p00_xxx_left.jpg
              p00_xxx_right.jpg
              ...
    """
    for subj_dir in sorted(root.iterdir()):
        if not subj_dir.is_dir():
            continue
        label_file = subj_dir / f"{subj_dir.name}.label"
        if not label_file.exists():
            continue
        norm_dir = subj_dir / "Normalized"
        for line in label_file.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            # Format (varies by dataset version):
            # img_path  left_cx left_cy right_cx right_cy gaze_x gaze_y gaze_z ...
            # OR: img_path  gaze_x gaze_y gaze_z  left_eye_crop right_eye_crop ...
            try:
                # Try the standard format: col 0 = face img, cols 1-3 = gaze vec
                face_img = norm_dir / parts[0]
                gaze_vec = np.array([float(parts[1]),
                                     float(parts[2]),
                                     float(parts[3])], dtype=np.float64)
                left_eye  = norm_dir / parts[4] if len(parts) > 4 else None
                right_eye = norm_dir / parts[5] if len(parts) > 5 else None
            except (ValueError, IndexError):
                continue
            gaze_n = np.linalg.norm(gaze_vec)
            if gaze_n < 0.1:
                continue
            gaze_vec /= gaze_n
            yield (face_img if face_img.exists() else None,
                   left_eye if (left_eye and left_eye.exists()) else None,
                   right_eye if (right_eye and right_eye.exists()) else None,
                   gaze_vec)


def _iter_mpii_normalized_mat(root: pathlib.Path):
    """Yield (eye_img_uint8_36x60, unit_gaze_3d) from MPIIGaze normalized .mat files.

    v16: lets F6 train on the MPIIGaze download (Data/Normalized/pXX/dayYY.mat)
    without registering for MPIIFaceGaze.  Verified structure:
        loadmat(f)["data"][side][0,0]["image"][0,0] -> (N, 36, 60) uint8
        loadmat(f)["data"][side][0,0]["gaze"][0,0]  -> (N, 3) float64 (z<0 forward)

    `root` may be the MPIIGaze root, its Data dir, or the Normalized dir itself.
    """
    import scipy.io

    for cand in (root / "Data" / "Normalized", root / "Normalized", root):
        if cand.is_dir() and next(cand.glob("p*/day*.mat"), None) is not None:
            norm_root = cand
            break
    else:
        return

    for mat_path in sorted(norm_root.glob("p*/day*.mat")):
        try:
            d = scipy.io.loadmat(str(mat_path))["data"]
        except Exception as e:
            print(f"[Train] Skipping unreadable {mat_path.name}: {e}")
            continue
        for side in d.dtype.names or ():
            s     = d[side][0, 0]
            imgs  = s["image"][0, 0]
            gazes = s["gaze"][0, 0]
            for i in range(len(imgs)):
                g = np.asarray(gazes[i], dtype=np.float64)
                n = np.linalg.norm(g)
                if n < 0.1:
                    continue
                yield imgs[i], g / n


def _gaze_to_head_angles(gaze_vec: np.ndarray) -> tuple[float, float]:
    """Convert normalised 3D gaze direction to (yaw_deg, pitch_deg) in head space."""
    gx, gy, gz = float(gaze_vec[0]), float(gaze_vec[1]), float(gaze_vec[2])
    yaw   = math.degrees(math.atan2(gx, -gz))
    pitch = math.degrees(math.atan2(gy, math.sqrt(gx**2 + gz**2)))
    return yaw, pitch


def _load_eye_crop(img_path, target_size: int = 48) -> np.ndarray | None:
    """Load and resize a pre-normalized eye crop image to (target_size, target_size)."""
    if img_path is None or not pathlib.Path(img_path).exists():
        return None
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (target_size, target_size))
    return img.astype(np.float32) / 255.0


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    sys.path.insert(0, str(pathlib.Path(__file__).parent / "scr_webcam"))
    from gaze_tracker_v15.appearance import GazeResidualNet

    root     = pathlib.Path(args.dataset)
    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    TARGET_SIZE = 48

    # ── Load samples ──────────────────────────────────────────────────
    # v16: prefer MPIIGaze normalized .mat (held as uint8 — the full dataset
    # is ~430k eye crops, float32 would not fit in RAM). Falls back to the
    # MPIIFaceGaze .label/.jpg layout.
    print(f"[Train] Loading dataset from {root}...")
    crops_u8, targets = [], []
    n_skip = 0

    for img_u8, gt_gaze in _iter_mpii_normalized_mat(root):
        yaw_deg, pitch_deg = _gaze_to_head_angles(gt_gaze)
        crop = cv2.resize(img_u8, (TARGET_SIZE, TARGET_SIZE))
        crops_u8.append(crop)
        targets.append([yaw_deg / 90.0, pitch_deg / 90.0])

    if crops_u8:
        print(f"[Train] {len(crops_u8)} samples from MPIIGaze normalized .mat")
    else:
        for face_img, left_eye, right_eye, gt_gaze in _iter_mpii_facegaze(root):
            yaw_deg, pitch_deg = _gaze_to_head_angles(gt_gaze)
            for eye_path in (left_eye, right_eye):
                crop = _load_eye_crop(eye_path, TARGET_SIZE)
                if crop is None:
                    n_skip += 1
                    continue
                crops_u8.append((crop * 255.0).astype(np.uint8))
                targets.append([yaw_deg / 90.0, pitch_deg / 90.0])
        print(f"[Train] {len(crops_u8)} samples from MPIIFaceGaze  ({n_skip} skipped)")

    if len(crops_u8) == 0:
        sys.exit("[Train] No training samples found — check dataset path and format.")

    crops_u8 = np.stack(crops_u8)                                # (N, 48, 48) uint8
    targets  = np.asarray(targets, dtype=np.float32)             # (N, 2)

    if args.max_samples and len(crops_u8) > args.max_samples:
        sel = np.random.default_rng(0).choice(len(crops_u8), args.max_samples,
                                              replace=False)
        crops_u8, targets = crops_u8[sel], targets[sel]
        print(f"[Train] Subsampled to {len(crops_u8)} samples (--max_samples)")

    class _EyeCropDataset(torch.utils.data.Dataset):
        """uint8 storage; float conversion + 3-channel stack per batch item."""
        def __init__(self, crops, tgts):
            self.crops = torch.from_numpy(crops)            # uint8 (N,48,48)
            self.tgts  = torch.from_numpy(tgts)
            self.geo   = torch.zeros(2, dtype=torch.float32)  # zero geo prior

        def __len__(self):
            return len(self.crops)

        def __getitem__(self, i):
            c = self.crops[i].to(torch.float32) / 255.0
            return c.unsqueeze(0).expand(3, -1, -1), self.geo, self.tgts[i]

    dataset = _EyeCropDataset(crops_u8, targets)
    loader  = DataLoader(dataset, batch_size=256, shuffle=True, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Device: {device}")

    model     = GazeResidualNet().to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs)
    loss_fn   = nn.MSELoss()

    print(f"[Train] Training {args.epochs} epochs on {len(dataset)} samples...")
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for xc, xg, y in loader:
            xc, xg, y = xc.to(device), xg.to(device), y.to(device)
            optimiser.zero_grad()
            pred = model(xc, xg)
            loss = loss_fn(pred, y)
            loss.backward()
            optimiser.step()
            epoch_loss += loss.item() * len(xc)
        scheduler.step()
        epoch_loss /= len(dataset)
        if epoch % 5 == 0 or epoch == 1:
            elapsed = time.time() - t0
            # Convert MSE on normalised to degrees: sqrt(mse) * 90
            rmse_deg = math.sqrt(epoch_loss) * 90.0
            print(f"  Epoch {epoch:3d}/{args.epochs}  loss={epoch_loss:.6f}  "
                  f"RMSE~{rmse_deg:.2f}deg  ({elapsed:.0f}s)")

    model = model.cpu()
    torch.save({"state_dict": model.state_dict()}, str(out_path))
    print(f"[Train] Model saved → {out_path}")


# ---------------------------------------------------------------------------
# ONNX export
# ---------------------------------------------------------------------------

def export_onnx(args):
    import torch
    sys.path.insert(0, str(pathlib.Path(__file__).parent / "scr_webcam"))
    from gaze_tracker_v15.appearance import GazeResidualNet

    pth_path  = pathlib.Path(args.export)
    onnx_path = pathlib.Path(args.onnx)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    model = GazeResidualNet()
    ckpt  = torch.load(str(pth_path), map_location="cpu")
    model.load_state_dict(ckpt.get("state_dict", ckpt))
    model.eval()

    dummy_crop = torch.zeros(1, 3, 48, 48)
    dummy_geo  = torch.zeros(1, 2)

    try:
        # torch >= 2.6 dynamo exporter: keep weights embedded so deployment
        # stays a single appearance.onnx file (no .onnx.data sidecar).
        torch.onnx.export(
            model,
            (dummy_crop, dummy_geo),
            str(onnx_path),
            input_names=["crop", "geo"],
            output_names=["delta"],
            dynamic_axes={"crop": {0: "batch"}, "geo": {0: "batch"}, "delta": {0: "batch"}},
            opset_version=18,
            external_data=False,
        )
    except TypeError:
        torch.onnx.export(
            model,
            (dummy_crop, dummy_geo),
            str(onnx_path),
            input_names=["crop", "geo"],
            output_names=["delta"],
            dynamic_axes={"crop": {0: "batch"}, "geo": {0: "batch"}, "delta": {0: "batch"}},
            opset_version=14,
        )
    print(f"[Export] ONNX saved → {onnx_path}")
    print(f"[Deploy] Copy to ~/.gaze_v15/appearance.onnx to enable F6 at runtime.")


# ---------------------------------------------------------------------------
# Argument parsing & main
# ---------------------------------------------------------------------------

def _parse():
    ap = argparse.ArgumentParser(description="Train GazeResidualNet (v15 F6)")
    ap.add_argument("--dataset", default=None,
                    help="Path to MPIIFaceGaze root (required for training)")
    ap.add_argument("--output", default="models/appearance_v15.pth",
                    help="Output .pth path (default: models/appearance_v15.pth)")
    ap.add_argument("--epochs", type=int, default=20,
                    help="Training epochs (default: 20)")
    ap.add_argument("--max_samples", type=int, default=0,
                    help="Random-subsample cap on training samples (0 = all)")
    ap.add_argument("--export", default=None,
                    help="Path to .pth file to export as ONNX")
    ap.add_argument("--onnx", default="models/appearance_v15.onnx",
                    help="Output .onnx path when --export is used")
    return ap.parse_args()


def main():
    args = _parse()
    if args.export:
        export_onnx(args)
    elif args.dataset:
        train(args)
    else:
        print("Usage:")
        print("  Train:  python train_appearance.py --dataset <MPIIFaceGaze_root> [--epochs 20]")
        print("  Export: python train_appearance.py --export models/appearance_v15.pth --onnx models/appearance_v15.onnx")
        sys.exit(1)


if __name__ == "__main__":
    main()
