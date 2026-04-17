"""python booster_eval_visual.py `
  --image "C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_gt\train\balanced\Bathroom\camera_00\im0.png" `
  --gt_disp "C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_gt\train\balanced\Bathroom\disp_00.npy" `
  --pred_disp "C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_md2\prediction\raw\disp_npy\000000.npy" `
  --mask "C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_gt\train\balanced\Bathroom\mask_00.png" `
  --out "bathroom_disp_check.png"
  """


import argparse
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

def to_hw(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    while a.ndim > 2:
        a = a[0]
    return a.astype(np.float32)

def resize_float_image(arr_hw: np.ndarray, W: int, H: int) -> np.ndarray:
    im = Image.fromarray(arr_hw.astype(np.float32), mode="F")
    im = im.resize((W, H), resample=Image.BILINEAR)
    return np.array(im, dtype=np.float32)

def load_mask(path, shape):
    if path is None:
        return np.ones(shape, dtype=bool)
    m = np.array(Image.open(path))
    if m.ndim == 3:
        m = m[..., 0]
    return (m > 0)

def robust_minmax(x, valid=None, lo=1, hi=99):
    if valid is None:
        v = x[np.isfinite(x)]
    else:
        v = x[valid & np.isfinite(x)]
    if v.size == 0:
        return 0.0, 1.0
    return float(np.percentile(v, lo)), float(np.percentile(v, hi))

parser = argparse.ArgumentParser()
parser.add_argument("--image", required=True, help="Left image used for prediction (camera_00 frame)")
parser.add_argument("--gt_disp", required=True, help="Booster GT disparity .npy (disp_00.npy)")
parser.add_argument("--pred_disp", required=True, help="Monodepth2 predicted img_disp.npy (or your saved pred)")
parser.add_argument("--mask", default=None, help="mask_00.png")
parser.add_argument("--out", default="booster_disp_check.png")
args = parser.parse_args()

# Load data
img = np.array(Image.open(args.image).convert("RGB"))
gt = np.load(args.gt_disp).astype(np.float32)
pred = to_hw(np.load(args.pred_disp))

H, W = gt.shape
if pred.shape != gt.shape:
    pred_up = resize_float_image(pred, W=W, H=H)
else:
    pred_up = pred

mask = load_mask(args.mask, gt.shape)
valid = mask & np.isfinite(gt) & (gt > 0) & np.isfinite(pred_up)

# Fit scale (least squares) on valid pixels
p = pred_up[valid]
g = gt[valid]
s = float((p @ g) / (p @ p + 1e-12)) if p.size else 1.0
pred_scaled = s * pred_up

# Error maps
err = np.full_like(gt, np.nan, dtype=np.float32)
err[valid] = np.abs(pred_scaled[valid] - gt[valid])

# Display ranges (robust)
gt_vmin, gt_vmax = robust_minmax(gt, valid=mask & (gt > 0))
pr_vmin, pr_vmax = robust_minmax(pred_scaled, valid=valid)
er_vmin, er_vmax = robust_minmax(err, valid=valid)

print("GT:", gt.shape, "min/max(valid):", gt_vmin, gt_vmax)
print("Pred(raw):", pred.shape, "Pred(up):", pred_up.shape)
print("Fitted scale s:", s)
print("Error abs: vmin/vmax(valid):", er_vmin, er_vmax, "mean:", float(np.nanmean(err)))

# Plot
fig, axs = plt.subplots(2, 2, figsize=(14, 10))
axs = axs.ravel()

axs[0].imshow(img)
axs[0].set_title("Input image (camera_00)")
axs[0].axis("off")

im1 = axs[1].imshow(gt, cmap="magma", vmin=gt_vmin, vmax=gt_vmax)
axs[1].set_title("GT disparity (disp_00.npy)")
axs[1].axis("off")
fig.colorbar(im1, ax=axs[1], fraction=0.046, pad=0.04)

im2 = axs[2].imshow(pred_scaled, cmap="magma", vmin=gt_vmin, vmax=gt_vmax)
axs[2].set_title(f"Pred disparity (upsampled + scaled), s={s:.3f}")
axs[2].axis("off")
fig.colorbar(im2, ax=axs[2], fraction=0.046, pad=0.04)

im3 = axs[3].imshow(err, cmap="viridis", vmin=er_vmin, vmax=er_vmax)
axs[3].set_title("Abs error |pred - gt| (px)")
axs[3].axis("off")
fig.colorbar(im3, ax=axs[3], fraction=0.046, pad=0.04)

plt.tight_layout()
plt.savefig(args.out, dpi=150)
print("Saved:", args.out)
plt.show()