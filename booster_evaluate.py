from __future__ import absolute_import, division, print_function
import os
import argparse
import numpy as np
import cv2
import progressbar

MIN_DEPTH = 1e-3


def compute_eigen_errors(gt, pred):
    thresh = np.maximum((gt / pred), (pred / gt))
    a1 = (thresh < 1.25).mean()
    a2 = (thresh < 1.25 ** 2).mean()
    a3 = (thresh < 1.25 ** 3).mean()

    rmse = np.sqrt(((gt - pred) ** 2).mean())
    rmse_log = np.sqrt(((np.log(gt) - np.log(pred)) ** 2).mean())

    abs_rel = np.mean(np.abs(gt - pred) / gt)
    sq_rel = np.mean(((gt - pred) ** 2) / gt)

    return abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3


def readlines(path):
    with open(path, "r") as f:
        return [l.strip() for l in f.readlines() if l.strip()]


def load_calib(data_path, scene):
    """Loads K_norm and baseline (meters) from preprocessed Booster folder."""
    seq_dir = os.path.join(data_path, scene)
    K_norm = np.load(os.path.join(seq_dir, "K_norm.npy")).astype(np.float32)
    T_lr = np.load(os.path.join(seq_dir, "stereo_T_left_to_right.npy")).astype(np.float32)
    baseline_m = float(abs(T_lr[0, 3]))
    return K_norm, baseline_m


def fx_pixels_from_Knorm(K_norm, width):
    # K_norm[0,0] = fx / W  -> fx_pixels = K_norm[0,0] * W
    return float(K_norm[0, 0]) * float(width)


def disparity_to_depth(disp, fx, baseline_m):
    disp = disp.astype(np.float32)
    depth = np.zeros_like(disp, dtype=np.float32)
    valid = disp > 1e-6
    depth[valid] = (fx * baseline_m) / disp[valid]
    return depth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_path", required=True,
                    help="Path to Booster preprocessed data (contains K_norm.npy and stereo_T_left_to_right.npy per scene)")
    ap.add_argument("--gt_root", required=True,
                    help="Root folder for Booster GT disparities, e.g. .../booster_gt/train/balanced")
    ap.add_argument("--pred_dir", required=True,
                    help="Prediction output dir from inference (expects pred_dir/raw/disp_npy/*.npy)")
    ap.add_argument("--split_file", required=True,
                    help="Split file listing evaluation samples")
    ap.add_argument("--pred_subdir", default="raw/disp_npy",
                    help="Subdir under pred_dir containing predicted disparity .npy files")
    ap.add_argument("--max_depth", type=float, default=80.0)
    ap.add_argument("--use_right_gt", action="store_true",
                    help="If set, uses disp_02.npy for GT when side is right; otherwise always disp_00.npy")
    args = ap.parse_args()

    # load list
    lines = readlines(args.split_file)
    assert len(lines) > 0, f"Empty split file: {args.split_file}"

    # predicted files
    pred_folder = os.path.join(args.pred_dir, args.pred_subdir)
    if not os.path.isdir(pred_folder):
        raise FileNotFoundError(
            f"Missing prediction folder '{pred_folder}'.\n"
            f"Save predicted disps as .npy to: {pred_folder}/000000.npy etc."
        )

    errors = []
    bar = progressbar.ProgressBar(max_value=len(lines))

    for idx, line in enumerate(lines):
        bar.update(idx)

        parts = line.split()
        # expect: scene frame side
        scene = parts[0]
        side = parts[2] if len(parts) >= 3 else "l"

        # load calib for this scene
        K_norm, baseline_m = load_calib(args.data_path, scene)
        fx = fx_pixels_from_Knorm(K_norm, width=640)  # width used by your network
        # If your network width differs, pass it as an argument and use it here.

        # load GT disparity (constant per scene in your setup)
        if side == "r" and args.use_right_gt:
            gt_disp_path = os.path.join(args.gt_root, scene, "disp_02.npy")
        else:
            gt_disp_path = os.path.join(args.gt_root, scene, "disp_00.npy")

        if not os.path.isfile(gt_disp_path):
            raise FileNotFoundError(f"Missing GT disparity: {gt_disp_path}")

        gt_disp = np.load(gt_disp_path).astype(np.float32)
        gt_depth = disparity_to_depth(gt_disp, fx, baseline_m)

        # load predicted disparity (per-sample index)
        pred_path = os.path.join(pred_folder, f"{idx:06d}.npy")
        if not os.path.isfile(pred_path):
            raise FileNotFoundError(f"Missing predicted disparity: {pred_path}")

        pred_disp = np.load(pred_path).astype(np.float32)

        # resize prediction to GT size if needed
        if pred_disp.shape != gt_disp.shape:
            pred_disp = cv2.resize(pred_disp, (gt_disp.shape[1], gt_disp.shape[0]), interpolation=cv2.INTER_LINEAR)

        pred_depth = disparity_to_depth(pred_disp, fx, baseline_m)

        # mask valid depth
        mask = (gt_depth > MIN_DEPTH) & (gt_depth < args.max_depth)
        pred_depth = pred_depth[mask]
        gt_depth = gt_depth[mask]

        # cap prediction
        pred_depth = np.clip(pred_depth, MIN_DEPTH, args.max_depth)

        errors.append(compute_eigen_errors(gt_depth, pred_depth))

    mean_errors = np.array(errors).mean(0)
    print("\n  " + ("{:>8} | " * 7).format("abs_rel", "sq_rel", "rmse", "rmse_log", "a1", "a2", "a3"))
    print(("  {:8.3f} | " * 6 + "{:8.3f}").format(*mean_errors.tolist()))
    print("\n-> Done!")


if __name__ == "__main__":
    main()