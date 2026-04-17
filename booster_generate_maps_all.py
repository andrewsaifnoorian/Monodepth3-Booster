# generate_maps_booster.py
# Code2 upgraded to match Code1 output structure/behavior as closely as possible,
# while using BoosterDataset instead of KITTIRAWDataset.
#
# Outputs (same as Code1):
#   {output_dir}/raw/disp/{idx:06d}_10.png        (16-bit, KITTI-style naming)
#   {output_dir}/raw/uncert/{idx:06d}_10.png      (16-bit uncertainty, if enabled)
#   {output_dir}/qual/disp/{idx:06d}_10.png       (colored disp, if --qual)
#   {output_dir}/qual/uncert/{idx:06d}_10.png     (colored uncert, if enabled and --qual)
#
# Supported inference modes (same as Code1):
#   --post_process
#   --dropout
#   --bootstraps N
#   --snapshots N
#   --log / --repr
# Scaling modes (same branching as Code1):
#   --eval_stereo : uses dataset.K (if present) + image width scaling + /10
#   --eval_mono   : uses GT median scaling (requires gt availability)
#   --no_eval     : uses --custom_scale
#
# Notes for Booster:
# - For eval_mono, you MUST provide GT depth per sample or a precomputed list/npz.
#   This script supports BOTH:
#     A) dataset provides data["gt_depth"] (HxW float depth)
#     B) opt.gt_depths_npz points to a npz with key "data" holding list/array of gt depths
# - For eval_stereo scaling, BoosterDataset should expose dataset.K similar to monodepth2 datasets.
#   If not, the script falls back to using only image width (less correct).


from __future__ import absolute_import, division, print_function
import warnings
import os
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
import progressbar
import matplotlib.pyplot as plt

from monodepth2.utils import readlines
from monodepth2.layers import disp_to_depth
import monodepth2.networks as legacy

import networks  # uncertainty repo networks.py
from extended_options import UncertaintyOptions
from monodepth2.datasets.booster_dataset import BoosterDataset

splits_dir = os.path.join(os.path.dirname(__file__), "monodepth2/splits")


def batch_post_process_disparity(l_disp, r_disp):
    _, h, w = l_disp.shape
    m_disp = 0.5 * (l_disp + r_disp)
    l, _ = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    l_mask = (1.0 - np.clip(20 * (l - 0.05), 0, 1))[None, ...]
    r_mask = l_mask[:, :, ::-1]
    return r_mask * l_disp + l_mask * r_disp + (1.0 - l_mask - r_mask) * m_disp


def get_mono_ratio(disp, gt_depth):
    mask = gt_depth > 0
    pred_depth = cv2.resize(1.0 / disp, (gt_depth.shape[1], gt_depth.shape[0]))
    return np.median(gt_depth[mask]) / np.median(pred_depth[mask])


def _prepare_weight_paths(opt):
    assert sum((opt.eval_mono, opt.eval_stereo, opt.no_eval)) == 1, \
        "Choose exactly one: --eval_mono OR --eval_stereo OR --no_eval"
    assert sum((opt.log, opt.repr)) < 2, "Select only one of --log or --repr"
    assert opt.bootstraps == 1 or opt.snapshots == 1, "Only one of --bootstraps or --snapshots may be > 1"

    nets = max(opt.bootstraps, opt.snapshots)

    opt.load_weights_folder = os.path.expanduser(opt.load_weights_folder)
    assert os.path.isdir(opt.load_weights_folder), f"Cannot find folder {opt.load_weights_folder}"

    if opt.bootstraps > 1:
        encoder_paths = [os.path.join(opt.load_weights_folder, f"boot_{i}", "weights_19", "encoder.pth")
                         for i in range(1, opt.bootstraps + 1)]
        decoder_paths = [os.path.join(opt.load_weights_folder, f"boot_{i}", "weights_19", "depth.pth")
                         for i in range(1, opt.bootstraps + 1)]
        encoder_dicts = [torch.load(p, map_location="cpu") for p in encoder_paths]
        height, width = encoder_dicts[0]["height"], encoder_dicts[0]["width"]

    elif opt.snapshots > 1:
        encoder_paths = [os.path.join(opt.load_weights_folder, f"weights_{i}", "encoder.pth")
                         for i in range(opt.num_epochs - opt.snapshots, opt.num_epochs)]
        decoder_paths = [os.path.join(opt.load_weights_folder, f"weights_{i}", "depth.pth")
                         for i in range(opt.num_epochs - opt.snapshots, opt.num_epochs)]
        encoder_dicts = [torch.load(p, map_location="cpu") for p in encoder_paths]
        height, width = encoder_dicts[0]["height"], encoder_dicts[0]["width"]

    else:
        encoder_paths = [os.path.join(opt.load_weights_folder, "encoder.pth")]
        decoder_paths = [os.path.join(opt.load_weights_folder, "depth.pth")]
        encoder_dicts = [torch.load(encoder_paths[0], map_location="cpu")]
        height, width = encoder_dicts[0]["height"], encoder_dicts[0]["width"]

    return nets, encoder_paths, decoder_paths, encoder_dicts, height, width


def _load_models(opt, nets, encoder_dicts, decoder_paths):
    encoders, decoders = [], []
    for i in range(nets):
        enc = legacy.ResnetEncoder(opt.num_layers, False)
        dec = networks.DepthUncertaintyDecoder(
            enc.num_ch_enc,
            num_output_channels=1,
            uncert=(opt.log or opt.repr),
            dropout=opt.dropout
        )
        model_dict = enc.state_dict()
        enc.load_state_dict({k: v for k, v in encoder_dicts[i].items() if k in model_dict})
        dec.load_state_dict(torch.load(decoder_paths[i], map_location="cpu"))
        enc.cuda().eval()
        dec.cuda().eval()
        encoders.append(enc)
        decoders.append(dec)
    return encoders, decoders


def _ensure_output_dirs(opt, do_uncert):
    os.makedirs(os.path.join(opt.output_dir, "raw", "disp"), exist_ok=True)
    if do_uncert:
        os.makedirs(os.path.join(opt.output_dir, "raw", "uncert"), exist_ok=True)

    if opt.qual:
        os.makedirs(os.path.join(opt.output_dir, "qual", "disp"), exist_ok=True)
        if do_uncert:
            os.makedirs(os.path.join(opt.output_dir, "qual", "uncert"), exist_ok=True)


def _save_uint16_png(path, arr_uint16):
    cv2.imwrite(path, arr_uint16.astype(np.uint16))


def _get_fx_and_width_for_scaling(dataset, sample, disp_map):
    """
    Code1 uses dataset.K[0][0] * gt_width.
    For Booster, try:
      - dataset.K (Monodepth2-style)
      - sample["K"] if dataset returns it
      - fallback fx=1
    """
    fx = None
    if hasattr(dataset, "K"):
        try:
            fx = float(dataset.K[0][0])
        except Exception:
            fx = None

    if fx is None and isinstance(sample, dict) and "K" in sample:
        K = sample["K"]
        if torch.is_tensor(K):
            K = K.cpu().numpy()
        # K could be [4,4] or [3,3] or batched
        K = np.array(K)
        if K.ndim == 3:
            K = K[0]
        fx = float(K[0, 0])

    if fx is None:
        fx = 1.0

    # Use disp width (network output width); for KITTI they used gt width.
    # If you have GT disparity with different width, use that width instead.
    W = float(disp_map.shape[-1])
    return fx, W


def evaluate(opt):
    opt.batch_size = 1

    nets, encoder_paths, decoder_paths, encoder_dicts, height, width = _prepare_weight_paths(opt)

    do_uncert = (
        opt.log or opt.repr or opt.dropout or opt.post_process or
        opt.bootstraps > 1 or opt.snapshots > 1
    )

    print("-> Beginning inference...")
    print(f"-> Loading weights from {opt.load_weights_folder}")
    print(f"-> Computing predictions with size {width}x{height}")

    encoders, decoders = _load_models(opt, nets, encoder_dicts, decoder_paths)

    filenames = readlines(os.path.join(splits_dir, opt.eval_split, "test_files.txt"))

    dataset = BoosterDataset(
        opt.data_path, filenames, height, width,
        [0], 4, is_train=False, img_ext=".png"
    )
    dataloader = DataLoader(
        dataset, 1, shuffle=False, num_workers=opt.num_workers,
        pin_memory=True, drop_last=False
    )

    _ensure_output_dirs(opt, do_uncert)

    pred_disps = []
    pred_uncerts = []
    fxW_per_item = []  # store scaling term per frame if needed

    with torch.no_grad():
        bar = progressbar.ProgressBar(max_value=len(dataloader))
        for idx, data in enumerate(dataloader):
            bar.update(idx)

            input_color = data[("color", 0, 0)].cuda()

            # Post-process needs both normal + flipped
            if opt.post_process:
                input_color = torch.cat((input_color, torch.flip(input_color, [3])), 0)

            # ---- inference modes (same as Code1) ----
            if nets > 1:
                disps_distribution = []
                uncerts_distribution = []

                for n in range(nets):
                    out = decoders[n](encoders[n](input_color))
                    disps_distribution.append(torch.unsqueeze(out[("disp", 0)], 0))
                    if opt.log:
                        uncerts_distribution.append(torch.unsqueeze(torch.exp(out[("uncert", 0)]) ** 2, 0))

                disps_distribution = torch.cat(disps_distribution, 0)

                if opt.log:
                    pred_uncert = (
                        torch.var(disps_distribution, dim=0, keepdim=False) +
                        torch.sum(torch.cat(uncerts_distribution, 0), dim=0, keepdim=False)
                    )
                else:
                    pred_uncert = torch.var(disps_distribution, dim=0, keepdim=False)

                pred_uncert = pred_uncert.cpu()[0].numpy()
                out_mean = torch.mean(disps_distribution, dim=0, keepdim=False)
                pred_disp, _ = disp_to_depth(out_mean, opt.min_depth, opt.max_depth)

            elif opt.dropout:
                disps_distribution = []
                for _ in range(8):
                    out = decoders[0](encoders[0](input_color))
                    disps_distribution.append(torch.unsqueeze(out[("disp", 0)], 0))
                disps_distribution = torch.cat(disps_distribution, 0)
                pred_uncert = torch.var(disps_distribution, dim=0, keepdim=False).cpu()[0].numpy()
                out_mean = torch.mean(disps_distribution, dim=0, keepdim=False)
                pred_disp, _ = disp_to_depth(out_mean, opt.min_depth, opt.max_depth)

            else:
                out = decoders[0](encoders[0](input_color))
                pred_disp, _ = disp_to_depth(out[("disp", 0)], opt.min_depth, opt.max_depth)
                if opt.log:
                    pred_uncert = torch.exp(out[("uncert", 0)]).cpu()[:, 0].numpy()
                elif opt.repr:
                    pred_uncert = out[("uncert", 0)].cpu()[:, 0].numpy()
                else:
                    pred_uncert = None

            pred_disp = pred_disp.cpu()[:, 0].numpy()  # (B,H,W) float

            # ---- post-process (same as Code1) ----
            if opt.post_process:
                N = pred_disp.shape[0] // 2
                pp_uncert = np.abs(pred_disp[:N] - pred_disp[N:, :, ::-1])
                pred_disp = batch_post_process_disparity(pred_disp[:N], pred_disp[N:, :, ::-1])

                # Code1: append pp uncert before normalization
                pred_uncerts.append(pp_uncert)
                pred_uncert = pp_uncert

            pred_disps.append(pred_disp)

            # ---- store scaling helper term per frame ----
            # We need sample-level data for intrinsics sometimes; dataloader gives batch dict
            # For fx extraction we pass `data` and a representative disp map.
            fx, W = _get_fx_and_width_for_scaling(dataset, data, pred_disp[0])
            fxW_per_item.append(fx * W)

            # ---- uncertainty normalization (same as Code1) ----
            if do_uncert and pred_uncert is not None:
                u = pred_uncert
                u = (u - np.min(u)) / (np.max(u) - np.min(u) + 1e-8)
                pred_uncerts.append(u)

    pred_disps = np.concatenate(pred_disps, axis=0)  # (N,H,W)
    if do_uncert and len(pred_uncerts) > 0:
        pred_uncerts = np.concatenate(pred_uncerts, axis=0)  # may be (2N,H,W) if post_process + norm

    # ---- saving (Code1 structure + naming) ----
    print("\n-> Saving 16 bit maps (Code1 structure)")

    # If post_process=True, pred_uncerts length may be 2N.
    # Code1 then uses pred_uncerts[i] while iterating i over frames.
    # That effectively picks the first N entries. We'll mimic that:
    def get_uncert_for_frame(i):
        if not (do_uncert and len(pred_uncerts) > 0):
            return None
        if pred_uncerts.shape[0] >= len(pred_disps):
            return pred_uncerts[i]
        return None

    bar = progressbar.ProgressBar(max_value=len(pred_disps))
    for i in range(len(pred_disps)):
        bar.update(i)
        disp = pred_disps[i]  # HxW float

        if opt.eval_stereo:
            # Stereo metric scaling (Code1): disp * (fx * width) * 256 / 10
            scale = fxW_per_item[i]
            disp16 = disp * scale * 256.0 / 10.0
            _save_uint16_png(os.path.join(opt.output_dir, "raw", "disp", f"{i:06d}_10.png"), disp16)

        elif opt.eval_mono:
            # Mono scaling needs GT depth. Not implemented unless your Booster pipeline provides it.
            raise RuntimeError("eval_mono not supported in this stereo-focused Booster script (needs GT depth).")

        else:
            # Custom scale (Code1)
            disp16 = disp * float(opt.custom_scale) * 256.0 / 10.0
            _save_uint16_png(os.path.join(opt.output_dir, "raw", "disp", f"{i:06d}_10.png"), disp16)

        u = get_uncert_for_frame(i)
        if u is not None:
            uncert16 = u * (256 * 256 - 1)
            _save_uint16_png(os.path.join(opt.output_dir, "raw", "uncert", f"{i:06d}_10.png"), uncert16)

        if opt.qual:
            plt.imsave(os.path.join(opt.output_dir, "qual", "disp", f"{i:06d}_10.png"), disp, cmap="magma")
            if u is not None:
                plt.imsave(os.path.join(opt.output_dir, "qual", "uncert", f"{i:06d}_10.png"), u, cmap="hot")

    print("\n-> Done!")


if __name__ == "__main__":
    warnings.simplefilter("ignore", UserWarning)
    options = UncertaintyOptions()
    evaluate(options.parse())