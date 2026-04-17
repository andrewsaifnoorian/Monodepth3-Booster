from __future__ import absolute_import, division, print_function
import warnings
import os
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader
import progressbar
import matplotlib.pyplot as plt

from monodepth2.datasets.booster_dataset import BoosterDataset
import monodepth2.networks as legacy
import networks  # this is the uncertainty repo's networks.py
from monodepth2.utils import readlines
from extended_options import UncertaintyOptions
from monodepth2.layers import disp_to_depth

# Directory for splits: update if your layout differs!
splits_dir = os.path.join(os.path.dirname(__file__), "monodepth2/splits")

def batch_post_process_disparity(l_disp, r_disp):
    _, h, w = l_disp.shape
    m_disp = 0.5 * (l_disp + r_disp)
    l, _ = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    l_mask = (1.0 - np.clip(20 * (l - 0.05), 0, 1))[None, ...]
    r_mask = l_mask[:, :, ::-1]
    return r_mask * l_disp + l_mask * r_disp + (1.0 - l_mask - r_mask) * m_disp

def evaluate(opt):
    MIN_DEPTH = 1e-3
    MAX_DEPTH = 80
    opt.batch_size = 1

    print("-> Loading weights from {}".format(opt.load_weights_folder))
    encoder_path = os.path.join(opt.load_weights_folder, "encoder.pth")
    decoder_path = os.path.join(opt.load_weights_folder, "depth.pth")
    encoder_dict = torch.load(encoder_path)
    height = encoder_dict['height']
    width = encoder_dict['width']
    img_ext = '.png' # if opt.png else '.jpg'

    # print("encoder_path:", encoder_path)
    # print("decoder_path:", decoder_path)    

    # Read split file
    filenames = readlines(os.path.join(splits_dir, opt.eval_split, "test_files.txt"))

    # Instantiate BoosterDataset
    dataset = BoosterDataset(opt.data_path, filenames, height, width,
                            [0], 4, is_train=False, img_ext=img_ext)

    dataloader = DataLoader(dataset, 1, shuffle=False, num_workers=opt.num_workers, pin_memory=True, drop_last=False) #num_workers=0

    encoder = legacy.ResnetEncoder(opt.num_layers, False)
    depth_decoder = networks.DepthUncertaintyDecoder(
        encoder.num_ch_enc,
        num_output_channels=1,
        uncert=(opt.log or opt.repr),
        dropout=opt.dropout
    )
    model_dict = encoder.state_dict()
    encoder.load_state_dict({k: v for k, v in encoder_dict.items() if k in model_dict})
    depth_decoder.load_state_dict(torch.load(decoder_path))
    encoder.cuda()
    encoder.eval()
    depth_decoder.cuda()
    depth_decoder.eval()

    pred_disps = []
    pred_uncerts = []

    print("-> Computing predictions with size {}x{}".format(width, height))
    with torch.no_grad():
        bar = progressbar.ProgressBar(max_value=len(dataloader))
        for i, data in enumerate(dataloader):
            bar.update(i)
            input_color = data[("color", 0, 0)].cuda()

            # if i==0:
            #     print("input:", input_color.shape, input_color.min().item(), input_color.max().item(), input_color.mean().item(), flush=True)
            # bar.update(i)

            output = depth_decoder(encoder(input_color))
            pred_disp, _ = disp_to_depth(output[("disp", 0)], opt.min_depth, opt.max_depth)
            pred_disp = pred_disp.cpu()[:, 0].numpy()

            # if i==0:
            #     print(
            #         f"[{i}] pred_disp: shape={pred_disp.shape}, "
            #         f"min={pred_disp.min():.6f}, max={pred_disp.max():.6f}, mean={pred_disp.mean():.6f}", flush=True
            #     )
            # bar.update(i)

            pred_disps.append(pred_disp)

            # If uncertainty is enabled
            if opt.log:
                pred_uncert = torch.exp(output[("uncert", 0)]).cpu()[:, 0].numpy()
                pred_uncerts.append(pred_uncert)
            elif opt.repr:
                pred_uncert = (output[("uncert", 0)]).cpu()[:, 0].numpy()
                pred_uncerts.append(pred_uncert)

    # ---- finalize predictions ----
    pred_disps = np.concatenate(pred_disps, axis=0)

    has_uncert = len(pred_uncerts) > 0
    if has_uncert:
        pred_uncerts = np.concatenate(pred_uncerts, axis=0)
    else:
        pred_uncerts = None

    # ---- Save outputs ----
    raw_disp_dir = os.path.join(opt.output_dir, "raw", "disp")
    os.makedirs(raw_disp_dir, exist_ok=True)
    disp_npy_dir = os.path.join(opt.output_dir, "raw", "disp_npy")
    os.makedirs(disp_npy_dir, exist_ok=True)

    raw_uncert_dir = None
    if has_uncert:
        raw_uncert_dir = os.path.join(opt.output_dir, "raw", "uncert")
        os.makedirs(raw_uncert_dir, exist_ok=True)
        

    print("-> Saving predicted maps")

    for i, disp in enumerate(pred_disps):
        disp = np.squeeze(disp)  # HxW
        np.save(os.path.join(disp_npy_dir, f"{i:06d}.npy"), disp.astype(np.float32))
        
        disp_norm = (disp - disp.min()) / (disp.max() - disp.min() + 1e-8)

        # grayscale debug
        cv2.imwrite(os.path.join(raw_disp_dir, f"{i:06d}_gray.png"),
                    (disp_norm * 255).astype(np.uint8))

        # magma visualization (uncomment if you want)
        # plt.imsave(os.path.join(raw_disp_dir, f"{i:06d}_magma.png"), disp_norm, cmap="magma")

        if has_uncert:
            uncert = np.squeeze(pred_uncerts[i])
            uncert_norm = (uncert - uncert.min()) / (uncert.max() - uncert.min() + 1e-8)
            plt.imsave(os.path.join(raw_uncert_dir, f"{i:06d}_uncert_magma.png"),
                    uncert_norm, cmap="magma")

    print("\n-> Done!")

if __name__ == "__main__":
    warnings.simplefilter("ignore", UserWarning)
    options = UncertaintyOptions()
    evaluate(options.parse())