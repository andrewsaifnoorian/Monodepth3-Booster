from __future__ import absolute_import, division, print_function

import os
import numpy as np
import PIL.Image as pil

from .mono_dataset import MonoDataset


class BoosterDataset(MonoDataset):
    """
    Booster stereo dataset.

    Expected structure (per sequence):
        data_path/
          <seq>/
            camera_00/
              000000.png
              ...
            camera_02/
              000000.png
              ...
            K_norm.npy                       (4x4 normalized intrinsics)
            stereo_T_left_to_right.npy       (4x4, translation contains baseline in meters)
            (optional for eval)
            disparity_gt/
              000000.png or 000000.npy

    Split file line format (recommended):
        <seq> <frame_idx> <side>
    Example:
        seq_01 0 l
        seq_01 1 l
    Where side is 'l' or 'r'
    """

    def __init__(self, *args, **kwargs):
        super(BoosterDataset, self).__init__(*args, **kwargs)

        # map Monodepth2 side tokens to your camera folders
        self.side_to_cam = {"l": "camera_00", "r": "camera_02", "2": "camera_00", "3": "camera_02"}

        # cache per-sequence calibration so we don't reload npy every frame
        self._calib_cache = {}

    def _load_sequence_calib(self, folder):
        """
        folder: sequence name, e.g. "seq_01"
        returns: (K_norm 4x4 float32, baseline_m float32)
        """
        if folder in self._calib_cache:
            return self._calib_cache[folder]

        seq_dir = os.path.join(self.data_path, folder)

        K_path = os.path.join(seq_dir, "K_norm.npy")
        T_lr_path = os.path.join(seq_dir, "stereo_T_left_to_right.npy")

        if not os.path.isfile(K_path):
            raise FileNotFoundError(f"Missing intrinsics file: {K_path}")
        if not os.path.isfile(T_lr_path):
            raise FileNotFoundError(f"Missing stereo transform file: {T_lr_path}")

        K = np.load(K_path).astype(np.float32)          # normalized intrinsics (4x4)
        T_lr = np.load(T_lr_path).astype(np.float32)    # 4x4

        # baseline is magnitude of x translation (depends on sign convention)
        baseline_m = float(abs(T_lr[0, 3]))

        self._calib_cache[folder] = (K, baseline_m)
        return K, baseline_m

    def _get_fx_pixels(self, K_norm):
        """
        K_norm[0,0] = fx / W, so fx_pixels = K_norm[0,0] * W
        Here W is the network input width, which MonoDataset stores as self.width.
        This assumes K_norm was normalized by the same width/height as used for network input.
        If you normalized by original image size, you must adjust this logic.
        """
        return float(K_norm[0, 0]) * float(self.width)

    

    

    def get_color(self, folder, frame_index, side, do_flip):
        color = self.loader(self.get_image_path(folder, frame_index, side))
        if do_flip:
            color = color.transpose(pil.FLIP_LEFT_RIGHT)
        return color

    def get_K(self, folder):
        """
        Returns normalized intrinsics (4x4).
        MonoDataset expects self.K to exist; some codebases also call dataset.get_K.
        We'll provide both: set self.K dynamically in __getitem__ via override (below).
        """
        K, _ = self._load_sequence_calib(folder)
        return K

    def get_depth(self, folder, frame_index, side, do_flip):
        gt_root = r"C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_gt\train\balanced"

        # choose which GT disparity to use based on camera/side
        # (adjust mapping if your naming differs)
        if side in ["l", "2", None]:
            disp_name = "disp_00.npy"
        else:  # right
            disp_name = "disp_02.npy"

        disp_path = os.path.join(gt_root, folder, disp_name)
        if not os.path.isfile(disp_path):
            raise FileNotFoundError(f"Missing GT disparity: {disp_path}")

        disp = np.load(disp_path).astype(np.float32)

        K_norm, baseline_m = self._load_sequence_calib(folder)
        fx = self._get_fx_pixels(K_norm)

        eps = 1e-6
        valid = disp > eps
        depth = np.zeros_like(disp, dtype=np.float32)
        depth[valid] = (fx * baseline_m) / disp[valid]

        if do_flip:
            depth = np.fliplr(depth)

        return depth

    def __getitem__(self, index):
        """
        Override to set intrinsics per sample.
        Calls MonoDataset.__getitem__ after setting self.K, self.inv_K.
        """
        folder, frame_idx, side = self.index_to_folder_and_frame_idx(index)

        # set per-sequence K for this sample
        K = self.get_K(folder)
        self.K = K
        self.inv_K = np.linalg.pinv(K).astype(np.float32)

        # now use the original MonoDataset logic
        return super(BoosterDataset, self).__getitem__(index)
    
    def index_to_folder_and_frame_idx(self, index):
        s = self.filenames[index].strip()
        parts = s.split()

        # Your format: "Bathroom/im0"
        if len(parts) == 1 and "/" in parts[0]:
            folder, frame_id = parts[0].split("/", 1)   # frame_id like "im0"
            side = "l"
            return folder, frame_id, side

        # Optional support for other formats
        if len(parts) == 3:
            folder, frame_id, side = parts
            return folder, frame_id, side

        raise ValueError(f"Bad split line: {s}")
    
    def get_image_path(self, folder, frame_index, side):
        cam = "camera_00" if side in ["l", "2", None] else "camera_02"
        return os.path.join(self.data_path, folder, cam, f"im{int(frame_index)}{self.img_ext}")
    
    def check_depth(self):
        if len(self.filenames) == 0:
            return False

        folder = self.filenames[0].split()[0]  # "Bathroom"
        gt_root = r"C:\Users\jeanl\OneDrive - Johns Hopkins\Documents\BMEcourse\MLDL\Proj\Coding\booster_gt\train\balanced"

        left_ok = os.path.isfile(os.path.join(gt_root, folder, "disp_00.npy"))
        right_ok = os.path.isfile(os.path.join(gt_root, folder, "disp_02.npy"))
        return left_ok or right_ok