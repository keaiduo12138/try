import random
from typing import Dict, Tuple

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from events_contrast_maximization.utils.event_utils import (
    binary_search_h5_dset,
    events_to_neg_pos_voxel_torch,
    events_to_voxel_torch,
)


def _frame_key(i: int) -> str:
    return f"image{i:09d}"


class GoProRawEventsH5Dataset(Dataset):
    def __init__(
        self,
        h5_path: str,
        num_bins: int = 5,
        combined_voxel_channels: bool = False,
        crop_size: int = 256,
        center_crop: bool = True,
        lowlight_scale: float = 0.5,
        lowlight_noise_sigma: float = 5.0,
    ):
        self.h5_path = h5_path
        self.num_bins = num_bins
        self.combined_voxel_channels = combined_voxel_channels
        self.channels = self.num_bins if combined_voxel_channels else self.num_bins * 2
        self.crop_size = crop_size
        self.center_crop = center_crop
        self.lowlight_scale = lowlight_scale
        self.lowlight_noise_sigma = lowlight_noise_sigma

        self.h5 = h5py.File(self.h5_path, 'r')

        # groups
        self.grp_vis_blur = self.h5['images']
        self.grp_ir_blur = self.h5['images_infrared']
        self.grp_vis_gt = self.h5['sharp_images']
        self.grp_ir_gt = self.h5['sharp_images_infrared']

        # basic shape
        sample = self.grp_vis_blur[_frame_key(0)][:]
        if sample.ndim == 3:
            # assume HWC
            self.H, self.W = sample.shape[0], sample.shape[1]
        else:
            self.H, self.W = sample.shape

        # number of frames: assume all groups same length
        self.num_frames = len(self.grp_vis_blur.keys())

        # timestamps for each frame (us)
        self.frame_ts_us = np.zeros(self.num_frames, dtype=np.float64)
        for i in range(self.num_frames):
            self.frame_ts_us[i] = self.grp_vis_blur[_frame_key(i)].attrs['timestamp']

        # events
        self.events_xs = self.h5['events/xs']
        self.events_ys = self.h5['events/ys']
        self.events_ts = self.h5['events/ts']
        self.events_ps = self.h5['events/ps']

        # ensure we can index bounds
        self.events_t0 = float(self.events_ts[0])
        self.events_tk = float(self.events_ts[-1])

    def __len__(self):
        # skip first/last to form window via neighbors
        return max(0, self.num_frames - 2)

    def _crop_coords(self, seed: int) -> Tuple[int, int, int, int]:
        if self.crop_size is None:
            return 0, self.H, 0, self.W
        ch, cw = self.crop_size, self.crop_size
        if ch > self.H or cw > self.W:
            raise ValueError(f"crop_size {self.crop_size} exceeds image size {(self.H, self.W)}")

        if self.center_crop:
            h_start = (self.H - ch) // 2
            w_start = (self.W - cw) // 2
        else:
            random.seed(seed)
            h_start = random.randint(0, self.H - ch)
            w_start = random.randint(0, self.W - cw)
        return h_start, h_start + ch, w_start, w_start + cw

    def _read_gray(self, grp, idx: int) -> np.ndarray:
        arr = grp[_frame_key(idx)][:]
        if arr.ndim == 3:
            # if HWC, take first channel (assume already grayscale or RGB)
            # model expects 1ch in current pipeline; keep minimal.
            arr = arr[:, :, 0]
        return arr

    def _to_tensor_1ch(self, img_u8: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(img_u8).float().unsqueeze(0) / 255.0

    def _make_lowlight(self, img_u8: np.ndarray) -> np.ndarray:
        frame_f = img_u8.astype(np.float32)
        frame_f = frame_f * float(self.lowlight_scale)
        frame_f = frame_f + np.random.normal(loc=0.0, scale=float(self.lowlight_noise_sigma), size=frame_f.shape).astype(np.float32)
        frame_f = np.clip(frame_f, 0.0, 255.0)
        return frame_f.astype(np.uint8)

    def _event_window_us(self, frame_i: int) -> Tuple[float, float]:
        # frame_i is in [1, num_frames-2] in original indexing
        mid = self.frame_ts_us[frame_i]
        prev = self.frame_ts_us[frame_i - 1]
        nxt = self.frame_ts_us[frame_i + 1]
        start = (prev + mid) / 2.0
        end = (mid + nxt) / 2.0
        # clamp to event ts range
        start = max(start, self.events_t0)
        end = min(end, self.events_tk)
        if end <= start:
            end = start
        return start, end

    def _get_events_between_ts(self, start_ts_us: float, end_ts_us: float):
        idx0 = binary_search_h5_dset(self.events_ts, start_ts_us)
        idx1 = binary_search_h5_dset(self.events_ts, end_ts_us)
        if idx1 < idx0:
            idx1 = idx0
        xs = self.events_xs[idx0:idx1]
        ys = self.events_ys[idx0:idx1]
        ts = self.events_ts[idx0:idx1]
        ps = self.events_ps[idx0:idx1]
        # polarity: map 0/1 -> -1/+1
        ps = ps * 2.0 - 1.0
        return xs, ys, ts, ps

    def _voxelize(self, xs, ys, ts, ps, h_start, h_end, w_start, w_end) -> torch.Tensor:
        if len(xs) < 3:
            size = (self.num_bins, self.crop_size, self.crop_size) if self.combined_voxel_channels else (2 * self.num_bins, self.crop_size, self.crop_size)
            return torch.zeros(size, dtype=torch.float32)

        xs = xs.astype(np.float32)
        ys = ys.astype(np.float32)
        ts = ts.astype(np.float32)
        ps = ps.astype(np.float32)

        # crop filter in numpy domain
        cond = (xs >= w_start) & (xs < w_end) & (ys >= h_start) & (ys < h_end)
        xs = xs[cond] - w_start
        ys = ys[cond] - h_start
        ts = ts[cond]
        ps = ps[cond]

        if len(xs) < 3:
            size = (self.num_bins, self.crop_size, self.crop_size) if self.combined_voxel_channels else (2 * self.num_bins, self.crop_size, self.crop_size)
            return torch.zeros(size, dtype=torch.float32)

        ts0 = float(ts[0])
        xs_t = torch.from_numpy(xs)
        ys_t = torch.from_numpy(ys)
        ts_t = torch.from_numpy((ts - ts0).astype(np.float32))
        ps_t = torch.from_numpy(ps)

        if self.combined_voxel_channels:
            voxel = events_to_voxel_torch(xs_t, ys_t, ts_t, ps_t, self.num_bins, sensor_size=[self.crop_size, self.crop_size])
        else:
            voxel_np = events_to_neg_pos_voxel_torch(xs_t, ys_t, ts_t, ps_t, self.num_bins, sensor_size=[self.crop_size, self.crop_size])
            voxel = torch.cat([voxel_np[0], voxel_np[1]], 0)
        return voxel

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # dataset idx maps to frame index in [1, num_frames-2]
        frame_i = idx + 1
        seed = random.randint(0, 2**32)
        h_start, h_end, w_start, w_end = self._crop_coords(seed)

        vis_blur = self._read_gray(self.grp_vis_blur, frame_i)[h_start:h_end, w_start:w_end]
        ir_blur = self._read_gray(self.grp_ir_blur, frame_i)[h_start:h_end, w_start:w_end]
        vis_gt = self._read_gray(self.grp_vis_gt, frame_i)[h_start:h_end, w_start:w_end]
        ir_gt = self._read_gray(self.grp_ir_gt, frame_i)[h_start:h_end, w_start:w_end]

        vis_low = self._make_lowlight(vis_blur)

        start_ts, end_ts = self._event_window_us(frame_i)
        xs, ys, ts, ps = self._get_events_between_ts(start_ts, end_ts)
        voxel = self._voxelize(xs, ys, ts, ps, h_start, h_end, w_start, w_end)

        item = {
            'vis_low_blur': self._to_tensor_1ch(vis_low),
            'ir_blur': self._to_tensor_1ch(ir_blur),
            'events_voxel': voxel.float(),
            'gt_vis': self._to_tensor_1ch(vis_gt),
            'gt_ir': self._to_tensor_1ch(ir_gt),
        }
        return item
