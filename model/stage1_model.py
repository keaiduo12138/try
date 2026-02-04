import torch
import torch.nn as nn
import torch.nn.functional as F

from .ref_EFNet_arch import EFNet
from .unet import CTCA_stages


class VisBranch(nn.Module):
    def __init__(self, efnet_args=None):
        super().__init__()
        if efnet_args is None:
            efnet_args = {
                "wf": 64,
                "fuse_before_downsample": True,
                "in_chn": 3,
                "ev_chn": 10,
            }
        self.efnet = EFNet(**efnet_args)

    def forward(self, vis_low_blur, events_voxel, return_feats: bool = False):
        if vis_low_blur.shape[1] == 1:
            vis_in = torch.cat((vis_low_blur, vis_low_blur, vis_low_blur), 1)
        else:
            vis_in = vis_low_blur

        ev = self.efnet.forward_evt(events_voxel)
        x = self.efnet.forward_before_enc(vis_in, ev)
        for i in range(self.efnet.depth):
            x = self.efnet.forward_enc_stage(x, i)
        outs = self.efnet.forward_rest(x)
        vis_pred = outs[1]

        # Convert 3-channel prediction to 1-channel for consistent loss computation
        if vis_pred.shape[1] == 3:
            vis_pred = vis_pred.mean(dim=1, keepdim=True)

        # Note: EFNet collects intermediate features into self.encs/self.decs during forward.
        f_vis_clean = self.efnet.encs
        if return_feats:
            vis_dec_feats = self.efnet.decs
            return vis_pred, f_vis_clean, vis_dec_feats
        return vis_pred, f_vis_clean


class IrBranch(nn.Module):
    def __init__(self, efnet_args=None, fuse_stages=2):
        super().__init__()
        if efnet_args is None:
            efnet_args = {
                "wf": 64,
                "fuse_before_downsample": True,
                "in_chn": 3,
                "ev_chn": 10,
            }
        self.efnet = EFNet(**efnet_args)
        self.ctca = CTCA_stages(self.efnet)
        self.fuse_stages = int(fuse_stages)

        ef_chs = [(2**i) * self.efnet.wf for i in range(self.efnet.depth)]
        self.ef_chs = ef_chs

        # Dynamic-align convs: create lazily on first forward (since C_in depends on vis branch)
        self.vis_align = nn.ModuleList([None for _ in range(self.efnet.depth)])

    def _get_align(self, stage_idx, c_in, device):
        c_out = self.ef_chs[stage_idx]
        if self.vis_align[stage_idx] is None:
            # Create the layer on the correct device to support DataParallel replicas.
            self.vis_align[stage_idx] = nn.Conv2d(c_in, c_out, kernel_size=1, stride=1, padding=0).to(device)
        return self.vis_align[stage_idx]

    def forward(self, ir_blur, events_voxel, f_vis_clean, return_feats: bool = False):
        ef_evt_f = self.efnet.forward_evt(events_voxel)

        merged_feats = []
        num_stages = len(ef_evt_f)
        for i in range(num_stages):
            if i < self.fuse_stages and i < len(f_vis_clean):
                g = f_vis_clean[i]
                if g.shape[2] != ef_evt_f[i].shape[2] or g.shape[3] != ef_evt_f[i].shape[3]:
                    g = F.interpolate(
                        g,
                        size=(ef_evt_f[i].shape[2], ef_evt_f[i].shape[3]),
                        mode='bilinear',
                        align_corners=False,
                    )

                align = self._get_align(i, g.shape[1], g.device)
                g = align(g)
                fused = self.ctca(g, ef_evt_f[i], i)
                merged_feats.append(fused)
            else:
                merged_feats.append(ef_evt_f[i])

        if ir_blur.shape[1] == 1:
            ir_in = torch.cat((ir_blur, ir_blur, ir_blur), 1)
        else:
            ir_in = ir_blur

        x = self.efnet.forward_before_enc(ir_in, merged_feats)
        for i in range(self.efnet.depth):
            x = self.efnet.forward_enc_stage(x, i)
        outs = self.efnet.forward_rest(x)
        ir_pred = outs[1]

        # Convert 3-channel prediction to 1-channel for consistent loss computation
        if ir_pred.shape[1] == 3:
            ir_pred = ir_pred.mean(dim=1, keepdim=True)

        if return_feats:
            ir_dec_feats = self.efnet.decs
            return ir_pred, ir_dec_feats
        return ir_pred


class Stage1DualRestoration(nn.Module):
    def __init__(self, efnet_args=None):
        super().__init__()
        self.vis_branch = VisBranch(efnet_args=efnet_args)
        self.ir_branch = IrBranch(efnet_args=efnet_args)

    def forward(self, vis_low_blur, ir_blur, events_voxel, return_feats: bool = False):
        if return_feats:
            vis_pred, f_vis_clean, vis_dec_feats = self.vis_branch(vis_low_blur, events_voxel, return_feats=True)
            ir_pred, ir_dec_feats = self.ir_branch(ir_blur, events_voxel, f_vis_clean, return_feats=True)
            feats = {
                'vis_enc_feats': f_vis_clean,
                'vis_dec_feats': vis_dec_feats,
                'ir_dec_feats': ir_dec_feats,
            }
            return vis_pred, ir_pred, feats

        vis_pred, f_vis_clean = self.vis_branch(vis_low_blur, events_voxel, return_feats=False)
        ir_pred = self.ir_branch(ir_blur, events_voxel, f_vis_clean, return_feats=False)
        return vis_pred, ir_pred
