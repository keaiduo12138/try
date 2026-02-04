import torch
import torch.nn.functional as F
# local modules
from PerceptualSimilarity import models
from utils import loss
import numpy as np


def _gradient_map(x: torch.Tensor) -> torch.Tensor:
    # x: N,C,H,W
    if x.dim() != 4:
        raise ValueError(f"Expected 4D tensor NCHW, got {x.shape}")
    # Sobel kernels
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    c = x.shape[1]
    kx = kx.repeat(c, 1, 1, 1)
    ky = ky.repeat(c, 1, 1, 1)
    gx = F.conv2d(x, kx, padding=1, groups=c)
    gy = F.conv2d(x, ky, padding=1, groups=c)
    return torch.sqrt(gx * gx + gy * gy + 1e-12)


def _ssim(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11, sigma: float = 1.5, data_range: float = 1.0) -> torch.Tensor:
    # Simple SSIM (per-channel) using Gaussian window via conv2d.
    if pred.dim() != 4 or target.dim() != 4:
        raise ValueError(f"Expected 4D tensor NCHW, got pred {pred.shape}, target {target.shape}")
    if pred.shape != target.shape:
        raise ValueError(f"SSIM shape mismatch: pred {pred.shape}, target {target.shape}")

    device = pred.device
    dtype = pred.dtype
    c = pred.shape[1]

    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = (g / g.sum()).view(1, 1, -1)  # 1x1xW
    window_2d = (g.transpose(1, 2) @ g).view(1, 1, window_size, window_size)
    window_2d = window_2d / window_2d.sum()
    window = window_2d.repeat(c, 1, 1, 1)

    mu1 = F.conv2d(pred, window, padding=window_size // 2, groups=c)
    mu2 = F.conv2d(target, window, padding=window_size // 2, groups=c)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu12 = mu1 * mu2

    sigma1_sq = F.conv2d(pred * pred, window, padding=window_size // 2, groups=c) - mu1_sq
    sigma2_sq = F.conv2d(target * target, window, padding=window_size // 2, groups=c) - mu2_sq
    sigma12 = F.conv2d(pred * target, window, padding=window_size // 2, groups=c) - mu12

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    ssim_map = ((2 * mu12 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2) + 1e-12)
    return ssim_map.mean()


class combined_perceptual_loss():
    def __init__(self, weight=1.0, use_gpu=True):
        """
        Flow wrapper for perceptual_loss
        """
        self.loss = perceptual_loss(weight=1.0, use_gpu=use_gpu)
        self.weight = weight

    def __call__(self, pred_img, pred_flow, target_img, target_flow):
        """
        image is tensor of N x 2 x H x W, flow of N x 2 x H x W
        These are concatenated, as perceptualLoss expects N x 3 x H x W.
        """
        pred = torch.cat([pred_img, pred_flow], dim=1)
        target = torch.cat([target_img, target_flow], dim=1)
        dist = self.loss(pred, target, normalize=False)
        return dist * self.weight


class warping_flow_loss():
    def __init__(self, weight=1.0, L0=1):
        assert L0 > 0
        self.loss = loss.warping_flow_loss
        self.weight = weight
        self.L0 = L0
        self.default_return = None

    def __call__(self, i, image1, flow):
        """
        flow is from image1 to image0 
        """
        loss = self.default_return if i < self.L0 else self.weight * self.loss(
                self.image0, image1, flow)
        self.image0 = image1
        return loss


class voxel_warp_flow_loss():
    def __init__(self, weight=1.0):
        self.loss = loss.voxel_warping_flow_loss
        self.weight = weight

    def __call__(self, voxel, displacement, output_images=False):
        """
        Warp the voxel grid by the displacement map. Variance 
        of resulting image is loss
        """
        loss = self.loss(voxel, displacement, output_images)
        if output_images:
            loss = (self.weight * loss[0], loss[1])
        else:
            loss *= self.weight
        return loss


class flow_perceptual_loss():
    def __init__(self, weight=1.0, use_gpu=True):
        """
        Flow wrapper for perceptual_loss
        """
        self.loss = perceptual_loss(weight=1.0, use_gpu=use_gpu)
        self.weight = weight

    def __call__(self, pred, target):
        """
        pred and target are Tensors with shape N x 2 x H x W
        PerceptualLoss expects N x 3 x H x W.
        """
        dist_x = self.loss(pred[:, 0:1, :, :], target[:, 0:1, :, :], normalize=False)
        dist_y = self.loss(pred[:, 1:2, :, :], target[:, 1:2, :, :], normalize=False)
        return (dist_x + dist_y) / 2 * self.weight


class flow_l1_loss():
    def __init__(self, weight=1.0):
        self.loss = F.l1_loss
        self.weight = weight

    def __call__(self, pred, target):
        return self.weight * self.loss(pred, target)


# keep for compatibility
flow_loss = flow_l1_loss


class perceptual_loss():
    def __init__(self, weight=1.0, net='alex', use_gpu=True):
        """
        Wrapper for PerceptualSimilarity.models.PerceptualLoss
        """
        self.model = models.PerceptualLoss(net=net, use_gpu=use_gpu)
        self.weight = weight

    def __call__(self, pred, target, normalize=True):
        """
        pred and target are Tensors with shape N x C x H x W (C {1, 3})
        normalize scales images from [0, 1] to [-1, 1] (default: True)
        PerceptualLoss expects N x 3 x H x W.
        """
        if pred.shape[1] == 1:
            pred = torch.cat([pred, pred, pred], dim=1)
        if target.shape[1] == 1:
            target = torch.cat([target, target, target], dim=1)
        dist = self.model.forward(pred, target, normalize=normalize)
        return self.weight * dist.mean()


class l2_loss():
    def __init__(self, weight=1.0):
        self.loss = F.mse_loss
        self.weight = weight

    def __call__(self, pred, target):
        return self.weight * self.loss(pred, target)


class charbonnier_loss():

    def __init__(self, weight=1.0, eps=1e-3, reduction='mean'):
        self.weight = weight
        self.eps = eps
        self.reduction = reduction

    def __call__(self, pred, target):
        diff = pred - target
        loss = torch.sqrt(diff * diff + (self.eps * self.eps))
        if self.reduction == 'mean':
            loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()
        else:
            raise ValueError(f"Unsupported reduction: {self.reduction}")
        return self.weight * loss


class ssim_loss():

    def __init__(self, weight=1.0, window_size=11, sigma=1.5, data_range=1.0):
        self.weight = weight
        self.window_size = window_size
        self.sigma = sigma
        self.data_range = data_range

    def __call__(self, pred, target):
        ssim_val = _ssim(pred, target, window_size=self.window_size, sigma=self.sigma, data_range=self.data_range)
        return self.weight * (1.0 - ssim_val)


class gradient_loss():

    def __init__(self, weight=1.0, reduction='mean'):
        self.weight = weight
        self.reduction = reduction

    def __call__(self, pred, target):
        gp = _gradient_map(pred)
        gt = _gradient_map(target)
        diff = torch.abs(gp - gt)
        if self.reduction == 'mean':
            loss = diff.mean()
        elif self.reduction == 'sum':
            loss = diff.sum()
        else:
            raise ValueError(f"Unsupported reduction: {self.reduction}")
        return self.weight * loss


class event_intensity_grad_consistency_loss():

    def __init__(self, weight=0.1, eps=1e-6, reduction='mean', mask_temp=3.0):
        self.weight = weight
        self.eps = eps
        self.reduction = reduction
        self.mask_temp = mask_temp

    def __call__(self, ir_pred, events_voxel):
        # E: event magnitude projection (pos/neg separated -> abs then sum)
        E = events_voxel.abs().sum(dim=1, keepdim=True)  # [N,1,H,W]
        # mean normalization (per-sample)
        E_norm = E / (E.mean(dim=(2, 3), keepdim=True) + self.eps)
        # soft mask
        M = torch.clamp(E_norm / self.mask_temp, 0.0, 1.0)

        G = _gradient_map(ir_pred)
        diff = G - E_norm
        loss = torch.sqrt(diff * diff + (self.eps * self.eps))

        if self.reduction == 'mean':
            loss = (M * loss).mean()
        elif self.reduction == 'sum':
            loss = (M * loss).sum()
        else:
            raise ValueError(f"Unsupported reduction: {self.reduction}")

        return self.weight * loss


class psnr_loss():

    def __init__(self, weight=1.0, reduction='mean', toY=False):
        self.scale = 10 / np.log(10)
        self.weight = weight
        self.toY = toY
        self.coef = torch.tensor([65.481, 128.553, 24.966]).reshape(1, 3, 1, 1)
        self.first = True

    def __call__(self, pred, target):
        assert len(pred.size()) == 4
        if self.toY:
            if self.first:
                self.coef = self.coef.to(pred.device)
                self.first = False

            pred = (pred * self.coef).sum(dim=1).unsqueeze(dim=1) + 16.
            target = (target * self.coef).sum(dim=1).unsqueeze(dim=1) + 16.

            pred, target = pred / 255., target / 255.
            pass
        assert len(pred.size()) == 4

        return self.weight * self.scale * torch.log(((pred - target) ** 2).mean(dim=(1, 2, 3)) + 1e-8).mean()




class temporal_consistency_loss():
    def __init__(self, weight=1.0, L0=1):
        assert L0 > 0
        self.loss = loss.temporal_consistency_loss
        self.weight = weight
        self.L0 = L0

    def __call__(self, i, image1, processed1, flow, output_images=False):
        """
        flow is from image1 to image0 
        """
        if i >= self.L0:
            loss = self.loss(self.image0, image1, self.processed0, processed1,
                             flow, output_images=output_images)
            if output_images:
                loss = (self.weight * loss[0], loss[1])
            else:
                loss *= self.weight
        else:
            loss = None
        self.image0 = image1
        self.processed0 = processed1
        return loss
