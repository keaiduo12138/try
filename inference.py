import argparse
import os
from os.path import join

import cv2
import numpy as np
import torch
from tqdm import tqdm

from data_loader.data_loaders import InferenceDataLoader
from model.loss import psnr_loss
from utils.util import get_height_width, CropParameters, torch2cv2


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def load_model(checkpoint):
    config = checkpoint['config']
    state_dict = checkpoint['state_dict']

    model = config.init_obj('arch', __import__('model', fromlist=['model']))
    if config['n_gpu'] > 1:
        model = torch.nn.DataParallel(model)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def _save_png(path, img):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ok = cv2.imwrite(path, img)
    if not ok:
        raise RuntimeError(f'cv2.imwrite failed: {path}, shape={getattr(img, "shape", None)}, dtype={getattr(img, "dtype", None)}')


def _to_cv2_gray_or_bgr(x):
    """Convert torch tensor to cv2 image (uint8). Supports 1ch or 3ch tensor."""
    if torch.is_tensor(x):
        x = x.detach().cpu()
        if x.dim() == 4:
            x = x[0]
        if x.dim() == 3:
            # C,H,W
            if x.shape[0] == 1:
                return torch2cv2(x)
            if x.shape[0] == 3:
                img = x.permute(1, 2, 0).numpy()
                img = np.clip(img, 0, 1)
                # model is RGB, cv2 expects BGR
                img = (img * 255).astype(np.uint8)
                img = img[:, :, ::-1]
                return img
        # fallback
        return torch2cv2(x)

    # numpy input
    if isinstance(x, np.ndarray):
        if x.ndim == 3 and x.shape[2] not in (1, 3, 4):
            x = x[:, :, :3]
        return x

    raise TypeError(f'Unsupported type for image conversion: {type(x)}')


def _is_txt_list(path: str) -> bool:
    if path is None:
        return False
    p = str(path)
    return p.endswith('.txt')


def _read_lines(path: str):
    with open(path, 'r') as f:
        return [ln.strip() for ln in f.readlines() if ln.strip()]


def _infer_one_pair(args, model, events_h5: str, deblur_h5: str, output_folder: str):
    dataset_kwargs = {
        'transforms': {},
        'sensor_resolution': None,
        'num_bins': 5,
        'voxel_method': {
            'method': args.voxel_method,
            'k': args.k,
            't': args.t,
            'sliding_window_w': args.sliding_window_w,
            'sliding_window_t': args.sliding_window_t,
        },
        'history_size': 0,
        'dt': 0.05,
        'skip_size': 15,
        'combined_voxel_channels': False,
        'crop_size': 256,
    }

    data_loader = InferenceDataLoader(
        events_h5,
        deblur_h5,
        dataset_kwargs=dataset_kwargs,
        ltype=args.loader_type,
    )

    height, width = get_height_width(data_loader)
    _ = CropParameters(width, height, 0)

    ploss = psnr_loss()
    mean_psnr_vis = 0.0
    mean_psnr_ir = 0.0
    count = 0

    for i, item in enumerate(tqdm(data_loader)):
        vis_low_blur = item['vis_low_blur'].float().to(device)
        ir_blur = item['ir_blur'].float().to(device)
        events_voxel = item['events_voxel'].float().to(device)
        gt_vis = item['gt_vis'].float().to(device)
        gt_ir = item['gt_ir'].float().to(device)

        with torch.no_grad():
            if args.save_stage2_feats:
                pred_vis, pred_ir, feats = model(vis_low_blur, ir_blur, events_voxel, return_feats=True)
            else:
                pred_vis, pred_ir = model(vis_low_blur, ir_blur, events_voxel)
                feats = None

        psnr_vis = -1 * ploss(pred_vis, gt_vis)
        psnr_ir = -1 * ploss(pred_ir, gt_ir)
        mean_psnr_vis += psnr_vis
        mean_psnr_ir += psnr_ir
        count += 1

        vis_in_img = _to_cv2_gray_or_bgr(vis_low_blur)
        vis_gt_img = _to_cv2_gray_or_bgr(gt_vis)
        vis_pred_img = _to_cv2_gray_or_bgr(pred_vis)

        ir_in_img = _to_cv2_gray_or_bgr(ir_blur)
        ir_gt_img = _to_cv2_gray_or_bgr(gt_ir)
        ir_pred_img = _to_cv2_gray_or_bgr(pred_ir)

        sample_dir = join(output_folder, f'frame_{i:010d}')

        _save_png(join(sample_dir, 'vis_input.png'), vis_in_img)
        _save_png(join(sample_dir, 'vis_gt.png'), vis_gt_img)
        _save_png(join(sample_dir, 'vis_pred.png'), vis_pred_img)

        _save_png(join(sample_dir, 'ir_input.png'), ir_in_img)
        _save_png(join(sample_dir, 'ir_gt.png'), ir_gt_img)
        _save_png(join(sample_dir, 'ir_pred.png'), ir_pred_img)

        if args.save_stage2_feats and feats is not None:
            # Save multi-scale features for Stage2 (offline, detached)
            payload = {
                'vis_enc_feats': [t.detach().cpu() for t in feats.get('vis_enc_feats', [])],
                'vis_dec_feats': [t.detach().cpu() for t in feats.get('vis_dec_feats', [])],
                'ir_dec_feats': [t.detach().cpu() for t in feats.get('ir_dec_feats', [])],
            }
            torch.save(payload, join(sample_dir, 'stage1_feats.pt'))
            meta = {
                'vis_enc_feats': [list(t.shape) for t in payload['vis_enc_feats']],
                'vis_dec_feats': [list(t.shape) for t in payload['vis_dec_feats']],
                'ir_dec_feats': [list(t.shape) for t in payload['ir_dec_feats']],
            }
            with open(join(sample_dir, 'stage1_feats_meta.json'), 'w') as f:
                import json
                json.dump(meta, f)

        # IR absolute error heatmap
        if args.save_ir_diff:
            ir_err = (pred_ir.detach().cpu() - gt_ir.detach().cpu()).abs()
            if ir_err.dim() == 4:
                ir_err = ir_err[0]
            if ir_err.dim() == 3:
                ir_err = ir_err.mean(dim=0)
            ir_err = torch.clamp(ir_err, 0, 1).numpy()
            ir_err_u8 = (ir_err * 255).astype(np.uint8)
            ir_err_color = cv2.applyColorMap(ir_err_u8, cv2.COLORMAP_JET)
            _save_png(join(sample_dir, 'ir_diff.png'), ir_err_color)

    if count > 0:
        mean_psnr_vis = mean_psnr_vis / count
        mean_psnr_ir = mean_psnr_ir / count

    return mean_psnr_vis, mean_psnr_ir, count


def main(args, model):
    if args.dataset == 'gopro':
        dataset_kwargs = {
            'num_bins': 5,
            'combined_voxel_channels': False,
            'crop_size': 256,
            'center_crop': True,
            'lowlight_scale': args.gopro_lowlight_scale,
            'lowlight_noise_sigma': args.gopro_lowlight_noise_sigma,
        }
        data_loader = InferenceDataLoader(
            args.gopro_h5_path,
            None,
            dataset_kwargs=dataset_kwargs,
            ltype='GOPRO_H5',
        )

        height, width = get_height_width(data_loader)
        _ = CropParameters(width, height, 0)

        ploss = psnr_loss()
        mean_psnr_vis = 0.0
        mean_psnr_ir = 0.0
        count = 0

        for i, item in enumerate(tqdm(data_loader)):
            vis_low_blur = item['vis_low_blur'].float().to(device)
            ir_blur = item['ir_blur'].float().to(device)
            events_voxel = item['events_voxel'].float().to(device)
            gt_vis = item['gt_vis'].float().to(device)
            gt_ir = item['gt_ir'].float().to(device)

            with torch.no_grad():
                pred_vis, pred_ir = model(vis_low_blur, ir_blur, events_voxel)

            psnr_vis = -1 * ploss(pred_vis, gt_vis)
            psnr_ir = -1 * ploss(pred_ir, gt_ir)
            mean_psnr_vis += psnr_vis
            mean_psnr_ir += psnr_ir
            count += 1

            vis_in_img = _to_cv2_gray_or_bgr(vis_low_blur)
            vis_gt_img = _to_cv2_gray_or_bgr(gt_vis)
            vis_pred_img = _to_cv2_gray_or_bgr(pred_vis)

            ir_in_img = _to_cv2_gray_or_bgr(ir_blur)
            ir_gt_img = _to_cv2_gray_or_bgr(gt_ir)
            ir_pred_img = _to_cv2_gray_or_bgr(pred_ir)

            sample_dir = join(args.output_folder, f'frame_{i:010d}')

            _save_png(join(sample_dir, 'vis_input.png'), vis_in_img)
            _save_png(join(sample_dir, 'vis_gt.png'), vis_gt_img)
            _save_png(join(sample_dir, 'vis_pred.png'), vis_pred_img)

            _save_png(join(sample_dir, 'ir_input.png'), ir_in_img)
            _save_png(join(sample_dir, 'ir_gt.png'), ir_gt_img)
            _save_png(join(sample_dir, 'ir_pred.png'), ir_pred_img)

            if args.save_ir_diff:
                ir_err = (pred_ir.detach().cpu() - gt_ir.detach().cpu()).abs()
                if ir_err.dim() == 4:
                    ir_err = ir_err[0]
                if ir_err.dim() == 3:
                    ir_err = ir_err.mean(dim=0)
                ir_err = torch.clamp(ir_err, 0, 1).numpy()
                ir_err_u8 = (ir_err * 255).astype(np.uint8)
                ir_err_color = cv2.applyColorMap(ir_err_u8, cv2.COLORMAP_JET)
                _save_png(join(sample_dir, 'ir_diff.png'), ir_err_color)

        if count > 0:
            mean_psnr_vis = mean_psnr_vis / count
            mean_psnr_ir = mean_psnr_ir / count
        print('mean psnr vis: ', mean_psnr_vis)
        print('mean psnr ir: ', mean_psnr_ir)
        return

    # kaist mode
    if _is_txt_list(args.events_file_path) or _is_txt_list(args.deblur_file_path):
        evt_list = _read_lines(args.events_file_path)
        deblur_list = _read_lines(args.deblur_file_path)
        if len(evt_list) != len(deblur_list):
            raise ValueError(f'events txt lines ({len(evt_list)}) != deblur txt lines ({len(deblur_list)})')

        total_vis = 0.0
        total_ir = 0.0
        total_cnt = 0

        for seq_idx, (evt_h5, deblur_h5) in enumerate(zip(evt_list, deblur_list)):
            seq_name = os.path.basename(os.path.dirname(evt_h5))
            out_dir = join(args.output_folder, f'{seq_idx:04d}_{seq_name}')
            print(f'== Sequence {seq_idx}: {evt_h5} | {deblur_h5} -> {out_dir}')
            mean_vis, mean_ir, cnt = _infer_one_pair(args, model, evt_h5, deblur_h5, out_dir)
            print('mean psnr vis: ', mean_vis)
            print('mean psnr ir: ', mean_ir)
            if cnt > 0:
                total_vis += mean_vis * cnt
                total_ir += mean_ir * cnt
                total_cnt += cnt

        if total_cnt > 0:
            print('== Overall ==')
            print('mean psnr vis: ', total_vis / total_cnt)
            print('mean psnr ir: ', total_ir / total_cnt)
        return

    # single h5 pair
    mean_vis, mean_ir, _ = _infer_one_pair(args, model, args.events_file_path, args.deblur_file_path, args.output_folder)
    print('mean psnr vis: ', mean_vis)
    print('mean psnr ir: ', mean_ir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stage1 Dual Restoration Inference')
    parser.add_argument('--checkpoint_path', required=True, type=str)

    parser.add_argument('--dataset', default='kaist', type=str, choices=['kaist', 'gopro'])

    # kaist-style (separate h5)
    parser.add_argument('--events_file_path', type=str)
    parser.add_argument('--deblur_file_path', type=str)

    # gopro-style (single h5)
    parser.add_argument('--gopro_h5_path', type=str)
    parser.add_argument('--gopro_lowlight_scale', default=0.5, type=float)
    parser.add_argument('--gopro_lowlight_noise_sigma', default=5.0, type=float)

    parser.add_argument('--output_folder', default='/tmp/output_stage1_dual', type=str)
    parser.add_argument('--device', default='0', type=str)
    parser.add_argument('--save_ir_diff', action='store_true', help='save ir_diff.png (abs error heatmap) for each sample')
    parser.add_argument('--save_stage2_feats', action='store_true', help='save stage1 intermediate feats (pt+json) for stage2 fusion')

    parser.add_argument('--voxel_method', default='between_frames', type=str,
                        choices=['between_frames', 'k_events', 't_seconds'])
    parser.add_argument('--k', type=int)
    parser.add_argument('--sliding_window_w', type=int)
    parser.add_argument('--t', type=float)
    parser.add_argument('--sliding_window_t', type=float)
    parser.add_argument('--loader_type', default='H5', type=str)

    args = parser.parse_args()

    if args.device is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.device

    checkpoint = torch.load(args.checkpoint_path, map_location='cpu')
    model = load_model(checkpoint)
    main(args, model)
