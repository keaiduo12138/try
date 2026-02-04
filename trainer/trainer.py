import collections
import torch

from base import BaseTrainer
from utils import inf_loop, MetricTracker
from utils.myutil import mean
from utils.training_utils import select_evenly_spaced_elements


class Trainer(BaseTrainer):
    def __init__(
        self,
        model,
        loss_ftns,
        optimizer,
        config,
        data_loader,
        valid_data_loader=None,
        lr_scheduler=None,
        len_epoch=None,
    ):
        super().__init__(model, loss_ftns, optimizer, config)
        self.config = config
        self.data_loader = data_loader
        if len_epoch is None:
            self.len_epoch = len(self.data_loader)
        else:
            self.data_loader = inf_loop(data_loader)
            self.len_epoch = len_epoch
        self.valid_data_loader = valid_data_loader
        self.do_validation = self.valid_data_loader is not None
        self.lr_scheduler = lr_scheduler
        self.log_step = max(len(data_loader) // 100, 1)
        self.val_log_step = max(len(valid_data_loader) // 100, 1) if self.do_validation else 1

        # Track total loss + per-branch + per-loss-item metrics
        self.train_metrics = MetricTracker(
            'loss', 'loss_vis_total', 'loss_ir_total',
            'loss_vis_psnr', 'loss_vis_ssim', 'loss_vis_perceptual',
            'loss_ir_charbonnier', 'loss_ir_ssim', 'loss_ir_gradient', 'loss_ir_event_phys',
            writer=self.writer
        )
        self.valid_metrics = MetricTracker(
            'loss', 'loss_vis_total', 'loss_ir_total',
            'loss_vis_psnr', 'loss_vis_ssim', 'loss_vis_perceptual',
            'loss_ir_charbonnier', 'loss_ir_ssim', 'loss_ir_gradient', 'loss_ir_event_phys',
            writer=self.writer
        )

        self.num_previews = config['trainer']['num_previews']
        self.val_num_previews = config['trainer'].get('val_num_previews', self.num_previews)
        self.val_preview_indices = select_evenly_spaced_elements(self.val_num_previews, len(self.valid_data_loader)) if self.do_validation else []
        self.valid_only = config['trainer'].get('valid_only', False)

        # Optional dual loss config:
        # config["loss_ftns"] can be either:
        # - {"psnr_loss": {"weight": 1.0}}  (legacy, same loss for vis/ir)
        # - {"vis": {"psnr_loss": {...}}, "ir": {"charbonnier_loss": {...}}}
        loss_cfg = config['loss_ftns'] if 'loss_ftns' in config.config else None
        self._has_dual_loss = isinstance(loss_cfg, dict) and ('vis' in loss_cfg or 'ir' in loss_cfg)

        self.loss_ftns_vis = None
        self.loss_ftns_ir = None
        self.loss_ir_weight = float(config['trainer'].get('loss_ir_weight', 1.0))

        if self._has_dual_loss:
            import model.loss as module_loss

            vis_cfg = config['loss_ftns'].get('vis', {})
            ir_cfg = config['loss_ftns'].get('ir', {})

            self.loss_ftns_vis = [getattr(module_loss, loss)(**kwargs) for loss, kwargs in vis_cfg.items()]

            # Special loss that requires events_voxel
            evt_loss_cfg = None
            if 'event_intensity_grad_consistency_loss' in ir_cfg:
                evt_loss_cfg = ir_cfg.pop('event_intensity_grad_consistency_loss')
            elif 'event_grad_consistency_loss' in ir_cfg:
                # backward-compat: config typo
                evt_loss_cfg = ir_cfg.pop('event_grad_consistency_loss')

            self.loss_ftns_ir = [getattr(module_loss, loss)(**kwargs) for loss, kwargs in ir_cfg.items()]
            self.event_phys_loss = getattr(module_loss, 'event_intensity_grad_consistency_loss')(**evt_loss_cfg) if evt_loss_cfg is not None else None

            if len(self.loss_ftns_vis) == 0 or len(self.loss_ftns_ir) == 0:
                raise ValueError('Dual-loss enabled but loss_ftns.vis or loss_ftns.ir is empty')

    def _compute_loss_list(self, loss_ftns, pred, target, all_losses=False):
        losses = []
        loss_names = []
        for loss_ftn in loss_ftns:
            tmp_weight = getattr(loss_ftn, 'weight', 1.0)
            if all_losses and hasattr(loss_ftn, 'weight'):
                loss_ftn.weight = 1.0
            loss_val = loss_ftn(pred, target)
            losses.append(loss_val)
            loss_names.append(loss_ftn.__class__.__name__)
            if hasattr(loss_ftn, 'weight'):
                loss_ftn.weight = tmp_weight
        return losses, loss_names

    def forward_sequence(self, item, all_losses=False):
        losses = collections.defaultdict(list)

        vis_in = item['vis_low_blur'].float().to(self.device)
        ir_in = item['ir_blur'].float().to(self.device)
        events_voxel = item['events_voxel'].float().to(self.device)
        gt_vis = item['gt_vis'].float().to(self.device)
        gt_ir = item['gt_ir'].float().to(self.device)

        vis_pred, ir_pred = self.model(vis_in, ir_in, events_voxel)

        if self._has_dual_loss:
            vis_losses, vis_names = self._compute_loss_list(self.loss_ftns_vis, vis_pred, gt_vis, all_losses=all_losses)
            ir_losses, ir_names = self._compute_loss_list(self.loss_ftns_ir, ir_pred, gt_ir, all_losses=all_losses)

            vis_total = mean(vis_losses) if len(vis_losses) > 0 else torch.tensor(0.0, device=vis_pred.device)
            ir_total = mean(ir_losses) if len(ir_losses) > 0 else torch.tensor(0.0, device=ir_pred.device)

            if self.event_phys_loss is not None:
                loss_evt = self.event_phys_loss(ir_pred, events_voxel)
                losses['loss_ir_event_phys'].append(loss_evt)
                ir_total += loss_evt

            losses['loss_vis_total'].append(vis_total)
            losses['loss_ir_total'].append(ir_total)
            losses['loss'].append(vis_total)
            losses['loss'].append(self.loss_ir_weight * ir_total)

            # record per-item losses (by class name)
            vis_map = {n: v for n, v in zip(vis_names, vis_losses)}
            ir_map = {n: v for n, v in zip(ir_names, ir_losses)}

            if 'psnr_loss' in vis_map:
                losses['loss_vis_psnr'].append(vis_map['psnr_loss'])
            if 'ssim_loss' in vis_map:
                losses['loss_vis_ssim'].append(vis_map['ssim_loss'])
            if 'perceptual_loss' in vis_map:
                losses['loss_vis_perceptual'].append(vis_map['perceptual_loss'])

            if 'charbonnier_loss' in ir_map:
                losses['loss_ir_charbonnier'].append(ir_map['charbonnier_loss'])
            if 'ssim_loss' in ir_map:
                losses['loss_ir_ssim'].append(ir_map['ssim_loss'])
            if 'gradient_loss' in ir_map:
                losses['loss_ir_gradient'].append(ir_map['gradient_loss'])
        else:
            # legacy: same loss for vis/ir
            for loss_ftn in self.loss_ftns:
                tmp_weight = loss_ftn.weight
                if all_losses:
                    loss_ftn.weight = 1.0

                losses['loss'].append(loss_ftn(vis_pred, gt_vis))
                losses['loss'].append(loss_ftn(ir_pred, gt_ir))

                loss_ftn.weight = tmp_weight

        losses = {k: mean(v) for k, v in losses.items()}
        return losses

    def _train_epoch(self, epoch):
        if self.valid_only:
            with torch.no_grad():
                val_log = self._valid_epoch(epoch)
                return {'val_' + k: v for k, v in val_log.items()}

        self.model.train()
        self.train_metrics.reset()

        for batch_idx, item in enumerate(self.data_loader):
            self.optimizer.zero_grad()
            losses = self.forward_sequence(item)
            loss = losses['loss']
            if torch.isnan(loss).item():
                print('Nan Loss!!!')
                continue
            loss.backward()
            self.optimizer.step()

            self.writer.set_step((epoch - 1) * self.len_epoch + batch_idx)
            for k, v in losses.items():
                if isinstance(v, torch.Tensor):
                    self.train_metrics.update(k, v.item())
                else:
                    self.train_metrics.update(k, v)

            if self.lr_scheduler is not None:
                self.lr_scheduler.step()

            if batch_idx % self.log_step == 0:
                # build detailed loss message
                parts = [f'loss={loss.item():.4f}']
                if 'loss_vis_total' in losses:
                    parts.append(f'vis_total={losses["loss_vis_total"].item():.4f}')
                if 'loss_ir_total' in losses:
                    parts.append(f'ir_total={losses["loss_ir_total"].item():.4f}')
                if 'loss_vis_psnr' in losses:
                    parts.append(f'vis_psnr={losses["loss_vis_psnr"].item():.4f}')
                if 'loss_vis_ssim' in losses:
                    parts.append(f'vis_ssim={losses["loss_vis_ssim"].item():.4f}')
                if 'loss_vis_perceptual' in losses:
                    parts.append(f'vis_lpips={losses["loss_vis_perceptual"].item():.4f}')
                if 'loss_ir_charbonnier' in losses:
                    parts.append(f'ir_char={losses["loss_ir_charbonnier"].item():.4f}')
                if 'loss_ir_ssim' in losses:
                    parts.append(f'ir_ssim={losses["loss_ir_ssim"].item():.4f}')
                if 'loss_ir_gradient' in losses:
                    parts.append(f'ir_grad={losses["loss_ir_gradient"].item():.4f}')
                if 'loss_ir_event_phys' in losses:
                    parts.append(f'loss_ir_event_phys={losses["loss_ir_event_phys"].item():.4f}')
                msg = 'Train Epoch: {} {} {}'.format(epoch, self._progress(batch_idx, self.data_loader), ' | '.join(parts))
                if self.lr_scheduler is not None:
                    lr = self.lr_scheduler.get_last_lr()
                    msg += ' lr: {:.8f}'.format(lr[0])
                self.logger.debug(msg)

            if batch_idx == self.len_epoch:
                break

        log = self.train_metrics.result()

        if self.do_validation and (epoch) % self.val_period == 0:
            with torch.no_grad():
                val_log = self._valid_epoch(epoch)
                log.update(**{'val_' + k: v for k, v in val_log.items()})

        return log

    def _valid_epoch(self, epoch):
        self.model.eval()
        self.valid_metrics.reset()

        for batch_idx, item in enumerate(self.valid_data_loader):
            losses = self.forward_sequence(item, all_losses=True)
            loss = losses['loss']
            self.writer.set_step((epoch - 1) * len(self.valid_data_loader) + batch_idx, 'valid')
            self.valid_metrics.update('loss', loss.item())

            if batch_idx % self.val_log_step == 0:
                msg = 'Valid Epoch: {} {} loss: {:.4f}'.format(epoch, self._progress(batch_idx, self.valid_data_loader), loss.item())
                self.logger.debug(msg)

        return self.valid_metrics.result()

    def _progress(self, batch_idx, data_loader):
        base = '[{}/{} ({:.0f}%)]'
        if hasattr(data_loader, 'n_samples'):
            current = batch_idx * data_loader.batch_size
            total = data_loader.n_samples
        else:
            current = batch_idx
            total = len(data_loader)
        return base.format(current, total, 100.0 * current / total)
