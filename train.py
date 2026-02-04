import argparse
import collections
import random

import numpy as np
import torch

import data_loader.data_loaders as module_data
import model.loss as module_loss
import model as module_arch
from parse_config import ConfigParser
from trainer import Trainer


SEED = 123
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
np.random.seed(SEED)
random.seed(SEED)


def main(config):
    logger = config.get_logger('train')

    data_loader = config.init_obj('data_loader', module_data)
    valid_data_loader = config.init_obj('valid_data_loader', module_data)

    model = config.init_obj('arch', module_arch)
    logger.info(model)



    # Support both legacy single-loss and dual-loss configs.
    # legacy: {"psnr_loss": {"weight": 1.0}}
    # dual:   {"vis": {"psnr_loss": {...}}, "ir": {"charbonnier_loss": {...}}}
    loss_cfg = config['loss_ftns']
    if isinstance(loss_cfg, dict) and ('vis' in loss_cfg or 'ir' in loss_cfg):
        loss_ftns = []
    else:
        loss_ftns = [getattr(module_loss, loss)(**kwargs) for loss, kwargs in loss_cfg.items()]

    trainable_params = list(filter(lambda p: p.requires_grad, model.parameters()))
    optimizer = config.init_obj('optimizer', torch.optim, trainable_params)
    lr_scheduler = config.init_obj('lr_scheduler', torch.optim.lr_scheduler, optimizer)

    trainer = Trainer(
        model,
        loss_ftns,
        optimizer,
        config=config,
        data_loader=data_loader,
        valid_data_loader=valid_data_loader,
        lr_scheduler=lr_scheduler,
    )

    trainer.train()


if __name__ == '__main__':
    args = argparse.ArgumentParser(description='PyTorch Template')
    args.add_argument('-c', '--config', default=None, type=str,
                      help='config file path (default: None)')
    args.add_argument('-r', '--resume', default=None, type=str,
                      help='path to latest checkpoint (default: None)')
    args.add_argument('-d', '--device', default=None, type=str,
                      help='indices of GPUs to enable (default: all)')
    args.add_argument('--limited_memory', default=False, action='store_true',
                      help='prevent "too many open files" error by setting pytorch multiprocessing to "file_system".')

    CustomArgs = collections.namedtuple('CustomArgs', 'flags type target')
    options = [
        CustomArgs(['--lr', '--learning_rate'], type=float, target='optimizer;args;lr'),
        CustomArgs(['--bs', '--batch_size'], type=int, target='data_loader;args;batch_size'),
        CustomArgs(['--rmb', '--reset_monitor_best'], type=bool, target='trainer;reset_monitor_best'),
        CustomArgs(['--vo', '--valid_only'], type=bool, target='trainer;valid_only')
    ]
    config = ConfigParser.from_args(args, options)

    if args.parse_args().limited_memory:
        import torch.multiprocessing
        torch.multiprocessing.set_sharing_strategy('file_system')

    main(config)
