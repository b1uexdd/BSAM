"""Train the AgeDB Rank-N-Contrast encoder with SAM.

    python RNC_SMA.py --data_folder ./data --rho 0.2

Use --rho 0 for the plain RnC baseline. Pass last.pth to main_linear.py.
Reference: https://github.com/kaiwenzha/Rank-N-Contrast/blob/main/main_rnc.py
"""

import argparse
import logging
import math
import random
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from dataset import AgeDB
from model import Encoder
from utils import AverageMeter, TwoCropTransform, adjust_learning_rate, get_transforms, set_optimizer


def parse_option():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data_folder', '--data_dir', default='./data')
    parser.add_argument('--dataset', default='AgeDB', choices=['AgeDB'])
    parser.add_argument('--model', default='resnet18', choices=['resnet18', 'resnet50'])
    parser.add_argument('--aug', default='crop,flip,color,grayscale')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--num_workers', '--workers', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--learning_rate', '--lr', type=float, default=0.5)
    parser.add_argument('--lr_decay_rate', type=float, default=0.1)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--rho', type=float, default=0.2, help='SAM radius, 0 for plain RnC')
    parser.add_argument('--temp', type=float, default=2.0)
    parser.add_argument('--label_diff', choices=['l1'], default='l1')
    parser.add_argument('--feature_sim', choices=['l2'], default='l2')
    parser.add_argument('--print_freq', type=int, default=10)
    parser.add_argument('--save_freq', type=int, default=50)
    parser.add_argument('--save_curr_freq', type=int, default=1)
    parser.add_argument('--save_folder', type=Path)
    parser.add_argument('--trial', default='0')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--resume', default='', help='resume from curr_last.pth')
    opt = parser.parse_args()
    if opt.batch_size < 2 or min(opt.epochs, opt.print_freq, opt.save_freq, opt.save_curr_freq) < 1:
        parser.error('RnC requires batch_size >= 2 and positive epochs and log/save intervals')
    if not math.isfinite(opt.temp) or opt.temp <= 0:
        parser.error('--temp must be positive and finite')
    if opt.save_folder is None:
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        name = f'RnC_SAM_{opt.model}_rho_{opt.rho}_trial_{opt.trial}_{stamp}'
        opt.save_folder = Path(opt.resume).parent if opt.resume else Path('save/AgeDB_models') / name
    return opt


def set_loader(opt):
    transform = TwoCropTransform(get_transforms(split='train', aug=opt.aug))
    dataset = AgeDB(data_folder=opt.data_folder, transform=transform, split='train')
    if len(dataset) < opt.batch_size:
        raise ValueError(f'Only {len(dataset)} training images for batch size {opt.batch_size}')
    return DataLoader(dataset, batch_size=opt.batch_size, shuffle=True, drop_last=True,
                      num_workers=opt.num_workers, pin_memory=torch.cuda.is_available())


def set_model(opt):
    from loss import RnCLoss

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Encoder(name=opt.model)
    criterion = RnCLoss(temperature=opt.temp, label_diff=opt.label_diff, feature_sim=opt.feature_sim)
    if torch.cuda.device_count() > 1:
        model.encoder = nn.DataParallel(model.encoder)
    return model.to(device), criterion.to(device)


class SAM:
    """Perform two RnC forwards and one base-optimizer update per batch."""

    def __init__(self, optimizer, model, rho=0.2):
        if not math.isfinite(rho) or rho < 0:
            raise ValueError("rho must be nonnegative and finite")
        self.optimizer = optimizer
        self.model = model
        self.rho = rho

    @contextmanager
    def perturbed(self):
        params = [p for p in self.model.parameters() if p.grad is not None]
        norm = torch.stack([p.grad.norm() for p in params]).norm()
        if not torch.isfinite(norm):
            raise FloatingPointError("Non-finite SAM gradient norm")
        scale = self.rho / norm.clamp_min(1e-12)
        originals = {}
        # Keep training-mode batch statistics, but update running buffers only once.
        bn_layers = [m for m in self.model.modules()
                     if isinstance(m, nn.modules.batchnorm._BatchNorm) and m.track_running_stats]
        try:
            with torch.no_grad():
                for p in params:
                    originals[p] = p.clone()
                    p.add_(p.grad * scale)
            for layer in bn_layers:
                layer.track_running_stats = False
            yield
        finally:
            with torch.no_grad():
                for p, original in originals.items():
                    p.copy_(original)
            for layer in bn_layers:
                layer.track_running_stats = True

    def step(self, closure):
        def backward():
            self.optimizer.zero_grad(set_to_none=True)
            loss = closure()
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite RnC loss")
            loss.backward()
            return loss.detach()

        loss = backward()
        if self.rho > 0:
            with self.perturbed():
                backward()
        self.optimizer.step()
        return loss


def train(loader, model, criterion, sam, epoch, opt):
    model.train()
    device = next(model.parameters()).device
    losses = AverageMeter()
    for step, (views, labels) in enumerate(loader, 1):
        # Reuse these exact augmented images for both passes. Recompute features.
        images = torch.cat(views, dim=0).to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        def closure():
            features = torch.stack(model(images).chunk(2, dim=0), dim=1)
            return criterion(features, labels)

        loss = sam.step(closure)
        losses.update(loss.item(), labels.size(0))
        if step % opt.print_freq == 0 or step == len(loader):
            logging.info("Encoder [%d/%d] [%d/%d] RnC %.5f (avg %.5f)",
                         epoch, opt.epochs, step, len(loader), losses.val, losses.avg)
    return losses.avg


def main():
    opt = parse_option()
    random.seed(opt.seed)
    np.random.seed(opt.seed)
    torch.manual_seed(opt.seed)
    opt.save_folder.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(message)s',
                        handlers=[logging.FileHandler(opt.save_folder / 'training.log'),
                                  logging.StreamHandler()])
    logging.info("Options: %s", opt)
    model, criterion = set_model(opt)
    loader = set_loader(opt)
    optimizer = set_optimizer(opt, model)
    start = 1
    if opt.resume:
        checkpoint = torch.load(opt.resume, map_location='cpu', weights_only=True)
        # Accept encoder checkpoints saved with or without DataParallel.
        prefix = 'encoder.module.' if isinstance(model.encoder, nn.DataParallel) else 'encoder.'
        weights = {k.replace('encoder.module.', 'encoder.').replace('encoder.', prefix, 1): v
                   for k, v in checkpoint['model'].items()}
        model.load_state_dict(weights)
        optimizer.load_state_dict(checkpoint['optimizer'])
        start = checkpoint['epoch'] + 1
        logging.info('Resuming at epoch %d from %s', start, opt.resume)
        del weights, checkpoint

    sam = SAM(optimizer, model, rho=opt.rho)
    for epoch in range(start, opt.epochs + 1):
        adjust_learning_rate(opt, optimizer, epoch)
        train(loader, model, criterion, sam, epoch, opt)
        state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                 'epoch': epoch, 'opt': dict(vars(opt), save_folder=str(opt.save_folder))}
        if epoch % opt.save_freq == 0:
            torch.save(state, opt.save_folder / f'ckpt_epoch_{epoch}.pth')
        if epoch % opt.save_curr_freq == 0:
            torch.save(state, opt.save_folder / 'curr_last.pth')
        if epoch == opt.epochs:
            torch.save(state, opt.save_folder / 'last.pth')
    logging.info("Checkpoints: %s", opt.save_folder)


if __name__ == '__main__':
    main()
