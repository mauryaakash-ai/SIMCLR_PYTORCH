import os
import argparse
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from resnet import ResNetSimCLR
from objective import NTXentLoss
from model_util import LARS, get_lr_schedule
from data import build_dataloaders


def parse_args():
    parser = argparse.ArgumentParser(description='SimCLR PyTorch Pretraining')
    parser.add_argument('--data_dir', type=str,
        default='/home/projectwork/A Nitin/june-july/ankit_sir/simclr-master/plantvillage/split')
    parser.add_argument('--model_dir', type=str, default='./checkpoints')
    parser.add_argument('--resnet_depth', type=int, default=18)
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--train_batch_size', type=int, default=64)
    parser.add_argument('--train_epochs', type=int, default=100)
    parser.add_argument('--learning_rate', type=float, default=0.5)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--temperature', type=float, default=0.5)
    parser.add_argument('--proj_out_dim', type=int, default=128)
    parser.add_argument('--num_proj_layers', type=int, default=3)
    parser.add_argument('--color_jitter_strength', type=float, default=1.0)
    parser.add_argument('--use_blur', type=bool, default=True)
    parser.add_argument('--warmup_epochs', type=float, default=10)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--checkpoint_epochs', type=int, default=1)
    parser.add_argument('--resume', type=str, default=None,
        help='Path to checkpoint to resume from')
    return parser.parse_args()


def save_checkpoint(state, model_dir, epoch):
    os.makedirs(model_dir, exist_ok=True)
    path = os.path.join(model_dir, f'checkpoint_epoch{epoch:04d}.pth')
    torch.save(state, path)
    # Also save as latest
    torch.save(state, os.path.join(model_dir, 'checkpoint_latest.pth'))
    print(f"Checkpoint saved: {path}")


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, epoch):
    model.train()
    total_loss = 0.0
    total_acc  = 0.0

    pbar = tqdm(loader, desc=f"Epoch {epoch}", leave=False)
    for step, (views, _) in enumerate(pbar):
        # views: (batch, 2, C, H, W)
        batch_size = views.shape[0]

        # Reshape to (2*batch, C, H, W)
        # views: (batch, 2, C, H, W) -> reorder so all view1s come first, then all view2s
        views = views.transpose(0, 1).reshape(-1, *views.shape[2:]).to(device)

        optimizer.zero_grad()

        # Forward
        _, z = model(views)  # z: (2*batch, proj_dim)

        loss, logits_ab, labels = criterion(z)

        loss.backward()
        optimizer.step()
        scheduler.step()

        # Contrastive accuracy
        acc = (logits_ab.argmax(dim=1) == labels).float().mean().item()

        total_loss += loss.item()
        total_acc  += acc

        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc':  f'{acc:.4f}',
            'lr':   f'{scheduler.get_last_lr()[0]:.6f}'
        })

    n = len(loader)
    return total_loss / n, total_acc / n


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Data
    train_loader, eval_loader, num_classes = build_dataloaders(
        data_dir=args.data_dir,
        image_size=args.image_size,
        batch_size=args.train_batch_size,
        color_jitter_strength=args.color_jitter_strength,
        use_blur=args.use_blur,
        num_workers=args.num_workers
    )
    print(f"Dataset: {num_classes} classes, {len(train_loader)} train batches")

    # Model
    model = ResNetSimCLR(
        depth=args.resnet_depth,
        proj_out_dim=args.proj_out_dim,
        num_proj_layers=args.num_proj_layers
    ).to(device)
    print(f"Model: ResNet-{args.resnet_depth} + {args.num_proj_layers}-layer projection head")

    # Loss
    criterion = NTXentLoss(
        temperature=args.temperature,
        hidden_norm=True
    )

    # LR scaling (same as original SimCLR)
    scaled_lr = args.learning_rate * args.train_batch_size / 256.0

    # Optimizer
    optimizer = LARS(
        model.parameters(),
        lr=scaled_lr,
        momentum=0.9,
        weight_decay=args.weight_decay
    )

    # Scheduler
    total_steps   = args.train_epochs * len(train_loader)
    warmup_steps  = min(int(args.warmup_epochs * len(train_loader)), total_steps - 1)
    scheduler = get_lr_schedule(optimizer, warmup_steps, total_steps, scaled_lr)

    # Resume from checkpoint
    start_epoch = 1
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1
        print(f"Resumed from epoch {ckpt['epoch']}")

    # Tensorboard
    writer = SummaryWriter(log_dir=os.path.join(args.model_dir, 'logs'))

    print(f"\nStarting pretraining for {args.train_epochs} epochs...")
    print(f"LR: {scaled_lr:.6f} | Warmup: {warmup_steps} steps | Total: {total_steps} steps\n")

    for epoch in range(start_epoch, args.train_epochs + 1):
        loss, acc = train_one_epoch(
            model, train_loader, criterion,
            optimizer, scheduler, device, epoch
        )

        print(f"Epoch [{epoch:3d}/{args.train_epochs}] "
              f"Loss: {loss:.4f} | Contrast Acc: {acc:.4f} | "
              f"LR: {scheduler.get_last_lr()[0]:.6f}")

        writer.add_scalar('Loss/train', loss, epoch)
        writer.add_scalar('Accuracy/contrastive', acc, epoch)
        writer.add_scalar('LR', scheduler.get_last_lr()[0], epoch)

        # Save checkpoint
        if epoch % args.checkpoint_epochs == 0:
            save_checkpoint({
                'epoch': epoch,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'loss': loss,
            }, args.model_dir, epoch)

    writer.close()
    print("\nPretraining complete!")


if __name__ == '__main__':
    main()
