import torch
import torch.nn as nn
import argparse
import os
from resnet import ResNetSimCLR
from model_util import LARS
from data import build_dataloaders

def parse_args():
    parser = argparse.ArgumentParser(description='SimCLR Fine-tuning (official-recipe faithful)')
    parser.add_argument('--data_dir', type=str,
        default='/home/projectwork/A Nitin/june-july/ankit_sir/simclr-master/plantvillage/split')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--resnet_depth', type=int, default=18)
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=20)
    # Official SimCLRv2 full-finetune recipe: optimizer=lars, lr=0.005, scaling=sqrt, weight_decay=0
    parser.add_argument('--lr', type=float, default=0.005)
    parser.add_argument('--learning_rate_scaling', type=str, default='sqrt', choices=['linear', 'sqrt'])
    parser.add_argument('--weight_decay', type=float, default=0.0)  # official: 0 during finetune
    parser.add_argument('--num_workers', type=int, default=1)
    parser.add_argument('--model_dir', type=str, default='./finetuned')
    return parser.parse_args()

def topk_accuracy(output, target, topk=(1, 5)):
    maxk = max(topk)
    batch_size = target.size(0)
    _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0)
        res.append((correct_k / batch_size).item() * 100)
    return res

def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    os.makedirs(args.model_dir, exist_ok=True)

    _, eval_loader, num_classes = build_dataloaders(
        data_dir=args.data_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    print(f"Num classes: {num_classes}")

    # Load pretrained encoder
    model = ResNetSimCLR(depth=args.resnet_depth).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    encoder = model.backbone
    encoder.train()
    for p in encoder.parameters():
        p.requires_grad = True  # fine_tune_after_block=-1 equivalent: everything unfrozen

    in_dim = model.projection_head.layers[0].in_features
    classifier = nn.Linear(in_dim, num_classes).to(device)
    # Official: zero_init_logits_layer=True — head zero-initialized, not random
    nn.init.zeros_(classifier.weight)
    nn.init.zeros_(classifier.bias)

    # Official LR scaling: linear = lr*bs/256, sqrt = lr*sqrt(bs)
    if args.learning_rate_scaling == 'linear':
        scaled_lr = args.lr * args.batch_size / 256.0
    else:  # sqrt
        scaled_lr = args.lr * (args.batch_size ** 0.5)

    # Single global LARS optimizer over ALL params (encoder + head) — matches official.
    # LARS' per-param trust-ratio automatically gives each layer an appropriate
    # effective step, so no manual backbone/head LR split is needed.
    all_params = list(encoder.parameters()) + list(classifier.parameters())
    optimizer = LARS(
        all_params,
        lr=scaled_lr,
        momentum=0.9,
        weight_decay=args.weight_decay  # official: 0.0 during finetune
    )

    # Official finetune recipe uses warmup_epochs=0 -> plain cosine decay, no warmup
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    from torchvision.datasets import ImageFolder
    from data_util import SimCLREvalTransform
    train_dir = os.path.join(args.data_dir, 'train')
    train_dataset = ImageFolder(root=train_dir, transform=SimCLREvalTransform(image_size=args.image_size))
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True
    )

    print(f"\nStarting fine-tuning (LARS, scaled_lr={scaled_lr:.6f}, wd={args.weight_decay}, zero-init head)...")
    best_top1 = 0.0
    for epoch in range(1, args.epochs + 1):
        encoder.train()
        classifier.train()
        total_loss = 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            feats = encoder(imgs)
            logits = classifier(feats)
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        encoder.eval()
        classifier.eval()
        top1_sum, top5_sum, n = 0.0, 0.0, 0
        with torch.no_grad():
            for imgs, labels in eval_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                feats = encoder(imgs)
                logits = classifier(feats)
                k = min(5, num_classes)
                t1, t5 = topk_accuracy(logits, labels, topk=(1, k))
                bs = labels.size(0)
                top1_sum += t1 * bs
                top5_sum += t5 * bs
                n += bs
        top1, top5 = top1_sum/n, top5_sum/n

        print(f"Finetune Epoch [{epoch:3d}/{args.epochs}] Loss: {total_loss/len(train_loader):.4f} | "
              f"Test Top-1: {top1:.2f}% | Test Top-5: {top5:.2f}%")

        if top1 > best_top1:
            best_top1 = top1
            torch.save({
                'encoder': encoder.state_dict(),
                'classifier': classifier.state_dict(),
                'epoch': epoch,
                'top1': top1,
                'top5': top5
            }, os.path.join(args.model_dir, 'best_finetuned.pth'))

    print(f"\n=== Final Best Results ===")
    print(f"Best Top-1 Accuracy: {best_top1:.2f}%")

if __name__ == '__main__':
    main()
