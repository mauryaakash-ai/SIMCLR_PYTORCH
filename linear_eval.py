import torch
import torch.nn as nn
import argparse
from resnet import ResNetSimCLR
from data import build_dataloaders

def parse_args():
    parser = argparse.ArgumentParser(description='SimCLR Linear Evaluation')
    parser.add_argument('--data_dir', type=str,
        default='/home/projectwork/A Nitin/june-july/ankit_sir/simclr-master/plantvillage/split')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--resnet_depth', type=int, default=18)
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--num_workers', type=int, default=2)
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

    train_loader, eval_loader, num_classes = build_dataloaders(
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
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    in_dim = model.projection_head.layers[0].in_features
    classifier = nn.Linear(in_dim, num_classes).to(device)
    nn.init.normal_(classifier.weight, std=0.01)
    nn.init.zeros_(classifier.bias)

    optimizer = torch.optim.SGD(classifier.parameters(), lr=args.lr, momentum=0.9, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    # NOTE: train_loader here gives SimCLR 2-view tuples; for linear eval we need
    # single-view labeled batches, so we use eval_transform-style loader from train split too.
    from torchvision.datasets import ImageFolder
    from data_util import SimCLREvalTransform
    import os
    train_dir = os.path.join(args.data_dir, 'train')
    train_eval_dataset = ImageFolder(root=train_dir, transform=SimCLREvalTransform(image_size=args.image_size))
    train_eval_loader = torch.utils.data.DataLoader(
        train_eval_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True
    )

    print("\nStarting linear evaluation training...")
    for epoch in range(1, args.epochs + 1):
        classifier.train()
        total_loss = 0.0
        for imgs, labels in train_eval_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            with torch.no_grad():
                feats = encoder(imgs)
            logits = classifier(feats)
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        print(f"Linear-eval Epoch [{epoch:3d}/{args.epochs}] Loss: {total_loss/len(train_eval_loader):.4f}")

    # Final evaluation on test set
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

    print(f"\n=== Final Results ===")
    print(f"Top-1 Accuracy: {top1_sum/n:.2f}%")
    print(f"Top-5 Accuracy: {top5_sum/n:.2f}%")

if __name__ == '__main__':
    main()
