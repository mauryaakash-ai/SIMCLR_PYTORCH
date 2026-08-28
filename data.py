import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import ImageFolder
from data_util import SimCLRTransform, SimCLREvalTransform


class SimCLRDataset(Dataset):
    """
    Wraps ImageFolder to return two augmented views per image.
    Mirrors original SimCLR data.py behavior.
    """
    def __init__(self, root, transform):
        self.dataset = ImageFolder(root=root)
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        view1, view2 = self.transform(img)
        # Stack views: (2, C, H, W) then reshape in training loop
        return torch.stack([view1, view2], dim=0), label

    @property
    def num_classes(self):
        return len(self.dataset.classes)

    @property
    def classes(self):
        return self.dataset.classes


def build_dataloaders(data_dir, image_size=224, batch_size=32,
                      color_jitter_strength=1.0, use_blur=True,
                      num_workers=4):
    """
    Build train and eval dataloaders for SimCLR pretraining.
    
    Args:
        data_dir: path to dataset with train/ and test/ subfolders
        image_size: input image size
        batch_size: batch size
        color_jitter_strength: strength of color jitter augmentation
        use_blur: whether to use Gaussian blur
        num_workers: number of dataloader workers
    
    Returns:
        train_loader, eval_loader, num_classes
    """
    train_dir = os.path.join(data_dir, 'train')
    test_dir  = os.path.join(data_dir, 'test')

    train_transform = SimCLRTransform(
        image_size=image_size,
        color_jitter_strength=color_jitter_strength,
        use_blur=use_blur
    )
    eval_transform = SimCLREvalTransform(image_size=image_size)

    train_dataset = SimCLRDataset(root=train_dir, transform=train_transform)
    eval_dataset  = ImageFolder(root=test_dir, transform=eval_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, eval_loader, train_dataset.num_classes


if __name__ == '__main__':
    data_dir = "/home/projectwork/A Nitin/june-july/ankit_sir/simclr-master/plantvillage/split"
    
    train_loader, eval_loader, num_classes = build_dataloaders(
        data_dir=data_dir,
        image_size=224,
        batch_size=32
    )

    print(f"Num classes: {num_classes}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Eval batches:  {len(eval_loader)}")

    # Check one batch
    (views, labels) = next(iter(train_loader))
    print(f"Views shape: {views.shape}")   # (32, 2, 3, 224, 224)
    print(f"Labels shape: {labels.shape}") # (32,)
    print("data.py OK!")
