import random
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import ImageFilter, Image


class GaussianBlur:
    """Gaussian blur augmentation (same as SimCLR paper)."""
    def __init__(self, sigma_min=0.1, sigma_max=2.0):
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def __call__(self, img):
        sigma = random.uniform(self.sigma_min, self.sigma_max)
        return img.filter(ImageFilter.GaussianBlur(radius=sigma))


class SimCLRTransform:
    """
    Two random augmented views of the same image.
    Mirrors original SimCLR data_util.py augmentations:
      - Random crop + resize
      - Random horizontal flip
      - Color jitter
      - Random grayscale
      - Gaussian blur
    Returns: (view1, view2) — two augmented versions
    """
    def __init__(self, image_size=224, color_jitter_strength=1.0,
                 use_blur=True, mean=(0.485, 0.456, 0.406),
                 std=(0.229, 0.224, 0.225)):

        self.use_blur = use_blur

        brightness = 0.8 * color_jitter_strength
        contrast   = 0.8 * color_jitter_strength
        saturation = 0.8 * color_jitter_strength
        hue        = 0.2 * color_jitter_strength

        self.transform = T.Compose([
            T.RandomResizedCrop(
                size=image_size,
                scale=(0.08, 1.0),
                ratio=(3/4, 4/3),
                interpolation=T.InterpolationMode.BICUBIC
            ),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomApply([
                T.ColorJitter(brightness, contrast, saturation, hue)
            ], p=0.8),
            T.RandomGrayscale(p=0.2),
            T.RandomApply([GaussianBlur(sigma_min=0.1, sigma_max=2.0)],
                          p=0.5 if use_blur else 0.0),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])

    def __call__(self, x):
        view1 = self.transform(x)
        view2 = self.transform(x)
        return view1, view2


class SimCLREvalTransform:
    """Simple transform for evaluation (no augmentation)."""
    def __init__(self, image_size=224,
                 mean=(0.485, 0.456, 0.406),
                 std=(0.229, 0.224, 0.225)):
        self.transform = T.Compose([
            T.Resize(int(image_size * (8/7))),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])

    def __call__(self, x):
        return self.transform(x)


if __name__ == '__main__':
    from PIL import Image
    import numpy as np

    # Quick test
    dummy = Image.fromarray(np.uint8(np.random.rand(256, 256, 3) * 255))
    transform = SimCLRTransform(image_size=224)
    v1, v2 = transform(dummy)
    print(f"View 1: {v1.shape}")  # (3, 224, 224)
    print(f"View 2: {v2.shape}")  # (3, 224, 224)
    print("data_util.py OK!")
