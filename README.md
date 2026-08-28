# SimCLR: A Simple Framework for Contrastive Learning of Visual Representations (PyTorch)

This repository provides a faithful, clean PyTorch implementation of the **SimCLR** framework (*A Simple Framework for Contrastive Learning of Visual Representations* by Chen et al.) matching key algorithmic choices and optimization recipes from the official Google Research implementation.

---

## Features

- **Backbones**: Out-of-the-box support for standard ResNet architectures (`ResNet-18`, `34`, `50`, `101`, `152`) via standard PyTorch models with customized projection heads.
- **Projection Head**: Multi-layer MLP projection head (configurable layers, defaults to 3) with Batch Normalization and ReLU activations, ending in a normalized projection vector (dimension `128` by default).
- **LARS Optimizer**: A custom implementation of the Layer-wise Adaptive Rate Scaling (LARS) optimizer, replicating the official `classic_momentum=True` path, including the exclusion of 1D parameters (biases and BatchNorm parameters) from weight decay and trust ratio adaptation.
- **Learning Rate Schedule**: Cosine learning rate decay with linear warmup.
- **NT-Xent Loss**: Normalized Temperature-scaled Cross Entropy loss with customizable temperature parameter, masking out self-similarity.
- **Data Augmentations**: Replicates SimCLR's augmentations:
  - Random resized crop (bicubic interpolation)
  - Random horizontal flip
  - Color jittering (strength adjusted via `--color_jitter_strength`)
  - Random grayscale conversion
  - Gaussian blur
- **Downstream Evaluation**:
  - **Linear Probing (`linear_eval.py`)**: Freeze the trained backbone encoder and train a linear classifier on top.
  - **Fine-Tuning (`finetune.py`)**: End-to-end fine-tuning of the backbone and head using LARS, following the SimCLRv2 recipe.

---

## File Structure

```text
├── data.py             # Custom dataset wrappers and DataLoader builders
├── data_util.py        # Image augmentation pipelines (transforms, Gaussian blur)
├── run.py              # Main entry point for pretraining
├── resnet.py           # ResNet backbone with customizable SimCLR projection head
├── objective.py        # NT-Xent loss function
├── model_util.py       # LARS optimizer, learning rate schedule, and MLP projection heads
├── linear_eval.py      # Downstream evaluation via linear probing (frozen backbone)
└── finetune.py         # Downstream evaluation via end-to-end fine-tuning
```

---

## Getting Started

### Prerequisites

Install the required packages using pip:

```bash
pip install torch torchvision tqdm tensorboard Pillow
```
### Dataset Setup

This project uses the **PlantVillage dataset** for self-supervised training and evaluation. You can download the dataset directly from Kaggle:
- **Kaggle Dataset Link**: [Plant Disease Dataset (emmarex/plantdisease)](https://www.kaggle.com/datasets/emmarex/plantdisease)


```
 download it programmatically using Python:
```python
import kagglehub

# Download latest version of the dataset
path = kagglehub.dataset_download("emmarex/plantdisease")
print("Path to dataset files:", path)
```

#### Expected Dataset Structure
Once downloaded/extracted, the scripts expect the dataset to be structured in subfolders for `train` and `test` (compatible with PyTorch's `ImageFolder` format):
```text
/path/to/dataset/
  ├── train/
  │     ├── class_A/
  │     └── class_B/
  └── test/
        ├── class_A/
        └── class_B/
```

---

## Usage

### 1. Pretraining

Run self-supervised pretraining with `run.py`.

```bash
python run.py \
    --data_dir "/path/to/dataset" \
    --model_dir "./checkpoints" \
    --resnet_depth 18 \
    --image_size 224 \
    --train_batch_size 64 \
    --train_epochs 100 \
    --learning_rate 0.5 \
    --temperature 0.5 \
    --warmup_epochs 10
```

#### Pretraining Arguments
- `--data_dir`: Path to the split dataset directory.
- `--model_dir`: Directory to save checkpoints and Tensorboard logs.
- `--resnet_depth`: Depth of the ResNet backbone (`18`, `34`, `50`, `101`, `152`). Default is `18`.
- `--image_size`: Dimensions to resize input crop. Default is `224`.
- `--train_batch_size`: Batch size per step. Default is `64`.
- `--train_epochs`: Number of epochs to train. Default is `100`.
- `--learning_rate`: Base learning rate. Re-scaled dynamically based on batch size (`learning_rate * batch_size / 256.0`). Default is `0.5`.
- `--weight_decay`: L2 weight decay strength. Default is `1e-4`.
- `--temperature`: Temperature parameter ($\tau$) in NT-Xent loss. Default is `0.5`.
- `--proj_out_dim`: Dimensionality of output projection $z$. Default is `128`.
- `--num_proj_layers`: Number of layers in MLP projection head. Default is `3`.
- `--color_jitter_strength`: Multiplier scaling the strength of color jittering. Default is `1.0`.
- `--use_blur`: Boolean flag to enable/disable Gaussian blur. Default is `True`.
- `--warmup_epochs`: Epochs allocated to linear learning rate warmup. Default is `10`.
- `--resume`: Path to checkpoint `.pth` to resume training from. Default is `None`.

---

### 2. Downstream Evaluation

#### Linear Probing (Linear Evaluation)

To evaluate the learned representation quality, train a linear classifier on top of the *frozen* backbone representation using standard cross-entropy:

```bash
python linear_eval.py \
    --data_dir "/path/to/dataset" \
    --checkpoint "./checkpoints/checkpoint_latest.pth" \
    --resnet_depth 18 \
    --epochs 30 \
    --lr 0.1
```

#### End-to-End Fine-Tuning

To fine-tune both the encoder and classification head end-to-end on the downstream labels (following official SimCLRv2 guidelines):

```bash
python finetune.py \
    --data_dir "/path/to/dataset" \
    --checkpoint "./checkpoints/checkpoint_latest.pth" \
    --resnet_depth 18 \
    --epochs 20 \
    --lr 0.005 \
    --learning_rate_scaling sqrt
```

---

## Detailed Implementation Notes

### LARS Optimizer (`model_util.py`)
Standard PyTorch optimizers like Adam or SGD with momentum can struggle at scale in self-supervised learning settings. This project implements the Layer-wise Adaptive Rate Scaling (LARS) optimizer:
- Excludes 1D tensors (e.g., biases, batch norm weights, and running statistics) from weight decay and trust ratio adjustment.
- Re-scales the learning rate layer-wise using a trust ratio:
  $$\text{Trust Ratio} = \eta \cdot \frac{\|w\|_2}{\|g\|_2 + \lambda \|w\|_2}$$
  where $w$ is the layer weights, $g$ is the gradients, and $\lambda$ is the weight decay.

### NT-Xent Loss (`objective.py`)
Given a batch of $N$ images, two augmented views are generated per image, producing a batch of size $2N$. The NT-Xent loss maximizes cosine similarity between the positive pairs (two views of the same image) relative to the negative pairs (all other views in the batch):
- Subtraction/masking of self-similarity values is performed via filling diagonals with $-\infty$ before computing softmax.
- Computes loss in both directions (view A $\to$ view B, and view B $\to$ view A), summing the two cross-entropy terms.

