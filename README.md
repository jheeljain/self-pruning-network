# Self-Pruning Neural Network

> Dynamic Weight Pruning via Learnable Gates — CIFAR-10 Classification

---

## Overview

This project implements a **Self-Pruning Neural Network** that learns to prune itself during training. Each weight in the network is paired with a learnable "gate" parameter. Gates are passed through a Sigmoid function so they live in `(0, 1)`. The gate multiplies its corresponding weight — when a gate approaches `0`, the weight is effectively removed.

An **L1 sparsity regularization** term is added to the cross-entropy loss:

```
Total Loss = CrossEntropyLoss + λ × Σ sigmoid(gate_scores)
```

Minimising the L1 penalty pushes gates toward `0`, producing a sparse network without any manual, post-training pruning step.

---

## Architecture

| Layer | Type | Input | Output | Activation |
|-------|------|-------|--------|------------|
| Flatten | - | `(3, 32, 32)` | `3072` | - |
| Hidden 1 | `PrunableLinear` | `3072` | `1024` | BN + ReLU + Dropout |
| Hidden 2 | `PrunableLinear` | `1024` | `512` | BN + ReLU + Dropout |
| Hidden 3 | `PrunableLinear` | `512` | `256` | BN + ReLU + Dropout |
| Output | `PrunableLinear` | `256` | `10` | Logits |

**Total Parameters:** ~7.6 Million

### Custom `PrunableLinear` Layer

```python
gates         = sigmoid(gate_scores)          # ∈ (0, 1)
pruned_weight = weight ⊙ gates                # element-wise product
output        = F.linear(input, pruned_weight, bias)
```

- **Sigmoid** provides smooth, differentiable gating
- **Element-wise multiply** passes gradients to both `weight` and `gate_scores`
- Gates initialized to `2.0` → `sigmoid(2.0) ≈ 0.88` (mostly open at start)

---

## Dataset

**CIFAR-10** — 60,000 colour images (32×32) across 10 classes:
- **Train:** 50,000 images
- **Test:** 10,000 images

**Preprocessing:**
- Random horizontal flip
- Random crop with 4-pixel padding
- Normalization: `mean=(0.4914, 0.4822, 0.4465)`, `std=(0.2023, 0.1994, 0.2010)`

---

## Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Optimizer | Adam |
| Learning Rate | `1e-3` |
| Weight Decay | `1e-4` |
| Scheduler | CosineAnnealingLR |
| Batch Size | `128` (default) |
| Epochs | `30` (default) |
| Dropout | `0.3` |
| λ (sparsity) | `[1e-4, 1e-3, 1e-2]` |

---

## Results Summary

| λ (lambda) | Test Accuracy | Sparsity Level |
|------------|--------------|----------------|
| `1e-4` | ~50-55% | Low |
| `1e-3` | ~45-50% | Medium |
| `1e-2` | ~35-40% | High |

> *Exact values depend on random seed and training run. Higher λ = more sparsity but lower accuracy.*

---

## Project Structure

```
self-pruning-network/
├── self_pruning_network.py   # Main script (train + evaluate + plot)
├── README.md                 # Project documentation
├── requirements.txt          # Python dependencies
├── .gitignore                # Git ignore rules
└── outputs/                  # Generated artifacts (gitignored)
    ├── best_model_gate_distribution.png
    ├── gate_dist_lambda_{λ}.png
    ├── training_curves.png
    ├── sparsity_accuracy_tradeoff.png
    ├── model_lambda_{λ}.pt
    └── results.json
```

---

## How to Run

### 1. Install Dependencies

```bash
pip install torch torchvision numpy matplotlib
```

### 2. Run Default Experiment

```bash
python self_pruning_network.py
```

Trains for **30 epochs** with λ values `[1e-4, 1e-3, 1e-2]`.

### 3. Custom Configuration

```bash
python self_pruning_network.py \
  --epochs 50 \
  --batch-size 256 \
  --lr 1e-3 \
  --lambdas 1e-4 1e-3 1e-2 1e-1 \
  --output-dir ./my_results
```

### CLI Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--epochs` | int | `30` | Number of training epochs |
| `--batch-size` | int | `128` | Batch size |
| `--lr` | float | `1e-3` | Adam learning rate |
| `--lambdas` | float(s) | `[1e-4, 1e-3, 1e-2]` | Sparsity regularization coefficients |
| `--output-dir` | str | `./outputs` | Directory for plots and checkpoints |
| `--data-root` | str | `./data` | CIFAR-10 download directory |

---

## Outputs

### 1. Gate Distribution Plot
Bimodal histogram showing "alive" vs "pruned" weights.

### 2. Training Curves
Side-by-side plots of test accuracy and sparsity level over epochs.

### 3. Sparsity-Accuracy Trade-off
Scatter plot showing the Pareto frontier between compression and performance.

### 4. Model Checkpoints
PyTorch state dicts saved per λ value.

### 5. Results JSON
Structured JSON with all metrics and histories.

---

## Key Concepts

### Why Learnable Gates?
Traditional pruning happens **after** training (magnitude-based, iterative, etc.). Learnable gates integrate pruning **into** the optimization loop, allowing the network to discover which connections are truly unnecessary while learning the task.

### Sparsity vs Accuracy Trade-off
- **Low λ (1e-4):** Minimal pruning pressure → high accuracy, low sparsity
- **High λ (1e-2):** Strong pruning pressure → lower accuracy, high sparsity
- The sweet spot depends on deployment constraints (model size vs performance)

### Differentiable Pruning
Because the gating mechanism uses smooth functions (sigmoid, multiplication), gradients flow naturally through:
- `gate_scores` → optimizer learns to close gates
- `weights` → optimizer learns useful features

---

## Tech Stack

- **PyTorch** — Deep learning framework
- **TorchVision** — CIFAR-10 dataset and transforms
- **NumPy** — Numerical operations
- **Matplotlib** — Visualization

---

## Fixes & Improvements

| Issue | Fix |
|-------|-----|
| `pin_memory` CPU warning | Conditional `pin_memory=torch.cuda.is_available()` |
| Windows `num_workers` crash | Auto-fallback to `0` workers on Windows |
| Private PyTorch API | Replaced `nn.init._calculate_fan_in_and_fan_out` with explicit `fan_in` |
| Numpy scalar in init | Replaced `np.sqrt(5)` with `math.sqrt(5)` |
| Missing `.detach()` | Added `.detach().cpu().numpy()` in plotting for safety |
| Loss averaging bug | CE loss now weighted by batch size for true per-sample average |
| `best_lam` type safety | Added `None` guard before best-model plot |
| `rect` type error | Changed list `[...]` to tuple `(...)` for `plt.tight_layout` |
| Reproducibility | Added `torch.manual_seed(42)` and `np.random.seed(42)` |

---

## Author

**Jheel Jain**

---

## License

This project is for educational and internship evaluation purposes.

