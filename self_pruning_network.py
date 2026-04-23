import os
import sys
import math
import json
import argparse
import platform
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for saving figures
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from typing import List, Tuple, Dict


# ─────────────────────────────────────────────────────────────────────────────
# Part 1: PrunableLinear — Custom Gated Linear Layer
# ─────────────────────────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that augments every weight with a
    learnable "gate score".  During the forward pass:

        gates         = sigmoid(gate_scores)          ∈ (0, 1)
        pruned_weight = weight ⊙ gates                (element-wise product)
        output        = F.linear(input, pruned_weight, bias)

    Why gradients flow correctly
    ----------------------------
    PyTorch's autograd differentiates through:
        • sigmoid   — smooth, well-defined derivative everywhere
        • element-wise multiply — passes gradient to both `weight` and `gates`
        • F.linear  — standard differentiable matrix multiply

    The optimizer therefore updates both `weight` and `gate_scores` each step.
    A large negative gate_score makes sigmoid(gate_score) ≈ 0, which zeroes out
    the corresponding weight — a "pruned" connection.

    Parameters
    ----------
    in_features  : int — size of each input sample
    out_features : int — size of each output sample
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # ── Standard parameters ───────────────────────────────────────────────
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # ── Learnable gate scores — same shape as weight ───────────────────────
        # Registered as a Parameter so the optimiser updates them alongside
        # the weights during each backward + step call.
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """Kaiming-uniform for weights (standard); positive init for gates."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        fan_in = self.weight.size(1)
        bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
        nn.init.uniform_(self.bias, -bound, bound)

        # sigmoid(2.0) ≈ 0.88 — gates start mostly open so the network can
        # learn freely before the sparsity pressure takes effect.
        nn.init.constant_(self.gate_scores, 2.0)

    # ── Accessors ─────────────────────────────────────────────────────────────

    def get_gates(self) -> torch.Tensor:
        """Return gate values ∈ (0, 1) with gradient tracking intact."""
        return torch.sigmoid(self.gate_scores)

    # ── Forward pass ──────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1 — map raw scores to [0,1] via Sigmoid
        gates = torch.sigmoid(self.gate_scores)

        # Step 2 — element-wise mask: gate ≈ 0 → weight contributes nothing
        pruned_weights = self.weight * gates

        # Step 3 — standard affine transform: y = x Wᵀ + b
        return F.linear(x, pruned_weights, self.bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


# ─────────────────────────────────────────────────────────────────────────────
# Network Definition
# ─────────────────────────────────────────────────────────────────────────────

class SelfPruningNetwork(nn.Module):
    """
    Feed-forward network for CIFAR-10 built entirely from PrunableLinear layers.

    Architecture
    ------------
    Input (3×32×32) → Flatten → 3072
         → PrunableLinear(3072 → 1024) → BN → ReLU → Dropout
         → PrunableLinear(1024 →  512) → BN → ReLU → Dropout
         → PrunableLinear( 512 →  256) → BN → ReLU → Dropout
         → PrunableLinear( 256 →   10) [logits — no activation]

    BatchNorm stabilises training; Dropout is an additional regulariser.
    All hidden-to-hidden connections pass through learnable gates.
    """

    def __init__(self, dropout_rate: float = 0.3) -> None:
        super().__init__()

        # ModuleList so PyTorch tracks all sub-parameters automatically
        self.prunable_layers: nn.ModuleList = nn.ModuleList([
            PrunableLinear(3072, 1024),
            PrunableLinear(1024,  512),
            PrunableLinear( 512,  256),
            PrunableLinear( 256,   10),
        ])

        self.batch_norms: nn.ModuleList = nn.ModuleList([
            nn.BatchNorm1d(1024),
            nn.BatchNorm1d( 512),
            nn.BatchNorm1d( 256),
        ])

        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Flatten: (B, 3, 32, 32) → (B, 3072)
        x = x.view(x.size(0), -1)

        # Three hidden layers with BN + ReLU + Dropout
        for linear, bn in zip(self.prunable_layers[:-1], self.batch_norms):
            x = linear(x)
            x = bn(x)
            x = F.relu(x)
            x = self.dropout(x)

        # Output layer — raw logits fed directly into CrossEntropyLoss
        x = self.prunable_layers[-1](x)
        return x

    # ── Gate utilities ────────────────────────────────────────────────────────

    def get_all_gates(self) -> torch.Tensor:
        """Flat tensor of every gate value across the whole network."""
        return torch.cat([layer.get_gates().view(-1)
                          for layer in self.prunable_layers])

    def compute_sparsity_loss(self) -> torch.Tensor:
        """
        L1 norm of all gates = Σ |gate| = Σ gate  (gates > 0 by construction).

        Minimising this term pushes every gate toward 0, which in turn drives
        the sigmoid input to large negative values and hard-zeros the weights.
        """
        return self.get_all_gates().sum()

    def compute_sparsity_level(self, threshold: float = 1e-2) -> float:
        """
        Fraction (%) of weights with gate value < threshold.
        High values indicate successful pruning.
        """
        with torch.no_grad():
            all_gates = self.get_all_gates()
            pruned    = (all_gates < threshold).float().sum()
            return (pruned / all_gates.numel()).item() * 100.0

    def total_parameters(self) -> int:
        """Total trainable scalar parameters in the network."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# Data Loading — CIFAR-10
# ─────────────────────────────────────────────────────────────────────────────

def get_cifar10_loaders(
    batch_size: int = 128,
    num_workers: int = 2,
    data_root: str = "./data",
) -> Tuple[DataLoader, DataLoader]:
    """
    Download (if needed) and return CIFAR-10 train / test DataLoaders.

    Training augmentations: random horizontal flip + random crop with padding.
    Both splits: standardised to (mean, std) computed on the training set.
    """
    _mean = (0.4914, 0.4822, 0.4465)
    _std  = (0.2023, 0.1994, 0.2010)

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(_mean, _std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(_mean, _std),
    ])

    train_ds = torchvision.datasets.CIFAR10(
        root=data_root, train=True,  download=True, transform=train_tf)
    test_ds  = torchvision.datasets.CIFAR10(
        root=data_root, train=False, download=True, transform=test_tf)

    # Windows multiprocessing can be unstable; fall back to 0 workers
    if platform.system() == "Windows" and num_workers > 0:
        num_workers = 0

    pin_mem = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_mem)
    test_loader  = DataLoader(
        test_ds,  batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_mem)

    return train_loader, test_loader


# ─────────────────────────────────────────────────────────────────────────────
# Part 2 & 3: Training Loop
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    model: SelfPruningNetwork,
    loader: DataLoader,
    optimizer: optim.Optimizer,
    lambda_sparsity: float,
    device: torch.device,
) -> Tuple[float, float, float]:
    """
    One full pass over the training set.

    Loss formulation
    ----------------
    Total Loss = CrossEntropyLoss(logits, labels)
               + λ × Σ sigmoid(gate_scores)   [over all PrunableLinear layers]
                       ↑
                   L1 penalty encourages sparsity

    Returns
    -------
    (avg_total_loss, avg_cls_loss, avg_sparsity_loss)
    """
    model.train()
    total_cls_sum = 0.0
    total_sp_sum  = 0.0
    total_samples = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        batch_size = images.size(0)

        optimizer.zero_grad()

        # ── Forward ───────────────────────────────────────────────────────────
        logits = model(images)

        cls_loss      = F.cross_entropy(logits, labels)
        sparsity_loss = model.compute_sparsity_loss()
        total_loss    = cls_loss + lambda_sparsity * sparsity_loss

        # ── Backward ──────────────────────────────────────────────────────────
        # Gradients propagate through both `weight` and `gate_scores` because
        # PrunableLinear.forward() is fully differentiable end-to-end.
        total_loss.backward()
        optimizer.step()

        # Accumulate weighted by batch size for accurate per-sample average
        total_cls_sum += cls_loss.item() * batch_size
        total_sp_sum  += sparsity_loss.item()
        total_samples += batch_size

    avg_cls = total_cls_sum / total_samples if total_samples > 0 else 0.0
    avg_sp  = total_sp_sum / len(loader) if len(loader) > 0 else 0.0
    avg_total = avg_cls + lambda_sparsity * avg_sp
    return avg_total, avg_cls, avg_sp


@torch.no_grad()
def evaluate(
    model: SelfPruningNetwork,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Return top-1 accuracy (%) on the provided DataLoader."""
    model.eval()
    correct = total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds   = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)

    return correct / total * 100.0


def train_model(
    lambda_sparsity: float,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 30,
    lr: float = 1e-3,
    verbose: bool = True,
) -> Tuple[SelfPruningNetwork, Dict]:
    """
    Train a SelfPruningNetwork with the given λ value.

    Optimiser  : Adam  (weight_decay=1e-4 as additional L2 regularisation)
    Scheduler  : CosineAnnealingLR — smooth LR warm-down to near 0
    """
    model     = SelfPruningNetwork(dropout_rate=0.3).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    history: Dict = {
        "lambda":              lambda_sparsity,
        "train_total_loss":    [],
        "train_cls_loss":      [],
        "train_sparsity_loss": [],
        "test_accuracy":       [],
        "sparsity_level":      [],
    }

    if verbose:
        sep = "─" * 65
        print(f"\n{sep}")
        print(f"  Training with λ = {lambda_sparsity}")
        print(f"  Total parameters : {model.total_parameters():,}")
        print(f"{sep}")
        print(f"  {'Epoch':>5}  {'Total':>8}  {'CE':>8}  {'Sparse':>10}  "
              f"{'TestAcc':>8}  {'Sparsity':>9}")
        print(f"  {'─'*5}  {'─'*8}  {'─'*8}  {'─'*10}  {'─'*8}  {'─'*9}")

    for epoch in range(1, num_epochs + 1):
        total_loss, cls_loss, sp_loss = train_one_epoch(
            model, train_loader, optimizer, lambda_sparsity, device)
        scheduler.step()

        test_acc = evaluate(model, test_loader, device)
        sparsity = model.compute_sparsity_level(threshold=1e-2)

        history["train_total_loss"].append(total_loss)
        history["train_cls_loss"].append(cls_loss)
        history["train_sparsity_loss"].append(sp_loss)
        history["test_accuracy"].append(test_acc)
        history["sparsity_level"].append(sparsity)

        if verbose and (epoch == 1 or epoch % 5 == 0):
            print(f"  {epoch:>5}  {total_loss:>8.4f}  {cls_loss:>8.4f}  "
                  f"{sp_loss:>10.1f}  {test_acc:>7.2f}%  {sparsity:>8.1f}%")

    if verbose:
        print(f"  {'─'*65}")
        print(f"  Final — TestAcc: {history['test_accuracy'][-1]:.2f}%  "
              f"Sparsity: {history['sparsity_level'][-1]:.1f}%\n")

    return model, history


# ─────────────────────────────────────────────────────────────────────────────
# Plotting Utilities
# ─────────────────────────────────────────────────────────────────────────────

PALETTE = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]


def plot_gate_distribution(
    model: SelfPruningNetwork,
    lambda_val: float,
    save_path: str,
) -> None:
    """
    Two-panel plot of gate value distribution for the given model.

    Left  : full histogram — shows the bimodal "alive vs pruned" split.
    Right : zoom into [0, 0.1] — highlights the near-zero (pruned) cluster.

    A well-pruned model will show a large spike at 0 and a secondary cluster
    at some higher value representing the surviving connections.
    """
    with torch.no_grad():
        gates = model.get_all_gates().detach().cpu().numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"Gate Value Distribution  |  λ = {lambda_val}",
        fontsize=14, fontweight="bold"
    )

    # ── Left: full range ──────────────────────────────────────────────────────
    ax1.hist(gates, bins=120, color="#2196F3", edgecolor="white", alpha=0.85)
    ax1.axvline(x=0.01, color="red", linestyle="--", linewidth=1.8,
                label="Prune threshold (0.01)")
    ax1.set_xlabel("Gate Value", fontsize=12)
    ax1.set_ylabel("Count", fontsize=12)
    ax1.set_title("Full Gate Distribution")
    ax1.legend()

    # ── Right: zoomed near-zero ───────────────────────────────────────────────
    near_zero = gates[gates < 0.1]
    ax2.hist(near_zero, bins=60, color="#FF5722", edgecolor="white", alpha=0.85)
    ax2.set_xlim(0, 0.1)
    ax2.set_xlabel("Gate Value  (zoomed: 0 – 0.1)", fontsize=12)
    ax2.set_ylabel("Count", fontsize=12)
    ax2.set_title("Near-Zero Gates (Pruned Region)")

    # ── Footer stats ──────────────────────────────────────────────────────────
    pct_pruned = (gates < 0.01).mean() * 100.0
    fig.text(
        0.5, 0.01,
        f"Total gates: {len(gates):,}  |  Pruned (<0.01): {pct_pruned:.1f}%  |  "
        f"Mean: {gates.mean():.4f}  |  Median: {np.median(gates):.4f}",
        ha="center", fontsize=10, style="italic"
    )

    plt.tight_layout(rect=(0, 0.04, 1, 1))
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {save_path}")


def plot_training_curves(all_histories: List[Dict], save_path: str) -> None:
    """
    Side-by-side plots of test accuracy and sparsity level over epochs,
    one line per λ value.  Shows the accuracy-sparsity trade-off clearly.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Self-Pruning Network: Training Dynamics",
        fontsize=14, fontweight="bold"
    )

    for i, h in enumerate(all_histories):
        lam    = h["lambda"]
        epochs = range(1, len(h["test_accuracy"]) + 1)
        color  = PALETTE[i % len(PALETTE)]
        label  = f"λ = {lam}"

        ax1.plot(epochs, h["test_accuracy"],  color=color, label=label,
                 linewidth=2.0, marker="o", markersize=3)
        ax2.plot(epochs, h["sparsity_level"], color=color, label=label,
                 linewidth=2.0, marker="s", markersize=3)

    for ax, title, ylabel in [
        (ax1, "Test Accuracy",  "Test Accuracy (%)"),
        (ax2, "Sparsity Level", "Sparsity Level (%)"),
    ]:
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, linestyle="--")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {save_path}")


def plot_sparsity_accuracy_tradeoff(results: List[Dict], save_path: str) -> None:
    """
    Scatter plot: Sparsity Level (x) vs Test Accuracy (y) for each λ.
    Shows the Pareto frontier between compression and performance.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    for i, r in enumerate(results):
        ax.scatter(r["sparsity_level"], r["test_accuracy"],
                   color=PALETTE[i % len(PALETTE)], s=150, zorder=5,
                   label=f"λ = {r['lambda']}")
        ax.annotate(
            f"λ={r['lambda']}\n{r['test_accuracy']:.1f}%, {r['sparsity_level']:.1f}%",
            xy=(r["sparsity_level"], r["test_accuracy"]),
            xytext=(10, -15), textcoords="offset points", fontsize=9
        )

    ax.set_xlabel("Sparsity Level (%)", fontsize=12)
    ax.set_ylabel("Test Accuracy (%)", fontsize=12)
    ax.set_title("Sparsity vs Accuracy Trade-Off", fontsize=13, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, linestyle="--")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Saved: {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main — Experiment Runner
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Self-Pruning Neural Network — Tredence Case Study"
    )
    parser.add_argument("--epochs",     type=int,   default=30,
                        help="Number of training epochs (default: 30)")
    parser.add_argument("--batch-size", type=int,   default=128,
                        help="Batch size (default: 128)")
    parser.add_argument("--lr",         type=float, default=1e-3,
                        help="Adam learning rate (default: 1e-3)")
    parser.add_argument("--lambdas",    type=float, nargs="+",
                        default=[1e-4, 1e-3, 1e-2],
                        help="λ values to experiment with (default: 1e-4 1e-3 1e-2)")
    parser.add_argument("--output-dir", type=str,   default="outputs",
                        help="Directory to save plots and results")
    parser.add_argument("--data-root",  type=str,   default="./data",
                        help="Root directory for CIFAR-10 download")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── Reproducibility ───────────────────────────────────────────────────────
    torch.manual_seed(42)
    np.random.seed(42)

    # ── Setup ─────────────────────────────────────────────────────────────────
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    print("╔══════════════════════════════════════════════════════╗")
    print("║    Self-Pruning Neural Network  —  CIFAR-10          ║")
    print("╚══════════════════════════════════════════════════════╝")
    print(f"  Device     : {DEVICE}")
    print(f"  Epochs     : {args.epochs}")
    print(f"  Batch size : {args.batch_size}")
    print(f"  LR         : {args.lr}")
    print(f"  λ values   : {args.lambdas}")
    print(f"  Output dir : {args.output_dir}")

    # ── Data ──────────────────────────────────────────────────────────────────
    print("\nLoading CIFAR-10…")
    train_loader, test_loader = get_cifar10_loaders(
        batch_size=args.batch_size,
        data_root=args.data_root,
    )
    print(f"  Train batches : {len(train_loader)}")
    print(f"  Test  batches : {len(test_loader)}")

    # ── Experiment loop ───────────────────────────────────────────────────────
    results:       List[Dict] = []
    all_histories: List[Dict] = []
    best_model,  best_lam, best_acc = None, None, -1.0

    for lam in args.lambdas:
        model, history = train_model(
            lambda_sparsity=lam,
            train_loader=train_loader,
            test_loader=test_loader,
            device=DEVICE,
            num_epochs=args.epochs,
            lr=args.lr,
            verbose=True,
        )

        final_acc      = history["test_accuracy"][-1]
        final_sparsity = history["sparsity_level"][-1]

        results.append({
            "lambda":        lam,
            "test_accuracy": final_acc,
            "sparsity_level": final_sparsity,
        })
        all_histories.append(history)

        if final_acc > best_acc:
            best_acc, best_model, best_lam = final_acc, model, lam

        # Per-λ gate distribution plot
        plot_gate_distribution(
            model, lam,
            os.path.join(args.output_dir, f"gate_dist_lambda_{lam}.png")
        )

        # Save checkpoint
        torch.save(
            model.state_dict(),
            os.path.join(args.output_dir, f"model_lambda_{lam}.pt")
        )

    # ── Aggregate plots ───────────────────────────────────────────────────────
    plot_training_curves(
        all_histories,
        os.path.join(args.output_dir, "training_curves.png")
    )
    plot_sparsity_accuracy_tradeoff(
        results,
        os.path.join(args.output_dir, "sparsity_accuracy_tradeoff.png")
    )
    # Best-model gate distribution — this is the main required deliverable plot
    if best_model is not None and best_lam is not None:
        plot_gate_distribution(
            best_model, best_lam,
            os.path.join(args.output_dir, "best_model_gate_distribution.png")
        )

    # ── Save results JSON ─────────────────────────────────────────────────────
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump({"results": results, "histories": all_histories}, f, indent=2)

    # ── Print summary table ───────────────────────────────────────────────────
    print("\n╔══════════════════════════════════════════════════════╗")
    print("║                 RESULTS SUMMARY                      ║")
    print("╠══════════════════════════════════════════════════════╣")
    print(f"  {'Lambda':<10} {'Test Accuracy':>14} {'Sparsity Level':>16}")
    print(f"  {'──────':<10} {'─────────────':>14} {'──────────────':>16}")
    for r in results:
        print(f"  {r['lambda']:<10} {r['test_accuracy']:>13.2f}%"
              f" {r['sparsity_level']:>15.1f}%")
    print("╠══════════════════════════════════════════════════════╣")
    print(f"  Best model: λ = {best_lam}  |  Accuracy: {best_acc:.2f}%")
    print("╚══════════════════════════════════════════════════════╝")
    print(f"\n  Outputs saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
