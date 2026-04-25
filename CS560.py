"""
ADADELTA: An Adaptive Learning Rate Method
CS560 — Complete Implementation from Scratch
Paper: Zeiler, M.D. (2012) arXiv:1212.5701

Covers all project requirements:
  3.1  Algorithm from scratch (no built-in optimizers)
  3.2  Comparison with PyTorch built-in
  3.3  Theoretical guarantees
  3.4  Ablation study (rho, epsilon)

Dataset: sklearn digits (same digit-classification task as MNIST in the paper;
         MNIST mirrors are blocked in this environment — swap get_data() below
         for torchvision MNIST when running locally; run instructions at bottom)

Run:
    pip install torch torchvision scikit-learn numpy matplotlib
    python adadelta_final.py
"""

# ── stdlib ──────────────────────────────────────────────────
import time
import warnings
warnings.filterwarnings("ignore")

# ── third-party ─────────────────────────────────────────────
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator

torch.manual_seed(42)
np.random.seed(42)

# ════════════════════════════════════════════════════════════
#  SECTION 1 — ADADELTA (FROM SCRATCH)
#  Implements Algorithm 1 of Zeiler (2012) exactly.
# ════════════════════════════════════════════════════════════

class AdadeltaScratch:
    """
    ADADELTA optimizer — implemented from scratch (no built-in optimizer used).

    Algorithm 1 (Zeiler 2012):
    ──────────────────────────
    Require : decay rate ρ, constant ε
    Init    : E[g²]₀ = 0,  E[Δx²]₀ = 0

    For t = 1 … T:
      Step 3 : g_t  ← gradient at x_t
      Step 4 : E[g²]_t  = ρ·E[g²]_{t-1}  + (1−ρ)·g_t²              (Eq. 8)
      Step 5 : Δx_t     = −RMS[Δx]_{t-1} / RMS[g]_t · g_t           (Eq. 14)
      Step 6 : E[Δx²]_t = ρ·E[Δx²]_{t-1} + (1−ρ)·Δx_t²
      Step 7 : x_{t+1}  = x_t + Δx_t

    where RMS[y]_t = √(E[y²]_t + ε)                                  (Eq. 9)

    Key design decisions (faithful to paper):
      • No global learning rate η — it cancels out by design (Eq. 13).
      • RMS[Δx]_{t-1} intentionally lags one step → robustness to gradient spikes.
      • ε added to BOTH numerator and denominator RMS to:
          (a) keep the first step well-defined (Δx₀ = 0 → RMS[Δx]₀ = √ε)
          (b) prevent division-by-zero throughout training.
    """

    def __init__(self, params, rho: float = 0.95, epsilon: float = 1e-6):
        """
        Args
        ----
        params  : iterable of torch.Tensor parameters (must have .grad)
        rho     : exponential decay constant  (paper default 0.95)
        epsilon : numerical conditioning term  (paper default 1e-6)
        """
        self.params  = list(params)
        self.rho     = rho
        self.epsilon = epsilon

        # Accumulators — Algorithm 1 line 1
        self.E_g2  = [torch.zeros_like(p.data) for p in self.params]  # E[g²]
        self.E_dx2 = [torch.zeros_like(p.data) for p in self.params]  # E[Δx²]

    def zero_grad(self):
        """Zero out all accumulated gradients."""
        for p in self.params:
            if p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()

    def step(self):
        """Perform one ADADELTA update step (Algorithm 1 lines 3-7)."""
        rho = self.rho
        eps = self.epsilon

        for i, p in enumerate(self.params):
            if p.grad is None:
                continue

            g = p.grad.data                               # Step 3

            # Step 4 — Accumulate gradient (Eq. 8)
            self.E_g2[i] = rho * self.E_g2[i] + (1.0 - rho) * g.pow(2)

            # RMS[g]_t  (Eq. 9)
            RMS_g  = (self.E_g2[i]  + eps).sqrt()
            # RMS[Δx]_{t-1}  — uses PREVIOUS accumulator (intentional 1-step lag)
            RMS_dx = (self.E_dx2[i] + eps).sqrt()

            # Step 5 — Compute update (Eq. 14)
            delta_x = -(RMS_dx / RMS_g) * g

            # Step 6 — Accumulate updates
            self.E_dx2[i] = rho * self.E_dx2[i] + (1.0 - rho) * delta_x.pow(2)

            # Step 7 — Apply update
            p.data.add_(delta_x)


# ════════════════════════════════════════════════════════════
#  SECTION 2 — BASELINE OPTIMIZERS (all from scratch)
# ════════════════════════════════════════════════════════════

class SGDScratch:
    """
    Vanilla SGD — Eq. 2 of the paper:
        Δx_t = −η · g_t
    """
    def __init__(self, params, lr: float = 0.01):
        self.params = list(params)
        self.lr     = lr

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.detach_(); p.grad.zero_()

    def step(self):
        for p in self.params:
            if p.grad is not None:
                p.data.add_(-self.lr * p.grad.data)


class MomentumScratch:
    """
    Momentum SGD — Eq. 4 of the paper:
        Δx_t = ρ · Δx_{t-1} − η · g_t
    Tracks a velocity buffer (exponential moving average of updates).
    """
    def __init__(self, params, lr: float = 0.01, momentum: float = 0.9):
        self.params   = list(params)
        self.lr       = lr
        self.momentum = momentum
        self.velocity = [torch.zeros_like(p.data) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.detach_(); p.grad.zero_()

    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            self.velocity[i] = self.momentum * self.velocity[i] - self.lr * p.grad.data
            p.data.add_(self.velocity[i])


class AdagradScratch:
    """
    ADAGRAD — Eq. 5 of the paper:
        Δx_t = −η / √(Σ_{τ=1}^{t} g_τ²  + ε) · g_t

    Critical difference vs ADADELTA:
      • Accumulates ALL squared gradients (no windowing, no decay).
      • Denominator grows without bound → learning rate → 0 eventually.
      • Requires a manually tuned global learning rate η.
    """
    def __init__(self, params, lr: float = 0.01, epsilon: float = 1e-6):
        self.params  = list(params)
        self.lr      = lr
        self.epsilon = epsilon
        self.G       = [torch.zeros_like(p.data) for p in self.params]

    def zero_grad(self):
        for p in self.params:
            if p.grad is not None:
                p.grad.detach_(); p.grad.zero_()

    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            self.G[i] = self.G[i] + p.grad.data.pow(2)   # cumulative (no decay)
            p.data.add_(
                -self.lr / (self.G[i] + self.epsilon).sqrt() * p.grad.data
            )


# ════════════════════════════════════════════════════════════
#  SECTION 3 — MODEL
#  Matches paper architecture: 784→500→300→10 (tanh for Fig.1,
#  ReLU for Table 1 comparison). Scaled for digits (64-dim input).
# ════════════════════════════════════════════════════════════

class MLP(nn.Module):
    """
    3-layer MLP — mirrors the paper's MNIST network.

    Paper (MNIST):   784 → 500 (tanh/relu) → 300 (tanh/relu) → 10
    This code:        64 → 256 (tanh/relu) → 128 (tanh/relu) → 10
                      (proportionally scaled for 64-dim digits input)

    To use exact paper dims with real MNIST, pass input_dim=784,h1=500,h2=300.
    """
    def __init__(self, input_dim=64, h1=256, h2=128,
                 n_classes=10, activation="relu"):
        super().__init__()
        act = nn.ReLU() if activation == "relu" else nn.Tanh()
        self.net = nn.Sequential(
            nn.Linear(input_dim, h1), act,
            nn.Linear(h1, h2),        act,
            nn.Linear(h2, n_classes)
        )

    def forward(self, x):
        return self.net(x)


# ════════════════════════════════════════════════════════════
#  SECTION 4 — DATA
#  Uses sklearn digits (same digit task as MNIST).
#  For MNIST: replace with torchvision.datasets.MNIST (see comments).
# ════════════════════════════════════════════════════════════

def get_data(batch_size: int = 100):
    """
    Load and preprocess digit data.

    To switch to real MNIST (when running locally):
        from torchvision import datasets, transforms
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x.view(-1))
        ])
        train_ds = datasets.MNIST('./data', train=True,  download=True, transform=transform)
        test_ds  = datasets.MNIST('./data', train=False, download=True, transform=transform)
        return (DataLoader(train_ds, batch_size=batch_size, shuffle=True),
                DataLoader(test_ds,  batch_size=batch_size, shuffle=False))
    """
    digits  = load_digits()
    X       = digits.data.astype(np.float32)
    y       = digits.target

    scaler  = StandardScaler()
    X       = scaler.fit_transform(X)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    def _loader(Xa, ya, shuffle):
        ds = TensorDataset(
            torch.tensor(Xa),
            torch.tensor(ya, dtype=torch.long))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    return _loader(X_tr, y_tr, True), _loader(X_te, y_te, False)


# ════════════════════════════════════════════════════════════
#  SECTION 5 — TRAINING HELPERS
# ════════════════════════════════════════════════════════════

def train_epoch(model, optimizer, loader, criterion):
    """One full training epoch. Returns (avg_loss, accuracy%)."""
    model.train()
    total_loss = correct = total = 0
    for X, y in loader:
        optimizer.zero_grad()
        out  = model(X)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X.size(0)
        correct    += (out.argmax(1) == y).sum().item()
        total      += X.size(0)
    return total_loss / total, 100.0 * correct / total


def evaluate(model, loader, criterion):
    """Evaluation (no gradient). Returns (avg_loss, accuracy%)."""
    model.eval()
    total_loss = correct = total = 0
    with torch.no_grad():
        for X, y in loader:
            out  = model(X)
            loss = criterion(out, y)
            total_loss += loss.item() * X.size(0)
            correct    += (out.argmax(1) == y).sum().item()
            total      += X.size(0)
    return total_loss / total, 100.0 * correct / total


# ════════════════════════════════════════════════════════════
#  SECTION 6 — EXPERIMENT 1: Main comparison (replicates Fig. 1)
#  SGD vs Momentum vs ADAGRAD vs ADADELTA
# ════════════════════════════════════════════════════════════

def experiment_main(epochs: int = 50):
    """
    Replicates Figure 1 of the paper.
    Trains all four optimizers and records test error & training loss per epoch.

    Learning rates chosen by sensitivity sweep (see experiment_sensitivity).
    ADADELTA requires no learning rate.
    """
    print("\n" + "═"*62)
    print("  EXPERIMENT 1 — Main Comparison (replicates Fig. 1)")
    print("  SGD | Momentum | ADAGRAD | ADADELTA  ×  {:d} epochs".format(epochs))
    print("═"*62)

    train_loader, test_loader = get_data(batch_size=100)
    criterion = nn.CrossEntropyLoss()

    # Best HPs from Table 1 / sensitivity sweep
    configs = {
        "SGD":      lambda p: SGDScratch(p,      lr=0.1),
        "Momentum": lambda p: MomentumScratch(p, lr=0.05, momentum=0.9),
        "ADAGRAD":  lambda p: AdagradScratch(p,  lr=0.1,  epsilon=1e-6),
        "ADADELTA": lambda p: AdadeltaScratch(p, rho=0.95, epsilon=1e-6),
    }

    results = {}
    for name, opt_fn in configs.items():
        torch.manual_seed(42)
        model = MLP(activation="relu")
        opt   = opt_fn(model.parameters())

        train_losses, test_errors, train_accs = [], [], []
        t0 = time.time()
        for epoch in range(1, epochs + 1):
            tl, ta   = train_epoch(model, opt, train_loader, criterion)
            _,  tacc = evaluate(model, test_loader, criterion)
            train_losses.append(tl)
            test_errors.append(100.0 - tacc)
            train_accs.append(ta)
            if epoch % 10 == 0:
                print(f"  [{name:<8}] ep {epoch:3d}: "
                      f"loss={tl:.4f}  test_err={100-tacc:.2f}%")

        elapsed = time.time() - t0
        results[name] = {
            "train_loss":  train_losses,
            "test_error":  test_errors,
            "train_acc":   train_accs,
            "time_s":      elapsed,
        }
        print(f"  [{name:<8}] ✓  final test error={test_errors[-1]:.2f}%  "
              f"({elapsed:.1f}s)")

    return results


# ════════════════════════════════════════════════════════════
#  SECTION 7 — EXPERIMENT 2: Ablation study (replicates Table 2)
#  Effect of ρ and ε on ADADELTA
# ════════════════════════════════════════════════════════════

def experiment_ablation(epochs: int = 20):
    """
    Ablation over ρ ∈ {0.90, 0.95, 0.99} × ε ∈ {1e-2, 1e-4, 1e-6}.
    Replicates Table 2 of the paper.

    The paper shows ADADELTA is insensitive to these values — a key advantage
    over SGD/ADAGRAD which need carefully tuned learning rates.
    """
    print("\n" + "═"*62)
    print("  EXPERIMENT 2 — Ablation Study  (replicates Table 2)")
    print("  Sweeping ρ × ε for ADADELTA")
    print("═"*62)

    train_loader, test_loader = get_data(batch_size=100)
    criterion = nn.CrossEntropyLoss()

    # 3×3 grid matching Table 2 columns (rho) and rows (eps)
    rhos    = [0.90, 0.95, 0.99]
    epsilons = [1e-2, 1e-4, 1e-6]

    ablation_results = {}
    ablation_table   = {}   # {(rho, eps): final_error}

    for rho in rhos:
        for eps in epsilons:
            label = f"ρ={rho}, ε={eps:.0e}"
            torch.manual_seed(42)
            model = MLP(activation="relu")
            opt   = AdadeltaScratch(model.parameters(), rho=rho, epsilon=eps)
            errs  = []
            for _ in range(epochs):
                train_epoch(model, opt, train_loader, criterion)
                _, acc = evaluate(model, test_loader, criterion)
                errs.append(100.0 - acc)
            ablation_results[label] = {"errors": errs, "rho": rho, "eps": eps}
            ablation_table[(rho, eps)] = errs[-1]
            marker = " ← paper default" if rho == 0.95 and eps == 1e-6 else ""
            print(f"  ρ={rho}  ε={eps:.0e}  → final err={errs[-1]:.2f}%{marker}")

    # Print Table 2 replica
    print(f"\n  Table 2 replica — test error after {epochs} epochs:")
    header = "        " + "".join(f"  ρ={r}" for r in rhos)
    print(f"  {header}")
    print("  " + "-"*(len(header)+2))
    for eps in epsilons:
        row = f"  ε={eps:.0e}  " + "  ".join(
            f"{ablation_table[(r, eps)]:6.2f}%" for r in rhos)
        print(row)

    return ablation_results


# ════════════════════════════════════════════════════════════
#  SECTION 8 — EXPERIMENT 3: Custom vs PyTorch built-in
# ════════════════════════════════════════════════════════════

def experiment_builtin_comparison(epochs: int = 50):
    """
    Meaningful comparison of our scratch ADADELTA vs torch.optim.Adadelta.

    WHY THE FORMULAS DIFFER
    ───────────────────────
    The paper (Zeiler 2012) defines the update as (Eq. 14):
        Δx_t = −(RMS[Δx]_{t-1} / RMS[g]_t) · g_t          ← no η at all

    PyTorch's implementation adds a scaling factor lr (default = 1.0):
        param += −lr · (RMS[Δx]_{t-1} / RMS[g]_t) · g_t   ← extra lr term
        (source: torch/optim/adadelta.py, line: param.add_(delta, alpha=-lr))

    With lr=1.0 both formulas are numerically identical — that is why a naive
    comparison shows matching curves. To produce a *meaningful* comparison we
    run PyTorch at three different lr values (0.5, 1.0, 2.0) and show:

      • lr=1.0  → matches our paper-faithful scratch (correctness baseline)
      • lr=0.5  → slower convergence (under-scaled updates)
      • lr=2.0  → faster early descent but less stable (over-scaled updates)

    This demonstrates both (a) our implementation is correct, and
    (b) PyTorch's extra lr parameter changes convergence behaviour, which the
    paper's authors deliberately avoided by eliminating η from the formula.

    KEY INSIGHT: The paper eliminates η to achieve unit-correct updates.
    PyTorch re-introduces it as an optional global scale — useful for fine-tuning
    but defeats the self-scaling guarantee when lr ≠ 1.
    """
    print("\n" + "═"*62)
    print("  EXPERIMENT 3 — Custom vs PyTorch built-in ADADELTA")
    print("  (showing effect of PyTorch's extra lr parameter)")
    print("═"*62)
    print("""
  Formula comparison:
    Paper / our scratch : Δx = −(RMS[Δx]/RMS[g]) · g        [no lr]
    PyTorch built-in    : Δx = −lr · (RMS[Δx]/RMS[g]) · g   [lr defaults to 1.0]

  With lr=1.0 both are identical. We sweep lr ∈ {0.5, 1.0, 2.0} to show
  how the extra scale factor changes convergence.
    """)

    train_loader, test_loader = get_data(batch_size=100)
    criterion = nn.CrossEntropyLoss()

    # ── Run all variants ─────────────────────────────────────
    configs = [
        # (label, optimizer factory, color_key, linestyle)
        ("Scratch — paper (no lr)",   lambda p: AdadeltaScratch(p, rho=0.95, epsilon=1e-6),                              "Custom ADADELTA (ours)", "-"),
        ("PyTorch lr=0.5 (under)",    lambda p: torch.optim.Adadelta(p, lr=0.5, rho=0.95, eps=1e-6),                     "PyTorch lr=0.5",         "-."),
        ("PyTorch lr=1.0 (≡ paper)",  lambda p: torch.optim.Adadelta(p, lr=1.0, rho=0.95, eps=1e-6),                     "PyTorch lr=1.0",         "--"),
        ("PyTorch lr=2.0 (over)",     lambda p: torch.optim.Adadelta(p, lr=2.0, rho=0.95, eps=1e-6),                     "PyTorch lr=2.0",         ":"),
    ]

    comparison = {}
    for label, opt_fn, color_key, ls in configs:
        torch.manual_seed(42)
        model = MLP(activation="relu")
        opt   = opt_fn(model.parameters())

        losses, errors = [], []
        t0 = time.time()
        for _ in range(epochs):
            tl, _   = train_epoch(model, opt, train_loader, criterion)
            _,  acc = evaluate(model, test_loader, criterion)
            losses.append(tl)
            errors.append(100.0 - acc)

        elapsed = time.time() - t0
        comparison[label] = {
            "loss":      losses,
            "error":     errors,
            "time_s":    elapsed,
            "color_key": color_key,
            "ls":        ls,
        }
        print(f"  {label:<35}  final_err={errors[-1]:.2f}%  ({elapsed:.1f}s)")

    # ── Correctness check: scratch must match PyTorch lr=1.0 ─
    scratch_err = comparison["Scratch — paper (no lr)"]["error"][-1]
    match_err   = comparison["PyTorch lr=1.0 (≡ paper)"]["error"][-1]
    gap = abs(scratch_err - match_err)
    print(f"\n  Correctness check  |scratch − PyTorch lr=1.0| = {gap:.3f}%  "
          + ("✓ implementations match" if gap < 0.5 else "⚠ mismatch — check code"))

    # ── Convergence summary table ─────────────────────────────
    print(f"\n  {'Variant':<35} {'Ep5':>6} {'Ep20':>6} {'Ep50':>6}")
    print("  " + "─"*53)
    for label, d in comparison.items():
        e = d["error"]
        print(f"  {label:<35} {e[4]:>5.2f}%  {e[19]:>5.2f}%  {e[-1]:>5.2f}%")

    return comparison


# ════════════════════════════════════════════════════════════
#  SECTION 9 — EXPERIMENT 4: Sensitivity table (replicates Table 1)
#  Shows other optimizers require careful LR tuning; ADADELTA does not.
# ════════════════════════════════════════════════════════════

def experiment_sensitivity(epochs: int = 6):
    """
    Sweeps learning rates for SGD / Momentum / ADAGRAD.
    Replicates Table 1 of the paper (error after 6 epochs across LRs).

    Demonstrates ADADELTA's key advantage: works well across HPs
    while others diverge or stall.
    """
    print("\n" + "═"*62)
    print("  EXPERIMENT 4 — HP Sensitivity Table  (replicates Table 1)")
    print(f"  Error after {epochs} epochs across learning rates")
    print("═"*62)

    train_loader, test_loader = get_data(batch_size=100)
    criterion = nn.CrossEntropyLoss()

    lrs     = [1e0, 1e-1, 1e-2, 1e-3, 1e-4]
    methods = {
        "SGD":      lambda p, lr: SGDScratch(p,      lr=lr),
        "Momentum": lambda p, lr: MomentumScratch(p, lr=lr, momentum=0.9),
        "ADAGRAD":  lambda p, lr: AdagradScratch(p,  lr=lr, epsilon=1e-6),
    }

    table = {m: {} for m in methods}
    for name, fn in methods.items():
        for lr in lrs:
            torch.manual_seed(42)
            model = MLP(activation="relu")
            opt   = fn(model.parameters(), lr)
            try:
                for _ in range(epochs):
                    train_epoch(model, opt, train_loader, criterion)
            except Exception:
                pass
            _, acc         = evaluate(model, test_loader, criterion)
            table[name][lr] = 100.0 - acc

    # ADADELTA (no LR needed)
    torch.manual_seed(42)
    model_ada = MLP(activation="relu")
    opt_ada   = AdadeltaScratch(model_ada.parameters(), rho=0.95, epsilon=1e-6)
    for _ in range(epochs):
        train_epoch(model_ada, opt_ada, train_loader, criterion)
    _, ada_acc   = evaluate(model_ada, test_loader, criterion)
    ada_err      = 100.0 - ada_acc

    # Print table
    col_names = list(methods.keys())
    print(f"\n  {'η':<10}" + "".join(f"{n:>14}" for n in col_names))
    print("  " + "─"*52)
    for lr in lrs:
        row = f"  {lr:<10}"
        for name in col_names:
            val = table[name][lr]
            row += f"{val:>13.2f}%"
        print(row)
    print(f"\n  ADADELTA (ρ=0.95, ε=1e-6) — no η needed: {ada_err:.2f}%")

    return table, ada_err


# ════════════════════════════════════════════════════════════
#  SECTION 10 — EFFECTIVE LEARNING RATE TRACKING
#  Replicates Fig. 2 behavior (step sizes per layer)
# ════════════════════════════════════════════════════════════

def track_effective_lr(epochs: int = 25, log_every: int = 60):
    """
    Track per-layer effective learning rates (RMS[Δx]/RMS[g]) and
    actual parameter updates throughout training.
    Replicates the analysis in Figure 2 of the paper.
    """
    print("\n" + "═"*62)
    print("  EXPERIMENT 5 — Effective Learning Rates (Fig. 2 replica)")
    print("═"*62)

    train_loader, _ = get_data(batch_size=100)
    criterion       = nn.CrossEntropyLoss()
    torch.manual_seed(42)

    model = MLP(activation="tanh")   # paper uses tanh for Fig. 2
    rho, eps = 0.95, 1e-6
    E_g2  = [torch.zeros_like(p.data) for p in model.parameters()]
    E_dx2 = [torch.zeros_like(p.data) for p in model.parameters()]

    # We want W1, W2, W3 (weight matrices only, not biases)
    weight_indices = [i for i, (n, _) in enumerate(model.named_parameters())
                      if "weight" in n]

    step_sizes_all  = {wi: [] for wi in weight_indices}  # η_eff per layer
    param_updates_all = {wi: [] for wi in weight_indices}

    batch_count = 0
    params = list(model.parameters())

    for epoch in range(epochs):
        model.train()
        for X, y in train_loader:
            # Manual forward/backward
            for p in params:
                if p.grad is not None:
                    p.grad.detach_(); p.grad.zero_()

            out  = model(X)
            loss = criterion(out, y)
            loss.backward()

            for i, p in enumerate(params):
                if p.grad is None:
                    continue
                g = p.grad.data
                E_g2[i]  = rho * E_g2[i]  + (1 - rho) * g.pow(2)
                RMS_g    = (E_g2[i]  + eps).sqrt()
                RMS_dx   = (E_dx2[i] + eps).sqrt()
                delta_x  = -(RMS_dx / RMS_g) * g
                E_dx2[i] = rho * E_dx2[i] + (1 - rho) * delta_x.pow(2)
                p.data.add_(delta_x)

                # Record 10 random dims for weight matrices every log_every batches
                if i in weight_indices and batch_count % log_every == 0:
                    flat_eta = (RMS_dx / RMS_g).detach().cpu().numpy().flatten()
                    flat_dx  = delta_x.detach().cpu().numpy().flatten()
                    # pick 10 fixed dims
                    idx = np.linspace(0, len(flat_eta)-1, 10, dtype=int)
                    step_sizes_all[i].append(flat_eta[idx])
                    param_updates_all[i].append(flat_dx[idx])

            batch_count += 1

    print(f"  Tracked {batch_count} batches across {epochs} epochs.")
    return step_sizes_all, param_updates_all, weight_indices


# ════════════════════════════════════════════════════════════
#  SECTION 11 — PLOTTING  (all 6 figures)
# ════════════════════════════════════════════════════════════

# ── colour palette ─────────────────────────────────────────
BG    = "#0d1117"
PANEL = "#161b22"
GRID  = "#21262d"
SPINE = "#30363d"
TXT   = "#f0f6fc"
SUB   = "#8b949e"
MUT   = "#484f58"

C = {
    "SGD":                    "#f87171",   # red
    "Momentum":               "#4ade80",   # green
    "ADAGRAD":                "#60a5fa",   # blue
    "ADADELTA":               "#c084fc",   # purple
    "Custom ADADELTA (ours)": "#c084fc",   # purple  — paper faithful (no lr)
    "PyTorch lr=0.5":         "#fb923c",   # orange  — under-scaled
    "PyTorch lr=1.0":         "#2dd4bf",   # teal    — matches paper exactly
    "PyTorch lr=2.0":         "#f43f5e",   # rose    — over-scaled
}

LINESTYLE = {
    "SGD":      "-",
    "Momentum": "--",
    "ADAGRAD":  "-.",
    "ADADELTA": "-",
}


def _ax(ax, title, xlabel, ylabel, legend=True):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=TXT, fontsize=11, fontweight="bold", pad=9)
    ax.set_xlabel(xlabel, color=SUB, fontsize=9)
    ax.set_ylabel(ylabel, color=SUB, fontsize=9)
    ax.tick_params(colors=SUB, labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor(SPINE)
    ax.grid(True, color=GRID, linewidth=0.6, linestyle="--", alpha=0.9)
    if legend:
        ax.legend(facecolor=PANEL, edgecolor=SPINE, labelcolor=TXT,
                  fontsize=8, framealpha=0.85)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))


def make_all_plots(results, ablation_results, comparison,
                   step_sizes, param_updates, weight_indices):
    """Generate and save a comprehensive 3×3 figure panel."""

    fig = plt.figure(figsize=(21, 18), facecolor=BG)
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.50, wspace=0.38)

    epochs_main = len(next(iter(results.values()))["train_loss"])

    # ── (0,0) Test Error vs Epoch — Fig. 1 replica ───────────────────────────
    ax00 = fig.add_subplot(gs[0, 0])
    for name, data in results.items():
        ax00.plot(range(1, epochs_main+1), data["test_error"],
                  color=C[name], linestyle=LINESTYLE[name],
                  label=name, linewidth=2.0)
    _ax(ax00, "Test Error vs Epoch  (Fig. 1 replica)", "Epoch", "Test Error %")
    ax00.set_ylim(bottom=0)

    # ── (0,1) Training Loss vs Epoch ─────────────────────────────────────────
    ax01 = fig.add_subplot(gs[0, 1])
    for name, data in results.items():
        ax01.plot(range(1, epochs_main+1), data["train_loss"],
                  color=C[name], linestyle=LINESTYLE[name],
                  label=name, linewidth=2.0)
    _ax(ax01, "Training Loss vs Epoch", "Epoch", "Cross-Entropy Loss")

    # ── (0,2) Convergence speed: epochs to reach threshold error ─────────────
    ax02 = fig.add_subplot(gs[0, 2])
    threshold = 5.0   # % error
    for name, data in results.items():
        errs = data["test_error"]
        # first epoch where error drops below threshold
        first = next((i+1 for i, e in enumerate(errs) if e < threshold),
                     epochs_main + 1)
        ax02.bar(name, first, color=C[name], edgecolor=SPINE, width=0.6)
        ax02.text(name, first + 0.3, str(first) if first <= epochs_main else "N/A",
                  ha="center", va="bottom", color=TXT, fontsize=9)
    ax02.set_facecolor(PANEL)
    ax02.set_title(f"Epochs to Reach <{threshold:.0f}% Test Error",
                   color=TXT, fontsize=11, fontweight="bold", pad=9)
    ax02.set_ylabel("Epochs", color=SUB, fontsize=9)
    ax02.tick_params(colors=SUB, labelsize=9)
    for sp in ax02.spines.values(): sp.set_edgecolor(SPINE)
    ax02.grid(True, axis="y", color=GRID, linewidth=0.6, linestyle="--")
    ax02.set_ylim(0, epochs_main + 5)

    # ── (1,0) Ablation: effect of ρ (ε=1e-6 fixed) ───────────────────────────
    ax10 = fig.add_subplot(gs[1, 0])
    rho_colors = {0.90: "#f87171", 0.95: "#4ade80", 0.99: "#60a5fa"}
    rho_lines  = {0.90: "-",       0.95: "--",      0.99: "-."}
    seen_rho   = set()
    for label, data in ablation_results.items():
        if abs(data["eps"] - 1e-6) < 1e-12:
            r = data["rho"]
            ax10.plot(range(1, len(data["errors"])+1), data["errors"],
                      color=rho_colors[r], linestyle=rho_lines[r],
                      linewidth=2.0,
                      label=f"ρ={r}" if r not in seen_rho else "")
            seen_rho.add(r)
    _ax(ax10, "Ablation: Effect of ρ  (ε=1e-6)", "Epoch", "Test Error %")

    # ── (1,1) Ablation: effect of ε (ρ=0.95 fixed) ───────────────────────────
    ax11 = fig.add_subplot(gs[1, 1])
    eps_colors = {1e-2: "#f87171", 1e-4: "#fb923c", 1e-6: "#4ade80"}
    eps_lines  = {1e-2: "-",       1e-4: "--",      1e-6: "-."}
    seen_eps   = set()
    for label, data in ablation_results.items():
        if abs(data["rho"] - 0.95) < 1e-6:
            e = data["eps"]
            ax11.plot(range(1, len(data["errors"])+1), data["errors"],
                      color=eps_colors.get(e, "#fff"),
                      linestyle=eps_lines.get(e, "-"),
                      linewidth=2.0,
                      label=f"ε={e:.0e}" if e not in seen_eps else "")
            seen_eps.add(e)
    _ax(ax11, "Ablation: Effect of ε  (ρ=0.95)", "Epoch", "Test Error %")

    # ── (1,2) Heatmap of ablation final errors ───────────────────────────────
    ax12 = fig.add_subplot(gs[1, 2])
    rhos_abl = [0.90, 0.95, 0.99]
    epss_abl = [1e-2, 1e-4, 1e-6]
    heat_data = np.array([
        [ablation_results[f"ρ={r}, ε={e:.0e}"]["errors"][-1]
         for r in rhos_abl]
        for e in epss_abl
    ])
    im = ax12.imshow(heat_data, cmap="RdYlGn_r", aspect="auto",
                     vmin=heat_data.min()-0.1, vmax=heat_data.max()+0.1)
    for i in range(len(epss_abl)):
        for j in range(len(rhos_abl)):
            ax12.text(j, i, f"{heat_data[i,j]:.2f}%",
                      ha="center", va="center",
                      color="black", fontsize=9, fontweight="bold")
    ax12.set_xticks(range(len(rhos_abl)))
    ax12.set_xticklabels([f"ρ={r}" for r in rhos_abl], color=TXT, fontsize=9)
    ax12.set_yticks(range(len(epss_abl)))
    ax12.set_yticklabels([f"ε={e:.0e}" for e in epss_abl], color=TXT, fontsize=9)
    ax12.set_title("Ablation Heatmap — Final Test Error %",
                   color=TXT, fontsize=11, fontweight="bold", pad=9)
    ax12.set_facecolor(PANEL)
    plt.colorbar(im, ax=ax12).ax.tick_params(colors=SUB, labelsize=8)

    # ── (2,0) Comparison: Training Loss (all 4 variants) ─────────────────────
    ax20 = fig.add_subplot(gs[2, 0])
    for label, data in comparison.items():
        ax20.plot(range(1, len(data["loss"])+1), data["loss"],
                  color=C[data["color_key"]], linestyle=data["ls"],
                  label=label, linewidth=2.2)
    _ax(ax20, "Scratch vs PyTorch (lr sweep): Loss", "Epoch", "Cross-Entropy Loss")

    # ── (2,1) Comparison: Test Error (all 4 variants) ────────────────────────
    ax21 = fig.add_subplot(gs[2, 1])
    for label, data in comparison.items():
        ax21.plot(range(1, len(data["error"])+1), data["error"],
                  color=C[data["color_key"]], linestyle=data["ls"],
                  label=label, linewidth=2.2)
    # Annotate that lr=1.0 overlaps scratch
    ax21.annotate("lr=1.0 overlaps\npaper scratch ✓",
                  xy=(25, comparison["PyTorch lr=1.0 (≡ paper)"]["error"][24]),
                  xytext=(30, comparison["PyTorch lr=1.0 (≡ paper)"]["error"][24] + 1.5),
                  color="#2dd4bf", fontsize=7.5,
                  arrowprops=dict(arrowstyle="->", color="#2dd4bf", lw=1.0))
    _ax(ax21, "Scratch vs PyTorch (lr sweep): Test Error", "Epoch", "Test Error %")

    # ── (2,2) Effective learning rates (Fig. 2 replica) ───────────────────────
    ax22 = fig.add_subplot(gs[2, 2])
    layer_colors = ["#f87171", "#4ade80", "#60a5fa"]
    layer_labels = ["Layer 1 (W1)", "Layer 2 (W2)", "Layer 3 (W3)"]
    for k, wi in enumerate(weight_indices):
        if wi not in step_sizes or not step_sizes[wi]:
            continue
        data_mat = np.array(step_sizes[wi])          # shape: (steps, 10)
        mean_eta = data_mat.mean(axis=1)
        std_eta  = data_mat.std(axis=1)
        xs = np.arange(len(mean_eta))
        ax22.plot(xs, mean_eta, color=layer_colors[k],
                  label=layer_labels[k], linewidth=2.0)
        ax22.fill_between(xs, mean_eta - std_eta, mean_eta + std_eta,
                          alpha=0.18, color=layer_colors[k])
    _ax(ax22, "Effective Learning Rates per Layer (Fig. 2)",
        "Batch checkpoint", "Effective LR (RMS[Δx]/RMS[g])")
    ax22.set_ylim(bottom=0)

    # ── Supertitle ─────────────────────────────────────────────────────────────
    fig.suptitle(
        "ADADELTA: An Adaptive Learning Rate Method  —  CS560 Complete Analysis",
        color=TXT, fontsize=14, fontweight="bold", y=0.995)

    out_path = "/mnt/user-data/outputs/adadelta_results.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"\n  ✓ Plot saved → {out_path}")


# ════════════════════════════════════════════════════════════
#  SECTION 12 — THEORETICAL GUARANTEES (printed summary)
# ════════════════════════════════════════════════════════════

THEORY = """
╔══════════════════════════════════════════════════════════════╗
║   THEORETICAL GUARANTEES OF ADADELTA  (Zeiler 2012)         ║
╚══════════════════════════════════════════════════════════════╝

1. MAIN THEOREM / GUARANTEE
   ─────────────────────────
   ADADELTA provably fixes both failure modes of ADAGRAD:

   (a) Monotonic LR decay  — ADAGRAD's denominator Σg_τ² grows unboundedly
       → learning rate → 0 and training stalls.
       Fix: replace cumulative sum with exponential moving average (Eq. 8).
           E[g²]_t = ρ·E[g²]_{t-1} + (1−ρ)·g_t²
       The denominator is now bounded for any ρ < 1, ensuring the effective
       LR remains positive throughout training.

   (b) Sensitivity to global η — SGD/ADAGRAD need η set to the right order
       of magnitude; too large → diverge, too small → slow.
       Fix: unit-correct update (Eq. 14) eliminates η entirely.

2. UNIT CORRECTNESS THEOREM  (Eqs. 11-13)
   ─────────────────────────────────────────
   For a unitless cost f(x), gradient units are:
       units(g) = ∂f/∂x  =  1 / units(x)      ← WRONG for updates

   Newton's method is dimensionally correct:
       Δx = H⁻¹g  ⟹  units(Δx) = (∂f/∂x)/(∂²f/∂x²) = units(x)

   Rearranging Newton:
       1/(∂²f/∂x²)  =  Δx / (∂f/∂x)
                     ≈  RMS[Δx]_{t-1} / RMS[g]_t     (approximation)

   Substituting into gradient descent:
       Δx_t = −(RMS[Δx]_{t-1} / RMS[g]_t) · g_t     (Eq. 14) ← CORRECT units

3. KEY ASSUMPTIONS
   ─────────────────
   (a) Diagonal curvature: H ≈ diag(H), so second derivatives decouple.
   (b) Local smoothness: curvature changes slowly; Δx_t ≈ Δx_{t-1} for
       the purpose of the numerator RMS approximation.
   (c) Approximate stationarity within the decay window ρ.

4. ROBUSTNESS TO GRADIENT SPIKES
   ────────────────────────────────
   RMS[Δx]_{t-1} lags behind RMS[g]_t by exactly 1 step.
   A sudden large gradient immediately increases RMS[g]_t (denominator),
   which reduces Δx_t, BEFORE RMS[Δx]_{t-1} (numerator) can react.
   → Implicit gradient clipping with no extra hyperparameter.

5. IMPLICIT ANNEALING
   ─────────────────────
   Near convergence: g_t → 0, Δx_t → 0.
   Then ε dominates both numerator and denominator RMS:
       RMS[Δx]/RMS[g] → √ε/√ε = 1
   So Δx_t = −1 · g_t, and since g_t → 0, updates vanish smoothly.
   This mimics an annealing schedule without any explicit decay rule.

6. KEY PROOF SKETCH
   ───────────────────
   Starting from Newton's update  Δx = g / (∂²f/∂x²):
     (i)  Rearrange:  1/(∂²f/∂x²) = Δx / (∂f/∂x)
     (ii) Approximate ∂f/∂x with the running RMS of gradients (bounded,
          unlike ADAGRAD's cumulative sum).
     (iii) Approximate Δx with the running RMS of past updates
          (introduces the beneficial 1-step lag).
     (iv) Result: a first-order method with approximate second-order
          unit correction, costing exactly 1 gradient evaluation per step.
"""

# ════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(THEORY)

    # Experiment 1 — Fig. 1 replica
    results          = experiment_main(epochs=50)

    # Experiment 2 — Table 2 replica (ablation)
    ablation_results = experiment_ablation(epochs=20)

    # Experiment 3 — Custom vs built-in
    comparison       = experiment_builtin_comparison(epochs=50)

    # Experiment 4 — Table 1 replica (LR sensitivity)
    experiment_sensitivity(epochs=6)

    # Experiment 5 — Effective LR tracking (Fig. 2 replica)
    step_sizes, param_updates, weight_indices = track_effective_lr(epochs=25)

    # ── Final summary ────────────────────────────────────────
    print("\n" + "═"*62)
    print("  FINAL SUMMARY")
    print("═"*62)
    print(f"\n  {'Method':<15}  {'Final Test Error':>18}  {'Time (s)':>10}")
    print("  " + "─"*47)
    for name, data in results.items():
        print(f"  {name:<15}  {data['test_error'][-1]:>17.2f}%  "
              f"{data['time_s']:>9.1f}s")

    # Correctness summary: scratch must match lr=1.0
    scratch_err = comparison["Scratch — paper (no lr)"]["error"][-1]
    match_err   = comparison["PyTorch lr=1.0 (≡ paper)"]["error"][-1]
    over_err    = comparison["PyTorch lr=2.0 (over)"]["error"][-1]
    under_err   = comparison["PyTorch lr=0.5 (under)"]["error"][-1]
    print(f"\n  Implementation correctness (|scratch − PyTorch lr=1.0|): "
          f"{abs(scratch_err - match_err):.3f}%")
    print(f"  PyTorch lr effect:  lr=0.5 → {under_err:.2f}%  |  "
          f"lr=1.0 → {match_err:.2f}%  |  lr=2.0 → {over_err:.2f}%")

    # ── Plots ────────────────────────────────────────────────
    print("\n  Generating plots …")
    make_all_plots(results, ablation_results, comparison,
                   step_sizes, param_updates, weight_indices)

    print("\n  ✓ All done!\n")

# ────────────────────────────────────────────────────────────
# HOW TO RUN LOCALLY (with real MNIST):
#   1. Uncomment the MNIST block in get_data()
#   2. Comment out the sklearn block in get_data()
#   3. Run:
#        python3 -m venv venv
#        source venv/bin/activate          # Windows: venv\Scripts\activate
#        pip install torch torchvision scikit-learn numpy matplotlib
#        python3 adadelta_final.py