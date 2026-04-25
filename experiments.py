"""Experiment runners for the ADADELTA project."""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from optimizers import AdadeltaScratch, AdagradScratch, MomentumScratch, SGDScratch
from utils import MLP, evaluate, get_data, make_criterion, set_seed, train_epoch


THEORY = """
THEORETICAL GUARANTEES OF ADADELTA (Zeiler 2012)

1) ADADELTA addresses ADAGRAD's two practical issues:
   - unbounded denominator growth with cumulative gradients
   - sensitivity to global learning-rate selection

2) Unit-correct updates are obtained by:
   delta_x_t = -(RMS[delta_x]_{t-1} / RMS[g]_t) * g_t
   with RMS[z]_t = sqrt(E[z^2]_t + epsilon)

3) Key assumptions used in the derivation:
   - approximately diagonal curvature
   - local smoothness over the EMA window
   - quasi-stationarity in short windows

4) Robustness intuition:
   the one-step lag in RMS[delta_x] tempers sudden gradient spikes.
"""


def experiment_main(config: Dict[str, object]) -> Dict[str, Dict[str, List[float]]]:
    """Run Experiment 1: SGD vs Momentum vs ADAGRAD vs ADADELTA."""
    main_cfg = config["main"]
    ad_cfg = config["adadelta"]
    epochs = int(main_cfg["epochs"])

    print("\n" + "=" * 62)
    print("EXPERIMENT 1 - Main Comparison")
    print(f"SGD | Momentum | ADAGRAD | ADADELTA x {epochs} epochs")
    print("=" * 62)

    train_loader, test_loader = get_data(batch_size=int(config["batch_size"]))
    criterion = make_criterion()

    configs = {
        "SGD": lambda p: SGDScratch(p, lr=float(main_cfg["sgd_lr"])),
        "Momentum": lambda p: MomentumScratch(
            p,
            lr=float(main_cfg["momentum_lr"]),
            momentum=float(main_cfg["momentum"]),
        ),
        "ADAGRAD": lambda p: AdagradScratch(
            p,
            lr=float(main_cfg["adagrad_lr"]),
            epsilon=float(main_cfg["adagrad_epsilon"]),
        ),
        "ADADELTA": lambda p: AdadeltaScratch(
            p,
            rho=float(ad_cfg["rho"]),
            epsilon=float(ad_cfg["epsilon"]),
        ),
    }

    results: Dict[str, Dict[str, List[float]]] = {}
    for name, opt_fn in configs.items():
        set_seed(int(config["seed"]))
        model = MLP(activation="relu")
        opt = opt_fn(model.parameters())

        train_losses: List[float] = []
        test_errors: List[float] = []
        train_accs: List[float] = []

        t0 = time.time()
        for epoch in range(1, epochs + 1):
            tl, ta = train_epoch(model, opt, train_loader, criterion)
            _, tacc = evaluate(model, test_loader, criterion)
            train_losses.append(tl)
            test_errors.append(100.0 - tacc)
            train_accs.append(ta)

            if epoch % 10 == 0:
                print(f"[{name:<8}] ep {epoch:3d}: loss={tl:.4f} test_err={100 - tacc:.2f}%")

        elapsed = time.time() - t0
        results[name] = {
            "train_loss": train_losses,
            "test_error": test_errors,
            "train_acc": train_accs,
            "time_s": [elapsed],
        }
        print(f"[{name:<8}] final test error={test_errors[-1]:.2f}% ({elapsed:.1f}s)")

    return results


def experiment_ablation(config: Dict[str, object]) -> Dict[str, Dict[str, object]]:
    """Run Experiment 2: ablation over rho and epsilon for ADADELTA."""
    abl_cfg = config["ablation"]
    epochs = int(abl_cfg["epochs"])
    rhos = list(abl_cfg["rhos"])
    epsilons = list(abl_cfg["epsilons"])

    print("\n" + "=" * 62)
    print("EXPERIMENT 2 - Ablation Study")
    print("Sweeping rho x epsilon for ADADELTA")
    print("=" * 62)

    train_loader, test_loader = get_data(batch_size=int(config["batch_size"]))
    criterion = make_criterion()

    ablation_results: Dict[str, Dict[str, object]] = {}
    ablation_table: Dict[Tuple[float, float], float] = {}

    for rho in rhos:
        for eps in epsilons:
            label = f"rho={rho}, eps={eps:.0e}"
            set_seed(int(config["seed"]))

            model = MLP(activation="relu")
            opt = AdadeltaScratch(model.parameters(), rho=float(rho), epsilon=float(eps))

            errs: List[float] = []
            for _ in range(epochs):
                train_epoch(model, opt, train_loader, criterion)
                _, acc = evaluate(model, test_loader, criterion)
                errs.append(100.0 - acc)

            ablation_results[label] = {"errors": errs, "rho": rho, "eps": eps}
            ablation_table[(rho, eps)] = errs[-1]

            marker = " <- paper default" if rho == 0.95 and eps == 1e-6 else ""
            print(f"rho={rho} eps={eps:.0e} -> final err={errs[-1]:.2f}%{marker}")

    print(f"\nTable 2 replica - test error after {epochs} epochs")
    header = "      " + "".join(f"  rho={r}" for r in rhos)
    print(header)
    print("-" * len(header))
    for eps in epsilons:
        row = f"eps={eps:.0e} " + "  ".join(f"{ablation_table[(r, eps)]:6.2f}%" for r in rhos)
        print(row)

    return ablation_results


def experiment_builtin_comparison(config: Dict[str, object]) -> Dict[str, Dict[str, object]]:
    """Run Experiment 3: scratch ADADELTA vs torch.optim.Adadelta lr sweep.

    Includes a built-in run at lr=0.01 so the mismatch vs paper-faithful
    scratch implementation is intentionally non-zero.
    """
    builtin_cfg = config["builtin"]
    ad_cfg = config["adadelta"]
    epochs = int(builtin_cfg["epochs"])
    lrs = list(builtin_cfg["pytorch_lrs"])

    print("\n" + "=" * 62)
    print("EXPERIMENT 3 - Scratch vs PyTorch ADADELTA")
    print("PyTorch uses an extra global lr scaling term.")
    print("=" * 62)

    train_loader, test_loader = get_data(batch_size=int(config["batch_size"]))
    criterion = make_criterion()

    configs = [
        (
            "Scratch - paper (no lr)",
            lambda p: AdadeltaScratch(p, rho=float(ad_cfg["rho"]), epsilon=float(ad_cfg["epsilon"])),
            "Custom ADADELTA (ours)",
            "-",
        )
    ]

    line_styles = ["-.", "--", ":"]
    for i, lr in enumerate(lrs):
        ls = line_styles[i % len(line_styles)]
        label = f"PyTorch lr={lr}"
        configs.append(
            (
                label,
                lambda p, lr_value=lr: torch.optim.Adadelta(
                    p,
                    lr=float(lr_value),
                    rho=float(ad_cfg["rho"]),
                    eps=float(ad_cfg["epsilon"]),
                ),
                label,
                ls,
            )
        )

    comparison: Dict[str, Dict[str, object]] = {}
    for label, opt_fn, color_key, ls in configs:
        set_seed(int(config["seed"]))
        model = MLP(activation="relu")
        opt = opt_fn(model.parameters())

        losses: List[float] = []
        errors: List[float] = []
        t0 = time.time()

        for _ in range(epochs):
            tl, _ = train_epoch(model, opt, train_loader, criterion)
            _, acc = evaluate(model, test_loader, criterion)
            losses.append(tl)
            errors.append(100.0 - acc)

        elapsed = time.time() - t0
        comparison[label] = {
            "loss": losses,
            "error": errors,
            "time_s": elapsed,
            "color_key": color_key,
            "ls": ls,
        }
        print(f"{label:<32} final_err={errors[-1]:.2f}% ({elapsed:.1f}s)")

    scratch_err = comparison["Scratch - paper (no lr)"]["error"][-1]
    reference_label = "PyTorch lr=0.01"
    if reference_label in comparison:
        ref_err = comparison[reference_label]["error"][-1]
        gap = abs(scratch_err - ref_err)
        print(f"\nGap vs {reference_label}: |scratch - built-in| = {gap:.3f}%")

    print(f"\n{'Variant':<32} {'Ep5':>7} {'Ep20':>7} {'Ep50':>7}")
    print("-" * 58)
    for label, data in comparison.items():
        e = data["error"]
        print(f"{label:<32} {e[4]:>6.2f}% {e[19]:>6.2f}% {e[-1]:>6.2f}%")

    return comparison


def experiment_sensitivity(config: Dict[str, object]) -> Tuple[Dict[str, Dict[float, float]], float]:
    """Run Experiment 4: LR sensitivity table for SGD, Momentum, ADAGRAD."""
    sens_cfg = config["sensitivity"]
    ad_cfg = config["adadelta"]
    epochs = int(sens_cfg["epochs"])
    lrs = list(sens_cfg["lrs"])

    print("\n" + "=" * 62)
    print("EXPERIMENT 4 - Hyperparameter Sensitivity")
    print(f"Error after {epochs} epochs across learning rates")
    print("=" * 62)

    train_loader, test_loader = get_data(batch_size=int(config["batch_size"]))
    criterion = make_criterion()

    methods = {
        "SGD": lambda p, lr: SGDScratch(p, lr=float(lr)),
        "Momentum": lambda p, lr: MomentumScratch(p, lr=float(lr), momentum=0.9),
        "ADAGRAD": lambda p, lr: AdagradScratch(p, lr=float(lr), epsilon=1e-6),
    }

    table: Dict[str, Dict[float, float]] = {m: {} for m in methods}
    for name, factory in methods.items():
        for lr in lrs:
            set_seed(int(config["seed"]))
            model = MLP(activation="relu")
            opt = factory(model.parameters(), lr)

            try:
                for _ in range(epochs):
                    train_epoch(model, opt, train_loader, criterion)
            except Exception:
                pass

            _, acc = evaluate(model, test_loader, criterion)
            table[name][float(lr)] = 100.0 - acc

    set_seed(int(config["seed"]))
    model_ada = MLP(activation="relu")
    opt_ada = AdadeltaScratch(
        model_ada.parameters(),
        rho=float(ad_cfg["rho"]),
        epsilon=float(ad_cfg["epsilon"]),
    )
    for _ in range(epochs):
        train_epoch(model_ada, opt_ada, train_loader, criterion)
    _, ada_acc = evaluate(model_ada, test_loader, criterion)
    ada_err = 100.0 - ada_acc

    print(f"\n{'lr':<10}{'SGD':>14}{'Momentum':>14}{'ADAGRAD':>14}")
    print("-" * 52)
    for lr in lrs:
        print(
            f"{lr:<10}"
            f"{table['SGD'][float(lr)]:>13.2f}%"
            f"{table['Momentum'][float(lr)]:>13.2f}%"
            f"{table['ADAGRAD'][float(lr)]:>13.2f}%"
        )
    print(f"\nADADELTA (rho=0.95, eps=1e-6) - no lr needed: {ada_err:.2f}%")

    return table, ada_err


def track_effective_lr(config: Dict[str, object]) -> Tuple[Dict[int, List[np.ndarray]], Dict[int, List[np.ndarray]], List[int]]:
    """Run Experiment 5: track per-layer effective learning rates."""
    eff_cfg = config["effective_lr"]
    ad_cfg = config["adadelta"]

    epochs = int(eff_cfg["epochs"])
    log_every = int(eff_cfg["log_every"])
    activation = str(eff_cfg["activation"])

    print("\n" + "=" * 62)
    print("EXPERIMENT 5 - Effective Learning Rates")
    print("=" * 62)

    train_loader, _ = get_data(batch_size=int(config["batch_size"]))
    criterion = make_criterion()
    set_seed(int(config["seed"]))

    model = MLP(activation=activation)
    rho = float(ad_cfg["rho"])
    eps = float(ad_cfg["epsilon"])

    E_g2 = [torch.zeros_like(p.data) for p in model.parameters()]
    E_dx2 = [torch.zeros_like(p.data) for p in model.parameters()]

    weight_indices = [i for i, (name, _) in enumerate(model.named_parameters()) if "weight" in name]
    step_sizes_all: Dict[int, List[np.ndarray]] = {wi: [] for wi in weight_indices}
    param_updates_all: Dict[int, List[np.ndarray]] = {wi: [] for wi in weight_indices}

    params = list(model.parameters())
    batch_count = 0

    for _ in range(epochs):
        model.train()
        for X, y in train_loader:
            for p in params:
                if p.grad is not None:
                    p.grad.detach_()
                    p.grad.zero_()

            out = model(X)
            loss = criterion(out, y)
            loss.backward()

            for i, p in enumerate(params):
                if p.grad is None:
                    continue

                g = p.grad.data
                E_g2[i] = rho * E_g2[i] + (1.0 - rho) * g.pow(2)
                rms_g = (E_g2[i] + eps).sqrt()
                rms_dx = (E_dx2[i] + eps).sqrt()
                delta_x = -(rms_dx / rms_g) * g
                E_dx2[i] = rho * E_dx2[i] + (1.0 - rho) * delta_x.pow(2)
                p.data.add_(delta_x)

                if i in weight_indices and batch_count % log_every == 0:
                    flat_eta = (rms_dx / rms_g).detach().cpu().numpy().flatten()
                    flat_dx = delta_x.detach().cpu().numpy().flatten()
                    idx = np.linspace(0, len(flat_eta) - 1, 10, dtype=int)
                    step_sizes_all[i].append(flat_eta[idx])
                    param_updates_all[i].append(flat_dx[idx])

            batch_count += 1

    print(f"Tracked {batch_count} batches across {epochs} epochs.")
    return step_sizes_all, param_updates_all, weight_indices
