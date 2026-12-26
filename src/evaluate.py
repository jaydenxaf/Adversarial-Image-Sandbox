import argparse
import json
import os

import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from keras.datasets import cifar10

from src.attacks import fast_gradient_sign_method, projected_gradient_descent

CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

EPSILONS = [0.0, 2 / 255, 8 / 255, 16 / 255]
EPS_LABELS = ["0", "2/255", "8/255", "16/255"]


def _generate_batch(attack_model, x_batch, y_batch, attack_name, eps, alpha, num_iter):
    if attack_name == "FGSM":
        return fast_gradient_sign_method(attack_model, x_batch, y_batch, epsilon=eps)
    if attack_name == "PGD":
        return projected_gradient_descent(
            attack_model, x_batch, y_batch, epsilon=eps, alpha=alpha, num_iter=num_iter
        )
    raise ValueError(f"Unsupported attack '{attack_name}'. Expected 'FGSM' or 'PGD'.")


def evaluate_batched(
    target_model,
    x_data,
    y_data,
    batch_size=128,
    attack_model=None,
    attack_name=None,
    eps=0.0,
    alpha=2 / 255,
    num_iter=10,
    seed=42,
):
    """Evaluate target_model accuracy in batches under clean, white-box, or transfer attacks."""
    source_model = target_model if attack_model is None else attack_model
    dataset = tf.data.Dataset.from_tensor_slices((x_data, y_data)).batch(batch_size)

    if attack_name == "PGD" and eps > 0.0:
        tf.random.set_seed(seed)

    correct = 0
    total = 0
    for x_batch, y_batch in dataset:
        if attack_name is None or eps == 0.0:
            x_in = x_batch
        else:
            x_in = _generate_batch(
                source_model, x_batch, y_batch, attack_name, eps, alpha, num_iter
            )

        probs = target_model(x_in, training=False).numpy()
        preds = np.argmax(probs, axis=1)
        labels = y_batch.numpy().flatten()
        correct += int(np.sum(preds == labels))
        total += len(labels)

    return correct / total


def save_accuracy_plot(white_box, epsilons, eps_labels, out_path):
    plt.switch_backend("Agg")
    x_vals = [eps * 255 for eps in epsilons]
    styles = [
        ("Baseline VGG", "FGSM", "#1f77b4", "--", "o"),
        ("Baseline VGG", "PGD", "#1f77b4", "-", "o"),
        ("Robust VGG", "FGSM", "#d62728", "--", "s"),
        ("Robust VGG", "PGD", "#d62728", "-", "s"),
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    for model_name, attack_name, color, linestyle, marker in styles:
        y_vals = [white_box[model_name][attack_name][label] * 100 for label in eps_labels]
        ax.plot(
            x_vals,
            y_vals,
            label=f"{model_name} ({attack_name})",
            color=color,
            linestyle=linestyle,
            marker=marker,
            linewidth=2,
        )

    ax.set_xticks(x_vals)
    ax.set_xticklabels(eps_labels)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Perturbation budget ε (L∞ on [0, 1] pixels)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("CIFAR-10 Accuracy vs. Attack Strength (10k Test Set)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_examples_plot(
    baseline_model, robust_model, x_data, y_data, out_path, eps=8 / 255, seed=42, n_examples=5
):
    """Plot clean | rescaled perturbation | PGD adv examples generated against baseline_model."""
    plt.switch_backend("Agg")
    pool_size = min(64, len(x_data))
    x_pool = tf.convert_to_tensor(x_data[:pool_size])
    y_pool = tf.convert_to_tensor(y_data[:pool_size])
    y_flat = y_data[:pool_size].flatten()

    clean_base = np.argmax(baseline_model(x_pool, training=False).numpy(), axis=1)
    tf.random.set_seed(seed)
    x_adv = projected_gradient_descent(
        baseline_model, x_pool, y_pool, epsilon=eps, alpha=2 / 255, num_iter=10
    )
    adv_base = np.argmax(baseline_model(x_adv, training=False).numpy(), axis=1)
    adv_rob = np.argmax(robust_model(x_adv, training=False).numpy(), axis=1)

    fooled = [
        i for i in range(pool_size) if clean_base[i] == y_flat[i] and adv_base[i] != y_flat[i]
    ]
    others = [i for i in range(pool_size) if i not in fooled]
    indices = (fooled + others)[:n_examples]

    x_clean_np = x_pool.numpy()
    x_adv_np = x_adv.numpy()

    fig, axes = plt.subplots(3, len(indices), figsize=(2.6 * len(indices), 7.5))
    row_labels = ["Clean", "Perturbation (±ε)", "PGD Adv (ε=8/255)"]

    for col, idx in enumerate(indices):
        true_lbl = CIFAR10_CLASSES[y_flat[idx]]
        base_clean_lbl = CIFAR10_CLASSES[clean_base[idx]]
        base_adv_lbl = CIFAR10_CLASSES[adv_base[idx]]
        rob_adv_lbl = CIFAR10_CLASSES[adv_rob[idx]]

        delta = x_adv_np[idx] - x_clean_np[idx]
        vis_delta = np.clip(0.5 + delta / (2 * eps), 0.0, 1.0)

        axes[0, col].imshow(x_clean_np[idx])
        axes[0, col].set_title(f"True: {true_lbl}\nBase: {base_clean_lbl}", fontsize=9)
        axes[1, col].imshow(vis_delta)
        axes[1, col].set_title(f"max|δ|={np.max(np.abs(delta))*255:.1f}/255", fontsize=9)
        axes[2, col].imshow(x_adv_np[idx])
        axes[2, col].set_title(f"Base: {base_adv_lbl}\nRobust: {rob_adv_lbl}", fontsize=9)

        for row in range(3):
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

    for row, text in enumerate(row_labels):
        axes[row, 0].set_ylabel(text, fontsize=10, fontweight="bold")

    fig.suptitle("Clean vs. PGD Adversarial Examples (Crafted on Baseline VGG)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_evaluation(args):
    print("Initializing Pipeline Evaluation...")
    _, (x_test, y_test) = cifar10.load_data()
    x_test = x_test.astype("float32") / 255.0

    eval_size = len(x_test) if args.eval_size is None else min(args.eval_size, len(x_test))
    x_eval = x_test[:eval_size]
    y_eval = y_test[:eval_size]

    print(f"Loading models from disk (eval_size={eval_size}, batch_size={args.batch_size})...")
    baseline_model = keras.models.load_model(args.baseline)
    robust_model = keras.models.load_model(args.robust)
    models_map = [("Baseline VGG", baseline_model), ("Robust VGG", robust_model)]

    # 1. White-box evaluation matrix
    white_box = {}
    print("\n### White-Box Evaluation Matrix")
    print("| Model | Attack | ε = 0 | ε = 2/255 | ε = 8/255 | ε = 16/255 |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for model_name, model in models_map:
        white_box[model_name] = {}
        for attack_name in ["FGSM", "PGD"]:
            white_box[model_name][attack_name] = {}
            cells = [model_name, attack_name]
            for eps, label in zip(EPSILONS, EPS_LABELS):
                acc = evaluate_batched(
                    model,
                    x_eval,
                    y_eval,
                    batch_size=args.batch_size,
                    attack_name=None if eps == 0.0 else attack_name,
                    eps=eps,
                    alpha=2 / 255,
                    num_iter=10,
                    seed=args.seed,
                )
                white_box[model_name][attack_name][label] = acc
                cells.append(f"{acc * 100:.2f}%")
            print(f"| {' | '.join(cells)} |")

    # 2. Black-box transferability check (ε = 8/255)
    transfer_eps = 8 / 255
    transfer = {}
    transfer_pairs = [
        ("Baseline -> Robust", baseline_model, robust_model),
        ("Robust -> Baseline", robust_model, baseline_model),
    ]
    print("\n### Black-Box Transfer Check (ε = 8/255)")
    print("| Source -> Target | FGSM | PGD-10 |")
    print("| :--- | :--- | :--- |")
    for pair_name, src_model, tgt_model in transfer_pairs:
        fgsm_acc = evaluate_batched(
            tgt_model,
            x_eval,
            y_eval,
            batch_size=args.batch_size,
            attack_model=src_model,
            attack_name="FGSM",
            eps=transfer_eps,
            seed=args.seed,
        )
        pgd_acc = evaluate_batched(
            tgt_model,
            x_eval,
            y_eval,
            batch_size=args.batch_size,
            attack_model=src_model,
            attack_name="PGD",
            eps=transfer_eps,
            alpha=2 / 255,
            num_iter=10,
            seed=args.seed,
        )
        transfer[pair_name] = {"FGSM": fgsm_acc, "PGD": pgd_acc}
        print(f"| {pair_name} | {fgsm_acc * 100:.2f}% | {pgd_acc * 100:.2f}% |")

    # 3. Large-budget gradient-masking sanity check (ε = 64/255)
    # Use larger alpha & more iterations so PGD can traverse the full ε = 64/255 ball.
    large_eps = 64 / 255
    large_alpha = 8 / 255
    large_steps = 20
    masking_check = {
        "epsilon": large_eps,
        "alpha": large_alpha,
        "num_iter": large_steps,
    }
    print("\n### Large-Budget Gradient-Masking Check (ε = 64/255)")
    print("| Model | FGSM (ε=64/255) | PGD-20 (α=8/255, ε=64/255) |")
    print("| :--- | :--- | :--- |")
    for model_name, model in models_map:
        fgsm_big = evaluate_batched(
            model,
            x_eval,
            y_eval,
            batch_size=args.batch_size,
            attack_name="FGSM",
            eps=large_eps,
            seed=args.seed,
        )
        pgd_big = evaluate_batched(
            model,
            x_eval,
            y_eval,
            batch_size=args.batch_size,
            attack_name="PGD",
            eps=large_eps,
            alpha=large_alpha,
            num_iter=large_steps,
            seed=args.seed,
        )
        masking_check[model_name] = {"FGSM": fgsm_big, "PGD": pgd_big}
        print(f"| {model_name} | {fgsm_big * 100:.2f}% | {pgd_big * 100:.2f}% |")

    # 4. Save metrics and plots
    os.makedirs(args.out_dir, exist_ok=True)
    metrics_path = os.path.join(args.out_dir, "metrics.json")
    acc_plot_path = os.path.join(args.out_dir, "accuracy_vs_epsilon.png")
    ex_plot_path = os.path.join(args.out_dir, "adversarial_examples.png")

    payload = {
        "config": {
            "seed": args.seed,
            "eval_size": eval_size,
            "batch_size": args.batch_size,
            "epsilons": EPS_LABELS,
            "pgd_alpha": 2 / 255,
            "pgd_steps": 10,
            "baseline_path": args.baseline,
            "robust_path": args.robust,
        },
        "white_box": white_box,
        "transfer_eps_8_255": transfer,
        "gradient_masking_check": masking_check,
    }
    with open(metrics_path, "w") as f:
        json.dump(payload, f, indent=2)

    save_accuracy_plot(white_box, EPSILONS, EPS_LABELS, acc_plot_path)
    save_examples_plot(
        baseline_model, robust_model, x_eval, y_eval, ex_plot_path, eps=8 / 255, seed=args.seed
    )

    print(f"\nSaved metrics to {metrics_path}")
    print(f"Saved plot to {acc_plot_path}")
    print(f"Saved examples to {ex_plot_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=str, default="models/baseline_vgg.keras")
    parser.add_argument("--robust", type=str, default="models/robust_vgg.keras")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()