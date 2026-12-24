import argparse
import json
import os
import time
import numpy as np
import tensorflow as tf
import keras
from keras import layers
from keras.datasets import cifar10

from src.attacks import fast_gradient_sign_method, projected_gradient_descent
from src.defense import train_robust_model

import ssl
ssl._create_default_https_context = ssl._create_unverified_context


def evaluate_model(model, x_test, y_test, eval_size=2000, epsilon=8/255, seed=42):
    _, clean_acc = model.evaluate(x_test, y_test, verbose=0)

    x_eval = tf.convert_to_tensor(x_test[:eval_size])
    y_eval = tf.convert_to_tensor(y_test[:eval_size])
    y_flat = y_test[:eval_size].flatten()

    x_fgsm = fast_gradient_sign_method(model, x_eval, y_eval, epsilon=epsilon)
    fgsm_preds = model.predict(x_fgsm, verbose=0)
    fgsm_acc = float(np.mean(np.argmax(fgsm_preds, axis=1) == y_flat))

    tf.random.set_seed(seed)
    x_pgd = projected_gradient_descent(
        model, x_eval, y_eval, epsilon=epsilon, alpha=2/255, num_iter=10
    )
    pgd_preds = model.predict(x_pgd, verbose=0)
    pgd_acc = float(np.mean(np.argmax(pgd_preds, axis=1) == y_flat))

    return {
        "clean_10k": float(clean_acc),
        "fgsm_eps8": fgsm_acc,
        "pgd10_eps8": pgd_acc,
    }


def recalibrate_bn_on_clean(model, x_clean, batch_size=128):
    """Clone model and recompute BN moving stats on clean data with Dropout off."""
    cloned = keras.models.clone_model(model)
    cloned.set_weights(model.get_weights())
    cloned.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    bn_layers = [l for l in cloned.layers if isinstance(l, layers.BatchNormalization)]
    orig_momentums = [l.momentum for l in bn_layers]
    for l in bn_layers:
        l.moving_mean.assign(tf.zeros_like(l.moving_mean))
        l.moving_variance.assign(tf.ones_like(l.moving_variance))
        l.momentum = 0.9  # ~78 batches on 10k images -> 0.9^78 ≈ 0.0003 init weight

    for start in range(0, len(x_clean), batch_size):
        x = tf.convert_to_tensor(x_clean[start : start + batch_size])
        for layer in cloned.layers:
            x = layer(x, training=isinstance(layer, layers.BatchNormalization))

    for l, m in zip(bn_layers, orig_momentums):
        l.momentum = m
    return cloned


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-size", type=int, default=2000)
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--include-100-gn", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--out", type=str, default="results/bn_ablation.json")
    args = parser.parse_args()

    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0
    data = ((x_train, y_train), (x_test, y_test))

    configs = [
        ("100% PGD (BN)", 1.0, "batch", "ablation_100pgd_bn.keras"),
        ("50/50 Mixed (BN)", 0.5, "batch", "ablation_50mix_bn.keras"),
        (f"50/50 Mixed (GN g={args.groups})", 0.5, "group", "ablation_50mix_gn.keras"),
    ]
    if args.include_100_gn:
        configs.append(
            (f"100% PGD (GN g={args.groups})", 1.0, "group", "ablation_100pgd_gn.keras")
        )

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    results = []
    for name, adv_ratio, norm, filename in configs:
        print(f"\n=== Running: {name} ===")
        t0 = time.perf_counter()
        save_path = None if args.no_save else os.path.join("models", filename)
        model = train_robust_model(
            adv_ratio=adv_ratio,
            norm=norm,
            groups=args.groups,
            epochs=args.epochs,
            batch_size=args.batch_size,
            epsilon=8/255,
            alpha=2/255,
            pgd_steps=7,
            seed=args.seed,
            save_path=save_path,
            data=data,
        )
        metrics = evaluate_model(
            model, x_test, y_test, eval_size=args.eval_size, seed=args.seed
        )
        row = {
            "name": name,
            "adv_ratio": adv_ratio,
            "norm": norm,
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            **metrics,
        }

        if norm == "batch":
            print(f"--- BN clean-stat recalibration diagnostic: {name} ---")
            recal_model = recalibrate_bn_on_clean(
                model, x_train[:10000], batch_size=args.batch_size
            )
            row["recalibrated_clean_bn"] = evaluate_model(
                recal_model, x_test, y_test, eval_size=args.eval_size, seed=args.seed
            )

        results.append(row)
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "results": results}, f, indent=2)
        print(f"Saved checkpoint ({len(results)}/{len(configs)}) to {args.out}")

    print("\n| Run | Clean (10k) | FGSM ε=8/255 | PGD-10 ε=8/255 |")
    print("| :--- | :--- | :--- | :--- |")
    for r in results:
        print(
            f"| {r['name']} | {r['clean_10k']*100:.2f}% | "
            f"{r['fgsm_eps8']*100:.2f}% | {r['pgd10_eps8']*100:.2f}% |"
        )
        if "recalibrated_clean_bn" in r:
            c = r["recalibrated_clean_bn"]
            print(
                f"| ↳ {r['name']} (clean-BN recal.) | {c['clean_10k']*100:.2f}% | "
                f"{c['fgsm_eps8']*100:.2f}% | {c['pgd10_eps8']*100:.2f}% |"
            )

    print(f"\nFinished. Saved ablation results to {args.out}")
    print(f"\nSaved ablation results to {args.out}")


if __name__ == "__main__":
    main()