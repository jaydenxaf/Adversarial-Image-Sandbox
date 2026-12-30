# Adversarial Image Sandbox

![Python](https://img.shields.io/badge/python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-3-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![CI](https://github.com/jaydenxf/Adversarial-Image-Sandbox/actions/workflows/ci.yml/badge.svg)

An adversarial machine learning pipeline built from scratch in TensorFlow/Keras. It trains a VGG-style CNN on CIFAR-10, breaks it with **FGSM** and **PGD** attacks, and then hardens it with a custom **adversarial training loop**, measuring exactly what that robustness costs in clean accuracy.

![Accuracy vs. epsilon for baseline and robust models](results/accuracy_vs_epsilon.png)

![Clean vs. adversarial examples](results/adversarial_examples.png)
*Perturbations above are crafted on **Baseline VGG** (`ε = 8/255`), so the bottom-row `Robust:` predictions illustrate **black-box transfer resistance** (`66.71%` across the 10k test set) rather than white-box PGD-10 (`29.91%`).*

## Key Results

- **The undefended model is completely broken.** On the full 10,000-image CIFAR-10 test set, the baseline reaches **84.39%** clean accuracy but drops to **0.00%** under PGD-10 at ε = 8/255 (~3% of the pixel range).
- **Adversarial training works, at a cost.** The 50/50 robust model holds **29.91%** accuracy under the same white-box PGD-10 attack, while clean accuracy drops from 84.39% to **69.79%** (−14.60 points).
- **Gradients are real, not masked.** White-box PGD-10 (`29.91%`) is far stronger than black-box transfer PGD-10 (`66.71%`) on the robust model, and both models collapse to **0.00%** under PGD-20 at ε = 64/255.
- **Controlled ablation falsified my BN-shift hypothesis.** At 10 epochs, the clean-accuracy gap between 50/50 and 100% PGD is nearly identical under both BatchNorm (**+9.59 pts**) and GroupNorm (**+9.99 pts**), and recalibrating BN statistics on clean data moves clean accuracy by less than ±0.5 pts.

## Evaluation Matrix

Full 10,000-image CIFAR-10 test set, fixed seed (`42`), batched evaluation (`batch_size = 128`). ε is the L∞ perturbation budget on pixel values scaled to `[0, 1]` (`8/255 ≈ 0.031`).

| Model | Attack | ε = 0 | ε = 2/255 | ε = 8/255 | ε = 16/255 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Baseline VGG | FGSM | 84.39% | 30.38% | 5.96% | 6.99% |
| Baseline VGG | PGD-10 | 84.39% | 14.85% | **0.00%** | 0.00% |
| Robust VGG (`50/50 BN`) | FGSM | 69.79% | 60.55% | 35.14% | 15.25% |
| Robust VGG (`50/50 BN`) | PGD-10 | 69.79% | 60.26% | **29.91%** | 12.59% |

**Setup:** one trained model of each type (`models/baseline_vgg.keras` and `models/ablation_50mix_bn.keras`, which is identical to running `src/defense.py` with `seed=42`), with `tf.random.set_seed(42)` reset before each PGD run. Note that Baseline FGSM ticks up slightly from `5.96%` (`8/255`) to `6.99%` (`16/255`) because single-step linearization overshoots the loss surface at larger ε, while iterative PGD-10 stays at `0.00%`.

### Transferability & Gradient-Masking Checks

Black-box transfer attacks at **ε = 8/255** (10k test set):

| Source → Target | FGSM | PGD-10 |
| :--- | :--- | :--- |
| Baseline → Robust | 66.06% | 66.71% |
| Robust → Baseline | 54.07% | 49.81% |

- Attacks transfer **asymmetrically**: perturbations crafted on the robust model drop the baseline by **34.58 points** (`84.39% → 49.81%`), whereas baseline perturbations drop the robust model by only **3.08 points** (`69.79% → 66.71%`).
- On `Baseline → Robust`, single-step FGSM (`66.06%`) transfers slightly better than PGD-10 (`66.71%`), consistent with multi-step PGD slightly overfitting to the source model's decision boundary.

Large-budget gradient-masking check at **ε = 64/255** (`PGD-20`, `α = 8/255`, 10k test set):

| Model | FGSM (ε = 64/255) | PGD-20 (ε = 64/255) |
| :--- | :--- | :--- |
| Baseline VGG | 9.60% | **0.00%** |
| Robust VGG | 3.40% | **0.00%** |

## Background

Standard CNNs are vulnerable to small, carefully computed perturbations bounded in the L∞ norm: every pixel may change by at most ε, so the "epsilon ball" around an image looks unchanged to a person but can flip the model's prediction.

**FGSM** (Fast Gradient Sign Method) takes a single step in the direction that increases the loss:

$$x_{adv} = \text{clip}\big(x + \varepsilon \cdot \text{sign}(\nabla_x L(\theta, x, y))\big)$$

**PGD** (Projected Gradient Descent) is the iterative version of FGSM. It takes several smaller steps and, after each one, projects the result back into the ε-ball around the original image. It is a much stronger attack than FGSM.

## Method

### Attacks (`src/attacks.py`)

| Parameter | FGSM | PGD |
| :--- | :--- | :--- |
| Norm | L∞ | L∞ |
| Steps | 1 | 10 steps at evaluation and 7 during training |
| Step size (α) | n/a | 2/255 (8/255 for the 20-step ε = 64/255 check) |
| Random start | n/a | Yes, uniform in [−ε, ε] |

### Defense: custom adversarial training loop (`src/defense.py`)

Instead of `model.fit()`, the defense uses a custom loop built on `tf.GradientTape` (compiled with `@tf.function` for GPU throughput). For every batch:

1. Split the batch 50/50.
2. Leave one half clean.
3. Attack the first half with PGD (ε = 8/255, α = 2/255, 7 steps, random start) against the current model.
4. Recombine the halves and take one optimization step on the mixed batch.

Training runs for 10 epochs with Adam and a batch size of 128 (`shuffle(buffer_size=10000)`).

**Why 50/50 and not 100% adversarial? (Tested — hypothesis falsified.)** My initial hypothesis was that training on 100% adversarial images degraded clean accuracy primarily by shifting Batch Normalization running statistics. To test that directly, `src/ablate_bn.py` runs a controlled 2×2 ablation (same seed `42`, 10 epochs, `batch_size = 128`, clean accuracy on all 10k test images, attacks on the first 2k images) plus a zero-retraining clean-BN recalibration diagnostic:

| Run | Clean (10k) | FGSM ε = 8/255 (2k) | PGD-10 ε = 8/255 (2k) | Time |
| :--- | :--- | :--- | :--- | :--- |
| 100% PGD (BN) | 60.20% | 38.65% | 35.65% | 441.9s |
| ↳ clean-BN recal. | 59.79% (−0.41) | 38.60% (−0.05) | 36.55% (+0.90) | — |
| 50/50 Mixed (BN) | **69.79%** | 36.45% | 30.85% | 281.2s |
| ↳ clean-BN recal. | **70.21%** (+0.42) | 36.45% (0.00) | 31.20% (+0.35) | — |
| 50/50 Mixed (GN g=8) | 68.34% | 35.75% | 30.40% | 433.3s |
| 100% PGD (GN g=8) | 58.35% | 37.45% | 34.60% | 700.2s |

Clean-BN recalibration moves clean accuracy by less than ±0.5 points, and `GroupNorm` (no running stats at all) shows virtually the same 50/50 vs. 100% trade-off (+9.99 pts clean, −4.20 pts PGD-10) as `BatchNorm` (+9.59 pts clean, −4.80 pts PGD-10). The clean-accuracy gap at convergence is therefore driven by the robustness–accuracy trade-off of including clean examples in the gradient, not BN running statistics. (Caveat: single seed and small CNN; `100% PGD` also performs 2× more PGD iterations per epoch.)

## Quick Start

```bash
git clone https://github.com/jaydenxf/Adversarial-Image-Sandbox.git
cd Adversarial-Image-Sandbox
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

CIFAR-10 is downloaded automatically by Keras on first run. Trained models are saved as `.keras` files, which are gitignored, so run the scripts in order from the repo root:

```bash
# 1. Train the undefended baseline model on CIFAR-10
python3 -m src.train

# 2. Run the 2x2 BN vs. GroupNorm adversarial training ablation
#    (reuses the 50/50 BN checkpoint as the robust model)
python3 -m src.ablate_bn \
  --seed 42 \
  --epochs 10 \
  --batch-size 128 \
  --eval-size 2000 \
  --include-100-gn \
  --out results/bn_ablation_e10.json

# 3. Full 10k evaluation, transfer/masking checks, metrics.json, and plots
python3 -m src.evaluate \
  --baseline models/baseline_vgg.keras \
  --robust models/ablation_50mix_bn.keras \
  --out-dir results
```

*(Alternatively, run `python3 -m src.defense` to train only `models/robust_vgg.keras`, then `python3 -m src.evaluate` with default arguments.)*

For a guided tour, open [`notebooks/01_walkthrough.ipynb`](notebooks/01_walkthrough.ipynb).

## Repository Structure

```
.
├── .github/workflows/     # CI workflow (pytest)
├── src/
│   ├── model.py           # VGG-style architecture (BatchNorm / GroupNorm option)
│   ├── train.py           # baseline training
│   ├── attacks.py         # FGSM and PGD implementations
│   ├── defense.py         # custom @tf.function adversarial training loop
│   ├── ablate_bn.py       # controlled 2x2 BN vs. GroupNorm ablation
│   └── evaluate.py        # batched 10k eval, transfer/masking checks, plots
├── scripts/               # demo gallery export utilities
├── notebooks/             # walkthrough and visualizations
├── examples/              # sample CIFAR-10 images for Gradio demo & notebook
├── tests/                 # unit tests
├── results/               # figures and metrics JSONs
├── app.py                 # interactive Gradio adversarial sandbox demo
├── pyproject.toml         # package & tool configuration
├── requirements.txt       # runtime dependencies
├── requirements-dev.txt   # development & test dependencies
└── README.md
```

## Limitations

- **Threat model:** L∞ perturbations only, with white-box evaluation and Baseline ↔ Robust transfer checks. L2 attacks, query-based/external-architecture black-box attacks, and physical-world perturbations are not covered.
- **Attack strength:** Robustness is measured with FGSM and PGD only. A stronger evaluation (for example AutoAttack) would likely report lower robust accuracy, so treat the robust numbers as upper bounds.
- **Single training budget:** The robust model is trained against one ε, and accuracy falls off beyond it (`12.59%` under PGD-10 at `16/255`).
- **Single seed & scope:** Results come from one random seed (`42`) on CIFAR-10 (32×32 images) with one small VGG-style architecture. Results may not transfer to larger datasets or models.

## Roadmap

- [x] Run the 100%-adversarial vs. 50/50 comparison (with BN vs. GroupNorm 2×2 ablation)
- [ ] Repeat the ablation across multiple random seeds (currently 1 seed: `42`)
- [ ] Add a stronger evaluation (AutoAttack)
- [ ] Add L2-norm attacks
- [x] Test attack transferability between the baseline and robust models
- [x] Add unit tests (attack stays inside the ε-ball and the valid pixel range)

## References

- Goodfellow, Shlens, Szegedy. [*Explaining and Harnessing Adversarial Examples.*](https://arxiv.org/abs/1412.6572) ICLR 2015. (FGSM)
- Madry, Makelov, Schmidt, Tsipras, Vladu. [*Towards Deep Learning Models Resistant to Adversarial Attacks.*](https://arxiv.org/abs/1706.06083) ICLR 2018. (PGD adversarial training)
- Simonyan, Zisserman. [*Very Deep Convolutional Networks for Large-Scale Image Recognition.*](https://arxiv.org/abs/1409.1556) ICLR 2015. (VGG)

## Tech Stack

Python 3.11 · TensorFlow / Keras 3 (custom training loops, `tf.GradientTape`, `@tf.function`) · NumPy · Matplotlib

## License

Released under the MIT License. See [LICENSE](LICENSE).

## Author

Built by [@jaydenxf](https://github.com/jaydenxf).
