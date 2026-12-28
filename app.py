import os

import gradio as gr
import keras
import numpy as np
import tensorflow as tf
from PIL import Image

from src.attacks import fast_gradient_sign_method, projected_gradient_descent

CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",]
AUTO_LABEL = "Auto (source prediction)"

baseline_model = keras.models.load_model("models/baseline_vgg.keras")
robust_model = keras.models.load_model("models/ablation_50mix_bn.keras")

def preprocess(pil_img: Image.Image) -> tf.Tensor:
    resized = pil_img.convert("RGB").resize((32, 32), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0            # (32, 32, 3) NumPy
    return tf.convert_to_tensor(arr[None, ...], dtype=tf.float32)  # (1, 32, 32, 3) tf.Tensor

def top_k_dict(probs, k=3):
    top_k = np.argsort(probs)[::-1][:k]
    return {CIFAR10_CLASSES[i]: float(probs[i]) for i in top_k}

def predict_probs(model, x_tensor):
    logits = model(x_tensor, training=False)
    probs = tf.nn.softmax(logits, axis=-1)
    return probs.numpy()[0]

def upscale_nearest(arr_01):
    arr_01 = np.clip(arr_01, 0.0, 1.0)
    arr_u8 = (arr_01 * 255.0).astype(np.uint8)
    pil_img = Image.fromarray(arr_u8)
    return pil_img.resize((256, 256), Image.Resampling.NEAREST)

def run_clean_preview(pil_img):
    if pil_img is None:
        return None, {}, {}
    x_tensor = preprocess(pil_img) # (1, 32, 32, 3) tf.Tensor
    base_probs = predict_probs(baseline_model, x_tensor)
    robust_probs = predict_probs(robust_model, x_tensor)
    vis_clean = upscale_nearest(x_tensor.numpy()[0])
    return (
        vis_clean,
        gr.update(label="Baseline VGG — Top-3 (Clean)", value=top_k_dict(base_probs)),
        gr.update(label="Robust VGG — Top-3 (Clean)", value=top_k_dict(robust_probs)),
    )

def run_attack_demo(pil_img, true_cls, attack_type, source_name,eps_255, pgd_steps):
    if pil_img is None:
        return None, None, None, {}, {}, "Upload an image first."
    x_clean = preprocess(pil_img) # (1, 32, 32, 3) tf.Tensor
    source_model = baseline_model if source_name == "Baseline VGG" else robust_model
    base_mode = "White-Box" if source_name == "Baseline VGG" else "Black-Box Transfer"
    robust_mode = "White-Box" if source_name == "Robust VGG" else "Black-Box Transfer"
    clean_probs = predict_probs(source_model, x_clean)
    if true_cls == AUTO_LABEL:
        label_idx = int(np.argmax(clean_probs))
    else:
        label_idx = CIFAR10_CLASSES.index(true_cls)
    eps = eps_255 / 255.0
    y_tensor = tf.constant([label_idx], dtype=tf.int32)
    if eps == 0.0:
        x_adv = x_clean
    elif attack_type == "FGSM":
        x_adv = fast_gradient_sign_method(source_model, x_clean, y_tensor, epsilon=eps)
    else:
        tf.random.set_seed(42)
        x_adv = projected_gradient_descent(
            source_model, x_clean, y_tensor,
            epsilon=eps, alpha=2/255, num_iter=int(pgd_steps)
        )
    base_probs = predict_probs(baseline_model, x_adv)
    robust_probs = predict_probs(robust_model, x_adv)
    clean_np = x_clean.numpy()[0]
    adv_np = x_adv.numpy()[0]
    delta = adv_np - clean_np

    if eps > 0.0:
        pert_vis = np.clip(0.5 + delta / (2.0 * eps), 0.0, 1.0)
    else:
        pert_vis = np.full_like(clean_np, 0.5)

    linf = float(np.max(np.abs(delta)))
    within_budget = linf <= eps + 1e-6
    status = "PASS" if within_budget else "FAIL"
    readout = (
        f"**Crafted on:** {source_name}  |  **Label:** {CIFAR10_CLASSES[label_idx]}  |  "
        f"**max |δ|:** {linf * 255:.3f}/255 vs {eps_255}/255 — **{status}**"
    )
    return (
        upscale_nearest(clean_np),                                                             
        upscale_nearest(pert_vis),                                                           
        upscale_nearest(adv_np),                                                            
        gr.update(label=f"Baseline VGG — Top-3 ({base_mode})", value=top_k_dict(base_probs)),  
        gr.update(label=f"Robust VGG — Top-3 ({robust_mode})", value=top_k_dict(robust_probs)),
        readout,                                                                       
    )

def discover_examples():
    rows = []
    gallery_dir = "examples/gallery"
    if os.path.isdir(gallery_dir):
        for fname in sorted(os.listdir(gallery_dir)):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            matched_cls = next(
                (c for c in CIFAR10_CLASSES if c in fname.lower()),
                AUTO_LABEL,
            )
            # Matches: [img_in, true_cls, attack_type, source_name, eps_slider, steps_slider]
            rows.append(
                [os.path.join(gallery_dir, fname), matched_cls, "PGD", "Baseline VGG", 8, 10]
            )
        if os.path.exists("examples/airplane.jpg"):
            # Honest failure case: white-box PGD-10 at ε = 16/255 against Robust VGG
            rows.append(["examples/airplane.jpg", "airplane", "PGD", "Robust VGG", 16, 10])
    return rows

with gr.Blocks(title="Adversarial Image Sandbox") as demo:
    gr.Markdown("# Adversarial Image Sandbox")

    with gr.Row():
        with gr.Column(scale=1):
            img_in = gr.Image(type="pil", label="Upload an image")
            true_cls = gr.Dropdown(
                choices=[AUTO_LABEL] + CIFAR10_CLASSES,
                value=AUTO_LABEL,
                label="True Class",
            )
            attack_type = gr.Radio(["FGSM", "PGD"], label="Attack Type", value="PGD")
            source_name = gr.Radio(["Baseline VGG", "Robust VGG"], value="Baseline VGG", 
                                   label="Craft Attack On (Source Model)")
            eps_slider = gr.Slider(0, 16, step=1, label="Attack Strength ε (/255)", value=8)
            steps_slider = gr.Slider(1, 20, step=1, label="PGD Iterations", value=10)
            run_attack_btn = gr.Button("Run Attack", variant="primary")
            run_btn = gr.Button("Run Clean Preview")  # optional secondary button

        with gr.Column(scale=2):
            with gr.Row():
                clean_out = gr.Image(type="pil", label="Clean (32×32)", format="png")
                pert_out = gr.Image(type="pil", label="Perturbation (±ε rescaled)", format="png")
                adv_out = gr.Image(type="pil", label="Adversarial", format="png")

            linf_out = gr.Markdown("Run an attack to see verified L∞ stats.")

            with gr.Row():
                base_out = gr.Label(num_top_classes=3, label="Baseline VGG — Top-3")
                robust_out = gr.Label(num_top_classes=3, label="Robust VGG — Top-3")

    run_btn.click(
        fn=run_clean_preview,
        inputs=[img_in],
        outputs=[clean_out, base_out, robust_out],
    )

    inputs = [img_in, true_cls, attack_type, source_name, eps_slider, steps_slider]
    outputs = [clean_out, pert_out, adv_out, base_out, robust_out, linf_out]

    run_attack_btn.click(fn=run_attack_demo, inputs=inputs, outputs=outputs)

    for ctrl in [true_cls, attack_type, source_name]:
        ctrl.change(fn=run_attack_demo, inputs=inputs, outputs=outputs)

    for slider in [eps_slider, steps_slider]:
        slider.release(fn=run_attack_demo, inputs=inputs, outputs=outputs)

    examples = discover_examples()
    if examples:
        gr.Examples(
            examples=examples,
            inputs=inputs,
            outputs=outputs,
            fn=run_attack_demo,
            run_on_click=True,
            cache_examples=False,
            label="Sample Gallery (click any row to run immediately)",
        )
        
if __name__ == "__main__":
    demo.launch()
