import os
import tensorflow as tf
import keras
from keras.datasets import cifar10
from src.model import create_vgg_cnn
from src.attacks import projected_gradient_descent

# Bypass macOS SSL certificate check
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

def train_robust_model(
    adv_ratio=0.5,
    norm="batch",
    groups=8,
    epochs=10,
    batch_size=128,
    epsilon=8/255,
    alpha=2/255,
    pgd_steps=7,
    seed=None,
    save_path="models/robust_vgg.keras",
    data=None,
):
    if not 0.0 <= adv_ratio <= 1.0:
        raise ValueError(f"adv_ratio must be in [0.0, 1.0], got {adv_ratio}")

    if seed is not None:
        keras.utils.set_random_seed(seed)

    if data is None:
        print("Loading CIFAR-10 dataset for robust training...")
        (x_train, y_train), (x_test, y_test) = cifar10.load_data()
        x_train = x_train.astype("float32") / 255.0
        x_test = x_test.astype("float32") / 255.0
    else:
        (x_train, y_train), (x_test, y_test) = data

    robust_model = create_vgg_cnn(norm=norm, groups=groups)
    robust_model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    loss_fn = keras.losses.SparseCategoricalCrossentropy()

    @tf.function
    def train_step(x_batch, y_batch):
        if adv_ratio >= 1.0:
            x_batch_train = projected_gradient_descent(
                robust_model, x_batch, y_batch,
                epsilon=epsilon, alpha=alpha, num_iter=pgd_steps,
            )
            y_batch_train = y_batch
        elif adv_ratio <= 0.0:
            x_batch_train = x_batch
            y_batch_train = y_batch
        else:
            split = tf.cast(
                tf.cast(tf.shape(x_batch)[0], tf.float32) * adv_ratio, tf.int32
            )
            x_adv_part = projected_gradient_descent(
                robust_model, x_batch[:split], y_batch[:split],
                epsilon=epsilon, alpha=alpha, num_iter=pgd_steps,
            )
            x_batch_train = tf.concat([x_adv_part, x_batch[split:]], axis=0)
            y_batch_train = tf.concat([y_batch[:split], y_batch[split:]], axis=0)

        with tf.GradientTape() as tape:
            predictions = robust_model(x_batch_train, training=True)
            loss_value = loss_fn(y_batch_train, predictions)

        grads = tape.gradient(loss_value, robust_model.trainable_variables)
        robust_model.optimizer.apply_gradients(
            zip(grads, robust_model.trainable_variables)
        )
        return loss_value, y_batch_train, predictions

    train_dataset = tf.data.Dataset.from_tensor_slices((x_train, y_train))
    train_dataset = (
        train_dataset.shuffle(
            buffer_size=10000, seed=seed, reshuffle_each_iteration=True
        )
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    for epoch in range(epochs):
        epoch_loss = tf.keras.metrics.Mean()
        epoch_acc = tf.keras.metrics.SparseCategoricalAccuracy()

        for step, (x_batch, y_batch) in enumerate(train_dataset):
            loss_value, y_batch_train, predictions = train_step(x_batch, y_batch)
            epoch_loss.update_state(loss_value)
            epoch_acc.update_state(y_batch_train, predictions)

            if step % 50 == 0:
                print(
                    f"  Epoch {epoch+1}/{epochs} Step {step}: "
                    f"Loss = {epoch_loss.result():.4f}, "
                    f"Acc = {epoch_acc.result()*100:.2f}%"
                )

    _, clean_acc = robust_model.evaluate(x_test, y_test, verbose=0)
    print(f"Clean Test Accuracy (10k): {clean_acc * 100:.2f}%")

    if save_path:
        save_dir = os.path.dirname(save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        robust_model.save(save_path)

    return robust_model

if __name__ == "__main__": train_robust_model()