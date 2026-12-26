from src.defense import train_robust_model


def train_baseline(seed=42, epochs=10, batch_size=128):
    return train_robust_model(
        adv_ratio=0.0,
        norm="batch",
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        save_path="models/baseline_vgg.keras",
    )

if __name__ == "__main__":
    train_baseline()