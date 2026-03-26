"""
Treino de rede neural para classificação de imagens.
Usa Transfer Learning com MobileNetV2 por defeito.

Uso:
    python train.py --data_dir ./dataset --epochs 30
    python train.py --data_dir ./dataset --transfer  # Transfer Learning com MobileNetV2
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


def parse_args():
    parser = argparse.ArgumentParser(description="Treino de classificador de imagens")
    parser.add_argument("--data_dir", default="./dataset",
                        help="Pasta raiz com subpastas por classe")
    parser.add_argument("--output_dir", default="./outputs",
                        help="Pasta para guardar modelo e gráficos")
    parser.add_argument("--img_size", type=int, default=224,
                        help="Tamanho das imagens (px). MobileNetV2 requer 224.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--val_split", type=float, default=0.2,
                        help="Fração dos dados para validação")
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--fine_tune_at", type=int, default=100,
                        help="Índice da camada da MobileNetV2 a partir da qual descongelar")
    parser.add_argument("--transfer", action="store_true",
                        help="Usar Transfer Learning com MobileNetV2 em vez de CNN do zero")
    return parser.parse_args()


def load_datasets(args):
    kwargs = dict(
        directory=args.data_dir,
        image_size=(args.img_size, args.img_size),
        batch_size=args.batch_size,
        label_mode="categorical",
        seed=42,
        validation_split=args.val_split,
    )
    train_ds = tf.keras.utils.image_dataset_from_directory(subset="training", **kwargs)
    val_ds = tf.keras.utils.image_dataset_from_directory(subset="validation", **kwargs)
    return train_ds, val_ds


def build_augmentation():
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ], name="augmentation")


def build_transfer_model(num_classes, img_size, augmentation):
    print("A carregar MobileNetV2 com pesos ImageNet...")
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    x = augmentation(inputs)
    x = preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs)
    return model, base_model


def build_scratch_model(num_classes, img_size, augmentation):
    inputs = tf.keras.Input(shape=(img_size, img_size, 3))
    x = augmentation(inputs)
    x = layers.Rescaling(1.0 / 255)(x)

    x = layers.Conv2D(32, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return tf.keras.Model(inputs, outputs), None


def make_callbacks(output_dir):
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(output_dir, "best_model.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]


def merge_histories(h1, h2):
    merged = {}
    for key in h1.history:
        merged[key] = h1.history[key] + h2.history[key]
    return merged


def plot_history(history, output_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history["accuracy"], label="Treino")
    ax1.plot(history["val_accuracy"], label="Validação")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    ax2.plot(history["loss"], label="Treino")
    ax2.plot(history["val_loss"], label="Validação")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.legend()

    plt.tight_layout()
    path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(path)
    print(f"Gráfico guardado em: {path}")
    plt.show()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # --- Carregar dados ---
    print(f"\nA carregar imagens de: {args.data_dir}")
    train_ds, val_ds = load_datasets(args)

    class_names = train_ds.class_names
    num_classes = len(class_names)
    print(f"Classes encontradas ({num_classes}): {class_names}")

    total_samples = sum(1 for _ in train_ds.unbatch()) + sum(1 for _ in val_ds.unbatch())
    if total_samples < 500:
        print(f"AVISO: Dataset pequeno ({total_samples} imagens). "
              "Considera recolher mais dados para melhores resultados.")

    # Pipeline de performance
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    # Guardar nomes das classes
    class_names_path = os.path.join(args.output_dir, "class_names.json")
    with open(class_names_path, "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"Nomes das classes guardados em: {class_names_path}")

    # --- Construir modelo ---
    augmentation = build_augmentation()

    if not args.transfer:
        print("\nModo: CNN do zero")
        model, _ = build_scratch_model(num_classes, args.img_size, augmentation)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(args.learning_rate),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.summary()
        callbacks = make_callbacks(args.output_dir)
        history = model.fit(
            train_ds,
            epochs=args.epochs,
            validation_data=val_ds,
            callbacks=callbacks,
        )
        final_history = history.history

    else:
        print("\nModo: Transfer Learning (MobileNetV2)")
        model, base_model = build_transfer_model(num_classes, args.img_size, augmentation)
        model.summary()

        # Fase 1: topo apenas
        print("\n--- Fase 1: treinar o topo ---")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-3),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        callbacks = make_callbacks(args.output_dir)
        phase1_epochs = max(1, args.epochs // 2)
        h1 = model.fit(
            train_ds,
            epochs=phase1_epochs,
            validation_data=val_ds,
            callbacks=callbacks,
        )

        # Fase 2: fine-tuning
        print(f"\n--- Fase 2: fine-tuning a partir da camada {args.fine_tune_at} ---")
        base_model.trainable = True
        for layer in base_model.layers[: args.fine_tune_at]:
            layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-5),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        callbacks = make_callbacks(args.output_dir)
        h2 = model.fit(
            train_ds,
            epochs=args.epochs,
            initial_epoch=h1.epoch[-1] + 1,
            validation_data=val_ds,
            callbacks=callbacks,
        )

        final_history = merge_histories(h1, h2)

    # --- Guardar modelo final ---
    final_model_path = os.path.join(args.output_dir, "final_model.keras")
    model.save(final_model_path)
    print(f"\nModelo final guardado em: {final_model_path}")

    # --- Gráficos ---
    plot_history(final_history, args.output_dir)

    print("\nTreino concluído!")
    print(f"  Melhor modelo:  {os.path.join(args.output_dir, 'best_model.keras')}")
    print(f"  Modelo final:   {final_model_path}")
    print(f"  Classes:        {class_names_path}")


if __name__ == "__main__":
    main()
