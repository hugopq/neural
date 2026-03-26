"""
Inferência de imagem com o modelo treinado.

Uso:
    python predict.py --image caminho/para/imagem.jpg
    python predict.py --image foto.jpg --top_k 5
    python predict.py --image foto.jpg --model_path ./outputs/best_model.keras
"""

import argparse
import json
import os

import numpy as np
import tensorflow as tf


def parse_args():
    parser = argparse.ArgumentParser(description="Classificar uma imagem com o modelo treinado")
    parser.add_argument("--image", required=True,
                        help="Caminho para a imagem a classificar")
    parser.add_argument("--model_path", default="./outputs/final_model.keras",
                        help="Caminho para o modelo guardado")
    parser.add_argument("--class_names", default="./outputs/class_names.json",
                        help="Caminho para o ficheiro JSON com os nomes das classes")
    parser.add_argument("--img_size", type=int, default=224,
                        help="Tamanho da imagem (deve coincidir com o treino)")
    parser.add_argument("--top_k", type=int, default=3,
                        help="Mostrar as top-K previsões")
    return parser.parse_args()


def main():
    args = parse_args()

    # Verificações
    if not os.path.exists(args.image):
        print(f"Erro: imagem não encontrada: {args.image}")
        return
    if not os.path.exists(args.model_path):
        print(f"Erro: modelo não encontrado: {args.model_path}")
        print("Executa primeiro: python train.py --data_dir ./dataset")
        return
    if not os.path.exists(args.class_names):
        print(f"Erro: ficheiro de classes não encontrado: {args.class_names}")
        return

    # Carregar nomes das classes
    with open(args.class_names) as f:
        class_names = json.load(f)
    num_classes = len(class_names)

    # Carregar modelo
    print(f"A carregar modelo: {args.model_path}")
    model = tf.keras.models.load_model(args.model_path)

    # Pré-processar imagem
    img = tf.keras.utils.load_img(
        args.image, target_size=(args.img_size, args.img_size)
    )
    img_array = tf.keras.utils.img_to_array(img)
    img_array = tf.expand_dims(img_array, axis=0)  # (1, H, W, 3)

    # Inferência
    predictions = model.predict(img_array, verbose=0)
    probabilities = predictions[0]

    top_k = min(args.top_k, num_classes)
    top_k_indices = np.argsort(probabilities)[::-1][:top_k]

    # Output formatado
    print(f"\nImagem: {args.image}")
    print(f"{'Rank':<6} {'Classe':<25} {'Confiança':>10}")
    print("-" * 43)
    for rank, idx in enumerate(top_k_indices, 1):
        print(f"{rank:<6} {class_names[idx]:<25} {probabilities[idx] * 100:>9.2f}%")
    print()


if __name__ == "__main__":
    main()
