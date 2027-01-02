import argparse
from pathlib import Path

from src.sample import run_inference
from src.train import run_training


def main():
    parser = argparse.ArgumentParser(description="Modèle de diffusion sur MNIST")
    modes = parser.add_subparsers(dest="mode", required=True)

    train_parser = modes.add_parser("train", help="Entraîner le modèle")
    train_parser.add_argument("--config", dest="config_path", type=Path, help="Configuration JSON d'un essai")
    train_parser.add_argument("--lr", type=float, help="Taux d'apprentissage")
    train_parser.add_argument("--batch-size", type=int, help="Taille d'un mini-batch")
    train_parser.add_argument("--epochs", type=int, help="Nombre d'époques")
    train_parser.add_argument("--sample-every", type=int, help="Intervalle de génération en époques")
    train_parser.add_argument("--overfit-steps", type=int, help="Nombre de mises à jour sur un seul mini-batch")

    inference_parser = modes.add_parser("inference", help="Générer une grille d'images")
    inference_parser.add_argument("run_dir", type=Path, help="Dossier contenant config.json et model.pt")
    inference_parser.add_argument("--seed", type=int, help="Graine pour générer une autre grille")

    args = vars(parser.parse_args())
    mode = args.pop("mode")
    if mode == "train":
        run_training(**args)
    else:
        try:
            run_inference(**args)
        except FileNotFoundError as error:
            inference_parser.error(str(error))


if __name__ == "__main__":
    main()
