# Diffusion DDPM sur MNIST

Le U-Net apprend à prédire le bruit ajouté aux images MNIST de 16×16, normalisées dans `[-1, 1]`. À chaque mini-batch, on tire de nouveaux `t` et un nouveau bruit gaussien. La perte est la MSE entre le bruit tiré et le bruit prédit.

## Exécution

Depuis la racine du projet, installer les dépendances et lancer l'entraînement.

```bash
uv sync --locked
uv run --locked python main.py train
```

Pour les commandes qui utilisent un essai sauvegardé, remplacer `MON_ESSAI` par son nom de dossier.

| Action | Commande |
| --- | --- |
| Vérifier les données | `uv run --locked python -m src.data` |
| Faire un essai de deux époques | `uv run --locked python main.py train --epochs 2` |
| Tester un seul mini-batch | `uv run --locked python main.py train --batch-size 16 --overfit-steps 200` |
| Relancer un essai | `uv run --locked python main.py train --config runs/MON_ESSAI/config.json` |

## Paramètres d'entraînement

Une option passée dans la commande prend la priorité sur la valeur du JSON chargé avec `--config`. Les valeurs par défaut sont dans [src/config.py](src/config.py).

| Paramètre | Défaut | Option CLI | Rôle |
| --- | --- | --- | --- |
| `data_dir` | `data` | — | Dossier de MNIST. |
| `runs_dir` | `runs` | — | Dossier des essais. |
| `img_size` | `16` | — | Largeur et hauteur des images. |
| `batch_size` | `128` | `--batch-size` | Taille des mini-batchs d'entraînement et de test. |
| `epochs` | `20` | `--epochs` | Nombre de passages sur les données d'entraînement. |
| `lr` | `1e-3` | `--lr` | Taux d'apprentissage d'AdamW. |
| `T` | `1000` | — | Nombre de pas de la diffusion linéaire. |
| `seed` | `42` | — | Graine d'entraînement, d'évaluation et de génération. |
| `sample_every` | `1` | `--sample-every` | Nombre d'époques entre deux grilles de 16 images. La dernière époque est toujours sauvegardée. |
| `overfit_steps` | `0` | `--overfit-steps` | À `0`, entraînement normal. Une valeur positive fixe le nombre de mises à jour sur un seul mini-batch. |

## Inférence

Indiquer le dossier d'un essai contenant `config.json` et `model.pt`.

```bash
uv run --locked python main.py inference runs/MON_ESSAI
```

Le script enregistre une grille de 16 images dans `runs/MON_ESSAI/inference.png`. Pour obtenir une autre grille avec les mêmes poids, ajouter `--seed 123`. La nouvelle grille est enregistrée dans `inference_seed_123.png` dans le même dossier.
