# Contribution d'Aminata — Fashion-MNIST et CNN Baseline

## 1. Présentation

Cette contribution porte sur la préparation du dataset Fashion-MNIST, son analyse exploratoire et l'implémentation d'un modèle de classification basé sur un réseau de neurones convolutif (CNN).

L'objectif est de construire une baseline déterministe qui servira de référence pour comparer les méthodes d'estimation de l'incertitude, notamment MC Dropout et Deep Ensembles.

## 2. Structure des fichiers

```text
src/
├── data/
│   └── aminata_dataset.py
└── models/
    └── cnn.py

scripts/
├── aminata_eda.py
├── aminata_train_baseline.py
├── aminata_evaluate_baseline.py
└── plot_aminata_training.py

results/
├── aminata_eda/
├── aminata_test_fashion-mnist_seed42.json/
├── checkpoints/
├── splits/
└── livrables_aminata/
```

## 3. Environnement

- Python 3.13.3
- PyTorch 2.15.0+cpu
- Torchvision 0.29.2+cpu
- NumPy 2.4.0
- Matplotlib 3.10.8
- Pillow 12.1.0
- Pytest 9.2.0

Ces versions décrivent l'environnement de l'exécution initiale. La CI commune utilise Python 3.11, PyTorch 2.5.1, torchvision 0.20.1 et les dépendances épinglées dans `requirements.txt`.

Installation des dépendances :

```powershell
python -m pip install -r requirements.txt
```

## 4. Dataset et séparation des données

Le dataset utilisé est Fashion-MNIST. Il contient 60 000 images d'entraînement et 10 000 images de test officiel.

Le jeu d'entraînement est réparti de manière stratifiée en trois sous-ensembles :

- Entraînement : 48 000 images (80 %).
- Validation : 6 000 images (10 %).
- Calibration : 6 000 images (10 %).

La graine de séparation est fixée à 42. Le jeu de test officiel reste indépendant de cette séparation.

Le manifeste contenant les indices exacts des échantillons est conservé dans :

`results/splits/aminata_fashion-mnist_80-10-10_seed42.json`

## 5. Analyse exploratoire

Pour lancer l'analyse exploratoire :

```powershell
python scripts/aminata_eda.py --dataset fashion-mnist
```

Les résultats sont enregistrés dans `results/aminata_eda/` et comprennent :
- La distribution des classes.
- Des exemples d'images.
- Un résumé statistique du dataset.

## 6. Architecture du modèle

La baseline utilise un CNN déterministe appelé `SimpleCNN`.

L'architecture comprend deux couches convolutives, avec respectivement 32 et 64 filtres, suivies d'activations ReLU et de couches MaxPooling.

La partie classification comprend :
- Une couche Flatten.
- Une couche dense de 128 neurones.
- Une activation ReLU.
- Un Dropout de 0,25.
- Une couche de sortie de 10 neurones.

Un `AdaptiveAvgPool2d(7, 7)` sans paramètre garde une tête de classification commune aux entrées Fashion-MNIST et CIFAR-10. Le modèle retourne des logits pour les dix classes. La branche probabiliste utilise exactement cette même architecture ; pour MC Dropout, seule la couche Dropout du classifieur est réactivée à l'inférence.

## 7. Entraînement

Configuration utilisée :

| Paramètre | Valeur |
|---|---:|
| Seed | 42 |
| Split seed | 42 |
| Époques | 10 |
| Batch size | 128 |
| Optimiseur | Adam |
| Learning rate | 0,001 |
| Weight decay | 0,0001 |
| Dropout | 0,25 |
| Fonction de perte | Cross-Entropy |
| Device | CPU |

Commande utilisée :

```powershell
python scripts/aminata_train_baseline.py --dataset fashion-mnist --seed 42 --split-seed 42 --epochs 10
```

Le modèle sauvegardé correspond à la meilleure accuracy obtenue sur le jeu de validation.

Fichiers générés :
- `results/checkpoints/baseline_aminata_fashion-mnist_seed42.pt`
- `results/aminata_train_fashion-mnist_seed42.json`

## 8. Visualisation de l'entraînement

Pour générer les courbes d'entraînement :

```powershell
python scripts/plot_aminata_training.py results/aminata_train_fashion-mnist_seed42.json
```

Les graphiques permettent de visualiser l'évolution de la loss et de l'accuracy pendant les dix époques.

## 9. Évaluation finale

L'évaluation finale a été réalisée une seule fois sur le jeu de test officiel de 10 000 images, après la sélection du modèle.

Commande utilisée :

```powershell
python scripts/aminata_evaluate_baseline.py --dataset fashion-mnist --split-seed 42 --seed 42 --checkpoint results/checkpoints/baseline_aminata_fashion-mnist_seed42.pt --out results/aminata_test_fashion-mnist_seed42.json
```

Résultats obtenus :

| Métrique | Résultat |
|---|---:|
| Accuracy | 91,37 % |
| NLL | 0,2397 |
| Nombre d'images testées | 10 000 |
| Temps d'inférence | 7,24 secondes |

La matrice de confusion et les accuracies par classe sont également disponibles dans le dossier des résultats.

## 10. Livrables

Les livrables de cette contribution comprennent :

- Le manifeste de séparation des données.
- Le checkpoint de la baseline seed 42.
- L'historique d'entraînement.
- Les courbes de loss et d'accuracy.
- Les graphiques d'analyse exploratoire.
- Les métriques finales.
- La matrice de confusion.
- Les résultats par classe.

Ils sont regroupés dans `results/livrables_aminata/` pour le partage avec l'équipe.

## 11. État de la baseline et expériences complémentaires

L'architecture commune `SimpleCNN` et son interface MC Dropout sont alignées. Les seeds 43 et 44 ont été entraînées par Elias avec le protocole commun ; leur artefact GitHub contient les deux checkpoints, les historiques, les métriques et le manifeste commun. Le contrôle OneDrive du 5 décembre, consigné dans la PR #33, rapporte la confirmation des fichiers originaux de la seed 42, le chargement strict des trois checkpoints et l'identité des indices des manifestes (les empreintes brutes diffèrent à cause des fins de ligne LF/CRLF). Le checkpoint et les fichiers sources seed 42 ne sont toutefois pas inclus dans l'artefact GitHub 43/44. Les accuracies rapportées pour les checkpoints originaux sont 91,37 %, 91,52 % et 91,83 % ; ne pas présenter une moyenne à trois seeds comme recalculée par le workflow tant que les fichiers seed 42 n'y sont pas fournis.

La baseline originale doit être conservée sans écraser ses fichiers. Les campagnes réentraînées ou exploratoires doivent être identifiées séparément. Les preuves et résultats scientifiques de #38 relèvent de la recette collective.
