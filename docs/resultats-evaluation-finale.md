# Résultats de l'évaluation finale : calibration, OOD, robustesse et coûts

Responsable : Omar (issues #19 à #23). Tous les chiffres viennent de
`results/final/evaluation/` (tableaux CSV, `summary.json`, `RESULTATS.md`, figures),
produits par `scripts/run_final_evaluation.py`.

## Protocole
- **Données** : Fashion-MNIST, manifeste 80/10/10 d'Aminata (seed de split 42,
  SHA-256 LF `193e69f8…bacc`) : 48 000 entraînement, 6 000 validation, 6 000 calibration,
  test officiel de 10 000 images.
- **Modèle** : `SimpleCNN` commun (421 642 paramètres), seeds 42, 43 et 44, 10 époques,
  Adam (lr 1e-3, weight decay 1e-4), dropout 0,25, meilleur checkpoint en validation.
- **Méthodes** : déterministe, MC Dropout (T = 30, dropout seul réactivé), Deep Ensemble
  M = 3 (moyenne des softmax des trois checkpoints déterministes).
- **Calibration** : Temperature Scaling ajusté sur la validation.
- **Prédiction conforme** : LAC et APS, alpha = 0,1, ajustée sur la calibration
  (6 000 images jamais utilisées pour l'entraînement ni pour la sélection du checkpoint).
- **OOD** : test MNIST (10 000 images), normalisé avec les statistiques de Fashion-MNIST.
- **Robustesse** : 7 perturbations (bruit gaussien, sel-poivre, flou, contraste,
  luminosité, occlusion, rotation) × 5 sévérités, sur un sous-ensemble stratifié fixe de
  2 000 images test (200 par classe), identique pour toutes les méthodes.
- **Agrégation** : moyenne ± écart-type échantillonnal sur les 3 seeds. Le Deep Ensemble
  n'a qu'une valeur, car il utilise les trois seeds à la fois.

### Provenance des checkpoints
Les checkpoints originaux sont sur le OneDrive de l'équipe. Je n'y avais pas accès depuis
l'environnement d'exécution, et l'artefact GitHub Actions des seeds 43/44 n'était pas
téléchargeable. J'ai donc **réentraîné les trois seeds** avec `scripts/aminata_train_baseline.py`
et exactement le même protocole (CPU, Python 3.11, torch 2.5.1, numpy 2.3.5). Le manifeste
régénéré est identique à l'original. Accuracy sur le test officiel :

| Seed | Checkpoint original | Checkpoint réentraîné |
|---|---:|---:|
| 42 | 91,37 % | 91,40 % |
| 43 | 91,52 % | 91,64 % |
| 44 | 91,83 % | 91,74 % |

Les écarts (≤ 0,12 point) viennent du non-déterminisme CPU et de la version de PyTorch.
Pour obtenir les chiffres exacts sur les checkpoints originaux, il suffit de relancer le
script avec `--checkpoint-dir <dossier OneDrive>` (environ 12 minutes par seed sur 4 cœurs CPU).

## Résultats principaux (test officiel)

| Méthode | Accuracy (%) | NLL | Brier | ECE |
|---|---|---|---|---|
| Déterministe | 91,59 ± 0,17 | 0,239 ± 0,004 | 0,123 ± 0,003 | 0,0147 ± 0,0052 |
| Déterministe + TS | 91,59 ± 0,17 | 0,234 ± 0,003 | 0,122 ± 0,003 | 0,0067 ± 0,0033 |
| MC Dropout (T = 30) | 91,61 ± 0,19 | 0,237 ± 0,004 | 0,123 ± 0,003 | 0,0084 ± 0,0013 |
| MC Dropout + TS | 91,61 ± 0,19 | 0,236 ± 0,003 | 0,122 ± 0,003 | 0,0072 ± 0,0018 |
| Deep Ensemble (M = 3) | **92,20** | **0,217** | **0,113** | **0,0058** |

**Incertitude épistémique.** Avec MC Dropout, l'information mutuelle (MI) moyenne vaut
0,074 sur les erreurs contre 0,021 sur les bonnes prédictions, soit 3,5 fois plus.

**Détection OOD (Fashion-MNIST contre MNIST), AUROC :**

| Méthode | 1 − max p | Entropie prédictive | Information mutuelle |
|---|---|---|---|
| Déterministe | 0,758 ± 0,024 | 0,772 ± 0,028 | sans objet (MI nulle) |
| MC Dropout | 0,809 ± 0,017 | 0,828 ± 0,022 | **0,901 ± 0,022** |
| Deep Ensemble (M = 3) | 0,801 | 0,816 | 0,859 |

**Prédiction conforme (alpha = 0,1).** La couverture observée est de 0,893 à 0,897,
proche de la cible de 0,90 (l'écart reste dans la fluctuation d'un seul tirage de
calibration de 6 000 images). APS donne des ensembles de 1,12 à 1,14 classe en moyenne.
La couverture de la pire classe (« Shirt ») tombe entre 0,84 et 0,86 selon la seed : la garantie est
marginale, pas par classe.

**Robustesse (moyenne des 7 perturbations).** L'accuracy passe de 91,6 % (propre) à 60,2 %
(sévérité 5) pour le modèle déterministe et à 61,6 % pour le Deep Ensemble. La MI moyenne de
MC Dropout augmente de façon monotone avec la sévérité (de 0,026 à 0,077) : l'incertitude
épistémique suit bien le décalage de distribution. La rotation est la perturbation la plus
destructrice (environ 18 % d'accuracy à 35°), car l'entraînement ne comporte aucune
augmentation de données.

**Coûts (CPU, 4 threads, 10 000 images).** Déterministe : 0,19 ms par image. MC Dropout :
5,9 ms par image (30 passes, environ 30 fois plus). Deep Ensemble : 0,61 ms par image, mais
3 fois les paramètres (1,26 M) et 3 fois le temps d'entraînement (environ 495 s contre 165 s).

## Lecture critique
1. Le Temperature Scaling divise l'ECE du modèle déterministe par environ 2. Il améliore peu
   MC Dropout, qui est déjà presque calibré (T ≈ 0,98).
2. L'information mutuelle de MC Dropout est le **meilleur score OOD** (AUROC 0,90). Elle
   dépasse l'entropie et 1 − max p, alors que l'accuracy est la même que celle du modèle
   déterministe. C'est l'argument central du sujet 5.
3. Le Deep Ensemble est le meilleur en accuracy, NLL, Brier, ECE et robustesse, mais avec
   M = 3 seulement sa MI détecte moins bien l'OOD que MC Dropout avec T = 30.
4. Limites : un seul dataset OOD (MNIST, assez éloigné de Fashion-MNIST), un ensemble de
   3 membres seulement, une robustesse mesurée sur 2 000 images, et des checkpoints
   réentraînés (voir la provenance ci-dessus).

## Reproduire
```bash
python scripts/aminata_train_baseline.py --dataset fashion-mnist --seed 42 --split-seed 42 \
    --epochs 10 --batch-size 128 --lr 0.001 --weight-decay 0.0001 --dropout-p 0.25   # idem 43, 44
python scripts/run_final_evaluation.py --mc-passes 30 --out results/final/evaluation
```
Le script a besoin de `src/models/cnn.py` (SimpleCNN) et de `src/data/aminata_dataset.py`,
apportés par les PR #34 et #36. Les archives `.npz` vont dans `results/predictions/final/`,
qui n'est pas versionné.
