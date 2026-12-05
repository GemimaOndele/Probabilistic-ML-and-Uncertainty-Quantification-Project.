# Résultats de l'évaluation finale

Campagne : **reentraine-omar-2026-12-05** (commit `5006e77464acd85f28bb8af7cf92780f1b584a3a`), checkpoints : seed 42 `073d625941cb`, seed 43 `2618ee8cc693`, seed 44 `a9f48f5e74e4`.

Fashion-MNIST, SimpleCNN, seeds [42, 43, 44], split 80/10/10 (seed 42), test officiel 10 000 images, MC Dropout T=30. Moyenne ± écart-type échantillonnal sur les seeds (Deep Ensemble : une seule valeur).

## Performance et calibration (test officiel)

| Méthode | Accuracy (%) | NLL | Brier | ECE | MI moy. | MI correctes | MI erreurs | T |
|---|---|---|---|---|---|---|---|---|
| deterministic | 91.59 ± 0.17 | 0.2393 ± 0.0042 | 0.1225 ± 0.0027 | 0.0147 ± 0.0052 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 1 |
| deterministic+TS | 91.59 ± 0.17 | 0.2342 ± 0.0031 | 0.1219 ± 0.0028 | 0.0067 ± 0.0033 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 1.142 ± 0.101 |
| mc_dropout | 91.61 ± 0.19 | 0.2367 ± 0.0037 | 0.1225 ± 0.0028 | 0.0084 ± 0.0013 | 0.0253 ± 0.0026 | 0.0209 ± 0.0027 | 0.0740 ± 0.0009 | 1 |
| mc_dropout+TS | 91.61 ± 0.19 | 0.2362 ± 0.0034 | 0.1224 ± 0.0028 | 0.0072 ± 0.0018 | 0.0253 ± 0.0028 | 0.0207 ± 0.0024 | 0.0753 ± 0.0064 | 0.982 ± 0.097 |
| deep_ensemble (M=3) | 92.20 | 0.2174 | 0.1134 | 0.0058 | 0.0176 | 0.0138 | 0.0625 | 1 |
| deep_ensemble (M=3)+TS | 92.19 | 0.2172 | 0.1134 | 0.0053 | 0.0175 | 0.0137 | 0.0620 | 1.013 |

## Détection OOD (Fashion-MNIST test vs MNIST test)

| Méthode | AUROC 1-max p | AUROC entropie | AUROC MI | FPR95 entropie |
|---|---|---|---|---|
| deterministic | 0.7581 ± 0.0240 | 0.7723 ± 0.0283 | 0.5000 ± 0.0000 | 0.7042 ± 0.0465 |
| deterministic+TS | 0.7615 ± 0.0223 | 0.7780 ± 0.0255 | 0.5000 ± 0.0000 | 0.7037 ± 0.0466 |
| mc_dropout | 0.8093 ± 0.0173 | 0.8280 ± 0.0220 | 0.9011 ± 0.0218 | 0.6388 ± 0.0540 |
| mc_dropout+TS | 0.8093 ± 0.0191 | 0.8276 ± 0.0224 | 0.9001 ± 0.0177 | 0.6385 ± 0.0568 |
| deep_ensemble (M=3) | 0.8007 | 0.8161 | 0.8593 | 0.6551 |
| deep_ensemble (M=3)+TS | 0.8007 | 0.8164 | 0.8601 | 0.6555 |

## Prédiction conforme (alpha = 0.1, calibration indépendante 6 000 images)

| Méthode | Couverture LAC | Taille LAC | Couverture APS | Taille APS | Couverture min. classe (APS) |
|---|---|---|---|---|---|
| deterministic+TS | 0.8933 ± 0.0036 | 0.953 ± 0.002 | 0.8971 ± 0.0038 | 1.136 ± 0.015 | 0.8527 ± 0.0127 |
| mc_dropout+TS | 0.8937 ± 0.0024 | 0.954 ± 0.001 | 0.8974 ± 0.0046 | 1.137 ± 0.016 | 0.8430 ± 0.0056 |
| deep_ensemble (M=3)+TS | 0.8964 | 0.948 | 0.8935 | 1.116 | 0.8450 |

## Robustesse (7 perturbations, moyenne par sévérité, 2000 images test)

| Méthode | Sévérité | Accuracy (%) | NLL | ECE | MI moy. |
|---|---|---|---|---|---|
| deterministic | 0 | 91.57 ± 0.32 | 0.2451 ± 0.0032 | 0.0192 ± 0.0035 | 0.0000 ± 0.0000 |
| deterministic | 1 | 90.23 ± 0.34 | 0.2693 ± 0.0048 | 0.0195 ± 0.0009 | 0.0000 ± 0.0000 |
| deterministic | 2 | 87.06 ± 0.64 | 0.3706 ± 0.0138 | 0.0436 ± 0.0070 | 0.0000 ± 0.0000 |
| deterministic | 3 | 82.05 ± 1.19 | 0.5200 ± 0.0222 | 0.0641 ± 0.0129 | 0.0000 ± 0.0000 |
| deterministic | 4 | 71.99 ± 1.32 | 0.8962 ± 0.0527 | 0.1212 ± 0.0113 | 0.0000 ± 0.0000 |
| deterministic | 5 | 60.24 ± 1.60 | 1.4329 ± 0.1174 | 0.1595 ± 0.0134 | 0.0000 ± 0.0000 |
| mc_dropout | 0 | 91.42 ± 0.37 | 0.2431 ± 0.0045 | 0.0154 ± 0.0063 | 0.0257 ± 0.0022 |
| mc_dropout | 1 | 90.19 ± 0.33 | 0.2720 ± 0.0083 | 0.0208 ± 0.0049 | 0.0295 ± 0.0029 |
| mc_dropout | 2 | 86.98 ± 0.70 | 0.3761 ± 0.0167 | 0.0450 ± 0.0093 | 0.0404 ± 0.0030 |
| mc_dropout | 3 | 81.98 ± 1.08 | 0.5199 ± 0.0244 | 0.0624 ± 0.0147 | 0.0511 ± 0.0025 |
| mc_dropout | 4 | 72.05 ± 1.33 | 0.8598 ± 0.0383 | 0.1129 ± 0.0122 | 0.0668 ± 0.0015 |
| mc_dropout | 5 | 60.20 ± 1.52 | 1.3293 ± 0.0806 | 0.1425 ± 0.0153 | 0.0769 ± 0.0012 |
| deep_ensemble | 0 | 91.95 | 0.2225 | 0.0107 | 0.0172 |
| deep_ensemble | 1 | 91.01 | 0.2474 | 0.0190 | 0.0211 |
| deep_ensemble | 2 | 88.13 | 0.3398 | 0.0427 | 0.0321 |
| deep_ensemble | 3 | 83.80 | 0.4704 | 0.0608 | 0.0454 |
| deep_ensemble | 4 | 73.71 | 0.7928 | 0.1083 | 0.0643 |
| deep_ensemble | 5 | 61.59 | 1.2705 | 0.1360 | 0.0731 |

## Coûts (CPU)

| Méthode | Paramètres | Passes | Entraînement (s) | Inférence (ms/image) |
|---|---|---|---|---|
| deterministic | 421,642 | 1 | 164.9 ± 15.2 | 0.2000 ± 0.0102 |
| mc_dropout | 421,642 | 30 | 164.9 ± 15.2 | 5.8400 ± 0.1044 |
| deep_ensemble (M=3) | 1,264,926 | 3 | 494.6 | 0.5884 |
