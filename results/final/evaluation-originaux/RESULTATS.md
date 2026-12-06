# Résultats de l'évaluation finale

Campagne : **originaux-onedrive** (commit `aacc01c81136ba7954fa30a771109567d03ce8a5`), checkpoints : seed 42 `f68bcf0dab58`, seed 43 `e4bd869fff5e`, seed 44 `fb5219fd422e`.

Fashion-MNIST, SimpleCNN, seeds [42, 43, 44], split 80/10/10 (seed 42), test officiel 10 000 images, MC Dropout T=30. Moyenne ± écart-type échantillonnal sur les seeds (Deep Ensemble : une seule valeur).

## Performance et calibration (test officiel)

| Méthode | Accuracy (%) | NLL | Brier | ECE | MI moy. | MI correctes | MI erreurs | T |
|---|---|---|---|---|---|---|---|---|
| deterministic | 91.57 ± 0.23 | 0.2401 ± 0.0021 | 0.1226 ± 0.0020 | 0.0171 ± 0.0027 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 1 |
| deterministic+TS | 91.57 ± 0.23 | 0.2333 ± 0.0030 | 0.1216 ± 0.0021 | 0.0055 ± 0.0023 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 1.189 ± 0.038 |
| mc_dropout | 91.60 ± 0.21 | 0.2360 ± 0.0035 | 0.1223 ± 0.0020 | 0.0063 ± 0.0017 | 0.0260 ± 0.0017 | 0.0210 ± 0.0014 | 0.0804 ± 0.0048 | 1 |
| mc_dropout+TS | 91.59 ± 0.21 | 0.2355 ± 0.0038 | 0.1222 ± 0.0021 | 0.0049 ± 0.0016 | 0.0259 ± 0.0018 | 0.0210 ± 0.0014 | 0.0790 ± 0.0062 | 1.023 ± 0.039 |
| deep_ensemble (M=3) | 92.32 | 0.2152 | 0.1116 | 0.0071 | 0.0204 | 0.0154 | 0.0806 | 1 |
| deep_ensemble (M=3)+TS | 92.32 | 0.2146 | 0.1115 | 0.0059 | 0.0200 | 0.0152 | 0.0777 | 1.036 |

## Détection OOD (Fashion-MNIST test vs MNIST test)

| Méthode | AUROC 1-max p | AUROC entropie | AUROC MI | FPR95 entropie |
|---|---|---|---|---|
| deterministic | 0.7172 ± 0.0509 | 0.7285 ± 0.0533 | 0.5000 ± 0.0000 | 0.7528 ± 0.0782 |
| deterministic+TS | 0.7215 ± 0.0523 | 0.7360 ± 0.0556 | 0.5000 ± 0.0000 | 0.7517 ± 0.0784 |
| mc_dropout | 0.7790 ± 0.0440 | 0.7954 ± 0.0469 | 0.8720 ± 0.0345 | 0.6924 ± 0.0949 |
| mc_dropout+TS | 0.7785 ± 0.0432 | 0.7952 ± 0.0465 | 0.8731 ± 0.0361 | 0.6927 ± 0.0946 |
| deep_ensemble (M=3) | 0.7663 | 0.7788 | 0.8213 | 0.7290 |
| deep_ensemble (M=3)+TS | 0.7661 | 0.7792 | 0.8236 | 0.7295 |

## Prédiction conforme (alpha = 0.1, calibration indépendante 6 000 images)

| Méthode | Couverture LAC | Taille LAC | Couverture APS | Taille APS | Couverture min. classe (APS) |
|---|---|---|---|---|---|
| deterministic+TS | 0.8924 ± 0.0011 | 0.950 ± 0.004 | 0.8959 ± 0.0030 | 1.135 ± 0.009 | 0.8573 ± 0.0115 |
| mc_dropout+TS | 0.8918 ± 0.0006 | 0.950 ± 0.003 | 0.8961 ± 0.0037 | 1.137 ± 0.007 | 0.8530 ± 0.0106 |
| deep_ensemble (M=3)+TS | 0.8946 | 0.942 | 0.8898 | 1.106 | 0.8460 |

## Robustesse (7 perturbations, moyenne par sévérité, 2000 images test)

| Méthode | Sévérité | Accuracy (%) | NLL | ECE | MI moy. |
|---|---|---|---|---|---|
| deterministic | 0 | 91.13 ± 0.66 | 0.2443 ± 0.0053 | 0.0211 ± 0.0031 | 0.0000 ± 0.0000 |
| deterministic | 1 | 89.98 ± 0.48 | 0.2706 ± 0.0098 | 0.0205 ± 0.0022 | 0.0000 ± 0.0000 |
| deterministic | 2 | 86.37 ± 1.20 | 0.3785 ± 0.0237 | 0.0416 ± 0.0053 | 0.0000 ± 0.0000 |
| deterministic | 3 | 81.13 ± 2.04 | 0.5358 ± 0.0540 | 0.0638 ± 0.0095 | 0.0000 ± 0.0000 |
| deterministic | 4 | 71.00 ± 2.09 | 0.9438 ± 0.0660 | 0.1259 ± 0.0110 | 0.0000 ± 0.0000 |
| deterministic | 5 | 58.73 ± 3.17 | 1.5311 ± 0.1239 | 0.1728 ± 0.0203 | 0.0000 ± 0.0000 |
| mc_dropout | 0 | 91.15 ± 0.60 | 0.2420 ± 0.0045 | 0.0138 ± 0.0042 | 0.0266 ± 0.0011 |
| mc_dropout | 1 | 89.95 ± 0.50 | 0.2726 ± 0.0105 | 0.0188 ± 0.0020 | 0.0308 ± 0.0018 |
| mc_dropout | 2 | 86.31 ± 1.20 | 0.3817 ± 0.0246 | 0.0393 ± 0.0049 | 0.0423 ± 0.0030 |
| mc_dropout | 3 | 81.08 ± 2.09 | 0.5308 ± 0.0497 | 0.0594 ± 0.0093 | 0.0546 ± 0.0034 |
| mc_dropout | 4 | 70.95 ± 2.08 | 0.8895 ± 0.0628 | 0.1147 ± 0.0079 | 0.0721 ± 0.0048 |
| mc_dropout | 5 | 58.73 ± 3.31 | 1.3884 ± 0.1109 | 0.1533 ± 0.0189 | 0.0809 ± 0.0059 |
| deep_ensemble | 0 | 92.25 | 0.2201 | 0.0121 | 0.0202 |
| deep_ensemble | 1 | 90.93 | 0.2460 | 0.0204 | 0.0243 |
| deep_ensemble | 2 | 87.90 | 0.3430 | 0.0409 | 0.0354 |
| deep_ensemble | 3 | 83.06 | 0.4773 | 0.0525 | 0.0495 |
| deep_ensemble | 4 | 72.66 | 0.8398 | 0.1110 | 0.0666 |
| deep_ensemble | 5 | 60.35 | 1.3625 | 0.1404 | 0.0790 |

## Coûts (CPU)

| Méthode | Paramètres | Passes | Entraînement (s) | Inférence (ms/image) |
|---|---|---|---|---|
| deterministic | 421,642 | 1 | 387.8 ± 172.8 | 0.2489 ± 0.0194 |
| mc_dropout | 421,642 | 30 | 387.8 ± 172.8 | 7.4933 ± 0.5299 |
| deep_ensemble (M=3) | 1,264,926 | 3 | 1163.4 | 0.7209 |
