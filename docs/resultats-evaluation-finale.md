# Résultats de l'évaluation finale : calibration, OOD, robustesse et coûts

Responsable : Omar (issues #19 à #23). Deux campagnes sont disponibles, toutes deux produites par `scripts/run_final_evaluation.py` :
- [Résultats principaux sur les trois checkpoints originaux](../results/final/evaluation-originaux/RESULTATS.md) : `originaux-onedrive` (6 décembre 2026).
- [Contrôle de reproductibilité sur les checkpoints réentraînés](../results/final/evaluation-reentraine/RESULTATS.md) : `reentraine-omar-2026-12-05`.

> Le rapport V2 transmis au groupe utilise les originaux. Les deux campagnes ont des tableaux, figures et manifestes distincts. Ne pas les mélanger.

## Protocole
- **Données** : Fashion-MNIST, manifeste 80/10/10 d'Aminata (seed de split 42,
  SHA-256 LF `193e69f8…bacc`) : 48 000 entraînement, 6 000 validation, 6 000 calibration,
  test officiel de 10 000 images.
- **Modèle** : `SimpleCNN` commun (421 642 paramètres), seeds 42, 43 et 44, 10 époques,
  Adam (lr 1e-3, weight decay 1e-4), dropout 0,25, meilleur checkpoint en validation.
- **Méthodes** : déterministe, MC Dropout (T = 30, dropout seul réactivé), Deep Ensemble
  M = 3 (moyenne des softmax des trois checkpoints déterministes).
- **Calibration** : Temperature Scaling ajusté sur la **validation** (et non sur la calibration
  comme dans la version V7 du rapport), afin de garder la calibration intacte pour le conforme.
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

**Traçabilité.** `summary.json` enregistre la campagne, le SHA-256 de chaque checkpoint
évalué, l'empreinte du script, le commit et les trois empreintes du manifeste. Le script
refuse un checkpoint dont le dataset, la seed, le split ou l'empreinte du manifeste ne
correspondent pas. Les fins de ligne sont résolues explicitement : le manifeste en LF a
pour empreinte `193e69f8…bacc` et le même contenu en CRLF `da37638c…9341`, c'est-à-dire
l'empreinte du manifeste original sous Windows. Le champ `manifest_hash_form` de chaque
checkpoint indique la forme reconnue. Cette campagne a tourné sur la fusion locale (commit `5006e77`, non publié) de `dev`
avec les têtes #33 `e2b33bf`, #36 `bc30a9c`, #37 `174ed8e`, #34 `df4aa78` et #38 `2455ed0` ; l'empreinte du script (`8dee23b7…`) est celle de `scripts/run_final_evaluation.py` au commit `2455ed0` (seuls la docstring et les exemples ont changé depuis).

**Relancer sur les checkpoints originaux** (kit OneDrive de Gémima), dans des dossiers neufs :
```bash
# depuis la racine du dépôt, kit extrait dans originaux/
python scripts/run_final_evaluation.py --campaign originaux-onedrive \
    --checkpoint-dir originaux/checkpoints \
    --manifest originaux/splits/aminata_fashion-mnist_80-10-10_seed42.json \
    --history-dir originaux/historiques --mc-passes 30 \
    --out results/final/evaluation-originaux --predictions-dir results/predictions/originaux-onedrive
```
Sans `--history-dir`, les temps d'entraînement sont marqués « non renseigné » : les temps des
réentraînements ne sont jamais attribués aux poids d'origine. Compter environ 12 minutes par
seed sur 4 cœurs CPU.

## Campagne sur les checkpoints originaux (résultats principaux du rapport)

Dossier `results/final/evaluation-originaux/`, campagne `originaux-onedrive`, exécutée le
6 décembre 2026 avec ce même script (SHA-256 `995d4080…5542`, identique à celui de cette PR)
sur les trois checkpoints originaux d'Aminata (OneDrive du 5 décembre) :
seed 42 `f68bcf0d…`, seed 43 `e4bd869f…`, seed 44 `fb5219fd…`. La seed 42 référence le manifeste
sous sa forme CRLF, les seeds 43/44 sous sa forme LF. Le commit `aacc01c` est un commit de fusion
local de l'arbre `code/` du ZIP de rendu (non publié). Les accuracies déterministes retrouvent
exactement les valeurs d'origine (91,37 / 91,52 / 91,83 %). Les temps d'entraînement viennent des
historiques d'origine (machines différentes).

| Méthode | Accuracy (%) | NLL | ECE | AUROC OOD MI |
|---|---|---|---|---|
| Déterministe | 91,57 ± 0,23 | 0,240 | 0,0171 | sans objet |
| Déterministe + TS | 91,57 ± 0,23 | 0,233 | 0,0055 | sans objet |
| MC Dropout (T = 30) | 91,60 ± 0,21 | 0,236 | 0,0063 | **0,872 ± 0,035** |
| Deep Ensemble (M = 3) | **92,32** | **0,215** | 0,0071 | 0,821 |

Les conclusions sont les mêmes que pour la campagne réentraînée ci-dessous, qui sert de
contrôle de reproductibilité indépendant. Les deux campagnes restent dans des dossiers distincts
et ne doivent pas être mélangées.

## Résultats de la campagne réentraînée (test officiel)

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

| Méthode | 1 − max p | Entropie prédictive | Information mutuelle | FPR95 (MI) |
|---|---|---|---|---|
| Déterministe | 0,758 ± 0,024 | 0,772 ± 0,028 | sans objet (MI nulle) | sans objet |
| MC Dropout | 0,809 ± 0,017 | 0,828 ± 0,022 | **0,901 ± 0,022** | 0,603 |
| Deep Ensemble (M = 3) | 0,801 | 0,816 | 0,859 | 0,629 |

Même avec la MI, environ 60 % des images Fashion-MNIST dépassent le seuil qui détecte 95 % des
MNIST : l'AUROC est bonne, mais le score seul ne suffit pas comme filtre strict.

**Prédiction conforme (alpha = 0,1).** La couverture observée est de 0,893 à 0,897,
proche de la cible de 0,90 (l'écart reste dans la fluctuation d'un seul tirage de
calibration de 6 000 images). APS donne des ensembles de 1,12 à 1,14 classe en moyenne.
La garantie est marginale, pas par classe, et les deux scores diffèrent nettement sur la pire
classe (« Shirt ») : couverture de 0,61 à 0,65 avec LAC, contre 0,84 à 0,86 avec APS. LAC donne
des ensembles plus petits (0,95 classe en moyenne ; environ 5 % d'ensembles vides avec LAC, environ 7 % avec APS randomisé), mais il
sacrifie les classes difficiles.

**Robustesse (moyenne des 7 perturbations).** L'accuracy passe de 91,6 % (propre) à 60,2 %
(sévérité 5) pour le modèle déterministe et à 61,6 % pour le Deep Ensemble. La MI moyenne de
MC Dropout augmente de façon monotone avec la sévérité (de 0,026 à 0,077) : l'incertitude
épistémique suit bien le décalage de distribution. La rotation est la perturbation la plus
destructrice (environ 18 % d'accuracy à 35°), car l'entraînement ne comporte aucune
augmentation de données.

**Coûts (CPU, 4 threads, 10 000 images).** Déterministe : 0,19 ms par image. MC Dropout :
5,9 ms par image (30 passes, environ 30 fois plus). Deep Ensemble : 0,61 ms par image, mais
3 fois les paramètres (1,26 M) et 3 fois le temps d'entraînement (environ 495 s contre 165 s).

## Lecture critique de la campagne réentraînée
0. L'écart d'accuracy entre MC Dropout et le modèle déterministe (+0,02 point) est bien
   inférieur à l'écart-type entre seeds : **ces résultats ne démontrent pas un gain d'accuracy** (aucun test de significativité n'est rapporté).
   L'apport de MC Dropout porte sur l'incertitude, pas sur l'accuracy.
1. Le Temperature Scaling divise l'ECE du modèle déterministe par environ 2. Il améliore peu
   MC Dropout, qui est déjà presque calibré (T ≈ 0,98).
2. L'information mutuelle de MC Dropout est le **meilleur score OOD** (AUROC 0,90). Elle
   dépasse l'entropie et 1 − max p, alors que l'accuracy est la même que celle du modèle
   déterministe. C'est l'argument central du sujet 5.
3. Le Deep Ensemble (une seule combinaison de 3 membres ; sa version calibrée figure aussi dans
   les tableaux et `summary.json`) est le meilleur en accuracy, NLL, Brier, ECE et robustesse, mais avec
   M = 3 seulement sa MI détecte moins bien l'OOD que MC Dropout avec T = 30.
4. Limites : un seul dataset OOD (MNIST, assez éloigné de Fashion-MNIST), un ensemble de
   3 membres seulement, une robustesse mesurée sur 2 000 images, et des checkpoints
   réentraînés (voir la provenance ci-dessus).

## Lecture critique des résultats principaux (originaux)

- MC Dropout T=30 conserve une accuracy comparable (91,60 % contre 91,57 %), mais la MI moyenne est 0,0804 nat sur les erreurs contre 0,0210 sur les bonnes prédictions. AUROC MI OOD 0,872 (contre 0,7285 pour l'entropie déterministe).
- Le Temperature Scaling réduit l'ECE déterministe de 0,0171 à 0,0055 sans modifier l'accuracy. L'ECE MC+TS est 0,0049, la plus basse des méthodes comparées dans cette campagne.
- Deep Ensemble M=3 obtient la meilleure accuracy (92,32 %), NLL (0,2152) et Brier (0,1116) ; sa MI OOD est moins discriminante (AUROC 0,8213).
- Les couvertures conformes observées sont proches de 90 %, mais la garantie marginale n'est pas une garantie par classe. Les temps d'entraînement historiques ne sont pas strictement comparables entre machines.

## Reproduire
```bash
python scripts/aminata_train_baseline.py --dataset fashion-mnist --seed 42 --split-seed 42 \
    --epochs 10 --batch-size 128 --lr 0.001 --weight-decay 0.0001 --dropout-p 0.25   # idem 43, 44
python scripts/run_final_evaluation.py --campaign reentraine-omar-2026-12-05 --history-dir results \
    --out results/final/evaluation-reentraine --predictions-dir results/predictions/reentraine-omar-2026-12-05
```
Le script a besoin de `src/models/cnn.py` (SimpleCNN) et de `src/data/aminata_dataset.py`,
apportés par les PR #34 et #36. Les archives `.npz` vont dans `results/predictions/<campagne>/`,
qui n'est pas versionné.
