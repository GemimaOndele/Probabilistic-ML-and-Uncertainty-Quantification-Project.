# Compte-rendu historique — branche `feature/probabilistic-models`

> **Note de statut au 6 décembre 2026 :** ce document conserve le compte rendu du checkout expérimental initial d'Elias (environnement Windows/Python 3.15/PyTorch 2.15 et ancien split 50k/5k/5k). Il ne décrit pas l'environnement commun final ni les résultats collectifs finaux. Les tickets #12–#17 ont depuis été intégrés par la PR #34, fusionnée dans `dev`. Pour les résultats et le protocole de référence, consulter [le support de soutenance actualisé](soutenance-contribution-elias.md), [la recette MC/OOD](recette-mc-ood-elias.md) et [les résultats finaux](resultats-evaluation-finale.md).

Missions GitHub attribuées à Elias (`eliascre`) : **#12 à #17**. Toutes les expériences ci-dessous ont été exécutées localement ; les chiffres proviennent des fichiers JSON de `results/` (aucun résultat inventé). Matériel : CPU uniquement (`torch 2.15.0+cpu`, `torchvision 0.29.2+cpu`, Python 3.15, Windows).

> **Mise à jour (2 décembre 2026) :** l'équipe a retenu Fashion-MNIST, le split stratifié 48 000/6 000/6 000 (seed 42), le test officiel de 10 000 images, les seeds d'entraînement 42/43/44 et 30 passes MC. Les résultats chiffrés ci-dessous restent **exploratoires** : aucun manifeste ni checkpoint officiel d'Aminata n'est encore disponible sur `feature/data-baseline` dans ce checkout. La recette sera relancée après réception de ces fichiers. Voir [`docs/recette-archives-et-chronometrage.md`](recette-archives-et-chronometrage.md).

## État des missions

| Mission | Titre | Fichiers | État |
|---|---|---|---|
| #12 | Veille scientifique Bayesian CNN / MC Dropout | `docs/etat-art-bayesian-cnn.md` | ✅ |
| #13 | Formulation mathématique et probabiliste | `docs/formulation-probabiliste.md` | ✅ |
| #14 | Monte Carlo Dropout | `src/models/cnn.py`, `src/uncertainty/mc_dropout.py`, `scripts/train_baseline.py`, `scripts/run_mc_dropout.py` | ✅ |
| #15 | Incertitude épistémique | `src/uncertainty/mc_dropout.py`, `tests/test_uncertainty.py`, `results/mc_dropout_fashion-mnist_test.json` | ✅ |
| #16 | Visualisation des prédictions incertaines | `scripts/visualiser_incertitude.py`, `results/figures/`, `results/visualisation_incertitude_fashion-mnist.json` | ✅ |
| #17 | Deep Ensembles et coût | `src/uncertainty/decomposition.py`, `scripts/run_ensembles.py`, `results/deep_ensembles_fashion-mnist.json` | ✅ |

## Données

Deux datasets du sujet 5 ont été téléchargés dans `data/raw/` (ignoré par Git) via `scripts/download_datasets.py` :

- **Fashion-MNIST** : 60 000 train / 10 000 test, images 28×28 en niveaux de gris, 10 classes, licence MIT (Xiao et al., 2017).
- **CIFAR-10** : 50 000 train / 10 000 test, images 32×32 couleur, 10 classes (Krizhevsky, 2009).

Le manifeste `results/data_manifest.json` contient les effectifs, classes, forme des images, tailles et empreintes SHA-256 des archives. **Fashion-MNIST est retenu pour les expériences** : coût CPU plus faible que CIFAR-10 et subjectivité visuelle suffisante pour étudier l'incertitude. Le chargeur accepte le manifeste stratifié officiel ; celui-ci et les checkpoints communs restent à recevoir de `feature/data-baseline`.

Protocole des résultats historiques ci-dessous : split train remélangé avec seed 42 en train (50 000) / validation (5 000) / calibration (5 000), test officiel (10 000) inchangé. Ce découpage est désormais **supersédé** par le protocole stratifié 48 000/6 000/6 000 ; les métriques ci-dessous restent exploratoires.

## Résultats (Fashion-MNIST, split test, 10 000 images)

### CNN classique (référence déterministe, dropout désactivé)

- Meilleure accuracy de validation : **0,8966** après 3 époques (seed 42, 118,9 s d'entraînement).
- Sur le test : accuracy **0,8913**, NLL **0,2897**.

### MC Dropout (checkpoint seed 42, `T = 30`, dropout `p = 0,25`)

- Accuracy **0,8879**, NLL **0,3036**, temps d'inférence **78,1 s** sur CPU.
- Entropie prédictive moyenne **0,3769 nats**, entropie attendue **0,3283**, information mutuelle **0,0486**.
- MI moyenne sur les prédictions correctes : **0,0416** ; sur les erreurs : **0,1041** (≈ 2,5×). L'incertitude épistémique est donc bien plus élevée là où le modèle se trompe.
- Le passage de `T=1` à `T=30` est nécessaire : avec une seule passe, l'information mutuelle estimée est nulle par construction (test unitaire dédié).

### Deep Ensembles avec dropout (3 membres, seeds 42/43/44, 10 passes MC par membre)

La comparaison est faite **à budget de calcul égal** : 3 membres × 10 passes = **30 passes stochastiques**, comme le MC Dropout `T=30`. Les deux méthodes utilisent le même estimateur (`src/uncertainty/decomposition.py` : entropie de la probabilité moyennée sur toutes les passes moins entropie moyenne des passes). Les valeurs de MI sont donc directement comparables.

- Accuracy **0,8959**, NLL **0,2896**, entropie prédictive **0,3860**, entropie attendue **0,3242**.
- Information mutuelle moyenne **0,0619** (contre **0,0486** pour le MC Dropout au même budget).
- MI correctes **0,0522** ; MI erreurs **0,1451** (≈ 2,8×) — même constat que pour le MC Dropout : l'incertitude épistémique est plus élevée sur les erreurs.
- Diagnostic séparé : désaccord *entre* membres **0,0186** (les membres sont plus d'accord entre eux que ne le sont les masques dropout d'un même réseau).
- Coût : **360,4 s** d'entraînement au total (3 × ~120 s) et **67,7 s** d'inférence, contre 78,1 s pour le MC Dropout à 30 passes. L'ensemble est plus rapide à l'inférence ici, mais coûte ~3× plus cher à l'entraînement.

### Visualisation

`results/figures/exemples_incertitude.png` montre 3 groupes de 5 exemples : erreurs à forte MI, bonnes prédictions à forte MI, erreurs à faible MI. `results/figures/histogramme_mi.png` compare les distributions de MI pour prédictions correctes et erronées. Le rapport JSON donne les indices exacts des exemples, leurs labels, confiances, entropies et MI.

## Commandes d'expérimentation

```powershell
# 1. Dépendances (deux étapes : index PyTorch pour les wheels CPU, puis PyPI)
python -m pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-probabilistic-models.txt

# 2. Données
python scripts/download_datasets.py

# 3. Après réception du manifeste officiel (ne pas générer un split local)
$indices = "data/splits/fashion-mnist-split-seed42.json"
$checkpointTemplate = "results/checkpoints/baseline_{dataset}_seed{seed}.pt"

# Réentraîner seulement si les checkpoints fournis ne sont pas disponibles :
foreach ($seed in 42, 43, 44) {
    python scripts/train_baseline.py --dataset fashion-mnist --epochs 3 --seed $seed --split-seed 42 --indices $indices
}

# 4. Exports officiels par seed, puis diagnostic et figures
python scripts/export_predictions.py --indices $indices --checkpoint-template $checkpointTemplate --mc-passes 30
python scripts/run_mc_dropout.py --indices $indices --checkpoint results/checkpoints/baseline_fashion-mnist_seed42.pt --num-samples 30 --output results/mc_dropout_fashion-mnist_seed42_test_official.json --probs results/probs_mc_fashion-mnist_seed42_test_official.npz
python scripts/visualiser_incertitude.py --probs results/probs_mc_fashion-mnist_seed42_test_official.npz --figure results/figures/exemples_incertitude_official.png --histogram results/figures/histogramme_mi_official.png --report results/visualisation_incertitude_fashion-mnist_official.json
python scripts/run_ensembles.py --indices $indices --checkpoints results/checkpoints/baseline_fashion-mnist_seed42.pt results/checkpoints/baseline_fashion-mnist_seed43.pt results/checkpoints/baseline_fashion-mnist_seed44.pt --mc-samples 10 --output results/deep_ensembles_fashion-mnist_official.json --probs results/probs_ensemble_fashion-mnist_test_official.npz --member-probs results/probs_ensemble_members_fashion-mnist_test_official.npz --mc-summary results/mc_dropout_fashion-mnist_seed42_test_official.json

# 6. Tests
python -m pytest tests -q
```

## Archives par seed et chronométrage (30 novembre 2026)

`scripts/export_predictions.py` produit une paire calibration/test par seed et
par méthode, avec `sample_ids` globaux, labels, ordre des classes, empreintes
des indices et du checkpoint, statut exploratoire et mesures de temps
uniquement sur les passes forward (échauffement et assemblage exclus). Le
manifeste et les métadonnées sont légibles par `experiment.batch` (#33), et
les archives par `src.evaluation.evaluate` (#35). La passe MC de détection du
nombre de classes a été supprimée : `T=30` correspond désormais à 30 passes
réelles. L'export interrompu a été terminé sans écrasement grâce à `--resume` :
6 runs (3 seeds × 2 méthodes), 12 archives, hashes et `sample_ids` vérifiés.
Détails et commandes de vérification dans
[`docs/recette-archives-et-chronometrage.md`](recette-archives-et-chronometrage.md).

## Limites et points d'intégration

- Le checkpoint baseline est produit localement par notre script : si `feature/data-baseline` fournit un checkpoint officiel plus performant, `scripts/run_mc_dropout.py` accepte un autre `--checkpoint` (le taux de dropout et le jeu de données sont lus dans la config du checkpoint).
- Le temperature scaling, l'ECE, les diagrammes de fiabilité, l'OOD et le conforme relèvent de la mission d'Omar ; nos scripts exportent les probabilités `[T, N, K]` et les tableaux d'incertitude nécessaires, sans réimplémenter ces métriques.
- Aucune expérience CIFAR-10 ni GPU n'a été réalisée ici ; les résultats sont spécifiques au CPU et à Fashion-MNIST.
- Les fichiers binaires (`.pt`, `.npz`) et les indices de splits sont ignorés par Git mais régénérables par les commandes ci-dessus.
