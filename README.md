# Probabilistic Machine Learning and Uncertainty Quantification Project

MSc2 IA — ECE Paris 2026–2027. Sujet 5 : classification d'images avec quantification de l'incertitude épistémique.

CNN classique vs MC Dropout ; Deep Ensembles optionnels. Dataset retenu :
Fashion-MNIST, avec split stratifié 80/10/10 et test officiel séparé.
Mesures : Accuracy, NLL, Brier, ECE, calibration, OOD et coût de calcul.

## Équipe
- Gémima : `feature/project-integration`
- Aminata : `feature/data-baseline`
- Elias : `feature/probabilistic-models`
- Omar : `feature/evaluation-robustness`

PR regroupées vers `dev`, puis vers `main` après revue et tests. Conserver les branches permanentes, utiliser des merge commits, synchroniser depuis dev avant chaque PR. Référencer les Issues dans les commits.

## Livrables
ZIP avec code reproductible et rapport PDF 8–12 pages hors annexes : 5 décembre 2026. Soutenance : 7 décembre.

## Branche `feature/probabilistic-models` (Elias)

Implémentation MC Dropout, quantification de l'incertitude épistémique, visualisation et Deep Ensembles (missions #12 à #17). Le suivi des tickets et la conformité au PDF sont dans [`docs/suivi-missions.md`](docs/suivi-missions.md), le détail des résultats et les commandes de reproduction dans [`docs/compte-rendu-branche.md`](docs/compte-rendu-branche.md), la formulation probabiliste dans [`docs/formulation-probabiliste.md`](docs/formulation-probabiliste.md) et la veille dans [`docs/etat-art-bayesian-cnn.md`](docs/etat-art-bayesian-cnn.md).

Le support de prise de parole d'Elias (trois slides, notes orales et tableau de
résultats à compléter après les expériences officielles) est dans
[`docs/soutenance-contribution-elias.md`](docs/soutenance-contribution-elias.md).

Démarrage rapide (CPU). Pour les expériences officielles, utiliser le
manifeste stratifié fourni par Aminata ; ne pas régénérer les indices.
Remplacer le chemin ci-dessous par celui du fichier transmis :

```powershell
python -m pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-probabilistic-models.txt
python scripts/download_datasets.py
$indices = "data/splits/fashion-mnist-split-seed42.json"
$checkpointTemplate = "results/checkpoints/baseline_{dataset}_seed{seed}.pt"
# Copier les checkpoints d'Aminata dans le dossier ciblé, ou ajuster ce modèle de chemin.
python scripts/export_predictions.py --indices $indices --checkpoint-template $checkpointTemplate --mc-passes 30
python scripts/run_mc_dropout.py --indices $indices --checkpoint results/checkpoints/baseline_fashion-mnist_seed42.pt --num-samples 30 --output results/mc_dropout_fashion-mnist_seed42_test_official.json --probs results/probs_mc_fashion-mnist_seed42_test_official.npz
python scripts/run_ensembles.py --indices $indices --checkpoints results/checkpoints/baseline_fashion-mnist_seed42.pt results/checkpoints/baseline_fashion-mnist_seed43.pt results/checkpoints/baseline_fashion-mnist_seed44.pt --mc-samples 10 --output results/deep_ensembles_fashion-mnist_official.json --probs results/probs_ensemble_fashion-mnist_test_official.npz --member-probs results/probs_ensemble_members_fashion-mnist_test_official.npz --mc-summary results/mc_dropout_fashion-mnist_seed42_test_official.json
python scripts/visualiser_incertitude.py --probs results/probs_mc_fashion-mnist_seed42_test_official.npz --figure results/figures/exemples_incertitude_official.png --histogram results/figures/histogramme_mi_official.png --report results/visualisation_incertitude_fashion-mnist_official.json
python -m pytest tests -q
```

Les checkpoints existants d'Aminata peuvent remplacer l'étape d'entraînement.
Les scripts d'inférence vérifient le dataset, les tailles de split, la seed et,
si elle est présente dans le checkpoint, l'empreinte SHA-256 du manifeste.
Sans `--indices`, tout nouveau split généré est exploratoire et ne correspond
pas au protocole stratifié officiel.

Le pipeline accepte maintenant les métadonnées de checkpoint de la branche
Aminata (`dataset_metadata.split_sizes` et
`dataset_metadata.split_manifest_sha256`) et charge les poids de `SimpleCNN`
en mode strict. Utiliser le manifeste
`results/splits/aminata_fashion-mnist_80-10-10_seed42.json` et le modèle
`results/checkpoints/baseline_aminata_fashion-mnist_seed{seed}.pt`.
Le chargement du checkpoint seed 42 réel reste à vérifier dès réception de
l'artefact : il n'est pas inclus dans le dépôt ni dans l'archive OneDrive.

Archives calibration/test par seed (identifiants stables, labels, ordre des
classes, métadonnées et chronométrage homogène, consommables par #33/#35) :

```powershell
$indices = "data/splits/fashion-mnist-split-seed42.json"
$checkpointTemplate = "results/checkpoints/baseline_{dataset}_seed{seed}.pt"
python scripts/export_predictions.py --indices $indices --checkpoint-template $checkpointTemplate --mc-passes 30
# Reprise sans écrasement après une interruption :
python scripts/export_predictions.py --indices $indices --checkpoint-template $checkpointTemplate --resume --mc-passes 30
```

Le manifeste produit est `results/predictions/fashion-mnist-run/manifest.json`.
Le choix du dataset et du découpage est fait ; les fichiers officiels d'Aminata
restent à recevoir. Les anciens chiffres Fashion-MNIST ci-dessus sont
exploratoires et ne sont pas recalculés sans ces fichiers.
Voir [`docs/recette-archives-et-chronometrage.md`](docs/recette-archives-et-chronometrage.md)
pour le format, les commandes de vérification et les conflits d'intégration.

