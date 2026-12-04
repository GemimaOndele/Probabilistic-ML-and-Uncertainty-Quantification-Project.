# Recette des archives par seed et chronométrage homogène (2 décembre 2026)

Cette note répond à la demande de revue de la PR #34 : produire des archives
calibration/test par seed avec identifiants stables, labels, ordre des classes
et métadonnées, puis harmoniser le chronométrage. Elle prépare l'intégration
avec #33 (`experiment`) et #35 (`src/evaluation`) **sans fusion ni suppression
de branche**.

## Protocole retenu et statut scientifique

L'équipe a retenu Fashion-MNIST et le split stratifié du pool train en
48 000 / 6 000 / 6 000 (seed 42), avec le test officiel de 10 000 images
conservé séparément. Les seeds d'entraînement sont 42, 43 et 44 ; MC Dropout
utilise 30 passes.

Au 2 décembre, `origin/feature/data-baseline` pointe encore sur `dev` et aucun
manifeste ni checkpoint d'Aminata n'est présent dans ce checkout. Les anciens
résultats 50 000 / 5 000 / 5 000 restent donc **exploratoires** : aucun
résultat scientifique aligné sur le protocole retenu n'est revendiqué ici.
Les scripts acceptent désormais `--indices <manifeste officiel>`, vérifient
les tailles, l'ordre du test, la stratification locale et l'empreinte
SHA-256 lorsqu'elle est enregistrée dans le checkpoint.

À réception du manifeste et des checkpoints, lancer les exports sur ce
manifeste exact (ajuster les chemins aux fichiers transmis) :

```powershell
$indices = "data/splits/fashion-mnist-split-seed42.json"
$checkpoints = "results/checkpoints/baseline_{dataset}_seed{seed}.pt"
python scripts/export_predictions.py --indices $indices --checkpoint-template $checkpoints --mc-passes 30
python scripts/run_mc_dropout.py --indices $indices --checkpoint results/checkpoints/baseline_fashion-mnist_seed42.pt --num-samples 30 --output results/mc_dropout_fashion-mnist_seed42_test_official.json --probs results/probs_mc_fashion-mnist_seed42_test_official.npz
python scripts/run_ensembles.py --indices $indices --checkpoints results/checkpoints/baseline_fashion-mnist_seed42.pt results/checkpoints/baseline_fashion-mnist_seed43.pt results/checkpoints/baseline_fashion-mnist_seed44.pt --mc-samples 10 --output results/deep_ensembles_fashion-mnist_official.json --probs results/probs_ensemble_fashion-mnist_test_official.npz --member-probs results/probs_ensemble_members_fashion-mnist_test_official.npz --mc-summary results/mc_dropout_fashion-mnist_seed42_test_official.json
python scripts/visualiser_incertitude.py --probs results/probs_mc_fashion-mnist_seed42_test_official.npz --figure results/figures/exemples_incertitude_official.png --histogram results/figures/histogramme_mi_official.png --report results/visualisation_incertitude_fashion-mnist_official.json
```

Sans `--indices`, le chemin legacy demeure réservé à la reproduction des
résultats exploratoires ; il ne certifie pas la stratification du protocole
officiel.

## Format produit

`python scripts/export_predictions.py --indices <manifeste officiel> --mc-passes 30` crée un dossier neuf
contenant, pour chaque seed (42, 43, 44) et chaque méthode
(`deterministic`, `mc_dropout`) :

| Fichier | Contenu |
|---|---|
| `seed-<s>-<method>-calibration.npz` / `-test.npz` | une seule clé de prédiction (`probs [N,K]` ou `mc_probs [T,N,K]`), `labels [N]` entiers, `sample_ids [N]` chaînes uniques |
| `seed-<s>-<method>-<split>-metadata.json` | `schema_version=1`, nom canonique du dataset, split, seeds, `checkpoint_id` avec empreinte, `class_names` ordonnés, nombre de passes, chronométrage, environnement, empreintes des indices et du manifeste de données, statut exploratoire |
| `manifest.json` | une entrée par paire seed × méthode avec `calibration`, `test`, `metadata` (chemins relatifs) et SHA-256 des deux archives |
| `timing.json` | détail des mesures par seed, split et méthode |

Les identifiants sont construits comme `Fashion-MNIST:calibration:000123` et
`Fashion-MNIST:test:000007`. Ils sont identiques pour toutes les seeds et
toutes les méthodes d'un même split, et disjoints entre calibration et test.
L'ordre des classes est lu dans `results/data_manifest.json` et recopié dans
chaque métadonnée. Les écritures sont exclusives : une seconde exécution ne
peut pas écraser une archive existante.

Après une interruption, `--resume` complète l'export sans rien écraser : les
paires déjà écrites sont relues et vérifiées (dataset, split, seed, méthode,
classes, nombre de passes, `sample_ids`, empreintes), seules les paires
manquantes sont calculées, puis `manifest.json` et `timing.json` sont
reconstruits à partir de l'ensemble des paires présentes. Une paire partielle
(archive sans métadonnées, ou l'inverse) est refusée explicitement.

```powershell
$indices = "data/splits/fashion-mnist-split-seed42.json"
$checkpoints = "results/checkpoints/baseline_{dataset}_seed{seed}.pt"
python scripts/export_predictions.py --indices $indices --checkpoint-template $checkpoints --seeds 44 --resume --mc-passes 30
```

## Chronométrage

Un seul périmètre est utilisé par `export_predictions.py`,
`run_mc_dropout.py` et `run_ensembles.py` via `utils.time_inference` :
**les passes forward uniquement**. Le chargement des données, l'assemblage
des tenseurs, l'échauffement (32 exemples) et la synchronisation CUDA sont
hors mesure ; la graine est restaurée après échauffement pour que les passes
MC comptées soient reproductibles. Chaque JSON porte `timing_scope` et
`timing_seconds` (durée, exemple/image, nombre de passes, batch, device).

Deux corrections accompagnent cette harmonisation :

- `predict_mc` déduit le nombre de classes de la dernière couche linéaire ;
  l'ancienne passe de détection consommait un masque dropout non compté dans
  le budget annoncé (31 passes réelles pour `T=30`).
- `run_ensembles.py` ne compare plus le MC Dropout qu'à un résumé de même
  dataset, split, effectif et budget de passes ; son export canonique
  aplatit `[M,T,N,K]` en `mc_probs [M*T,N,K]`, la forme détaillée restant
  dans un fichier de diagnostic séparé.

## Commandes de vérification interbranches

Déposer temporairement les sources de #33 et #35 (sans fusion), puis :

```powershell
python -c "from src.experiment.artifacts import validate_pair; print(validate_pair('<cal.npz>', '<test.npz>'))"
python -m src.experiment.evaluate --cal <cal.npz> --test <test.npz> --metadata <meta.json> --output <dossier_neuf>
python -m src.evaluation.evaluate --method mc_dropout --dataset Fashion-MNIST --seed 42 --cal <cal.npz> --test <test.npz> --out <dossier_neuf>
python -m src.experiment.batch --manifest <dossier>/manifest.json --output <dossier_neuf>
```

La dernière commande exige les six paires (3 seeds × 2 méthodes) et vérifie
que les identifiants, labels, classes, checkpoints et nombres de passes sont
cohérents entre les méthodes.

## Réconciliation prévue à l'intégration

Les fichiers communs divergent et seront réconciliés dans une branche
d'intégration, sans supprimer les branches spécialisées :

| Fichier | #33 | #34 (cette branche) | Décision proposée |
|---|---|---|---|
| `.github/workflows/ci.yml` | Python 3.11, torch 2.5.1, tests combinés | Python 3.12, torch 2.15.0+cpu | Conserver Python 3.12 (dépendances réellement installées ici) et le contrôle combiné ; mettre à jour le pin #34 dans `check_cross_branch.py` |
| `requirements.txt` / `requirements-probabilistic-models.txt` | numpy 2.3.5, pytest 8.3.5 | numpy 2.5.4, pytest 9.2.0 | Choisir un seul jeu de versions figées, puis rejouer les deux suites |
| `.gitignore` | `results/*` avec `.gitkeep` | `*.npz`, `*.pt`, `results/splits/` | Garder les binaires ignorés et suivre uniquement manifestes, métadonnées et courbes légères |
| `README.md`, `docs/contrat-technique.md`, `src/*/__init__.py` | contrats et commandes communs | quickstart et modules scientifiques | Fusionner les sections, conserver les noms canoniques et les deux jeux de commandes |
| `configs/experiment.json` | dataset `null`, 80/10/10 | noms minuscules, splits 50/5/5 | Arbitrer avec Aminata (#5–#11) avant la recette définitive |

Aucun résultat scientifique définitif n'est revendiqué dans cette note :
elle documente un contrat d'échange logiciel et des preuves d'exécution.
