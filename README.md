# Probabilistic Machine Learning and Uncertainty Quantification Project

MSc2 IA — ECE Paris 2026–2027. Sujet 5 : classification d'images avec quantification de l'incertitude épistémique.

CNN classique vs MC Dropout ; Deep Ensembles optionnels. Fashion-MNIST retenu ; split officiel 80/10/10 et test indépendant. Mesures : Accuracy, NLL, Brier, ECE, calibration, OOD et coût de calcul.

## Équipe
- Gémima : `feature/project-integration`
- Aminata : `feature/data-baseline`
- Elias : `feature/probabilistic-models`
- Omar : `feature/evaluation-robustness`

PR regroupées vers `dev`, puis vers `main` après revue et tests. Conserver les branches permanentes, utiliser des merge commits, synchroniser depuis dev avant chaque PR. Référencer les Issues dans les commits.

## Livrables
ZIP avec code reproductible, rapport PDF principal (8 à 12 pages) et annexes complémentaires : 6 décembre 2026, 19 h (Paris). Soutenance : 7 décembre.

Voir README_AMINATA.md pour l'entraînement baseline et les documents scientifiques ci-dessous.


## Installation et vérification
Python 3.11 (CI de référence), CPU. Depuis la racine :
```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell : .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m pip check
python -m pytest
python scripts/check_environment.py
python -m pip freeze > results/environment.txt
```
Les dépendances directes sont figées ; environment.txt enregistre la résolution transitive de la machine. Le fichier requirements.txt ne constitue pas un verrou multi-plateforme complet. GPU : environnement séparé à valider et documenter avant comparaison.

Documents : [cadrage](docs/cadrage.md), [architecture](docs/architecture.md), [interfaces](docs/contrat-technique.md), [protocole](docs/protocole-experimental.md), [contrôle GitHub](docs/validation-github.md).

La commande de smoke test valide l'environnement et des probabilités synthétiques ; les entraînements et résultats scientifiques sont documentés séparément. Dataset configuré : Fashion-MNIST ; la sélection logicielle ne valide pas les artefacts scientifiques.
Pour les expériences futures, fixer aussi NumPy, PyTorch, CUDA et les workers de chargement ; consigner les limites de déterminisme matériel et les versions. PYTHONHASHSEED doit être défini avant le lancement si le code dépend du hash Python.


## Préparer les expériences
```bash
python -m experiment.cli validate
python -m experiment.cli plan
```
Le dataset est désormais configuré sur Fashion-MNIST. La commande `plan` ne lance pas d'entraînement. Après contrôle des artefacts et du commit de configuration, `python -m experiment.cli record --output results/run-001/manifest.json` prépare un manifeste de provenance sans inventer de résultats.
Voir [intégration et livraison](docs/integration-et-livraison.md) pour le raccordement des modules, les limites actuelles et la préparation du ZIP.

## Contrôler les exports entre modules
```bash
python -m experiment.artifacts normalize results/legacy.npz results/canonical.npz
python -m experiment.artifacts check-pair results/calibration.npz results/test.npz
```
La première commande relie les clés `probs_mc` et `mc_probs` sans modifier les valeurs. La seconde exige des identifiants réels et disjoints ; elle ne valide pas à elle seule le dataset, l'ordre des classes ou le checkpoint. Voir la [revue d'intégration du 28 novembre](docs/revue-integration-2026-11-28.md) pour les points à résoudre avec les PR #34 et #35.

## Évaluation, test combiné et livraison
Les commandes réelles d'évaluation des archives, le contrôle automatique des trois branches et la constitution du ZIP sont décrits dans [Exécution et vérification](docs/execution-et-verification.md). Le test combiné utilise des révisions scientifiques explicites sans fusionner les branches. La CI publie ses preuves et les versions résolues.
Une [contribution au rapport](docs/rapport-contribution-integration.md) décrit la partie intégration ; le rapport scientifique final reste collectif.

## Démonstration et soutenance
Une [interface HTML locale](docs/demo-synthetique.html) illustre la lecture des prédictions et incertitudes sur des données explicitement synthétiques. Voir le [mode d'emploi](docs/demo-mode-emploi.md) pour ouvrir l'exemple ou charger des archives réelles et leurs images. La [préparation de ma contribution à la soutenance](docs/soutenance-contribution-gemima.md) contient le script oral, le déroulé de démonstration et une répartition de parole proposée à confirmer en équipe.

## Rapport et recette finale
[Rapport collectif](docs/rapport-technique-collectif.md) · [Schéma d'architecture](docs/figures/architecture-fonctionnelle.svg) · [Recette finale](docs/recette-finale.md).

## Évaluation multi-seed appariée
```bash
python -m experiment.batch --manifest results/manifest-runs.json --output results/evaluation-finale
```
Le manifeste contient `schema_version: 1` et une liste `runs` d'objets avec les chemins `calibration`, `test`, `metadata` relatifs au manifeste. Fournir exactement une paire déterministe/MC pour chaque seed configurée. La commande refuse un dataset non validé, les checkpoints appariés différents, les différences d'identifiants/labels/ordre des classes et les nombres de passes incorrects. Elle produit les exports individuels et `summary.json` (moyennes, écarts-types échantillonnaux et différences appariées). Elle ne lance pas l'entraînement. Les fichiers sources doivent rester inchangés durant l'évaluation.

## Contribution probabiliste d'Elias

MC Dropout T=30, information mutuelle et Deep Ensembles ; [formulation](docs/formulation-probabiliste.md), [veille](docs/etat-art-bayesian-cnn.md), [suivi des missions](docs/suivi-missions.md), [recette MC/OOD](docs/recette-mc-ood-elias.md), [support oral](docs/soutenance-contribution-elias.md). Utiliser l'environnement commun et le manifeste officiel (seed 42, 48k/6k/6k, test 10k) ; consulter les commandes actualisées de la recette. Les trois poids originaux sont disponibles dans le kit OneDrive, mais le workflow historique GitHub ne contient que les seeds 43/44. Le workflow `elias-mc-ood-retrained.yml` est une campagne réentraînée distincte. Ne pas mélanger ses chiffres avec ceux des originaux. Les résultats définitifs d'Omar sont dans les [tableaux des checkpoints originaux](results/final/evaluation-originaux/RESULTATS.md), avec le [contrôle réentraîné](results/final/evaluation-reentraine/RESULTATS.md) et la [documentation scientifique](docs/resultats-evaluation-finale.md). Les résultats réentraînés constituent un contrôle de reproductibilité distinct ; les workflows historiques d'Elias ne sont pas la source des résultats du rapport final.

## Livraison finale

Le ZIP V2 (code intégré, résultats, checkpoints originaux, rapport PDF de 11 pages et annexes) ainsi que les slides et le script oral séparés ont été transmis au groupe WhatsApp le 6 décembre 2026. Le dépôt officiel auprès du professeur est suivi dans l'issue #31 ; ne pas assimiler transmission au groupe et dépôt confirmé. Les poids originaux ne sont pas versionnés dans ce dépôt public. Voir les [preuves de livraison](docs/livraison-finale.md) et la provenance dans chaque `summary.json`.
