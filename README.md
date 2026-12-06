# Probabilistic Machine Learning and Uncertainty Quantification Project

MSc2 IA — ECE Paris, 2026–2027 · Sujet 5 : classification d'images et quantification de l'incertitude épistémique sur Fashion-MNIST.

Le projet compare une baseline CNN déterministe, MC Dropout et un Deep Ensemble, puis étudie la calibration, l'incertitude, la robustesse et la détection Out-of-Distribution (OOD). Les résultats des checkpoints originaux et ceux d'une campagne réentraînée sont conservés comme deux campagnes distinctes.

## Équipe et responsabilités

- **Gémima** — intégration, contrats communs, CI, reproductibilité et livraison.
- **Aminata** — données, splits officiels et baseline CNN.
- **Elias** — modèles probabilistes, MC Dropout et exports de prédictions.
- **Omar** — calibration, évaluation, OOD, robustesse, conforme et coûts.

## État de l'intégration — 6 décembre 2026

- Fusionnées dans `dev` : #33, #35, #36 et #37.
- #34 : synchronisée avec `dev`, CI verte ; nouvelle revue indépendante requise après les demandes de modifications précédentes.
- #38 : CI verte et revue de Gémima approuvée ; fusion après #34 et confirmation de compatibilité.
- #39 : CI verte (172 tests pytest et contrôles interbranches rapportés) ; revue indépendante requise.
- #40 : PR d'intégration `dev` → `main`, encore en brouillon. Au dernier contrôle, `dev` était 93 commits en avance et 0 en retard sur `main`, avec CI verte.

Voir [l'état détaillé de ma contribution](docs/rapport-contribution-integration.md), la [recette finale](docs/recette-finale.md) et les [résultats d'évaluation](docs/resultats-evaluation-finale.md).

## Installation et contrôles logiciels

Environnement de référence : Python 3.11, PyTorch 2.5.1, torchvision 0.20.1 et NumPy 2.3.5. Depuis la racine du dépôt :

```bash
python -m venv .venv
source .venv/bin/activate
# Windows PowerShell : .venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m pip check
python -m pytest
python scripts/check_environment.py
```

La CI contrôle la compilation, les tests et les contrats interbranches. Une CI verte valide les contrôles exécutés ; elle ne remplace pas l'interprétation critique des résultats scientifiques.

## Structure utile

- `src/data/` — chargement et contrats des splits Fashion-MNIST.
- `src/models/` — architecture CNN commune.
- `src/uncertainty/` — MC Dropout et décomposition de l'incertitude.
- `src/evaluation/` — métriques, calibration, conforme, OOD et shift.
- `src/experiment/` — contrats d'archives, batch d'évaluation et démonstration.
- `scripts/` — entraînement, exports, évaluations et vérifications.
- `tests/` — tests unitaires et d'intégration.
- `docs/` — protocole, architecture, résultats, recette et soutenance.

## Provenance des résultats

Les résultats des checkpoints originaux `originaux-onedrive` et ceux de la campagne réentraînée sont séparés. Ne pas agréger leurs métriques ni présenter les résultats à deux seeds du workflow #34 comme une validation à trois seeds. Les résultats de référence et leurs limites sont décrits dans [la documentation d'évaluation finale](docs/resultats-evaluation-finale.md).

## Démonstration et soutenance

La [démo HTML](docs/demo-synthetique.html) utilise des données synthétiques par défaut : elle illustre l'interface et ne constitue pas un résultat expérimental. Le [guide de soutenance de Gémima](docs/soutenance-contribution-gemima.md) contient le script oral, la démonstration et les questions à préparer.

## Livrables

Le ZIP V2 et le rapport PDF V2 ont été transmis au groupe le 6 décembre 2026. Le dépôt effectif sur la plateforme du professeur et l'accusé de réception restent à confirmer (issue #31). La PR #40 ne doit être fusionnée dans `main` qu'après les revues indépendantes et les contrôles de clôture indiqués ci-dessus.
