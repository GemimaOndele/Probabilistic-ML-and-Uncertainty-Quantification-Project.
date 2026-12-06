# Recette Elias — MC Dropout T=30 et OOD / distribution shift

## Protocole

- ID : test officiel Fashion-MNIST (10 000 exemples).
- Split commun : manifeste stratifié 48 000 / 6 000 / 6 000, split seed 42.
- Checkpoints de la recette collective : originaux seeds 42, 43 et 44.
- MC Dropout : exactement 30 passes ; seul le dropout prévu par SimpleCNN est actif.
- Les exports calibration/test conservent labels, sample IDs, classes, hash du checkpoint/manifeste et chronométrage forward.

## OOD et shifts contrôlés

Le test Fashion-MNIST propre est la référence ID. Le workflow Elias évalue quatre familles de shifts à trois sévérités : bruit gaussien (sigma 0,08/0,16/0,24), rotation (10/20/30 degrés), contraste (0,8/0,6/0,4) et flou gaussien (sigma 0,5/1,0/1,5).

MNIST test est le dataset OOD externe. Ses labels ne sont pas comparés aux dix classes vêtements : il sert uniquement à évaluer la détection OOD avec AUROC, average precision et FPR à 95 % TPR, selon trois scores (entropie prédictive, MI, 1-confiance maximale).

Les corruptions représentent un covariate shift contrôlé ; MNIST est une expérience OOD sémantique distincte. Aucun seuil n'est ajusté sur ces données.

## Statut des workflows et artefacts — 6 décembre 2026

### Workflow historique 43/44

`.github/workflows/elias-mc-ood.yml` récupère uniquement les checkpoints seeds 43/44 et le manifeste du run baseline 47307793824. Il produit donc une campagne partielle à deux seeds. Elle ne doit pas être présentée comme le résultat final à trois seeds.

### Campagne réentraînée Elias — trois seeds

`.github/workflows/elias-mc-ood-retrained.yml` réentraîne les seeds 42/43/44 avec le même manifeste officiel et le protocole baseline documenté (10 époques, batch 128, Adam 1e-3, weight decay 1e-4, dropout 0,25), puis produit les exports déterministes/MC T=30 et les sorties OOD/shift.

Cette campagne a été exécutée avec succès :
- Run GitHub Actions : [47677004534](https://github.com/GemimaOndele/Probabilistic-ML-and-Uncertainty-Quantification-Project./actions/runs/47677004534).
- Commit exécuté : `5207811a85ee27889dc0964b99b4ee09bb73fe2d`.
- Artefact : `elias-mc-ood-retrained-three-seeds`, ID 16003162060.
- Les étapes de réentraînement, export déterministe/MC, OOD/shift, validation de la matrice trois seeds et publication de l'artefact ont réussi.

Les sorties sont explicitement marquées `retrained_github_not_originals` / `retrained_campaign_not_originals`. Cette solution fournit une campagne complète à trois seeds, mais ne remplace pas l'évaluation des poids originaux d'Aminata. Le run a été exécuté sur le commit `5207811`, antérieur au HEAD final de la branche ; il ne constitue pas une nouvelle exécution sur la tête courante.

### Campagne originale — PR #38

Les fichiers originaux seed 42, leurs historiques, métriques et manifestes ont été contrôlés au niveau des fichiers. Les manifestes JSON seed 42 et seeds 43/44 ont les mêmes indices ordonnés ; les différences d'empreinte documentées correspondent à LF/CRLF. Le kit original n'est pas publié dans GitHub et reste fourni séparément.

La campagne `originaux-onedrive` a été exécutée par Omar sur les trois checkpoints originaux 42/43/44, avec son script `run_final_evaluation.py` et un arbre d'intégration local identifié dans #38. Les résultats sont publiés dans `results/final/evaluation-originaux/`. Le rapport V2 transmis au groupe utilise cette campagne : accuracy déterministe 91,57 %, MC Dropout 91,60 %, Deep Ensemble 92,32 %, AUROC MNIST par MI 0,872 (MC Dropout). Le script, les poids et les résultats sont identifiés par empreintes. La publication GitHub des fichiers ne constitue pas une nouvelle exécution des inférences sur le HEAD actuel.

La PR #38 conserve aussi `evaluation-reentraine` comme contrôle de reproductibilité. Les résultats des campagnes originales et réentraînées ne doivent jamais être agrégés.

## Commande de reproduction de la campagne originale

Après intégration des modules nécessaires et extraction du kit original, utiliser un nouveau dossier de sortie :

```bash
python scripts/run_final_evaluation.py --campaign originaux-onedrive --checkpoint-dir originaux/checkpoints --manifest originaux/splits/aminata_fashion-mnist_80-10-10_seed42.json --history-dir originaux/historiques --mc-passes 30 --out results/final/evaluation-originaux-reproduction --predictions-dir results/predictions/originaux-onedrive-reproduction
```

Adapter les chemins aux dossiers réellement extraits. Les poids originaux ne sont pas publiés dans GitHub.

## État de mes contributions

- PR #34 : fusionnée dans `dev` après approbations d'Omar et d'Aminata sur le HEAD `c6c8f52`, CI 47693912016 réussie.
- PR #37 : fusionnée dans `dev` après synchronisation avec #36 ; son workflow historique reste limité aux seeds 43/44.
- PR #39 : fusionnée dans `dev` après approbation d'Omar ; le script de synthèse vérifie les hyperparamètres, les effectifs test et la correspondance manifeste/historique, avec prise en charge LF/CRLF.
- PR #40 : intégration `dev` vers `main`, ouverte et en attente de revues indépendantes ; CI de `dev` sur `f782b54` réussie (run 47696254927).

## Limites et prochaines vérifications

- Les corruptions sont synthétiques et ne représentent pas tous les shifts réels.
- MNIST est OOD sémantique mais conserve le format 28×28 niveaux de gris.
- Les résultats restent spécifiques à SimpleCNN, Fashion-MNIST et au protocole CPU.
- Ne pas présenter le workflow historique 43/44 comme une campagne finale à trois seeds.
- Ne pas présenter la campagne réentraînée d'Elias comme l'évaluation des checkpoints originaux.
