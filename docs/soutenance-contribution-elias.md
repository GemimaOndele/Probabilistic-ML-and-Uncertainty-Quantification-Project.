# Soutenance — contribution d'Elias

Ce document prépare la partie MC Dropout, incertitude épistémique et expériences associées. Il distingue les résultats sur checkpoints originaux, la campagne réentraînée d'Omar et le workflow réentraîné d'Elias.

## Slide 1 — Estimer l'incertitude épistémique

**À afficher**

- Même architecture et même checkpoint pour la comparaison déterministe / MC Dropout.
- En mode MC, seul le dropout prévu par SimpleCNN est réactivé.
- Approximation de la prédictive :

\[
p(y\mid x,\mathcal D) \approx \frac{1}{T}\sum_{t=1}^{T}
\operatorname{softmax}(f_{w_t}(x)), \quad T=30.
\]

- Incertitude épistémique estimée par l'information mutuelle :

\[
I[y,w\mid x,\mathcal D]
= H\!\left[\mathbb E_w p(y\mid x,w)\right]
- \mathbb E_w H[p(y\mid x,w)].
\]

**Notes orales**

« Une prédiction déterministe ne décrit pas la variabilité des prédictions obtenues avec différents masques dropout. MC Dropout garde le même réseau et échantillonne plusieurs masques à l'inférence. La différence entre l'entropie de la prédictive moyenne et l'entropie moyenne des passes fournit notre estimateur de l'information mutuelle. C'est une mesure d'incertitude liée au modèle et à l'approximation, pas une probabilité d'erreur ni une garantie de détecter chaque erreur. »

## Slide 2 — Protocole commun et reproductibilité

| Élément | Protocole retenu |
|---|---|
| Dataset | Fashion-MNIST |
| Pool d'entraînement | 48 000 train / 6 000 validation / 6 000 calibration |
| Test | 10 000 exemples officiels, conservés séparément |
| Seed de split | 42 |
| Seeds d'entraînement | 42, 43, 44 |
| Passes MC | 30 |

- Manifeste de splits commun, identifié par SHA-256.
- Checkpoints identifiés par seed et empreinte.
- Comparaison déterministe/MC appariée sur le même checkpoint.
- Exports calibration/test distincts, avec labels, identifiants, classes et métadonnées.

**Notes orales**

« Les trois seeds d'entraînement réutilisent les mêmes indices : changer la seed du modèle ne change pas le split. Les métadonnées relient chaque prédiction au checkpoint et au manifeste exact. Les archives de calibration et de test restent distinctes, et les identifiants permettent de contrôler leur séparation. »

## Slide 3 — Résultats : distinguer les campagnes

### Campagne sur les checkpoints originaux — PR #38

Les résultats principaux du rapport V2 proviennent des checkpoints originaux OneDrive 42/43/44, évalués par le script final d'Omar. Les résultats et leur provenance sont publiés dans `results/final/evaluation-originaux/`. Les poids originaux restent fournis séparément dans le kit OneDrive.

| Mesure | Résultat publié |
|---|---:|
| Accuracy CNN déterministe moyenne | 91,57 % |
| Accuracy MC Dropout T=30 | 91,60 % |
| Accuracy Deep Ensemble M=3 | 92,32 % |
| AUROC OOD par information mutuelle MC | 0,872 |
| ECE CNN déterministe avant TS | 0,0171 |
| ECE CNN déterministe après TS | 0,0055 |

La température est ajustée sur validation ; la prédiction conforme utilise un split de calibration indépendant. Les poids, le script et les résultats sont identifiés par empreintes. La publication des fichiers ne signifie pas que les inférences ont été relancées sur le HEAD GitHub actuel.

### Campagne réentraînée d'Omar — PR #38

Cette campagne constitue un contrôle de reproductibilité distinct ; elle ne remplace pas les checkpoints originaux.

| Méthode | Accuracy | NLL | ECE | AUROC OOD |
|---|---:|---:|---:|---:|
| CNN déterministe | 91,59 ± 0,17 % | 0,239 | 0,0147 | 0,772 |
| CNN déterministe + TS | 91,59 ± 0,17 % | 0,234 | 0,0067 | 0,778 |
| MC Dropout T=30 | 91,61 ± 0,19 % | 0,237 | 0,0084 | 0,901 (MI) |
| Deep Ensemble M=3 | 92,20 % | 0,217 | 0,0058 | 0,859 (MI) |

Autres résultats de cette campagne : MI MC moyenne de 0,074 sur les erreurs contre 0,021 sur les bonnes prédictions ; couverture conforme alpha=0,1 de 0,893 à 0,897 ; coûts CPU rapportés de 0,19 ms/image (déterministe), 5,9 ms/image (MC ×30) et 0,61 ms/image (ensemble ×3).

### Campagne réentraînée du workflow Elias

Le workflow `.github/workflows/elias-mc-ood-retrained.yml` a terminé avec succès sur le commit `5207811a85ee27889dc0964b99b4ee09bb73fe2d` (run 47677004534). Le réentraînement 42/43/44, les exports déterministes/MC T=30, l'évaluation OOD/shift, la validation des sorties et la publication de l'artefact ont réussi. L'artefact `elias-mc-ood-retrained-three-seeds` porte l'ID 16003162060.

Cette campagne est explicitement réentraînée et ne représente pas les checkpoints originaux. Le run a été déclenché sur un commit antérieur à la tête finale de la branche ; il ne constitue donc pas une nouvelle exécution sur le HEAD actuel.

### Workflow historique Elias 43/44

Le workflow `elias-mc-ood.yml` récupère les checkpoints 43/44 de l'artefact baseline. Il fournit une campagne partielle à deux seeds et ne doit pas être présentée comme une validation finale à trois seeds.

## Slide 4 — OOD, distribution shift et limites

- La campagne principale publiée dans #38 évalue MNIST comme OOD sémantique et sept familles de perturbations à cinq sévérités.
- Le workflow réentraîné d'Elias évalue quatre familles de shift à trois sévérités : bruit gaussien, rotation, contraste et flou.
- Les scores considérés sont l'entropie prédictive, l'information mutuelle et 1 - probabilité maximale ; les métriques incluent AUROC, average precision et FPR@95TPR.
- Les corruptions synthétiques ne représentent pas tous les shifts réels. Les résultats restent spécifiques à SimpleCNN, Fashion-MNIST et au protocole CPU.

**Notes orales**

« Nous séparons performance de classification, calibration, incertitude et coût. Une MI élevée sur les erreurs est une association observée, pas une preuve que l'incertitude détecte toutes les erreurs. Nous conservons une provenance distincte pour les checkpoints originaux et les réentraînements. »

## Questions probables

| Question | Réponse courte |
|---|---|
| Pourquoi le même checkpoint ? | Pour isoler l'effet du mode d'inférence déterministe ou MC. |
| Pourquoi 30 passes MC ? | C'est le protocole fixé et journalisé pour les comparaisons. |
| La MI est-elle une probabilité d'erreur ? | Non. C'est une estimation d'incertitude épistémique dépendante du modèle et de l'approximation. |
| Pourquoi la même seed de split ? | Pour apparier les exemples entre méthodes et seeds d'entraînement. |
| Les résultats réentraînés sont-ils ceux des checkpoints originaux ? | Non. Les campagnes sont séparées et doivent être citées avec leur provenance. |
| Le workflow 43/44 valide-t-il le protocole à trois seeds ? | Non. Il est partiel ; les résultats originaux à trois checkpoints sont publiés séparément dans #38. |
| Le workflow réentraîné d'Elias a-t-il fonctionné ? | Oui, run 47677004534 et artefact 16003162060 ; il a été exécuté sur le commit 5207811, pas sur le HEAD actuel. |

## État GitHub au 6 décembre 2026

- PR #34 — MC Dropout et incertitude : fusionnée dans `dev` après approbations d'Omar et d'Aminata sur le HEAD `c6c8f52` ; CI 47693912016 réussie.
- PR #37 — baseline multi-seed 43/44 : fusionnée dans `dev` après intégration de #36 ; le diff résiduel portait sur le workflow et le script de synthèse.
- PR #39 — validation multi-seed et support : fusionnée dans `dev` après approbation d'Omar ; CI verte et contrôles de l'archive de soutenance.
- PR #40 — intégration de `dev` vers `main` : ouverte, en attente d'approbations indépendantes et de fusion. CI de `dev` sur `f782b54` réussie (run 47696254927).

## À terminer pour ma partie

- Vérifier que les slides utilisent les chiffres de la campagne originale de #38 pour le rapport V2.
- Garder les chiffres des campagnes réentraînées séparés.
- Si l'artefact du workflow Elias est cité, préciser le commit d'exécution et le statut réentraîné.
- Faire une répétition chronométrée de la partie MC Dropout, des résultats et des limites.
- Vérifier les supports après intégration finale dans `main`.
