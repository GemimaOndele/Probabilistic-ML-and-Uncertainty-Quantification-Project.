# Soutenance — contribution d'Elias

Source de contenu pour les slides et les notes orales ; ce fichier n'est pas un export PowerPoint. Les résultats sont présentés avec leur provenance : campagne originale OneDrive, campagne réentraînée d'Omar et campagne réentraînée du workflow d'Elias ne sont pas interchangeables.

## Slide 1 — Estimer l'incertitude épistémique

**À afficher**

- Même CNN et même checkpoint pour la comparaison déterministe / MC Dropout.
- À l'inférence, activer les couches Dropout, garder les éventuelles couches BatchNorm en mode évaluation.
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

« Une prédiction déterministe ne décrit pas la variabilité des modèles compatibles avec les données. Le MC Dropout garde le même réseau et échantillonne plusieurs masques à l'inférence. La différence entre l'entropie de la prédictive moyenne et l'entropie moyenne des passes fournit notre estimateur de l'information mutuelle. C'est une mesure liée au modèle et à l'approximation, pas une probabilité d'erreur ni une garantie de détecter chaque erreur. »

## Slide 2 — Protocole commun et reproductibilité

| Élément | Protocole retenu |
|---|---|
| Dataset | Fashion-MNIST |
| Pool d'entraînement | 48 000 train / 6 000 validation / 6 000 calibration |
| Test | 10 000 exemples officiels, conservés séparément |
| Seed de split | 42 |
| Seeds d'entraînement | 42, 43, 44 |
| Passes MC | 30 |

- Un manifeste de splits commun, identifié par SHA-256.
- Checkpoints identifiés par seed et empreinte ; comparaison déterministe/MC appariée sur le même checkpoint.
- Exports calibration/test distincts, avec labels, identifiants, classes et métadonnées.

**Notes orales**

« Les trois méthodes réutilisent les mêmes indices ; changer la seed d'entraînement ne change pas le split. Les métadonnées relient chaque prédiction au checkpoint et au manifeste exact. Les archives de calibration et de test restent distinctes, et les identifiants permettent de contrôler leur séparation. »

## Slide 3 — Résultats : distinguer les campagnes

### Campagne sur les checkpoints originaux — PR #38

Les résultats publiés dans `results/final/evaluation-originaux/` proviennent des checkpoints originaux OneDrive 42/43/44, exécutés avec le script d'évaluation final d'Omar sur l'arbre d'intégration local identifié dans la PR #38. Les fichiers de résultats et la provenance sont publiés dans cette PR ; le kit binaire des checkpoints originaux reste séparé sur OneDrive.

| Mesure | Résultat publié |
|---|---:|
| Accuracy CNN déterministe moyenne | 91,57 % |
| Accuracy MC Dropout T=30 | 91,60 % |
| Accuracy Deep Ensemble M=3 | 92,32 % |
| AUROC OOD par information mutuelle MC | 0,872 |
| ECE CNN déterministe avant TS | 0,0171 |
| ECE CNN déterministe après TS | 0,0055 |

Ces chiffres sont ceux de la campagne originale. La PR #38 indique que la température est ajustée sur validation, et que la calibration conforme utilise un split indépendant. Le script, les poids et les résultats sont identifiés par empreintes ; la publication GitHub des résultats ne constitue pas une nouvelle exécution des inférences.

### Campagne réentraînée d'Omar — PR #38

Cette campagne constitue un contrôle de reproductibilité distinct ; elle ne remplace pas les poids originaux.

| Méthode | Accuracy | NLL | ECE | AUROC OOD |
|---|---:|---:|---:|---:|
| CNN déterministe | 91,59 ± 0,17 % | 0,239 | 0,0147 | 0,772 |
| CNN déterministe + TS | 91,59 ± 0,17 % | 0,234 | 0,0067 | 0,778 |
| MC Dropout T=30 | 91,61 ± 0,19 % | 0,237 | 0,0084 | 0,901 (MI) |
| Deep Ensemble M=3 | 92,20 % | 0,217 | 0,0058 | 0,859 (MI) |

Autres résultats de cette campagne : MI MC de 0,074 sur les erreurs contre 0,021 sur les bonnes prédictions ; couverture conforme alpha=0,1 de 0,893 à 0,897 ; coûts CPU rapportés de 0,19 ms/image (déterministe), 5,9 ms/image (MC ×30) et 0,61 ms/image (ensemble ×3).

### Campagne réentraînée du workflow Elias

Le workflow `.github/workflows/elias-mc-ood-retrained.yml` a terminé avec succès sur le commit `5207811a85ee27889dc0964b99b4ee09bb73fe2d` (run 47677004534). Les étapes de réentraînement 42/43/44, exports déterministes/MC T=30, OOD/shift, validation des sorties et publication de l'artefact ont réussi. L'artefact `elias-mc-ood-retrained-three-seeds` porte l'ID 16003162060.

Cette campagne est explicitement réentraînée et ne représente pas les checkpoints originaux. Le run a été déclenché sur un commit antérieur à la tête actuelle `dea6bee` ; il ne constitue donc pas une nouvelle exécution sur le HEAD actuel.

### Workflow historique Elias 43/44

Le workflow `elias-mc-ood.yml` récupère les checkpoints 43/44 de l'artefact baseline. Il fournit une campagne partielle à deux seeds et ne doit pas être présentée comme une validation finale à trois seeds.

## Slide 4 — OOD, distribution shift et limites

- ID : test officiel Fashion-MNIST.
- OOD sémantique : test MNIST ; ses labels ne sont pas comparés aux dix classes vêtements.
- Shifts contrôlés dans le workflow Elias : bruit gaussien, rotation, contraste et flou, chacun à trois sévérités.
- Scores de détection : entropie prédictive, information mutuelle et (1-\)confiance maximale ; métriques AUROC, average precision et FPR@95TPR.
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
| Les résultats réentraînés sont-ils ceux des checkpoints originaux ? | Non. Les deux campagnes sont séparées et doivent être citées avec leur provenance. |
| Le workflow 43/44 valide-t-il le protocole à trois seeds ? | Non. La campagne originale à trois checkpoints est celle publiée dans #38 ; le workflow 43/44 reste partiel. |
| Le workflow réentraîné d'Elias a-t-il fonctionné ? | Oui, run 47677004534 réussi et artefact publié, mais sur le commit 5207811, pas sur le HEAD actuel. |

## État de la PR #34 — 6 décembre 2026

- HEAD actuel : `dea6bee120df5b85f00f36ed07b745b03207fe73`.
- Synchronisation : 0 commit de retard sur `dev`.
- CI : run 47685954233 réussi.
- Les anciennes demandes de modifications d'Aminata restent enregistrées ; une nouvelle revue indépendante est nécessaire pour confirmer que la séparation entre workflow partiel #34 et campagne originale #38 répond à ses demandes.
- La revue d'Omar approuvant une tête précédente a été dismissée après de nouveaux commits. Il faut donc une nouvelle approbation sur le HEAD final.
