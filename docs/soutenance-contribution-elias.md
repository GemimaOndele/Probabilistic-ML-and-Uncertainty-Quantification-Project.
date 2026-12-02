# Soutenance — contribution d'Elias

Source de contenu pour les slides et les notes orales ; ce fichier n'est pas un
export PowerPoint. Les résultats numériques historiques ne sont pas repris
comme résultats finaux : ils utilisent un protocole antérieur et restent
exploratoires.

## Slide 1 — Estimer l'incertitude épistémique

**À afficher**

- Même CNN et même checkpoint pour la comparaison déterministe / MC Dropout.
- À l'inférence, activer les couches Dropout, garder BatchNorm en mode évaluation.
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

« Une prédiction déterministe ne décrit pas la variabilité des modèles
compatibles avec les données. Le MC Dropout garde le même réseau et échantillonne
plusieurs masques à l'inférence. La différence entre l'entropie de la
prédictive moyenne et l'entropie moyenne des passes fournit notre estimateur de
l'information mutuelle. C'est une mesure liée à l'approximation et au modèle,
pas une garantie de détection de chaque erreur. »

## Slide 2 — Protocole commun et reproductibilité

**À afficher**

| Élément | Protocole retenu |
|---|---|
| Dataset | Fashion-MNIST |
| Pool train | 48 000 train / 6 000 validation / 6 000 calibration |
| Test | 10 000 exemples officiels, conservés séparément |
| Seed de split | 42 |
| Seeds d'entraînement | 42, 43, 44 |
| Passes MC | 30 |

- Un manifeste de splits commun, identifié par SHA-256.
- Checkpoints identifiés par seed et empreinte ; comparaison déterministe/MC
  appariée sur le même checkpoint.
- Exports prévus : 3 seeds × 2 méthodes × 2 splits = 12 archives NPZ, avec
  labels, identifiants, classes et métadonnées par archive.

**Notes orales**

« Les trois méthodes doivent réutiliser les indices communs ; changer les
seeds d'entraînement ne doit pas changer le split. Les métadonnées relient
chaque prédiction au checkpoint et au manifeste exact. Les archives de
calibration et de test restent distinctes et les identifiants permettent de
contrôler leur séparation. »

**État au 2 décembre 2026**

Le code vérifie ce protocole, mais le manifeste et les checkpoints partagés
d'Aminata ne sont pas présents dans la branche data-baseline ni dans ce
checkout. Les 12 archives et les figures officielles restent donc à générer
après leur réception ; ne pas présenter les sorties du split antérieur comme
résultats définitifs.

## Slide 3 — Résultats et limites

**À remplacer après les expériences communes**

| Méthode | Accuracy test | NLL | ECE | MI moyenne | Temps d'inférence |
|---|---:|---:|---:|---:|---:|
| CNN déterministe | À calculer | À calculer | À calculer | Non estimée | À mesurer |
| MC Dropout (30 passes) | À calculer | À calculer | À calculer | À calculer | À mesurer |
| Deep Ensemble (si retenu) | À calculer | À calculer | À calculer | À calculer | À mesurer |

- Figure 1 : histogramme de MI correct / incorrect sur les prédictions test.
- Figure 2 : exemples d'erreurs à forte et faible MI.
- Ajouter moyenne, écart-type et différences appariées entre les trois seeds.

**Notes orales**

« Nous séparons performance de classification, calibration, incertitude et
coût. Une MI élevée sur les erreurs est une association à mesurer, pas une
preuve que l'incertitude détecte toutes les erreurs. Nous n'interprétons les
résultats qu'après validation des archives, de l'ordre des classes, des
identifiants, des checkpoints et du chronométrage. »

## Questions probables

| Question | Réponse courte |
|---|---|
| Pourquoi la même seed de split ? | Pour apparier les exemples entre méthodes et seeds d'entraînement. |
| Pourquoi 30 passes MC ? | C'est le protocole fixé ; toutes les passes sont comptées et exportées. |
| La MI est-elle une probabilité d'erreur ? | Non. C'est une estimation d'incertitude épistémique dépendante du modèle et de l'approximation. |
| Pourquoi ne pas montrer les anciens chiffres ? | Ils proviennent du split 50k/5k/5k et ne sont pas comparables au protocole stratifié retenu. |
| Quand les résultats finaux seront-ils disponibles ? | Après réception et vérification du manifeste et des checkpoints communs, puis exécution reproductible des scripts. |
