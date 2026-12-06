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

**État au 6 décembre 2026**

Les fichiers originaux seed 42, son historique, ses métriques et les manifestes
ont été reçus et contrôlés au niveau des fichiers selon l'actualisation de la
PR #33 du 5 décembre. Les manifestes seed 42 et seeds 43/44 portent les mêmes
indices ordonnés ; les empreintes LF/CRLF sont documentées. Un kit de travail
séparé préserve les originaux et contient une copie dérivée du checkpoint 42,
sans modification des tenseurs.

La branche de cette contribution n'a toutefois exécuté son workflow MC/OOD
qu'avec les seeds 43/44. Le kit seed 42 n'est pas encore consommé par ce
workflow : les exports originaux appariés des trois seeds restent à produire
et à valider avant de présenter cette campagne comme complète.

## Slide 3 — Résultats et limites

**Résultats disponibles — campagne réentraînée de la PR #38**

Les chiffres ci-dessous proviennent de la campagne réentraînée décrite dans la
PR #38 ; ils ne sont pas les exports obtenus à partir des checkpoints originaux
OneDrive. Il faut conserver cette distinction dans le rapport et à l'oral.

| Méthode | Accuracy test | NLL | ECE | AUROC OOD |
|---|---:|---:|---:|---:|
| CNN déterministe | 91,59 ± 0,17 % | 0,239 | 0,0147 | 0,772 |
| CNN déterministe + TS | 91,59 ± 0,17 % | 0,234 | 0,0067 | 0,778 |
| MC Dropout (T=30) | 91,61 ± 0,19 % | 0,237 | 0,0084 | **0,901 (MI)** |
| Deep Ensemble (M=3) | **92,20 %** | **0,217** | **0,0058** | 0,859 (MI) |

- La MI MC Dropout est de 0,074 sur les erreurs contre 0,021 sur les bonnes
  prédictions ; elle augmente avec la sévérité des perturbations.
- Prédiction conforme, alpha = 0,1 : couverture de 0,893 à 0,897 et ensembles
  APS de 1,12 à 1,14 classe.
- Coût CPU : 0,19 ms/image (déterministe), 5,9 ms/image (MC Dropout ×30) et
  0,61 ms/image (ensemble ×3).
- Figure 1 : diagrammes de fiabilité et figures de synthèse de la PR #38.
- Figure 2 : histogrammes de MI correct / incorrect et exemples incertains,
  à utiliser seulement s'ils proviennent de la même campagne.

**À ne pas confondre :** les résultats originaux à trois seeds de cette PR
restent à produire tant que le kit seed 42 n'a pas été consommé par le workflow
MC/OOD de la branche et que les sorties 42/43/44 n'ont pas été validées.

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
