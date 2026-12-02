# Rapport technique collectif — version de travail (tickets #27, #28)
MSc2 Intelligence Artificielle — ECE Paris — 2026–2027  
Probabilistic Machine Learning and Uncertainty Quantification — Adnan ANOUZLA  
Sujet 5 : classification d’images avec quantification de l’incertitude épistémique  
Gémima ONDELE POUROU · Yaye Aminata DIAGNE · Elias CREMNITER · Omar KRARTI  
Rendu : 5 décembre 2026 — Soutenance : 7 décembre 2026

**Statut : brouillon scientifique, non destiné au dépôt officiel.** Les résultats exploratoires sont distincts des résultats finaux. Objectif éditorial : 10 pages de corps de rapport, références comprises si possible, hors annexes. Pagination à contrôler sur le PDF exporté.

## 1. Introduction et problématique (1 page)
Les réseaux de classification fournissent une distribution de probabilités sur les classes, mais une confiance élevée ne garantit pas une prédiction correcte. Nous étudions si le Monte Carlo Dropout apporte une information supplémentaire sur les erreurs et les entrées décalées, à architecture et checkpoint identiques. Nous distinguons exactitude, calibration et capacité de détection. Le coût supplémentaire de l’inférence stochastique est également évalué. Nos hypothèses sont testables et ne présupposent pas une amélioration.

## 2. Données et protocole (1 page) — Aminata
Fashion-MNIST est configuré pour le protocole commun ; les artefacts et la validation scientifique restent à vérifier au ticket #5. Décrire source, licence, classes, exemples, normalisation et transformations. Publier le manifeste d’identifiants et les tailles exactes des splits.
Le protocole proposé prévoit un découpage 80/10/10 du pool d’entraînement avec seed 42 et test officiel préservé. L’essai exploratoire d’Elias utilisait 50 000/5 000/5 000 sur Fashion-MNIST : ce découpage diffère du protocole proposé (48 000/6 000/6 000 sur 60 000 images). Harmoniser explicitement avant expériences finales ; ne pas combiner des résultats incompatibles. Aucun réglage à partir du test.

## 3. Modélisation probabiliste (2 pages) — Elias, Aminata
Présenter l’architecture CNN, les couches dropout, la vraisemblance catégorielle et l’optimisation de l’entropie croisée. Décrire la distribution prédictive approximée par la moyenne des T probabilités softmax issues des masques dropout, et non par le softmax des logits moyens. Pour le MC Dropout, conserver BatchNorm en mode évaluation et activer uniquement dropout. Distinguer entropie prédictive, entropie attendue et information mutuelle ; cette dernière estime une composante épistémique sous les hypothèses du modèle. Présenter les Deep Ensembles si le protocole et le coût permettent une comparaison équitable. Compléter avec les références scientifiques vérifiées et les détails de l’architecture finale.

## 4. Architecture et reproductibilité (1 page) — Gémima
L’organisation sépare données, modèles, incertitude, évaluation et orchestration. Les identifiants stables relient les images, labels et prédictions. Les sorties déterministes [N,K] et stochastiques [T,N,K] sont validées avant calcul des métriques. Les manifestes conservent configuration, seed, commit, identifiant du checkpoint et empreintes des fichiers. Les tests de contrat contrôlent notamment les dimensions, les probabilités et la séparation calibration/test. Les PR regroupées convergent vers dev avant validation de main. Les tests synthétiques vérifient le logiciel, non sa performance scientifique. Voir rapport-contribution-integration.md pour le texte détaillé.

![Architecture fonctionnelle du projet](figures/architecture-fonctionnelle.svg)

*Figure 2 — Flux de données, prédiction et évaluation ; schéma méthodologique, non résultat expérimental.*

## 5. Résultats et calibration (2 pages) — Omar, Elias, Aminata
Tableau final à remplir exclusivement à partir des exports communs : méthode, seed, accuracy, NLL, Brier, ECE, avant/après calibration. Présenter moyenne et écart-type des seeds et différences appariées. La température est ajustée uniquement sur calibration ; pour MC, appliquer la température aux logits de chaque passe avant moyenne des probabilités.
Résultats exploratoires Fashion-MNIST (Elias, commit 9c08992, test 10 000, seed 42) : déterministe 89,13 %, NLL 0,28969 ; MC Dropout 30 passes 88,79 %, NLL 0,30357. MI moyenne 0,1041 nat sur erreurs contre 0,0416 sur prédictions correctes. Ces chiffres ne démontrent ni amélioration de l’accuracy ni détection fiable au niveau individuel ; mesurer AUROC et recouvrement des distributions. Ne pas substituer ces valeurs aux résultats finaux.

## 6. Robustesse et coûts (1 page) — Omar, Elias
Distinguer perturbations de données ID et dataset OOD. Fixer les perturbations et sévérités avant test, puis mesurer dégradation et AUROC/AUPR/FPR95 lorsque pertinent. Préciser classe positive, score et effectifs. Mesurer temps d’inférence et d’entraînement avec matériel, batch size, warm-up et périmètre identiques. Les temps exploratoires des scripts MC et ensemble incluent des étapes différentes et ne sont pas directement comparables. Prédiction conforme uniquement si calibration indépendante disponible.

## 7. Discussion, limites et conclusion (1 page) — équipe
La comparaison finale doit distinguer performance, calibration, incertitude et coût. Discuter variabilité entre seeds, approximation bayésienne, sensibilité au dropout, limites des datasets, coût d’inférence et consultation antérieure du test officiel si Fashion-MNIST est retenu. Les résultats négatifs sont scientifiquement valides. Conclure uniquement sur les résultats réellement reproduits.

## 8. Références (1 page)
Consolider les références vérifiées des trois veilles scientifiques (#8, #12, #18). Inclure Gal & Ghahramani (2016), Guo et al. (2017), Lakshminarayanan et al. (2017) selon les méthodes effectivement retenues. Vérifier titres, liens, auteurs et années avant export.

## Annexes (hors pagination du corps)
Commandes de reproduction, versions, manifestes, résultats par seed, tests complémentaires, preuves GitHub Actions et tableau Projects, détails du ZIP. Ne pas encombrer le corps du rapport de captures administratives.

## Registre des preuves visuelles
| Figure | Source attendue | Responsable | État |
|---|---|---|---|
| 1 Exemples et distribution des classes | EDA du dataset retenu | Aminata | À produire |
| 2 Architecture et flux des modules | docs/figures/architecture-fonctionnelle.svg | Gémima | Schéma réalisé |
| 3 Courbes entraînement/validation | historiques des seeds communs | Aminata | À produire |
| 4 Incertitudes correctes/erronées | scores par image et histogrammes MI | Elias | Exemple exploratoire disponible |
| 5 Diagrammes de fiabilité | exports calibration avant/après | Omar | À produire sur données réelles |
| 6 Robustesse/OOD et coût | exports communs | Omar, Elias | À produire |
| A1 Organisation et CI | captures du tableau et runs GitHub validés | Gémima | À capturer après intégration |

## Conditions avant PDF final
- [ ] Dataset, splits, ordre des classes et checkpoints validés (#5–10).
- [ ] PR #33, #34, #35 et contribution données relues et intégrées.
- [ ] Résultats reproduits, figures sourcées et coûts homogènes.
- [ ] Texte relu collectivement ; chiffres identiques aux exports.
- [ ] PDF de 8–12 pages hors annexes vérifié, ZIP testé après extraction.

### Note de suivi — 30 novembre 2026 : chronométrage exploratoire
Le fichier [timing.json d'Elias](https://github.com/GemimaOndele/Probabilistic-ML-and-Uncertainty-Quantification-Project./blob/050d4d2e82742bba9f27bddd98219db5cdbdec8a/results/predictions/fashion-mnist-exploratory/timing.json) déclare les durées des passes forward sur 10 000 images test, CPU, batch 256, warm-up exclu. Les trois seeds donnent respectivement CNN 2.83 / 2.09 / 2.08 s et MC Dropout (30 passes) 67.84 / 73.82 / 87.61 s. Moyennes : 2.34 s et 76.42 s ; moyenne des ratios appariés 33.76. Ces mesures sont déclarées par le producteur et non remesurées ici ; elles ne couvrent pas l'entraînement, ne certifient pas l'identité du matériel et concernent le protocole provisoire 50k/5k/5k. Ne pas les présenter comme des résultats définitifs. Les archives NPZ ne sont pas publiées, donc aucune nouvelle métrique scientifique n'est inférée à partir des manifestes seuls.

### 2 décembre — baseline déclarée par Aminata
La PR #36 (31533b1) publie le code de prétraitement stratifié et du CNN. Aminata annonce sur WhatsApp une accuracy de 91,37 %, NLL 0,2397 et 7,24 s pour 10 000 images test (seed 42, 10 epochs). Ces mesures ne sont pas reproduites indépendamment et ne doivent pas être comparées directement aux résultats MC exploratoires d'Elias : architecture, splits, checkpoints et périmètre de chronométrage différents. La matrice de confusion, les courbes et les métriques par classe restent à récupérer auprès de l'auteur. Les seeds 43 et 44 ne sont pas attestées par ce message.
