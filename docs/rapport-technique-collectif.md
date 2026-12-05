# Rapport technique collectif — version de travail (tickets #27, #28)
MSc2 Intelligence Artificielle — ECE Paris — 2026–2027  
Probabilistic Machine Learning and Uncertainty Quantification — Adnan ANOUZLA  
Sujet 5 : classification d’images avec quantification de l’incertitude épistémique  
Gémima ONDELE POUROU · Yaye Aminata DIAGNE · Elias CREMNITER · Omar KRARTI  
Rendu officiel : dimanche 6 décembre 2026, 19 h (Paris) — Soutenance : 7 décembre 2026

**Statut : brouillon scientifique, non destiné au dépôt officiel (mise à jour du 5 décembre 2026).** Les artefacts OneDrive originaux des trois seeds (checkpoints, historiques et métriques) ont été reçus et contrôlés au niveau des fichiers. Les manifestes des seeds 42/43/44 ont les mêmes indices ordonnés ; seul le format de fin de ligne diffère (SHA-256 CRLF `da37638cfd4f1cd30d2f324b8428cfa7be56f1c4117118b2e6d18cd9b3e19341`, LF `193e69f8148975e5c983fcfbcb82dc35827f388a7968355367440f6b64d1bacc`). Les trois checkpoints ont été chargés strictement dans SimpleCNN. Les accuracies recalculées depuis les matrices de confusion sont 91,37 / 91,52 / 91,83 % et les NLL des JSON 0,23971 / 0,24232 / 0,23815. Aucune nouvelle inférence sur les images test n'a été effectuée avec ces checkpoints originaux. La PR #38 rapporte une campagne réentraînée distincte avec ses propres résultats à trois seeds ; ne pas confondre ces chiffres avec les métriques sources des checkpoints OneDrive. Objectif éditorial : 8 à 12 pages hors annexes, conformément aux consignes. Pagination à contrôler sur le PDF exporté.

## 1. Introduction et problématique (1 page)
Les réseaux de classification fournissent une distribution de probabilités sur les classes, mais une confiance élevée ne garantit pas une prédiction correcte. Nous étudions si le Monte Carlo Dropout apporte une information supplémentaire sur les erreurs et les entrées décalées, à architecture et checkpoint identiques. Nous distinguons exactitude, calibration et capacité de détection. Le coût supplémentaire de l’inférence stochastique est également évalué. Nos hypothèses sont testables et ne présupposent pas une amélioration.

## 2. Données et protocole (1 page) — Aminata
Fashion-MNIST est le dataset configuré pour le protocole commun. Le pool officiel d'entraînement (60 000 images) est réparti de manière stratifiée en 48 000 images d'entraînement, 6 000 de validation et 6 000 de calibration ; le test officiel contient 10 000 images et reste séparé. La seed de découpage est 42. Les artefacts OneDrive du 5 décembre contiennent les checkpoints, historiques et métriques des seeds d'entraînement 42, 43 et 44. Les manifestes des trois seeds ont les mêmes indices ordonnés ; les empreintes diffèrent uniquement par le format CRLF/LF (`da37638cfd4f1cd30d2f324b8428cfa7be56f1c4117118b2e6d18cd9b3e19341` et `193e69f8148975e5c983fcfbcb82dc35827f388a7968355367440f6b64d1bacc`). Les trois checkpoints chargent strictement dans SimpleCNN. Aucune nouvelle inférence sur les images test n'a été effectuée dans cette vérification. Le fait que le manifeste porte `split_seed=42` désigne la seed de découpage, pas la seed d'entraînement. Décrire dans la version finale la source, la licence, les classes, la normalisation et les transformations à partir des fichiers et références validés. Aucun réglage ne doit être effectué à partir du test.
L'essai exploratoire antérieur d'Elias utilisait 50 000/5 000/5 000 : ses résultats ne doivent pas être agrégés avec ceux du protocole commun 48 000/6 000/6 000.

## 3. Modélisation probabiliste (2 pages) — Elias, Aminata
L'architecture commune retenue dans les dernières révisions est SimpleCNN : deux convolutions (32 et 64 filtres), ReLU et MaxPooling, puis une tête dense de 128 neurones avec Dropout (p=0,25) et une sortie de 10 logits. Le modèle est partagé par la baseline déterministe, MC Dropout et les membres éventuels des Deep Ensembles. En mode MC, seul le Dropout de la tête est réactivé ; les autres modules restent en mode évaluation. Les expériences de référence utilisent T=30 passes. Décrire la vraisemblance catégorielle et l'optimisation par entropie croisée. La prédiction MC est la moyenne des probabilités softmax obtenues à chaque passe, et non le softmax de logits moyens. Distinguer entropie prédictive, entropie attendue et information mutuelle ; cette dernière estime une composante épistémique sous les hypothèses du modèle. Les Deep Ensembles ne doivent être rapportés que si leurs checkpoints et leur protocole sont comparables.

## 4. Architecture et reproductibilité (1 page) — Gémima
L'organisation du dépôt sépare les contributions données/CNN, modèles probabilistes, évaluation/robustesse et intégration. GitHub Projects centralise 32 tickets et six vues de suivi. Les contrats relient logits [N,K], probabilités déterministes [N,K] et probabilités MC [T,N,K] aux identifiants stables, labels, classes et checkpoints. Les contrôles vérifient les dimensions, valeurs finies, normalisation, identifiants uniques, séparation calibration/test et empreintes SHA-256. Le batch confine les chemins des archives au répertoire du manifeste et publie ses résultats atomiquement. L'environnement commun est Python 3.11, PyTorch 2.5.1, torchvision 0.20.1 et NumPy 2.3.5. Au 5 décembre, la PR #35 d'Omar est fusionnée dans `dev` ; les PR #33, #34, #36, #37 et #38 sont ouvertes (#38 en draft). La CI du commit `b41cc75` de #33 (run 47509712161) est réussie. Des commits documentaires ultérieurs ont ensuite actualisé les rapports ; la CI de la tête documentaire la plus récente doit être vérifiée séparément. La revue d'Omar sur `e2b33bf` approuvait #33, mais son approbation a été invalidée par les commits documentaires : demander une nouvelle revue. Cette preuve couvre les contrôles logiciels et interbranches décrits dans la recette, mais ne remplace ni une CI après fusion Git réelle ni les expériences scientifiques sur les données finales. Voir rapport-contribution-integration.md pour le détail.

![Architecture fonctionnelle du projet](figures/architecture-fonctionnelle.svg)

*Figure 2 — Flux de données, prédiction et évaluation ; schéma méthodologique, non résultat expérimental.*

## 5. Résultats et calibration (2 pages) — Omar, Elias, Aminata
Les artefacts sources des trois seeds sont désormais disponibles et ont été contrôlés au niveau des fichiers. Les accuracies recalculées depuis les matrices de confusion des checkpoints originaux sont présentées ci-dessous ; elles ne résultent pas d'une nouvelle inférence sur les images test.

| Seed | Accuracy validation | Accuracy test officielle | NLL test officielle |
|---|---:|---:|---:|
| 42 | non renseignée dans les artefacts résumés | 91,37 % | 0,23971 |
| 43 | 91,87 % | 91,52 % | 0,24232 |
| 44 | 92,12 % | 91,83 % | 0,23815 |

Pour les trois checkpoints originaux, l'accuracy moyenne recalculée depuis les matrices de confusion est 91,573 % (écart-type échantillonnal : 0,235 point) et les NLL des JSON sont 0,23971 / 0,24232 / 0,23815. Ces statistiques sont une vérification des fichiers et des métriques enregistrées ; elles ne remplacent pas une nouvelle inférence appariée déterministe/MC. Les environnements d'entraînement consignés diffèrent : seed 42 sous torch 2.15.0+cpu, seeds 43/44 sous torch 2.5.1+cpu. Cette différence doit être signalée dans le rapport.

Les résultats exploratoires Fashion-MNIST d'Elias (commit 9c08992, ancien split 50k/5k/5k, seed 42) indiquaient déterministe 89,13 %, NLL 0,28969 et MC Dropout T=30 88,79 %, NLL 0,30357 ; la MI moyenne était rapportée à 0,1041 nat sur erreurs et 0,0416 nat sur prédictions correctes dans l'analyse exploratoire. Ces chiffres concernent un autre protocole et ne doivent pas être combinés avec les résultats baseline seeds 43/44 du split 48k/6k/6k.

Le tableau scientifique final doit être rempli exclusivement à partir des exports communs déterministe/MC appariés pour chaque seed, avec accuracy, NLL, Brier, ECE avant/après calibration, incertitude et différences appariées. La température est ajustée uniquement sur calibration ; pour MC, appliquer la température aux logits de chaque passe avant moyenne des probabilités.

## 6. Robustesse et coûts (1 page) — Omar, Elias
Le protocole OOD/shift implémenté dans `scripts/run_ood_shift.py` évalue le test Fashion-MNIST propre comme référence ID, puis quatre corruptions contrôlées à trois sévérités : bruit gaussien (sigma 0,08/0,16/0,24), rotation (10/20/30 degrés), contraste (0,8/0,6/0,4) et flou gaussien (sigma 0,5/1,0/1,5). Le test MNIST officiel sert d'OOD sémantique ; ses labels ne sont pas comparés aux dix classes vêtements. La détection utilise entropie prédictive, information mutuelle et 1-confiance maximale, avec AUROC, average precision et FPR à 95 % TPR. La PR #38 rapporte une campagne réentraînée à trois seeds avec évaluation OOD MNIST, robustesse (7 perturbations × 5 sévérités), calibration, prédiction conforme et coûts. Résultats rapportés : MC Dropout AUROC OOD 0,901 (MI), Deep Ensemble 0,859 (MI) ; couverture conforme alpha=0,1 de 0,893 à 0,897 et ensembles APS moyens de 1,12 à 1,14 classe. Ces chiffres proviennent de la campagne réentraînée de #38, pas des checkpoints OneDrive originaux. Les corruptions synthétiques ne représentent pas tous les shifts réels. Vérifier les fichiers d'exports et les mesures de coûts avant dépôt.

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
- [x] Artefacts originaux des trois seeds reçus ; manifestes comparés, empreintes CRLF/LF documentées et checkpoints chargés strictement. [ ] Confirmer la provenance avec Aminata et expliciter la différence de versions PyTorch.
- [ ] PR #33, #34 et #36 relues et intégrées ; PR #35 déjà fusionnée dans dev.
- [ ] Résultats reproduits, figures sourcées et coûts homogènes.
- [ ] Texte relu collectivement ; chiffres identiques aux exports.
- [ ] PDF de 8–12 pages hors annexes vérifié, ZIP testé après extraction.

### Note de suivi — 30 novembre 2026 : chronométrage exploratoire
Le fichier [timing.json d'Elias](https://github.com/GemimaOndele/Probabilistic-ML-and-Uncertainty-Quantification-Project./blob/050d4d2e82742bba9f27bddd98219db5cdbdec8a/results/predictions/fashion-mnist-exploratory/timing.json) déclare les durées des passes forward sur 10 000 images test, CPU, batch 256, warm-up exclu. Les trois seeds donnent respectivement CNN 2.83 / 2.09 / 2.08 s et MC Dropout (30 passes) 67.84 / 73.82 / 87.61 s. Moyennes : 2.34 s et 76.42 s ; moyenne des ratios appariés 33.76. Ces mesures sont déclarées par le producteur et non remesurées ici ; elles ne couvrent pas l'entraînement, ne certifient pas l'identité du matériel et concernent le protocole provisoire 50k/5k/5k. Ne pas les présenter comme des résultats définitifs. Les archives NPZ ne sont pas publiées, donc aucune nouvelle métrique scientifique n'est inférée à partir des manifestes seuls.

### 2 décembre — baseline déclarée par Aminata
Note historique du 2 décembre : une annonce attribuée à Aminata indiquait une accuracy de 91,37 %, une NLL de 0,2397 et 7,24 s pour 10 000 images test (seed d'entraînement 42, 10 epochs). Les fichiers sources permettant de reproduire ou de vérifier cette annonce ne sont pas présents dans les archives actuellement accessibles. Ces chiffres restent donc déclaratifs et ne doivent pas entrer dans les statistiques multi-seed avant validation du checkpoint et de sa provenance. Le temps de 7,24 s reste également une mesure déclarative dont le périmètre doit être documenté avant comparaison.


### Mise à jour du 5 décembre 2026 — état des preuves
Les artefacts originaux des trois seeds sont reçus ; manifestes identiques en indices ordonnés et checkpoints chargés strictement. Les métriques des fichiers sources ont été relues, mais aucune nouvelle inférence test n'a été réalisée sur ces checkpoints originaux. La PR #38 contient une campagne réentraînée avec ses propres résultats complets de calibration, OOD/shift, robustesse, prédiction conforme et coûts. Les deux campagnes doivent rester explicitement séparées dans le rapport et les slides. Le présent fichier demeure un brouillon : vérifier les exports, les références, les tableaux et les figures, puis obtenir la validation de toute l'équipe avant dépôt officiel.
