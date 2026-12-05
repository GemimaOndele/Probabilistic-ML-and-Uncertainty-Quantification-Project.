# Rapport technique collectif — version de travail (tickets #27, #28)
MSc2 Intelligence Artificielle — ECE Paris — 2026–2027  
Probabilistic Machine Learning and Uncertainty Quantification — Adnan ANOUZLA  
Sujet 5 : classification d’images avec quantification de l’incertitude épistémique  
Gémima ONDELE POUROU · Yaye Aminata DIAGNE · Elias CREMNITER · Omar KRARTI  
Rendu officiel : dimanche 6 décembre 2026, 19 h (Paris) — Soutenance : 7 décembre 2026

**Statut : brouillon scientifique, non destiné au dépôt officiel (mise à jour du 5 décembre 2026).** Les checkpoints baseline des seeds d'entraînement 43 et 44 sont présents dans l'archive `fashion-mnist-simplecnn-seeds-43-44.zip` et dans l'artefact GitHub du run 47307793824. Le manifeste commun porte une seed de découpage 42 : cela ne signifie pas qu'un checkpoint du modèle entraîné avec la seed 42 est fourni. Ce dernier n'est pas présent dans les archives actuellement accessibles. Les exports MC T=30 pour les seeds 43/44 ont terminé dans le workflow 47528830781 ; l'étape OOD/shift de ce workflow est encore en cours et aucun artefact final n'a été publié au dernier contrôle. Les exports déterministe/MC appariés, la calibration et les évaluations OOD/shift restent à consolider. Objectif éditorial : 8 à 12 pages hors annexes, conformément aux consignes. Pagination à contrôler sur le PDF exporté.

## 1. Introduction et problématique (1 page)
Les réseaux de classification fournissent une distribution de probabilités sur les classes, mais une confiance élevée ne garantit pas une prédiction correcte. Nous étudions si le Monte Carlo Dropout apporte une information supplémentaire sur les erreurs et les entrées décalées, à architecture et checkpoint identiques. Nous distinguons exactitude, calibration et capacité de détection. Le coût supplémentaire de l’inférence stochastique est également évalué. Nos hypothèses sont testables et ne présupposent pas une amélioration.

## 2. Données et protocole (1 page) — Aminata
Fashion-MNIST est le dataset configuré pour le protocole commun. Le pool officiel d'entraînement (60 000 images) est réparti de manière stratifiée en 48 000 images d'entraînement, 6 000 de validation et 6 000 de calibration ; le test officiel contient 10 000 images et reste séparé. La seed de découpage est 42. L'archive accessible contient le manifeste de découpage (48k/6k/6k) ainsi que les checkpoints et métriques des seeds d'entraînement 43 et 44. Elle ne contient pas le checkpoint, l'historique ni les métriques sources du modèle entraîné avec la seed 42 ; l'artefact GitHub 47307793824 ne contient lui aussi que les seeds 43/44. Le fait que le manifeste porte `split_seed=42` ne prouve donc pas la disponibilité du modèle seed 42. Les checkpoints 43/44 correspondent au SHA-256 du manifeste `193e69f8148975e5c983fcfbcb82dc35827f388a7968355367440f6b64d1bacc` et leurs poids sont chargeables strictement. Aucune nouvelle inférence sur les images de test n'a été effectuée dans cette vérification. La valeur de seed 42 mentionnée plus bas reste déclarative tant que le checkpoint et ses fichiers sources ne sont pas fournis et vérifiés. Décrire dans la version finale la source, la licence, les classes, la normalisation et les transformations à partir des fichiers et références validés. Aucun réglage ne doit être effectué à partir du test.
L'essai exploratoire antérieur d'Elias utilisait 50 000/5 000/5 000 : ses résultats ne doivent pas être agrégés avec ceux du protocole commun 48 000/6 000/6 000.

## 3. Modélisation probabiliste (2 pages) — Elias, Aminata
L'architecture commune retenue dans les dernières révisions est SimpleCNN : deux convolutions (32 et 64 filtres), ReLU et MaxPooling, puis une tête dense de 128 neurones avec Dropout (p=0,25) et une sortie de 10 logits. Le modèle est partagé par la baseline déterministe, MC Dropout et les membres éventuels des Deep Ensembles. En mode MC, seul le Dropout de la tête est réactivé ; les autres modules restent en mode évaluation. Les expériences de référence utilisent T=30 passes. Décrire la vraisemblance catégorielle et l'optimisation par entropie croisée. La prédiction MC est la moyenne des probabilités softmax obtenues à chaque passe, et non le softmax de logits moyens. Distinguer entropie prédictive, entropie attendue et information mutuelle ; cette dernière estime une composante épistémique sous les hypothèses du modèle. Les Deep Ensembles ne doivent être rapportés que si leurs checkpoints et leur protocole sont comparables.

## 4. Architecture et reproductibilité (1 page) — Gémima
L'organisation du dépôt sépare les contributions données/CNN, modèles probabilistes, évaluation/robustesse et intégration. GitHub Projects centralise 32 tickets et six vues de suivi. Les contrats relient logits [N,K], probabilités déterministes [N,K] et probabilités MC [T,N,K] aux identifiants stables, labels, classes et checkpoints. Les contrôles vérifient les dimensions, valeurs finies, normalisation, identifiants uniques, séparation calibration/test et empreintes SHA-256. Le batch confine les chemins des archives au répertoire du manifeste et publie ses résultats atomiquement. L'environnement commun est Python 3.11, PyTorch 2.5.1, torchvision 0.20.1 et NumPy 2.3.5. Au 5 décembre, la PR #35 d'Omar est fusionnée dans `dev` ; les PR #33, #34, #36 et #37 sont ouvertes. La CI de la tête actuelle de #33 (`b41cc75`, run 47509712161) est réussie. Cette preuve couvre les contrôles logiciels et interbranches décrits dans la recette, mais ne remplace ni une CI après fusion Git réelle ni les expériences scientifiques sur les données finales. Voir rapport-contribution-integration.md pour le détail.

![Architecture fonctionnelle du projet](figures/architecture-fonctionnelle.svg)

*Figure 2 — Flux de données, prédiction et évaluation ; schéma méthodologique, non résultat expérimental.*

## 5. Résultats et calibration (2 pages) — Omar, Elias, Aminata
Les résultats baseline vérifiables dans l'archive disponible sont ceux des seeds 43 et 44. Les valeurs de seed 42 ci-dessous sont reprises d'une déclaration antérieure et ne sont pas vérifiables à partir des fichiers actuellement accessibles ; elles ne doivent pas être utilisées pour valider la moyenne à trois seeds.

| Seed | Accuracy validation | Accuracy test officielle | NLL test officielle |
|---|---:|---:|---:|
| 42 | non renseignée dans les artefacts résumés | 91,37 % | 0,23971 |
| 43 | 91,87 % | 91,52 % | 0,24232 |
| 44 | 92,12 % | 91,83 % | 0,23815 |

Sur les deux seeds vérifiables (43/44), l'accuracy test moyenne descriptive est 91,675 % (écart-type échantillonnal : 0,219 point) et la NLL moyenne 0,24024 (écart-type échantillonnal : 0,00295). Ces statistiques sont descriptives et ne remplacent pas l'analyse appariée déterministe/MC. Les deux checkpoints ont été entraînés sous PyTorch 2.5.1+cpu. Aucune moyenne à trois seeds ne doit être publiée avant réception et validation du checkpoint d'entraînement seed 42, de son historique et des métriques sources.

Les résultats exploratoires Fashion-MNIST d'Elias (commit 9c08992, ancien split 50k/5k/5k, seed 42) indiquaient déterministe 89,13 %, NLL 0,28969 et MC Dropout T=30 88,79 %, NLL 0,30357 ; la MI moyenne était rapportée à 0,1041 nat sur erreurs et 0,0416 nat sur prédictions correctes dans l'analyse exploratoire. Ces chiffres concernent un autre protocole et ne doivent pas être combinés avec les résultats baseline seeds 43/44 du split 48k/6k/6k.

Le tableau scientifique final doit être rempli exclusivement à partir des exports communs déterministe/MC appariés pour chaque seed, avec accuracy, NLL, Brier, ECE avant/après calibration, incertitude et différences appariées. La température est ajustée uniquement sur calibration ; pour MC, appliquer la température aux logits de chaque passe avant moyenne des probabilités.

## 6. Robustesse et coûts (1 page) — Omar, Elias
Le protocole OOD/shift implémenté dans `scripts/run_ood_shift.py` évalue le test Fashion-MNIST propre comme référence ID, puis quatre corruptions contrôlées à trois sévérités : bruit gaussien (sigma 0,08/0,16/0,24), rotation (10/20/30 degrés), contraste (0,8/0,6/0,4) et flou gaussien (sigma 0,5/1,0/1,5). Le test MNIST officiel sert d'OOD sémantique ; ses labels ne sont pas comparés aux dix classes vêtements. La détection utilise entropie prédictive, information mutuelle et 1-confiance maximale, avec AUROC, average precision et FPR à 95 % TPR. Le workflow 47528830781 a terminé les exports MC T=30 pour seeds 43/44 ; le calcul OOD/shift est encore en cours et aucun artefact n'est encore disponible. Ne pas inventer ni compléter les métriques avant la fin du run. Les corruptions synthétiques ne représentent pas tous les shifts réels. Mesurer temps d’inférence et d’entraînement avec matériel, batch size, warm-up et périmètre identiques. Prédiction conforme uniquement si calibration indépendante disponible.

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
- [ ] Fichiers originaux seed 42 confirmés par Aminata ; empreintes, manifeste, provenance et chargement strict documentés ; différence de versions PyTorch explicitée.
- [ ] PR #33, #34 et #36 relues et intégrées ; PR #35 déjà fusionnée dans dev.
- [ ] Résultats reproduits, figures sourcées et coûts homogènes.
- [ ] Texte relu collectivement ; chiffres identiques aux exports.
- [ ] PDF de 8–12 pages hors annexes vérifié, ZIP testé après extraction.

### Note de suivi — 30 novembre 2026 : chronométrage exploratoire
Le fichier [timing.json d'Elias](https://github.com/GemimaOndele/Probabilistic-ML-and-Uncertainty-Quantification-Project./blob/050d4d2e82742bba9f27bddd98219db5cdbdec8a/results/predictions/fashion-mnist-exploratory/timing.json) déclare les durées des passes forward sur 10 000 images test, CPU, batch 256, warm-up exclu. Les trois seeds donnent respectivement CNN 2.83 / 2.09 / 2.08 s et MC Dropout (30 passes) 67.84 / 73.82 / 87.61 s. Moyennes : 2.34 s et 76.42 s ; moyenne des ratios appariés 33.76. Ces mesures sont déclarées par le producteur et non remesurées ici ; elles ne couvrent pas l'entraînement, ne certifient pas l'identité du matériel et concernent le protocole provisoire 50k/5k/5k. Ne pas les présenter comme des résultats définitifs. Les archives NPZ ne sont pas publiées, donc aucune nouvelle métrique scientifique n'est inférée à partir des manifestes seuls.

### 2 décembre — baseline déclarée par Aminata
Note historique du 2 décembre : une annonce attribuée à Aminata indiquait une accuracy de 91,37 %, une NLL de 0,2397 et 7,24 s pour 10 000 images test (seed d'entraînement 42, 10 epochs). Les fichiers sources permettant de reproduire ou de vérifier cette annonce ne sont pas présents dans les archives actuellement accessibles. Ces chiffres restent donc déclaratifs et ne doivent pas entrer dans les statistiques multi-seed avant validation du checkpoint et de sa provenance. Le temps de 7,24 s reste également une mesure déclarative dont le périmètre doit être documenté avant comparaison.


### Mise à jour du 5 décembre 2026 — état des preuves
Les artefacts baseline des seeds d'entraînement 43 et 44 sont disponibles et vérifiés au niveau du manifeste et du chargement strict. Le checkpoint d'entraînement seed 42, son historique et ses métriques sources restent à fournir et à valider. Les sorties déterministe/MC appariées finales, les résultats OOD/shift, la calibration et les coûts homogènes restent à produire et à évaluer par les responsables scientifiques. Le présent fichier demeure un brouillon : ne pas exporter en rapport officiel avant validation des sections, références, tableaux et figures par toute l'équipe.
