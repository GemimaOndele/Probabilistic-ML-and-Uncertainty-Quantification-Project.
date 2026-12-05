# Rapport technique collectif — version de travail (tickets #27, #28)
MSc2 Intelligence Artificielle — ECE Paris — 2026–2027  
Probabilistic Machine Learning and Uncertainty Quantification — Adnan ANOUZLA  
Sujet 5 : classification d’images avec quantification de l’incertitude épistémique  
Gémima ONDELE POUROU · Yaye Aminata DIAGNE · Elias CREMNITER · Omar KRARTI  
Rendu officiel : dimanche 6 décembre 2026, 19 h (Paris) — Soutenance : 7 décembre 2026

**Statut : brouillon scientifique, non destiné au dépôt officiel (mise à jour du 5 décembre 2026).** Les artefacts baseline des trois seeds 42/43/44 sont désormais disponibles et ont fait l'objet de contrôles de fichiers et de compatibilité décrits dans la PR #33. Les résultats probabilistes appariés, la calibration et les évaluations OOD/shift restent à consolider. Objectif éditorial : 8 à 12 pages hors annexes, conformément aux consignes. Pagination à contrôler sur le PDF exporté.

## 1. Introduction et problématique (1 page)
Les réseaux de classification fournissent une distribution de probabilités sur les classes, mais une confiance élevée ne garantit pas une prédiction correcte. Nous étudions si le Monte Carlo Dropout apporte une information supplémentaire sur les erreurs et les entrées décalées, à architecture et checkpoint identiques. Nous distinguons exactitude, calibration et capacité de détection. Le coût supplémentaire de l’inférence stochastique est également évalué. Nos hypothèses sont testables et ne présupposent pas une amélioration.

## 2. Données et protocole (1 page) — Aminata
Fashion-MNIST est le dataset configuré pour le protocole commun. Le pool officiel d'entraînement (60 000 images) est réparti de manière stratifiée en 48 000 images d'entraînement, 6 000 de validation et 6 000 de calibration ; le test officiel contient 10 000 images et reste séparé. La seed de split est 42. Les artefacts seed 42 (checkpoint, historique, métriques test et manifeste original) ont été reçus le 5 décembre. Selon la vérification consignée dans la PR #33, les manifestes seed 42 et 43/44 portent les mêmes indices ordonnés (seule différence de fin de ligne CRLF/LF), les indices sont disjoints et couvrent les 60 000 exemples du pool, et les 10 000 identifiants de test sont uniques. Le chargement strict des trois checkpoints dans SimpleCNN ainsi que des essais synthétiques forward/dropout ont réussi sous PyTorch 2.10.0 CPU. Aucune nouvelle inférence sur les images de test n'a été effectuée ; la confirmation des fichiers originaux par Aminata et les expériences déterministe/MC sur données réelles restent nécessaires. Décrire dans la version finale la source, la licence, les classes, la normalisation et les transformations à partir des fichiers et références validés. Aucun réglage ne doit être effectué à partir du test.
L'essai exploratoire antérieur d'Elias utilisait 50 000/5 000/5 000 : ses résultats ne doivent pas être agrégés avec ceux du protocole commun 48 000/6 000/6 000.

## 3. Modélisation probabiliste (2 pages) — Elias, Aminata
L'architecture commune retenue dans les dernières révisions est SimpleCNN : deux convolutions (32 et 64 filtres), ReLU et MaxPooling, puis une tête dense de 128 neurones avec Dropout (p=0,25) et une sortie de 10 logits. Le modèle est partagé par la baseline déterministe, MC Dropout et les membres éventuels des Deep Ensembles. En mode MC, seul le Dropout de la tête est réactivé ; les autres modules restent en mode évaluation. Les expériences de référence utilisent T=30 passes. Décrire la vraisemblance catégorielle et l'optimisation par entropie croisée. La prédiction MC est la moyenne des probabilités softmax obtenues à chaque passe, et non le softmax de logits moyens. Distinguer entropie prédictive, entropie attendue et information mutuelle ; cette dernière estime une composante épistémique sous les hypothèses du modèle. Les Deep Ensembles ne doivent être rapportés que si leurs checkpoints et leur protocole sont comparables.

## 4. Architecture et reproductibilité (1 page) — Gémima
L'organisation du dépôt sépare les contributions données/CNN, modèles probabilistes, évaluation/robustesse et intégration. GitHub Projects centralise 32 tickets et six vues de suivi. Les contrats relient logits [N,K], probabilités déterministes [N,K] et probabilités MC [T,N,K] aux identifiants stables, labels, classes et checkpoints. Les contrôles vérifient les dimensions, valeurs finies, normalisation, identifiants uniques, séparation calibration/test et empreintes SHA-256. Le batch confine les chemins des archives au répertoire du manifeste et publie ses résultats atomiquement. L'environnement commun est Python 3.11, PyTorch 2.5.1, torchvision 0.20.1 et NumPy 2.3.5. Au 5 décembre, la PR #35 d'Omar est fusionnée dans `dev` ; les PR #33, #34, #36 et #37 sont ouvertes. La CI de la tête actuelle de #33 (`b41cc75`, run 47509712161) est réussie. Cette preuve couvre les contrôles logiciels et interbranches décrits dans la recette, mais ne remplace ni une CI après fusion Git réelle ni les expériences scientifiques sur les données finales. Voir rapport-contribution-integration.md pour le détail.

![Architecture fonctionnelle du projet](figures/architecture-fonctionnelle.svg)

*Figure 2 — Flux de données, prédiction et évaluation ; schéma méthodologique, non résultat expérimental.*

## 5. Résultats et calibration (2 pages) — Omar, Elias, Aminata
Les résultats baseline disponibles pour les trois seeds sont les suivants. Pour la seed 42, l'accuracy a été recalculée depuis la matrice de confusion et la NLL provient du fichier métrique reçu ; les valeurs ne résultent pas d'une nouvelle inférence sur les images de test.

| Seed | Accuracy validation | Accuracy test officielle | NLL test officielle |
|---|---:|---:|---:|
| 42 | non renseignée dans les artefacts résumés | 91,37 % | 0,23971 |
| 43 | 91,87 % | 91,52 % | 0,24232 |
| 44 | 92,12 % | 91,83 % | 0,23815 |

Sur ces trois seeds, l'accuracy test moyenne descriptive est 91,573 % (écart-type échantillonnal : 0,235 point) et la NLL moyenne 0,24006 (écart-type échantillonnal : 0,00211). La vérification rapportée indique un chargement strict des trois checkpoints dans SimpleCNN et une correspondance des indices ordonnés des manifestes. La seed 42 a été entraînée sous PyTorch 2.15.0+cpu, contre PyTorch 2.5.1+cpu pour les seeds 43/44 ; le contrôle de chargement/forward/dropout synthétique a été exécuté sous PyTorch 2.10.0 CPU. Cette différence d'environnement doit être signalée dans l'analyse de reproductibilité. Ces statistiques résument les métriques reçues et ne valent pas nouvelle inférence indépendante sur le test.

Les résultats exploratoires Fashion-MNIST d'Elias (commit 9c08992, ancien split 50k/5k/5k, seed 42) indiquaient déterministe 89,13 %, NLL 0,28969 et MC Dropout T=30 88,79 %, NLL 0,30357 ; la MI moyenne était rapportée à 0,1041 nat sur erreurs et 0,0416 nat sur prédictions correctes dans l'analyse exploratoire. Ces chiffres concernent un autre protocole et ne doivent pas être combinés avec les résultats baseline seeds 43/44 du split 48k/6k/6k.

Le tableau scientifique final doit être rempli exclusivement à partir des exports communs déterministe/MC appariés pour chaque seed, avec accuracy, NLL, Brier, ECE avant/après calibration, incertitude et différences appariées. La température est ajustée uniquement sur calibration ; pour MC, appliquer la température aux logits de chaque passe avant moyenne des probabilités.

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
- [ ] Fichiers originaux seed 42 confirmés par Aminata ; empreintes, manifeste, provenance et chargement strict documentés ; différence de versions PyTorch explicitée.
- [ ] PR #33, #34 et #36 relues et intégrées ; PR #35 déjà fusionnée dans dev.
- [ ] Résultats reproduits, figures sourcées et coûts homogènes.
- [ ] Texte relu collectivement ; chiffres identiques aux exports.
- [ ] PDF de 8–12 pages hors annexes vérifié, ZIP testé après extraction.

### Note de suivi — 30 novembre 2026 : chronométrage exploratoire
Le fichier [timing.json d'Elias](https://github.com/GemimaOndele/Probabilistic-ML-and-Uncertainty-Quantification-Project./blob/050d4d2e82742bba9f27bddd98219db5cdbdec8a/results/predictions/fashion-mnist-exploratory/timing.json) déclare les durées des passes forward sur 10 000 images test, CPU, batch 256, warm-up exclu. Les trois seeds donnent respectivement CNN 2.83 / 2.09 / 2.08 s et MC Dropout (30 passes) 67.84 / 73.82 / 87.61 s. Moyennes : 2.34 s et 76.42 s ; moyenne des ratios appariés 33.76. Ces mesures sont déclarées par le producteur et non remesurées ici ; elles ne couvrent pas l'entraînement, ne certifient pas l'identité du matériel et concernent le protocole provisoire 50k/5k/5k. Ne pas les présenter comme des résultats définitifs. Les archives NPZ ne sont pas publiées, donc aucune nouvelle métrique scientifique n'est inférée à partir des manifestes seuls.

### 2 décembre — baseline déclarée par Aminata
Note historique du 2 décembre : Aminata avait annoncé une accuracy de 91,37 %, une NLL de 0,2397 et 7,24 s pour 10 000 images test (seed 42, 10 epochs). Cette annonce est désormais complétée par la réception des artefacts seed 42 et les contrôles de fichiers décrits dans l'actualisation du 5 décembre de la PR #33. Le temps de 7,24 s reste une mesure déclarative dont le périmètre doit être documenté avant comparaison.


### Mise à jour du 5 décembre 2026 — état des preuves
Les artefacts baseline des seeds 42, 43 et 44 sont disponibles ; les valeurs et contrôles documentés plus haut proviennent de l'actualisation de la PR #33 du 5 décembre. Les sorties déterministe/MC appariées finales, les résultats OOD/shift, la calibration et les coûts homogènes restent à fournir et à évaluer par les responsables scientifiques. Le présent fichier demeure un brouillon : ne pas exporter en rapport officiel avant validation des sections, références, tableaux et figures par toute l'équipe.
