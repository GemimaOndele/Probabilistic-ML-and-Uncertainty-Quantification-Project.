# Contribution de Gémima — architecture, intégration et reproductibilité

Texte de travail pour le rapport collectif (#27). La dernière section présente une analyse critique du premier essai déposé par Elias (#28). Le choix du dataset et les résultats du protocole commun restent à valider.

## Organisation du développement
Nous avons réparti le travail entre quatre branches spécialisées : données et CNN pour Aminata, modèles probabilistes pour Elias, évaluation et robustesse pour Omar, intégration pour Gémima. Les branches main et dev servent respectivement à la version validée et à l'intégration collective. Les six branches sont conservées. Les changements sont proposés par pull request vers dev puis relus avant fusion ; la protection exige une approbation et des tests réussis.

Le tableau GitHub Projects centralise 32 tâches, avec responsable, priorité, dates, sprint, livrable, branche et dépendances. Les six vues permettent un suivi global, par statut, dans le temps, par responsable, par sprint et par livrable. La validation indépendante de cette configuration a été réalisée le 28 novembre 2026.

## Architecture des échanges
Les données sont séparées en ensembles d'entraînement, de validation, de calibration et de test. Le CNN retourne des logits de forme [N,K]. Le mode déterministe produit une distribution par image ; MC Dropout produit T distributions par image, de forme [T,N,K]. Les méthodes doivent partager les indices des données, l'ordre des classes, les transformations et, pour la comparaison déterministe/MC, le même checkpoint.

L'intégration conserve des identifiants stables et des labels pour relier prédictions et images. Un contrôle des archives vérifie dimensions, valeurs finies, probabilités normalisées, labels entiers et absence de doublons d'identifiants. Un contrôle croisé refuse tout chevauchement déclaré entre calibration et test. L'adaptateur normalise la clé historique probs_mc vers mc_probs sans modifier les probabilités. Il ne déduit pas l'identité des images à partir de leur position dans un tableau.

## Évaluation et traçabilité
La commande commune d'évaluation réutilise les modules scientifiques d'Omar. Elle ajuste une température sur calibration et calcule les métriques brutes et calibrées sur test. Les entrées et leurs empreintes SHA-256, la méthode, les seeds et l'identifiant du checkpoint sont conservés dans les sorties. Un dossier distinct est créé par exécution afin de prévenir l'écrasement des résultats d'une autre seed.

La prédiction conforme n'est pas activée dans cette commande : son évaluation nécessite une séparation supplémentaire qui empêche de réutiliser les données ayant servi à régler la température. Les coûts d'entraînement et d'inférence doivent être mesurés pendant leur exécution, et ne sont pas déduits des archives de probabilités.

## Vérification logicielle
La validation comprend des tests unitaires des contrats et des cas combinant le CNN d'Elias, MC Dropout et l'évaluation d'Omar sur des tenseurs synthétiques. Les vérifications contrôlent notamment les formes, la variation entre passes dropout, la conservation des statistiques BatchNorm et des modes du modèle, la compatibilité des exports, la séparation calibration/test et l'absence d'ajustement sur les labels test.

Les sources des deux branches scientifiques sont fixées à des révisions explicites dans le contrôle combiné. La CI publie la synthèse de tests et les versions résolues. Cette stratégie permet de contrôler les interfaces avant les fusions ; elle ne remplace pas la résolution des conflits Git ni la répétition des expériences sur les données retenues.

## Livraison et limites
L'outil de constitution du ZIP utilise une liste explicite de résultats et un checkout propre. Il ajoute le code, les dépendances, les documents et un manifeste des fichiers. L'intégrité de l'archive est testée et les entrées portent des métadonnées fixes pour produire une archive identique lorsque les fichiers et le commit sont identiques.

Les tests logiciels démontrent la cohérence des interfaces dans les cas testés ; ils ne valident pas les performances scientifiques. Les résultats Fashion-MNIST présents dans la branche d'Elias n'ont pas été reproduits indépendamment ici. Avant la livraison, l'équipe doit figer le dataset et les splits communs, vérifier les checkpoints, consolider les résultats par seed et méthode, finaliser le rapport PDF de 8–12 pages et vérifier le ZIP depuis une extraction neuve. L'interface de démonstration reste une option secondaire.

## Analyse critique du premier essai

Notre question porte sur deux propriétés distinctes. Combien d’images le modèle classe-t-il correctement ? Son score d’incertitude aide-t-il à repérer les images sur lesquelles il se trompe ? Nous avons relu les fichiers de résultats d’Elias à la révision `9c08992` et recalculé les écarts ci-dessous à partir de ses valeurs. Cet essai exploratoire porte sur Fashion-MNIST, avec 50 000 images d’entraînement, 5 000 de validation, 5 000 de calibration et 10 000 de test. Pour la comparaison ci-dessous, les deux modes d’inférence utilisent le checkpoint de seed 42.

| Mesure sur le test | Déterministe | MC Dropout, 30 passes | Écart MC moins déterministe |
|---|---:|---:|---:|
| Images correctement classées | 89,13 % | 88,79 % | −0,34 point de pourcentage |
| Log-vraisemblance négative moyenne (NLL) | 0,28969 | 0,30357 | +0,01388 |

Sur ce checkpoint, le mode déterministe classe correctement 34 images de plus au total et obtient une NLL plus faible. Le total ne dit pas quelles images changent de classe. Dans le même essai, l’information mutuelle moyenne de MC Dropout est de 0,1041 nat pour les prédictions erronées et de 0,0416 nat pour les prédictions correctes. Cet écart motive l’étude du score comme indicateur d’erreur. Pour savoir si un seuil permet de signaler des erreurs individuelles, il faut examiner le recouvrement des distributions et mesurer la détection sur les scores par image, avec l’erreur comme classe positive. [Résultats de l’essai MC](https://github.com/GemimaOndele/Probabilistic-ML-and-Uncertainty-Quantification-Project./blob/9c08992faec6e8851e8bb39e1f35dde8026b34c8/results/mc_dropout_fashion-mnist_test.json)

**Coût de calcul.** Le premier essai indique 78,10 s d’inférence sur CPU pour un modèle avec 30 passes. L’essai d’ensemble indique 67,74 s pour trois modèles avec dix passes chacun et 360,42 s d’entraînement cumulé. Les scripts démarrent leurs chronomètres à des endroits différents. Pour MC Dropout, la lecture des lots et leur assemblage en un tenseur entrent dans la mesure. Pour l’ensemble, les images sont déjà assemblées au démarrage du chronomètre. Ces durées ne permettent donc pas de classer les méthodes par vitesse. Pour la comparaison finale, préparer les mêmes entrées avant le chronométrage, utiliser le même matériel et la même taille de lot, puis mesurer séparément l’inférence déterministe, MC et ensemble après échauffement. [Résultats de l’ensemble](https://github.com/GemimaOndele/Probabilistic-ML-and-Uncertainty-Quantification-Project./blob/9c08992faec6e8851e8bb39e1f35dde8026b34c8/results/deep_ensembles_fashion-mnist.json) · [Chronométrage MC](https://github.com/GemimaOndele/Probabilistic-ML-and-Uncertainty-Quantification-Project./blob/9c08992faec6e8851e8bb39e1f35dde8026b34c8/scripts/run_mc_dropout.py#L73-L81) · [Chronométrage de l’ensemble](https://github.com/GemimaOndele/Probabilistic-ML-and-Uncertainty-Quantification-Project./blob/9c08992faec6e8851e8bb39e1f35dde8026b34c8/scripts/run_ensembles.py#L71-L87)

**Passage au rapport final.** Les trois historiques d’entraînement donnent une accuracy de *validation* pour chaque seed. Le fichier de comparaison MC ci-dessus donne des mesures de *test* pour un seul checkpoint. Pour chaque seed 42, 43 et 44, produire la paire déterministe/MC sur les mêmes identifiants et avec le même checkpoint, puis rapporter la moyenne et l’écart-type des trois différences appariées. Présenter l’ECE et le score de Brier avant et après ajustement de la température sur la calibration réservée. Les choix de méthode, d’intensité de perturbation et de seuil doivent être fixés avant l’évaluation finale. Si l’équipe retient Fashion-MNIST, signaler dans le rapport que le test officiel a déjà été consulté lors de cet essai exploratoire.
