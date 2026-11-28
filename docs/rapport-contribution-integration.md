# Contribution de Gémima — architecture, intégration et reproductibilité

Texte de travail pour le rapport collectif (#27). Les résultats scientifiques et la décision dataset ne sont pas encore consolidés. Cette section décrit uniquement des développements et contrôles effectivement réalisés.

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
