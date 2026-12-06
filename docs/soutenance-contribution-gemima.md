# Soutenance — préparation de la contribution de Gémima

Durée collective prévue : 10 minutes. Soutenance prévue le 7 décembre 2026. Ce document prépare la partie architecture/intégration et distingue les validations logicielles des résultats scientifiques, ainsi que la campagne sur checkpoints originaux de la campagne réentraînée.

## Répartition proposée à confirmer en équipe

| Temps | Intervenant proposé | Sujet |
|---|---|---|
| 0:00–1:00 | Gémima | Problématique, objectif et organisation |
| 1:00–3:00 | Aminata | Dataset retenu, splits et CNN commun |
| 3:00–5:00 | Elias | MC Dropout, décomposition de l'incertitude et Deep Ensemble |
| 5:00–7:00 | Omar | Calibration, robustesse, résultats et coûts |
| 7:00–9:00 | Gémima | Intégration, démonstration et reproductibilité |
| 9:00–10:00 | Équipe | Limites et conclusion commune |

La répartition et les transitions restent à confirmer collectivement.

## Introduction — environ 45 secondes

« Dans ce projet, nous cherchons à répondre à une question simple : au-delà de la classe prédite, comment savoir quand un modèle de vision risque de se tromper ? Nous comparons une prédiction déterministe à plusieurs passes de Monte Carlo Dropout, en conservant le même réseau et le même checkpoint pour cette comparaison. Nous évaluons séparément la qualité de classification, la calibration et l'utilité des mesures d'incertitude. Mon rôle a été de définir le cadre commun et de rendre les contributions de l'équipe compatibles, testables et reproductibles. »

## Ma partie : intégration et reproductibilité — environ 90 secondes

« J'ai travaillé sur le socle commun qui permet aux différentes contributions de fonctionner ensemble. Nous avons structuré le projet autour des données, des modèles, de l'incertitude et de l'évaluation. Les modules échangent des tenseurs et des archives suivant des contrats explicites : chaque prédiction conserve les probabilités, les labels, les identifiants, l'ordre des classes et les métadonnées de provenance.

J'ai mis en place des contrôles de prévalidation des splits et des archives, ainsi qu'un pipeline d'agrégation des évaluations appariées par seed. Ces contrôles vérifient notamment que les méthodes déterministe et MC utilisent les mêmes checkpoints et les mêmes exemples, et que les jeux utilisés pour les différents rôles ne se chevauchent pas de façon interdite.

La séparation des données est importante pour éviter les fuites : le Temperature Scaling est ajusté sur la validation ; la prédiction conforme utilise un split de calibration indépendant ; le test reste réservé à l'évaluation finale.

Pour sécuriser l'intégration, j'ai aussi ajouté des vérifications interbranches sur des révisions précises, des contrôles d'environnement, des tests de contrats et des protections sur les chemins et la publication des résultats. Les résultats batch sont publiés seulement lorsque l'évaluation complète réussit. Les scripts de livraison construisent ensuite une archive avec un inventaire et des empreintes SHA-256, puis permettent de vérifier son intégrité.

Enfin, nous avons contrôlé la provenance des trois checkpoints originaux et l'identité des manifestes malgré les différences de fins de ligne Windows/Linux. Il faut distinguer ce contrôle des fichiers de l'exécution des inférences : les résultats scientifiques publiés identifient séparément la campagne sur checkpoints originaux et le contrôle réentraîné. »

## Démonstration — environ 30 secondes

1. Ouvrir la page HTML locale préparée avec `experiment.demo`.
2. Montrer une prédiction et les probabilités des trois classes les plus probables.
3. Trier les exemples par entropie puis par information mutuelle.
4. Activer « Erreurs uniquement » et expliquer ce que révèle le score d'incertitude.
5. Préciser que la page de démonstration fournie est synthétique et illustre l'interface ; ne pas la présenter comme une sortie d'inférence réelle.

## Questions à préparer

| Question | Réponse |
|---|---|
| Pourquoi garder le même checkpoint pour déterministe et MC Dropout ? | Pour isoler l'effet du mode d'inférence et comparer les méthodes sur le même modèle entraîné. |
| Pourquoi conserver les identifiants des images ? | Pour vérifier l'alignement des prédictions, l'ordre des exemples et l'absence de chevauchement entre splits. |
| Que prouvent les tests ? | Ils vérifient les contrats et le comportement du logiciel dans les cas testés ; ils ne prouvent pas à eux seuls la validité scientifique des résultats. |
| Pourquoi séparer validation et calibration conforme ? | La température est ajustée sur la validation. Le split de calibration indépendant sert ensuite à construire les scores conformes, sans réutiliser les données de réglage de la température. |
| Les résultats originaux et réentraînés sont-ils mélangés ? | Non. Le rapport V2 utilise la campagne évaluée sur les trois checkpoints originaux ; la campagne réentraînée est conservée séparément comme contrôle de reproductibilité. |
| Quel est le rôle de l'information mutuelle ? | Elle mesure la variabilité des prédictions entre passes MC et aide à caractériser l'incertitude épistémique. Elle n'est pas définie pour une prédiction déterministe à une seule passe. |

## État GitHub au 6 décembre 2026

- La PR #33 (socle d'intégration) est fusionnée dans `dev`.
- Les contributions #34 à #39 nécessaires à l'intégration sont fusionnées dans `dev`, après les revues et contrôles indiqués dans leurs PR respectives.
- La CI de `dev` sur le commit `f782b54` est réussie (run 47696254927).
- La PR #40 propose l'intégration de `dev` vers `main`. Elle est ouverte, techniquement mergeable, mais attend encore une approbation indépendante et la fusion.
- Le dépôt officiel et la répétition/soutenance doivent être confirmés séparément ; une CI verte ne constitue pas une preuve de dépôt ni une validation orale.

## Avant la répétition

- Confirmer avec l'équipe la répartition des 10 minutes et les transitions.
- Vérifier que les chiffres des slides correspondent au rapport V2 et à la campagne `originaux-onedrive`.
- Garder les tableaux de la campagne réentraînée séparés des résultats sur checkpoints originaux.
- Tester la démonstration HTML hors ligne et conserver une capture de secours.
- Si la démonstration reste synthétique, l'annoncer explicitement.
- Préparer les réponses sur les splits, la provenance, la calibration, l'information mutuelle et les limites des tests.
- Vérifier l'état final de la PR #40 et la CI de `main` après fusion.
- Faire une répétition chronométrée et confirmer collectivement la version finale des supports.
