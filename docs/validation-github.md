# Validation GitHub — 28 novembre 2026

Le ticket #1 est validé après contrôle indépendant du connecteur et de l'interface GitHub.

| Élément | Preuve observée |
|---|---|
| 32 tickets | #1 à #32 dans Projects #7, responsables et champs renseignés |
| Six branches permanentes | main, dev, feature/project-integration, feature/data-baseline, feature/probabilistic-models, feature/evaluation-robustness |
| Accès | yayeaminata12, eliascre et omk181920 : permission write via le connecteur |
| Suivi général | priorités, dates, estimations, sprint, livrable, type, branche et dépendances présents |
| Kanban | colonnes À faire, En cours, Terminé, En revue et Bloqué |
| Roadmap | Start date et Target date sélectionnés, tâches datées visibles |
| Vues groupées | Par responsable, Par sprint, Par livrable : regroupements correspondants visibles |
| Échéances | livraison du 5 décembre, soutenance du 7 décembre conservées |
| CI avant cette mise à jour | #33 commit 1c57e2e, #34 commit 9c08992, #35 commit 379c7dd réussis |

## Protections main et dev
Réglages lus directement dans les règles classiques GitHub 86887121 (main) et 86887142 (dev), sans modification : PR obligatoire, une approbation, invalidation des approbations obsolètes, statut `tests` de GitHub Actions requis, branche à jour, résolution des conversations, application aux administrateurs. Force pushes et suppressions interdits. L'historique linéaire n'est pas imposé, conformément à la décision de conserver les merge commits.

Le connecteur renvoyait HTTP 403 pour le détail des protections ; cette limite a été levée pour la vérification grâce à la lecture de l'interface. Aucun accès collaborateur ni protection n'a été modifié.

## Synchronisation effectuée
#1 : Terminé et issue fermée. #2, #3, #4 : En revue. #24, #25, #29 : En cours. Les autres tickets ne sont pas fermés sur la base d'une simple présence de fichiers. La validation des PR et des résultats scientifiques reste distincte du contrôle de configuration.
