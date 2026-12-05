# État d’intégration et plan de clôture — 5 décembre 2026

Ce document actualise les notes historiques de contribution et de recette. Il distingue les preuves logicielles, les validations scientifiques et les actions GitHub encore nécessaires. Il ne vaut ni approbation de PR, ni fusion, ni dépôt officiel.

## 1. Contribution de Gémima

La PR #33 porte le socle d’intégration : contrats de données et de prédictions, environnement commun, contrôle des manifestes et archives, évaluation batch reproductible, tests interbranches, démonstration hors ligne et préparation du ZIP.

La tête documentée de la branche `feature/project-integration` est `b41cc75`. La CI associée au run [47509712161](https://github.com/GemimaOndele/Probabilistic-ML-and-Uncertainty-Quantification-Project./actions/runs/47509712161) est annoncée réussie. La revue d’Omar sur la tête ultérieure `e2b33bf` approuve les corrections et rapporte 158 tests du checkout, 188 tests du contrôle conjoint des sources et 161 tests de la matrice baseline. Ces ensembles se recouvrent : ne pas les additionner. La simulation d’intégration `dev + #33 + #36 + #37 + #34 + #38` a été rapportée à 185 tests réussis.

La PR #33 reste ouverte dans l’état GitHub consulté. L’approbation d’Omar est présente, mais une revue antérieure d’Elias avait demandé des changements ; vérifier qu’elle a été explicitement résolue avant de considérer la PR prête à fusionner. Une simulation d’intégration n’est pas une fusion Git réelle.

## 2. État des PR consultées

| PR | Sujet | État observé | Conséquence |
|---|---|---|---|
| #33 | Contrats, intégration et reproductibilité | Ouverte ; approbation Omar rapportée | Vérifier les revues restantes puis intégrer en premier |
| #34 | MC Dropout et Deep Ensembles | Ouverte | Synchroniser avec `dev`, résoudre les conflits et vérifier la CI après intégration |
| #35 | Évaluation/calibration/robustesse | Fusionnée dans `dev` | Réutiliser le module intégré |
| #36 | Dataset et CNN baseline | Ouverte ; approbation rapportée dans #38 | Vérifier le statut de revue et intégrer après #33 |
| #37 | Baseline multi-seed 43/44 | Ouverte | Intégrer après validation de la branche baseline |
| #38 | Évaluation finale | Ouverte, en draft | Faire relire les résultats et la provenance avant fusion |

Ordre de fusion simulé rapporté par Omar : #33, puis #36, #37, #34 et #38. Conserver les versions d’intégration de `.github/workflows/ci.yml` et `.gitignore` lors des résolutions de conflits ; contrôler particulièrement les règles qui ignorent `results/` et l’exception de livraison `results/final/`.

## 3. Clarification indispensable sur les seeds et la provenance

Les artefacts OneDrive contrôlés le 5 décembre contiennent les trois checkpoints, historiques et métriques. Les manifestes des seeds 42, 43 et 44 ont les mêmes indices ordonnés ; seule la fin de ligne diffère. Empreintes rapportées :
- manifeste original CRLF : `da37638cfd4f1cd30d2f324b8428cfa7be56f1c4117118b2e6d18cd9b3e19341` ;
- manifeste normalisé LF : `193e69f8148975e5c983fcfbcb82dc35827f388a7968355367440f6b64d1bacc`.

Les trois checkpoints ont été chargés strictement dans SimpleCNN et les métadonnées/poids contrôlés. Les accuracies recalculées depuis les matrices de confusion des fichiers originaux sont rapportées à 91,37 %, 91,52 % et 91,83 % ; les NLL des JSON sont 0,23971, 0,24232 et 0,23815. La vérification décrite dans #33 précise qu’aucune nouvelle inférence n’a été effectuée sur les images test avec ces checkpoints originaux.

**Les résultats détaillés de la PR #38 sont ceux d’une campagne réentraînée**, car les checkpoints OneDrive originaux n’étaient pas accessibles à l’environnement d’exécution de cette campagne. Pour cette campagne réentraînée, les accuracies test sont 91,40 %, 91,64 % et 91,74 %. Ne pas présenter ces chiffres comme une évaluation faite sur les checkpoints originaux. Le rapport et les slides doivent indiquer clairement quelle campagne soutient chaque tableau, figure et conclusion.

## 4. Résultats finaux rapportés par la PR #38

Sur le test officiel, moyenne ± écart-type sur trois seeds de la campagne évaluée :

| Méthode | Accuracy | NLL | ECE | AUROC OOD (meilleur score) |
|---|---:|---:|---:|---:|
| Déterministe | 91,59 ± 0,17 % | 0,239 | 0,0147 | 0,772 (entropie) |
| Déterministe + Temperature Scaling | 91,59 ± 0,17 % | 0,234 | 0,0067 | 0,778 |
| MC Dropout T=30 | 91,61 ± 0,19 % | 0,237 | 0,0084 | 0,901 (MI) |
| Deep Ensemble M=3 | 92,20 % | 0,217 | 0,0058 | 0,859 (MI) |

Autres résultats rapportés : MI MC Dropout de 0,074 sur les erreurs contre 0,021 sur les bonnes prédictions ; couverture conforme pour alpha=0,1 de 0,893 à 0,897 et ensembles APS moyens de 1,12 à 1,14 classe ; coût d’inférence CPU de 0,19 ms/image (déterministe), 5,9 ms/image (MC Dropout ×30) et 0,61 ms/image (ensemble ×3).

Ces résultats sont repris de la description de #38 ; avant dépôt, les confronter aux fichiers de `docs/resultats-evaluation-finale.md`, `summary.json`, tableaux CSV et figures de la campagne. Vérifier en particulier la provenance des checkpoints, les seeds, le matériel, le calcul des écarts-types et la définition exacte des coûts.

## 5. Actions de clôture pour la contribution d’intégration

1. Obtenir la résolution explicite de toute demande de changement encore ouverte sur #33 ; ne pas assimiler l’approbation d’Omar à l’approbation de tous les reviewers.
2. Fusionner #33 dans `dev` selon le processus d’équipe, puis intégrer #36, #37 et #34 dans l’ordre convenu en conservant les fichiers communs d’intégration.
3. Exécuter la CI sur le véritable HEAD de `dev` après les fusions ; conserver l’URL du run et le SHA complet du commit testé.
4. Mettre à jour `docs/rapport-contribution-integration.md`, `docs/rapport-technique-collectif.md`, `docs/recette-finale.md` et les slides : remplacer les passages périmés « seed 42 absente » et « résultats à deux seeds », tout en explicitant la différence entre checkpoints originaux et campagne réentraînée.
5. Vérifier les résultats de #38 directement dans les fichiers produits et demander une revue scientifique indépendante ; la PR est encore en draft dans l’état consulté.
6. Générer le PDF final (8–12 pages hors annexes), relire la pagination et vérifier la concordance exacte des chiffres avec les exports.
7. Construire le ZIP depuis un checkout propre, vérifier son manifeste SHA-256, l’extraire dans un environnement neuf et exécuter les instructions de reproduction.
8. Après validation de `dev`, ouvrir et faire vérifier la PR `dev` vers `main`.

## 6. Échéance

Échéance actualisée dans les descriptions GitHub : dimanche 6 décembre 2026 à 19 h, heure de Paris. Cibles internes proposées : rapport/analyse à 15 h et ZIP vérifié à 17 h. Soutenance annoncée le 7 décembre 2026.

**Limite de ce document :** il synthétise l’état GitHub et les déclarations de PR consultés le 5 décembre. Il ne remplace pas l’inspection des artefacts complets, la CI sur l’arbre réellement fusionné, les approbations humaines ni la recette de l’archive finale.
