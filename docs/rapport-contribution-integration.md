# Contribution de Gémima — architecture, intégration et reproductibilité

**État arrêté au 5 décembre 2026 — document de contribution pour le rapport collectif (#27).**

## 1. Périmètre et organisation

La contribution de Gémima couvre l'organisation du dépôt, l'architecture d'intégration, les contrats communs, l'environnement logiciel, les contrôles automatisés, la reproductibilité et la préparation de livraison.

Le dépôt est organisé autour de branches spécialisées : données et CNN (Aminata), modèles probabilistes (Elias), évaluation et robustesse (Omar), intégration (Gémima). Les PR sont destinées à `dev`, tandis que `main` représente la version validée pour livraison. GitHub Projects centralise 32 tickets, leurs responsables, priorités, échéances, sprints, livrables et dépendances ; six vues permettent le suivi global et par dimension. La configuration du tableau a fait l'objet d'une validation indépendante le 28 novembre 2026.

## 2. Architecture et contrats d'intégration

Le flux commun sépare les données d'entraînement, de validation, de calibration et de test. Le modèle expose des logits de forme `[N,K]`. L'inférence déterministe produit une distribution par image ; MC Dropout produit `T` distributions de forme `[T,N,K]`. La comparaison déterministe/MC exige le même checkpoint, les mêmes exemples dans le même ordre, les mêmes labels et le même ordre des classes.

Les exports conservent les identifiants d'échantillons et les métadonnées nécessaires à leur traçabilité. Les contrôles vérifient notamment les dimensions, les valeurs finies, la normalisation des probabilités, les labels entiers, l'unicité des identifiants et la séparation calibration/test. L'adaptateur accepte la clé historique `probs_mc` et la normalise vers `mc_probs` sans modifier les valeurs. Il ne reconstitue pas les identifiants à partir de la position des lignes.

Le batch d'évaluation vérifie les archives, leurs empreintes SHA-256, les métadonnées, les seeds, les méthodes et les identifiants de checkpoints. Les sorties de chaque exécution sont isolées pour éviter l'écrasement. Les chemins référencés par un manifeste restent confinés à son répertoire, y compris après résolution des liens symboliques. La publication des résultats est atomique : le dossier final n'est publié qu'après la réussite complète du traitement.

## 3. Environnement et validation logicielle

L'environnement commun documenté est Python 3.11, PyTorch 2.5.1, torchvision 0.20.1 et NumPy 2.3.5. La CI commune et le fichier de dépendances racine sont conservés ; les environnements concurrents des branches spécialisées ne doivent pas être réintroduits dans l'intégration.

La contribution comprend des tests unitaires des contrats et des tests de compatibilité interbranches. La CI de la PR #33 (run 47311933262) a validé :
- 157 tests sur le checkout d'intégration ;
- 184 tests dans la combinaison probabiliste ;
- 160 tests dans la combinaison baseline.

Ces ensembles peuvent se recouvrir : ils ne doivent pas être additionnés comme un total de tests distincts. Les combinaisons isolées contrôlent les interfaces, mais ne remplacent ni une fusion Git réelle ni la recette scientifique sur les données finales. La PR #34 a également publié un run CI réussi (97 tests) et la PR #36 un run réussi (71 tests), selon les preuves référencées dans les descriptions de ces PR.

La PR #35 d'Omar a été fusionnée dans `dev`. Au dernier état examiné, les PR #33, #34, #36, #37 et #38 restent ouvertes. La revue d'Omar sur #33 approuve les corrections de code, mais cette approbation a été invalidée par des commits documentaires ultérieurs ; une nouvelle revue est donc à demander sur la tête courante. La PR #36 est indiquée comme approuvée sur `bc30a9c` dans la revue d'Omar. La PR #38 reste en draft. La PR #37 porte le workflow expérimental des seeds 43 et 44.

## 4. Architecture CNN commune et compatibilité des checkpoints

Après les divergences initiales entre les implémentations SimpleCNN et DropoutCNN, l'intégration documentée au 4 décembre retient SimpleCNN comme architecture partagée par les branches baseline et probabiliste. Les branches #34 et #36 exposent le même fichier de modèle dans les révisions citées par la PR #33. La PR #34 adapte la lecture des métadonnées de split et les scripts d'inférence pour réutiliser le manifeste de données d'Aminata. Les chargements de checkpoints utilisent `strict=True`.

La CI teste le chargement strict de poids synthétiques et le rejet de tenseurs incompatibles. Le 5 décembre, les artefacts OneDrive originaux des trois seeds (checkpoints, historiques, métriques) ont été signalés comme reçus et contrôlés au niveau des fichiers. Les manifestes des seeds 42/43/44 ont les mêmes indices ordonnés ; seul le format de fin de ligne diffère (SHA-256 CRLF `da37638cfd4f1cd30d2f324b8428cfa7be56f1c4117118b2e6d18cd9b3e19341`, LF `193e69f8148975e5c983fcfbcb82dc35827f388a7968355367440f6b64d1bacc`). Les trois checkpoints ont été chargés strictement dans SimpleCNN. Les accuracies recalculées depuis les matrices de confusion sont 91,37 %, 91,52 % et 91,83 % ; les NLL présentes dans les JSON sont 0,23971, 0,24232 et 0,23815. Cette vérification n'a pas relancé l'inférence sur les images test avec les checkpoints originaux.

## 5. Expériences baseline disponibles

Le workflow référencé par la PR #37 a terminé avec succès pour les seeds 43 et 44 sur Fashion-MNIST, avec le split stratifié 80/10/10 associé à la seed de split 42 et le test officiel de 10 000 images. L'artefact GitHub Actions référencé contient les checkpoints, historiques, manifeste de split et métriques. Les deux checkpoints ont été chargés strictement avec SimpleCNN ; le hash du manifeste consigné correspond au manifeste inclus dans l'artefact.

| Seed | Accuracy validation | Accuracy test officielle | NLL test officielle |
|---|---:|---:|---:|
| 43 | 91,87 % | 91,52 % | 0,2423 |
| 44 | 92,12 % | 91,83 % | 0,2382 |

Pour les trois checkpoints originaux, les accuracies recalculées depuis les matrices de confusion sont 91,37 %, 91,52 % et 91,83 % (moyenne 91,573 %, écart-type échantillonnal 0,235 point). Les NLL reportées dans les JSON sont 0,23971, 0,24232 et 0,23815. Il s'agit d'une vérification des artefacts et d'une relecture de métriques enregistrées, pas d'une nouvelle inférence sur les images test.

Les résultats exploratoires antérieurs de la branche probabiliste (notamment le protocole 50k/5k/5k et les mesures déterministe/MC sur seed 42) ne sont pas directement comparables aux résultats baseline 43/44 du protocole 48k/6k/6k. Ils doivent rester identifiés comme exploratoires et ne pas être intégrés à une moyenne commune.

## 6. Évaluation, calibration et limites scientifiques

La commande d'évaluation commune réutilise les métriques de la contribution d'Omar. Elle ajuste la température sur le split de calibration et calcule les métriques brutes et calibrées sur le test. Le rapport doit présenter au minimum accuracy, NLL, Brier et ECE, ainsi que les mesures d'incertitude applicables. Pour MC Dropout, l'information mutuelle est calculée à partir de l'entropie de la moyenne prédictive et de l'entropie moyenne des passes. Elle n'est pas applicable à la baseline déterministe.

La prédiction conforme reste désactivée tant qu'un split indépendant de calibration conforme n'est pas disponible ou qu'une méthode distincte n'est pas justifiée. Les coûts d'entraînement et d'inférence doivent être mesurés pendant les exécutions, avec un périmètre, un matériel, un batch et un protocole comparables ; ils ne peuvent pas être déduits des archives de probabilités.

Les tests synthétiques démontrent le fonctionnement des interfaces dans les cas couverts, pas la qualité prédictive des modèles. Les métriques baseline 43/44 sont disponibles, mais la validation scientifique complète à trois seeds nécessite toujours le checkpoint et le manifeste originaux de la seed 42, puis des sorties déterministes/MC appariées sur les mêmes checkpoints et splits. Les évaluations OOD/shift et la consolidation des métriques finales relèvent des contributions scientifiques d'Elias et d'Omar.

## 7. Reproductibilité et préparation de livraison

Les scripts de préparation et de vérification du ZIP utilisent une liste explicite d'artefacts, un checkout propre et un manifeste SHA-256. L'archive est contrôlée pour son intégrité et son inventaire. Le vérificateur indépendant recalcule les empreintes et compare l'inventaire au manifeste. Il faut ensuite extraire l'archive dans un environnement neuf, installer les dépendances, exécuter les commandes documentées et ouvrir le PDF pour vérifier son contenu et sa pagination.

La génération du ZIP ne certifie pas la validité scientifique des résultats, l'authenticité des données ni la conformité éditoriale du PDF. Le dépôt officiel ne doit intervenir qu'après validation collective des résultats, des documents, de l'arbre intégré et de l'archive.

## 8. État de passage de relais au 4 décembre

- **Gémima :** socle d'intégration, contrats, contrôles, CI, reproductibilité et outils de livraison publiés dans la PR #33 ; approbations humaines et intégration finale encore nécessaires.
- **Aminata :** transmettre le checkpoint, l'historique, les métriques test et le manifeste originaux de la seed 42 ; confirmer les éléments du protocole et les preuves de baseline.
- **Elias :** terminer les exports déterministes/MC appariés avec SimpleCNN et les trois checkpoints vérifiés, T=30 ; fournir les artefacts nécessaires aux évaluations OOD/shift.
- **Omar :** terminer l'évaluation des archives finales, la calibration, les métriques, l'incertitude, la robustesse/OOD, les coûts et les tableaux/figures ; relire les PR concernées.
- **Équipe :** effectuer les revues croisées, intégrer les PR autorisées dans `dev`, valider la CI sur l'arbre réel, préparer la PR `dev` vers `main`, relire le rapport et les slides, puis vérifier le ZIP après extraction.

**Conclusion.** La contribution d'intégration est techniquement avancée et ses principaux contrôles sont couverts par la CI référencée. Elle ne constitue pas à elle seule une validation des résultats scientifiques. La clôture dépend encore des approbations des PR, de la récupération de la seed 42 originale, des expériences probabilistes appariées, des évaluations de robustesse et de la recette collective de livraison.
