# Recette finale et passage de relais

## Ce qui peut être vérifié sans données finales
- Configuration et branches permanentes ; tests de contrat, de compatibilité interbranches et de ZIP.
- Démonstration synthétique ; aucun chiffre scientifique ne provient de la démo.
- Rapport collectif, schéma d'architecture et registre de figures.
- Évaluation groupée des archives : `python -m experiment.batch --manifest results/manifest-runs.json --output results/evaluation-finale`.
  Le manifeste JSON version 1 contient runs, liste d'objets {calibration, test, metadata} avec chemins relatifs au manifeste. Une paire déterministe/MC par seed configurée, même checkpoint déclaré, mêmes identifiants, labels et classes sur les mêmes splits, nombre de passes conforme. Le résumé calcule moyenne, écart-type échantillonnal et différences appariées pour Accuracy/NLL/Brier/ECE avant et après calibration. Un dossier de sortie nouveau est obligatoire. L'évaluation ne lance ni entraînement ni inférence et ne mesure pas leurs durées.

## Dépendances avant recette réelle
1. Aminata #5–11 : dataset validé, licence, splits communs et manifestes, CNN et checkpoints. Réconcilier le découpage exploratoire 50k/5k/5k avec le 80/10/10 proposé avant nouveaux calculs.
2. Elias #12–17 : sorties par seed, IDs et labels identiques, MC T=30, figures et coût mesuré de façon homogène ; PR #34.
3. Omar #18–23 : calibration/robustesse/OOD, métriques et figures réelles ; PR #35.
4. Omar relit #33 ; Elias relit #35 ; Aminata et Omar relisent #34. Les protections et contrôles doivent passer sur les têtes finales. Résoudre les conflits dans les branches spécialisées ; ne pas auto-approuver.
5. Gémima raccorde les commandes officielles de préparation/entraînement/prédiction après disponibilité des interfaces, lance la recette sur données réelles, vérifie les artefacts et le rapport, puis prépare le ZIP à partir du commit stable. Pas de dépôt officiel avant validation collective.

## Critères de sortie
- Aucune fuite entre train, validation, calibration, test ; identité des données vérifiée à partir des manifestes.
- Résultats bruts et calibrés pour les seeds communes, incertitude, robustesse et coût avec protocole homogène.
- CI sur dev et main, installation propre, tests complets et commandes reproductibles.
- Rapport PDF 8–12 pages hors annexes, figures réelles et références vérifiées ; archive extraite et contrôlée.
- Dépôt 5 décembre, soutenance 7 décembre 2026.

Le schéma de synthèse est dans [figures/architecture-fonctionnelle.svg](figures/architecture-fonctionnelle.svg). Les preuves GitHub définitives seront capturées après les fusions.

## Contrôle indépendant du ZIP avant extraction
```bash
python scripts/verify_submission.py /chemin/PML-UQ-submission.zip --expected-commit SHA_DU_COMMIT_FINAL
```
Remplacer SHA_DU_COMMIT_FINAL par le SHA complet de main après intégration validée. La commande compare l'inventaire exact du ZIP avec le manifeste et recalcule chaque SHA-256. Elle refuse les entrées en double, inattendues, dangereuses et les fichiers modifiés. Elle ne certifie pas l'authenticité du manifeste, la pagination du PDF ni la validité des résultats. Ouvrir ensuite le PDF et réaliser une recette d'installation/exécution après extraction.

## Transition de la CI vers les branches intégrées
La révision d'Omar `b784024` remplace `bf0c4d4` dans le contrôle interbranches. Après fusion par merge commit, les sources déjà intégrées sont testées depuis HEAD et non écrasées par une copie ancienne. Les nouvelles révisions non intégrées doivent toujours être identifiées et testées avant revue. En cas de conflit sur CI ou README, préserver les commandes et tests des quatre contributions.

## 30 novembre — révision des contributions et contrôles
Les pins de la CI sont actualisés vers Elias `050d4d2` et Omar `2050847`. Les archives publiées par Elias sont décrites par un manifeste de six runs et douze fichiers binaires non versionnés ; les métadonnées et le chronométrage sont versionnés. Le consommateur vérifie les SHA-256 lorsqu'ils sont fournis, refuse la réutilisation déclarée d'un checkpoint entre seeds et exige au moins deux passes stochastiques. La synthèse reste explicitement non validée scientifiquement, quel que soit le statut d'exécution. Les identifiants déclarés ne prouvent pas à eux seuls l'absence de fuite avec train/validation ; contrôler les indices et empreintes des splits officiels. Les coûts et MI restent dans les exports dédiés, non agrégés par batch. Les pins fixes assurent la reproductibilité, non le suivi automatique des nouvelles têtes ; les mettre à jour explicitement avant intégration. Le choix du dataset, des splits et de l'environnement commun reste collectif. Aucun chiffre final annoncé.

## Synthèse de l'incertitude et du coût
Le batch résume désormais l'information mutuelle MC en nats avant/après calibration, globalement et sur les prédictions correctes/erronées ; les sous-groupes vides restent indéfinis et le nombre de seeds définies est indiqué. L'information mutuelle du déterministe est notée non estimée. Option `--timing chemin/timing.json` : agrège les mesures test déclarées par le producteur (secondes/image et ratio apparié MC/déterministe), avec contrôle du périmètre, device, batch, effectif, passes et seeds. Aucune mesure de durée n'est effectuée par ce consommateur ; matériel et protocole doivent être attestés séparément. Sans timing, le statut est not_provided. Les résultats restent non validés scientifiquement.

## 2 décembre — contrôle préalable de la proposition Fashion-MNIST
La proposition d'Aminata (message transmis par la coordinatrice) est Fashion-MNIST stratifié 48k/6k/6k, test officiel 10k. Elle n'est pas encore confirmée dans #5 par tous les membres. La PR #36 est publiée à 31533b1 ; ne pas réutiliser les anciens indices 50k/5k/5k. La configuration de référence est maintenant Fashion-MNIST, avec validation des artefacts et revue collective en attente.

Après réception du manifeste d'indices au format de #34, exécuter :
```bash
python -m experiment.preflight --indices CHEMIN_INDICES.json
python -m experiment.preflight --indices CHEMIN_INDICES.json --root data/raw
```
Le premier contrôle vérifie les tailles exactes, bornes, unicité et couverture du pool officiel, sans vérifier la stratification. Le second lit les labels Fashion-MNIST locaux (pas de téléchargement automatique) et vérifie les effectifs par classe. Après contrôle collectif des artefacts et réexport des prédictions :
```bash
python -m experiment.preflight --indices CHEMIN_INDICES.json --root data/raw --manifest CHEMIN_PREDICTIONS/manifest.json --config configs/experiment.json
python -m experiment.batch --manifest CHEMIN_PREDICTIONS/manifest.json --timing CHEMIN_PREDICTIONS/timing.json --output results/evaluation-finale
```
Le précontrôle réutilise la validation des six runs et compare les identifiants globaux ordonnés et les labels aux indices officiels, l'ordre des classes et l'empreinte du manifeste déclarée dans la métadonnée calibration. Il ne prouve pas l'authenticité des données/checkpoints ni que les modèles ont réellement été entraînés sur les indices déclarés. Vérifier séparément les empreintes des fichiers, le modèle, la normalisation, le code d'entraînement et l'environnement commun. Les tests de ce contrôle utilisent des indices et labels synthétiques ; aucune expérience réelle n'est revendiquée. Si le format d'Aminata diffère, adapter le lecteur après inspection, sans reconstruire ni réordonner silencieusement les splits.

## 2 décembre — raccordement #36 / #34
Les deux branches ajoutent un `src/models/cnn.py` incompatible : #36 SimpleCNN (convolutions avec biais, sans BatchNorm, dropout final), #34 DropoutCNN (BatchNorm et Dropout2d par bloc). Ne pas écraser le modèle de #36 ni charger ses poids dans #34 sans adaptation explicite. Faire choisir un modèle commun et réutiliser exactement le même checkpoint par seed pour les modes déterministe et MC. Si le SimpleCNN est retenu, préserver son implémentation dans un module distinct, dispatcher explicitement l'architecture et tester le chargement strict des poids. Le hash de split de #36 est dans `dataset_metadata.split_manifest_sha256`, alors que l'export #34 lit `config.split_indices_sha256` ; aligner ce contrat sans inventer ni réécrire les empreintes des fichiers. Les checkpoints/NPZ restent à partager hors Git. Les temps d'inférence de #36 incluent la boucle d'évaluation et ne sont pas directement comparables au forward seul de #34. Les résultats d'Aminata annoncés sur WhatsApp (seed 42, 10 epochs, 91,37 %, NLL 0,2397, 7,24 s sur 10 000 images) sont déclaratifs jusqu'à réception des fichiers.

## 3 décembre — clôture de la revue #33
Les archives référencées sont des fichiers relatifs confinés au répertoire du manifeste, y compris après résolution des liens symboliques. Le batch publie le dossier final par renommage après réussite complète ; les fichiers temporaires sont nettoyés en cas d'échec. Ne pas exécuter deux productions vers la même destination.
La CI épingle #36 `67b226b` : deux combinaisons isolées (#33+#35+#34 et #33+#35+#36) et un test de contrat #36→#34→précontrôle avec manifeste produit à partir de cibles synthétiques. Le test prouve aussi l'incompatibilité des poids entre CNN, sans écraser un modèle. Cela ne constitue PAS une fusion commune des quatre branches : la divergence cnn.py et le contrat checkpoint restent bloquants pour la livraison. Proposition soumise à l'équipe : #33 puis #36 puis #34, déplacer le CNN historique d'Aminata dans un module dédié avec ses imports, conserver DropoutCNN pour les expériences appariées après accord, réentraîner tous les checkpoints communs, puis mettre à jour les pins et tester le véritable arbre fusionné. Conflits #34 à réconcilier : workflow (garder CI commune), .gitignore (exports légers sous results/final/), README (conserver les commandes de chaque membre), __init__.py (garder les exports utiles), cnn.py (choix scientifique). Le pin #35 est déjà ancêtre de HEAD et testé en mode integrated_checkout. OOD/shift : données à produire par Elias et évaluer par Omar. Conforme désactivé faute d'un split indépendant. Ne pas revendiquer des résultats définitifs issus de ces tests.

## 4 décembre — décision d'architecture CNN en attente

La proposition de coordination est de privilégier le `SimpleCNN` de la PR #36 afin de préserver le checkpoint baseline seed 42 déjà entraîné (91,37 % d'accuracy et NLL 0,2397 annoncés par Aminata). Ces métriques et ce checkpoint restent déclaratifs tant que les artefacts n'ont pas été reçus et vérifiés. Cette proposition n'est pas une validation technique : Elias doit confirmer que le pipeline MC Dropout et Deep Ensembles peut réutiliser strictement cette architecture et ses poids.

**Aucun entraînement des seeds 43 et 44 ne doit commencer avant cet accord.**

Procédure si `SimpleCNN` est confirmé :
1. Préserver l'implémentation et les noms de paramètres du modèle baseline ; ne pas remplacer silencieusement `src/models/cnn.py`.
2. Exposer un constructeur commun utilisé par l'entraînement déterministe, MC Dropout et les membres d'ensemble.
3. Charger le checkpoint seed 42 avec `load_state_dict(..., strict=True)` et vérifier la configuration, le hash du checkpoint, le prétraitement et les indices du split.
4. Utiliser exactement la même classe de modèle pour les seeds 43 et 44. Pour MC Dropout, conserver les couches non stochastiques en mode évaluation et n'activer que les modules Dropout ; vérifier que le mode déterministe et le mode MC partent du même checkpoint pour chaque seed.
5. Ajouter des tests de contrat sur les clés et formes du state dict, le chargement strict, les sorties logits et l'activation sélective du dropout.

Si l'adaptation de `SimpleCNN` n'est pas réalisable sans changer son contrat, retenir `DropoutCNN` impose de réentraîner la baseline seed 42 ainsi que les seeds 43 et 44. Les 91,37 % obtenus avec `SimpleCNN` peuvent être documentés comme résultat historique, mais ne doivent pas être comparés directement à MC Dropout/Deep Ensembles exécutés avec une autre architecture.

La PR #33 reste limitée aux contrats, contrôles et à la recette d'intégration. Les modifications de modèle et d'inférence appartiennent aux branches spécialisées d'Aminata et d'Elias ; aucune architecture n'est déclarée commune avant leur confirmation explicite. Après accord, mettre à jour les pins de CI et tester un arbre combiné réel avant fusion.


## État de l'intégration mixte — baseline Aminata + incertitude probabiliste

Ce commit assemble dans `feature/project-integration` les utilitaires Fashion-MNIST et les scripts EDA/entraînement/évaluation issus de la contribution d'Aminata avec le modèle `DropoutCNN` et les primitives MC Dropout / décomposition d'incertitude de la contribution probabiliste.

**Point de compatibilité important :** le constructeur `build_model` de l'arbre intégré désigne désormais `DropoutCNN`. Le checkpoint seed 42 annoncé à 91,37 % par Aminata a été entraîné avec `SimpleCNN` et ne doit donc pas être chargé dans ce modèle ni présenté comme baseline comparable. Il reste un résultat historique à conserver. Pour des expériences scientifiquement appariées, réentraîner les seeds 42, 43 et 44 avec `DropoutCNN`, le même manifeste stratifié 80/10/10 et les mêmes prétraitements. Cette intégration technique ne remplace pas la validation explicite de l'équipe.

Les scripts d'entraînement et d'évaluation d'Aminata construisent le modèle via `build_model`, ce qui les raccorde au constructeur commun. Les tests modèle, incertitude et split sont réunis dans `tests/`. Les résultats d'expérience ne sont pas déclarés validés par ce commit ; exécuter la CI et les expériences officielles sur l'arbre combiné avant de conclure.


## 4 décembre — prise en compte de la revue d'Omar sur #34

La revue d'Omar sur la tête `d78a1e8` de #34 recommande de conserver un seul environnement et de traiter les points suivants avant l'intégration réelle :

- **Environnement commun :** cette branche utilise déjà Python 3.11, PyTorch 2.5.1, torchvision 0.20.1 et NumPy 2.3.5 via le `requirements.txt` racine et `.github/workflows/ci.yml`. Ne pas réintroduire l'environnement séparé Python 3.12 / PyTorch 2.15 / NumPy 2.5.4 de la branche probabiliste. Le fichier `requirements-probabilistic-models.txt` est retiré de cette branche ; la CI commune est conservée.
- **Architecture :** Omar recommande de garder `DropoutCNN` comme architecture commune candidate. La revue confirme que le `SimpleCNN` de #36 et le `DropoutCNN` de #34 ont des state_dict incompatibles ; ne jamais contourner le chargement strict ni substituer silencieusement les poids. Cette recommandation technique ne remplace pas l'accord explicite d'Aminata et de l'équipe. Préserver le SimpleCNN et son checkpoint comme référence historique. Si l'équipe confirme DropoutCNN, réentraîner les seeds 42, 43 et 44 avec le même manifeste officiel 80/10/10 et le même prétraitement avant toute comparaison déterministe/MC.
- **Splits :** #34 et #36 exposent chacun une logique de création de splits (`src/data/splits.py` et `src/data/aminata_dataset.py`). Désigner un seul producteur du manifeste officiel ; l'autre interface devra le lire sans régénérer ni réordonner les indices.
- **OOD et robustesse :** les exports OOD (par exemple MNIST) et les tests perturbés (bruit/rotation) restent à produire côté pipeline d'Elias dans #34, au format des archives existantes. Omar pourra ensuite les consommer pour l'évaluation OOD/shift de #35. Ce travail n'est pas revendiqué comme livré par la présente PR d'intégration.
- **Intégration :** la branche est déjà à jour de `dev`. Garder le workflow CI commun, les exceptions `.gitignore` pour `results/final/`, les commandes de chaque contribution dans le README et les exports utiles des `__init__.py`. Avant fusion, actualiser les pins si nécessaire et exécuter les contrôles sur l'arbre réellement combiné, pas seulement sur des matrices isolées.

Les résultats numériques mentionnés dans la revue d'Omar sont des résultats de ses vérifications rapportées dans #34 ; ils ne constituent pas une nouvelle exécution de la CI par ce commit. Les résultats scientifiques finaux restent conditionnés à la disponibilité et à la validation des manifestes, checkpoints et archives communs.

## 4 décembre — résolution de l'intégration SimpleCNN

Cette section remplace les propositions antérieures des 2–4 décembre qui
envisageaient encore DropoutCNN ou un réentraînement complet.

- **Architecture retenue :** Aminata conserve SimpleCNN et son checkpoint historique seed 42. Les branches `feature/data-baseline` et `feature/probabilistic-models` exposent désormais le même `src/models/cnn.py` (même blob Git). Le Dropout de la tête est désactivé en évaluation déterministe et seul ce Dropout est réactivé en MC ; BatchNorm/Dropout2d ne sont pas introduits.
- **PR #33 :** `src/models/cnn.py` a été aligné sur cette implémentation commune. Les pins de CI pointent vers #34 `9023e03` et #36 `8da4697`. Les tests d'architecture et le contrôle de contrat baseline utilisent maintenant le chargement strict attendu pour SimpleCNN.
- **PR #34 :** ajout de `src.data.checkpoint_compat` pour lire les deux schémas de métadonnées. `run_mc_dropout.py`, `run_ensembles.py` et `export_predictions.py` réutilisent le manifeste Aminata, récupèrent les tailles depuis `dataset_metadata.split_sizes` et contrôlent `dataset_metadata.split_manifest_sha256`. Les poids sont chargés avec `strict=True`.
- **CI #34 :** run 47311495889 réussi, 97 tests réussis.
- **Expériences #37 :** le workflow seeds 43/44 a réussi (run 47307793824). L'artefact `fashion-mnist-simplecnn-seeds-43-44` contient les deux checkpoints, historiques, métriques de test et le manifeste 80/10/10. Les deux checkpoints seed 43/44 ont été chargés strictement avec SimpleCNN ; leur hash de manifeste correspond au fichier fourni.

Résultats officiels actuellement disponibles (seeds 43 et 44 uniquement) :

| Seed | Accuracy validation | Accuracy test officiel | NLL test officiel |
|---|---:|---:|---:|
| 43 | 0,9187 | 0,9152 | 0,2423 |
| 44 | 0,9212 | 0,9183 | 0,2382 |

Sur les deux seeds disponibles, accuracy test moyenne = 0,91675 (écart-type
population = 0,00155) et NLL moyenne = 0,24024 (écart-type population =
0,00209). **Ne pas présenter ces chiffres comme une moyenne sur trois seeds.**

**Blocage restant :** le checkpoint SimpleCNN seed 42, son historique et ses
métriques test ne sont présents ni dans le dépôt ni dans l'archive OneDrive
transmise. Les deux nouveaux checkpoints prouvent la compatibilité des
implémentations communes et du manifeste, mais ne remplacent pas le chargement
strict du véritable checkpoint historique seed 42. Dès réception de cet
artefact, exécuter le chargement strict puis le pipeline MC Dropout officiel.
Les expériences seeds 43/44 sont déjà terminées ; ne pas les relancer.

Les résultats historiques seed 42 annoncés précédemment (accuracy 91,37 %,
NLL 0,2397) restent des valeurs déclaratives tant que leurs fichiers sources
n'ont pas été fournis et contrôlés. Les évaluations OOD/shift et la
consolidation finale par Omar restent des étapes séparées.