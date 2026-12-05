# Recette finale et passage de relais

**Version de référence — 4 décembre 2026.** Cette recette remplace les consignes historiques devenues obsolètes dans les notes datées précédentes. Elle décrit l'état connu du dépôt et les contrôles restant à effectuer avant le rendu du 5 décembre.

## 1. État de l'intégration

| Élément | État au 4 décembre |
|---|---|
| PR #33 — intégration | Ouverte ; CI du run 47311933262 réussie ; nouvelles approbations Elias/Omar attendues |
| PR #34 — modèles probabilistes | Ouverte ; architecture SimpleCNN harmonisée dans la tête examinée ; expériences appariées finales à produire |
| PR #35 — évaluation/robustesse | Fusionnée dans `dev` |
| PR #36 — données et baseline | Ouverte ; validation collective et revue encore nécessaires |
| PR #37 — entraînements baseline seeds 43/44 | Workflow terminé ; PR expérimentale ouverte ; artefacts disponibles |
| PR `dev` vers `main` | À créer après intégration et validation de l'arbre final |

La CI de #33 rapporte 157 tests du checkout, 184 tests de la matrice probabiliste et 160 tests de la matrice baseline. Ces ensembles peuvent se recouvrir et ne constituent pas un total de tests distincts. Les matrices ne remplacent pas une CI sur l'arbre réellement fusionné ni les expériences scientifiques réelles.

## 2. Architecture et données de référence

L'architecture commune retenue dans les dernières révisions examinées est SimpleCNN. Les branches baseline et probabiliste exposent le même modèle ; le pipeline probabiliste adapte le chargement des métadonnées et charge les poids strictement. Les tests de compatibilité couvrent des poids synthétiques et le rejet de tenseurs incompatibles. Ils ne remplacent pas le chargement du véritable checkpoint historique seed 42.

Le protocole de référence est Fashion-MNIST avec séparation stratifiée 48 000 / 6 000 / 6 000 du pool d'entraînement et test officiel de 10 000 images. La seed de split est 42 ; les seeds d'entraînement attendues sont 42, 43 et 44. MC Dropout doit utiliser T=30. Les expériences déterministe et MC d'une même seed doivent partir du même checkpoint, des mêmes identifiants, labels, ordre des classes et prétraitements.

### Baseline réellement disponible

| Seed | Accuracy validation | Accuracy test officielle | NLL test officielle |
|---|---:|---:|---:|
| 43 | 91,87 % | 91,52 % | 0,2423 |
| 44 | 92,12 % | 91,83 % | 0,2382 |

Les deux checkpoints seed 43/44 ont été chargés strictement avec SimpleCNN ; le hash du manifeste inclus dans l'artefact correspond au manifeste de split associé. Pour ces deux seeds seulement, l'accuracy test moyenne est 91,675 % (écart-type population 0,155 point) et la NLL moyenne 0,24024 (écart-type population 0,00209).

**Blocage seed 42 :** le checkpoint SimpleCNN original, son historique d'entraînement et ses métriques officielles ne sont pas présents dans les artefacts du dépôt examinés. Les valeurs annoncées précédemment (91,37 % d'accuracy et NLL 0,2397) restent déclaratives tant que les fichiers sources n'ont pas été transmis et contrôlés. Ne pas produire de moyenne à trois seeds en les substituant manuellement.

## 3. Précontrôle des splits et des archives

Après réception du manifeste d'indices et des données Fashion-MNIST locales :

```bash
python -m experiment.preflight --indices CHEMIN_INDICES.json
python -m experiment.preflight --indices CHEMIN_INDICES.json --root data/raw
```

Le premier contrôle vérifie les tailles attendues, les bornes, l'unicité et la couverture des indices du pool officiel. Le second lit les labels locaux et contrôle les effectifs par classe. Il ne télécharge pas automatiquement les données.

Après production des archives de prédictions par Elias et réception de leur manifeste :

```bash
python -m experiment.preflight \
  --indices CHEMIN_INDICES.json \
  --root data/raw \
  --manifest CHEMIN_PREDICTIONS/manifest.json \
  --config configs/experiment.json
```

Le précontrôle compare les identifiants globaux ordonnés et les labels aux indices officiels, l'ordre des classes et l'empreinte du manifeste déclarée dans les métadonnées. Il ne prouve pas à lui seul l'authenticité des données ou des checkpoints ni que l'entraînement a réellement utilisé les indices déclarés. Vérifier également les empreintes des fichiers, le modèle, la normalisation, le code d'entraînement et l'environnement commun. Ne jamais reconstruire ou réordonner silencieusement les splits.

## 4. Évaluation scientifique finale

Quand toutes les paires d'archives sont disponibles, préparer un manifeste versionné contenant une paire déterministe/MC par seed, avec chemins relatifs vers calibration, test et métadonnées. Chaque paire doit partager le même checkpoint et les mêmes identifiants/labels/classes.

```bash
python -m experiment.batch \
  --manifest CHEMIN_PREDICTIONS/manifest.json \
  --timing CHEMIN_PREDICTIONS/timing.json \
  --output results/evaluation-finale
```

Le dossier de sortie doit être nouveau. Le batch contrôle les archives, agrège les métriques par seed et calcule les moyennes, écarts-types et différences appariées prévus par le contrat. Il ne lance ni entraînement ni inférence et ne mesure pas lui-même les durées. Le fichier timing doit provenir des producteurs et préciser le périmètre, le matériel, le batch, le nombre d'images et le nombre de passes.

À rapporter à partir des exports réels :
- accuracy, NLL, Brier et ECE, avant et après calibration ;
- entropie prédictive, entropie attendue et information mutuelle pour les méthodes stochastiques ;
- résultats appariés par seed, moyenne et écart-type ;
- robustesse aux perturbations et détection OOD/shift, avec populations, scores, classes positives et effectifs clairement indiqués ;
- temps d'entraînement et d'inférence mesurés dans des conditions comparables.

La température est ajustée uniquement sur le split de calibration. La prédiction conforme reste désactivée tant qu'un jeu de calibration indépendant de celui utilisé pour régler la température n'est pas disponible ou qu'une méthode distincte n'est pas justifiée. Les résultats exploratoires issus de l'ancien split 50k/5k/5k ne doivent pas être agrégés avec les résultats du protocole 48k/6k/6k.

## 5. Répartition des dernières actions

1. **Aminata :** transmettre le checkpoint, l'historique, les métriques test et le manifeste originaux de la seed 42 ; vérifier les empreintes et le chargement strict.
2. **Elias :** produire les exports déterministes et MC appariés pour les trois seeds avec SimpleCNN et T=30 ; fournir les artefacts OOD/shift nécessaires à Omar ; synchroniser et finaliser #34.
3. **Omar :** exécuter l'évaluation sur les archives réelles, finaliser calibration, métriques, incertitude, robustesse/OOD, coûts, tableaux et figures ; effectuer les revues demandées.
4. **Gémima :** maintenir la cohérence des contrats et de la recette, intégrer les preuves documentaires, vérifier la CI sur l'arbre réellement fusionné et préparer la procédure de livraison.
5. **Équipe :** approuver les PR, résoudre les éventuels conflits, fusionner les contributions autorisées vers `dev`, vérifier `dev`, puis ouvrir et valider la PR vers `main`.

Aucune auto-approbation ne remplace la revue indépendante. Une matrice de tests isolée n'est pas une fusion réelle.

## 6. Construction et vérification du ZIP

Après validation collective du code, des résultats et du PDF, utiliser un checkout propre et le commit final retenu :

```bash
python scripts/build_submission.py \
  --report docs/rapport-final.pdf \
  --artifact results/evaluation-finale/summary.json \
  --artifact results/integration-check.json \
  --artifact results/environment.txt \
  --output /chemin/exterieur/PML-UQ-submission.zip
```

L'option `--artifact` est répétable : ajouter explicitement les résultats de chaque méthode et seed, les manifestes, les figures et les preuves nécessaires à la reproduction. Le script exige un dépôt propre, une configuration dataset renseignée et un rapport PDF ; il construit un manifeste SHA-256 et contrôle l'intégrité de l'archive.

Avant dépôt, vérifier indépendamment l'archive :

```bash
python scripts/verify_submission.py \
  /chemin/exterieur/PML-UQ-submission.zip \
  --expected-commit SHA_COMPLET_DU_COMMIT_FINAL
```

Remplacer le SHA par le commit complet de `main` après validation. Extraire ensuite le ZIP dans un nouveau répertoire, vérifier l'inventaire, installer les dépendances et exécuter les commandes de reproduction. Ouvrir le PDF pour contrôler le contenu, les figures, les références et la pagination de 8 à 12 pages hors annexes.

Le générateur et le vérificateur contrôlent l'intégrité et l'inventaire ; ils ne certifient ni la validité scientifique des résultats, ni l'authenticité du manifeste, ni la pagination du PDF. Ces contrôles restent humains et collectifs.

## 7. Critères de sortie

- [ ] Checkpoint et manifeste seed 42 reçus, empreintes et chargement strict vérifiés.
- [ ] Trois seeds baseline et sorties déterministes/MC appariées vérifiées.
- [ ] Calibration, métriques, incertitude, OOD/shift et coûts consolidés à partir des exports réels.
- [ ] CI réussie sur l'arbre réellement fusionné dans `dev`.
- [ ] Revues indépendantes et PR vers `main` approuvées.
- [ ] Rapport PDF relu, figures et références vérifiées, pagination conforme.
- [ ] ZIP généré, vérifié, extrait et testé dans un environnement neuf.
- [ ] Dépôt du 5 décembre et préparation de la soutenance du 7 décembre 2026.

**Règle de publication :** ne présenter aucun résultat exploratoire, aucune moyenne à deux seeds et aucun test synthétique comme une validation scientifique finale à trois seeds.

## 8. Contrôle de clôture — 5 décembre
La CI du commit `a0cabefacb84f2bafff01ee1a7b401261657165a` est réussie : run [47497380479](https://github.com/GemimaOndele/Probabilistic-ML-and-Uncertainty-Quantification-Project./actions/runs/47497380479), job `tests` terminé avec succès. Les étapes validées comprennent l'installation des dépendances, `pip check`, `compileall`, `pytest`, le contrôle d'environnement, les tests combinés des modules épinglés #34/#35/#36, la génération de la démonstration hors ligne et le contrôle des fichiers de répétition. L'artefact `integration-verification` a été publié par ce run.

Le contrôle interbranches inclut les sources épinglées #34, #35 et #36 dans un seul arbre temporaire, en plus de la matrice baseline isolée et des tests de compatibilité historique. Les recouvrements différents restent refusés. Ce contrôle ne fusionne aucune branche et ne vérifie pas les conflits hors src/tests/scripts (workflow, README, résultats) ; une CI après les fusions autorisées reste obligatoire. La PR expérimentale #37 a deux contrôles réussis et doit être revue séparément ; conserver ses artefacts. Aucun entraînement supplémentaire ni validation scientifique n'est revendiqué par cette modification.
