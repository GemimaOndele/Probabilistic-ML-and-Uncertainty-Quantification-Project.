# Recette finale et passage de relais

**Version de référence — 5 décembre 2026.** Cette recette remplace les consignes historiques devenues obsolètes dans les notes datées précédentes. Elle décrit l'état connu du dépôt et les contrôles restant à effectuer avant le rendu officiel du dimanche 6 décembre 2026 à 19 h (Paris).

## 1. État de l'intégration

| Élément | État au 5 décembre |
|---|---|
| PR #33 — intégration | Ouverte ; CI de la tête `b41cc75` réussie (run 47509712161) ; approbations indépendantes Elias/Omar toujours attendues |
| PR #34 — modèles probabilistes | Ouverte ; MC T=30 seeds 43/44 exporté par le run 47528830781 ; OOD/shift toujours en cours au dernier contrôle ; seed 42 d'entraînement et exports appariés finaux encore nécessaires |
| PR #35 — évaluation/robustesse | Fusionnée dans `dev` |
| PR #36 — données et baseline | Ouverte ; revue et validation collective encore nécessaires |
| PR #37 — entraînements baseline seeds 43/44 | Workflow terminé ; PR expérimentale ouverte ; artefacts seeds 43/44 disponibles |
| PR `dev` vers `main` | À créer après intégration et validation de l'arbre final |

La CI de la tête #33 avant la correction de provenance était réussie. Après les corrections de ce document, le nouveau run 47529938404 est en cours ; attendre sa conclusion avant de déclarer la tête actuelle verte. La description de la PR rapporte également des contrôles combinés des sources #34/#35/#36 et une démonstration synthétique hors ligne. Les jeux de tests des différentes matrices peuvent se recouvrir et ne doivent pas être additionnés comme un total de tests distincts. Cette CI ne remplace pas une CI sur l'arbre réellement fusionné ni les expériences scientifiques sur données réelles.

## 2. Architecture et données de référence

L'architecture commune retenue dans les dernières révisions examinées est SimpleCNN. Les branches baseline et probabiliste exposent le même modèle ; le pipeline probabiliste adapte le chargement des métadonnées et charge les poids strictement. Les tests de compatibilité couvrent des poids synthétiques et le rejet de tenseurs incompatibles. Les checkpoints d'entraînement seeds 43/44 sont présents dans l'archive disponible et ont été chargés strictement ; le checkpoint d'entraînement seed 42 n'est pas présent dans les archives actuellement accessibles. Le manifeste partagé utilise `split_seed=42`, ce qui désigne la seed du découpage et non la seed d'entraînement du modèle. Ce contrôle de compatibilité ne remplace pas les inférences déterministe/MC sur les images réelles ni leur évaluation scientifique.

Le protocole de référence est Fashion-MNIST avec séparation stratifiée 48 000 / 6 000 / 6 000 du pool d'entraînement et test officiel de 10 000 images. La seed de split est 42 ; les seeds d'entraînement attendues sont 42, 43 et 44. MC Dropout doit utiliser T=30. Les expériences déterministe et MC d'une même seed doivent partir du même checkpoint, des mêmes identifiants, labels, ordre des classes et prétraitements.

### Baseline — artefacts vérifiables (seeds d'entraînement 43/44)

| Seed | Accuracy validation | Accuracy test officielle | NLL test officielle |
|---|---:|---:|---:|
| 42 | non renseignée dans les artefacts résumés | 91,37 % | 0,23971 |
| 43 | 91,87 % | 91,52 % | 0,24232 |
| 44 | 92,12 % | 91,83 % | 0,23815 |

L'archive accessible contient le manifeste commun (split seed 42), les checkpoints d'entraînement seeds 43/44 et leurs métriques. Elle ne contient pas le checkpoint, l'historique ni les métriques sources du modèle entraîné avec la seed 42 ; l'artefact GitHub 47307793824 ne contient lui aussi que les seeds 43/44. Les deux checkpoints disponibles référencent le SHA-256 du manifeste `193e69f8148975e5c983fcfbcb82dc35827f388a7968355367440f6b64d1bacc`. Le chargement strict de ces deux checkpoints et des essais synthétiques forward/dropout ont réussi sous PyTorch 2.10.0 CPU. Aucune nouvelle inférence sur les images test n'a été effectuée dans cette vérification ; la production des sorties déterministe/MC appariées reste nécessaire.

Sur les deux seeds vérifiables (43/44), l'accuracy test moyenne descriptive est 91,675 % (écart-type échantillonnal : 0,219 point) et la NLL moyenne 0,24024 (écart-type échantillonnal : 0,00295). Ces valeurs sont descriptives et ne remplacent pas l'évaluation appariée déterministe/MC. Aucune statistique à trois seeds ne doit être publiée avant réception et validation du checkpoint d'entraînement seed 42, de son historique et de ses métriques sources.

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
- robustesse aux perturbations et détection OOD/shift : le protocole actuel couvre bruit gaussien, rotation, contraste et flou à trois niveaux, plus MNIST comme OOD sémantique ; scores entropie prédictive, MI et 1-confiance maximale, AUROC/AP/FPR95 ; résultats encore en cours dans le run 47528830781 ;
- temps d'entraînement et d'inférence mesurés dans des conditions comparables.

La température est ajustée uniquement sur le split de calibration. La prédiction conforme reste désactivée tant qu'un jeu de calibration indépendant de celui utilisé pour régler la température n'est pas disponible ou qu'une méthode distincte n'est pas justifiée. Les résultats exploratoires issus de l'ancien split 50k/5k/5k ne doivent pas être agrégés avec les résultats du protocole 48k/6k/6k.

## 5. Répartition des dernières actions

1. **Aminata :** transmettre le checkpoint original du modèle entraîné avec la seed 42, son historique, ses métriques test et les métadonnées de provenance ; confirmer les empreintes et les versions logicielles de l'entraînement.
2. **Elias :** dès réception du checkpoint d'entraînement seed 42, contrôler sa provenance et l'intégrité de la copie de travail ; produire les exports déterministes et MC appariés pour les trois seeds avec SimpleCNN et T=30. En attendant, finaliser et documenter les expériences disponibles pour les seeds 43/44, dont OOD/shift, puis synchroniser #34.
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

- [ ] Checkpoint d'entraînement seed 42, historique et métriques sources reçus ; fichiers originaux confirmés par Aminata ; empreintes, provenance et version PyTorch documentées.
- [ ] Baseline trois seeds documentée ; sorties déterministe/MC appariées sur données réelles disponibles et contrôlées.
- [ ] Calibration, métriques, incertitude, OOD/shift et coûts consolidés à partir des exports réels.
- [ ] CI réussie sur l'arbre réellement fusionné dans `dev`.
- [ ] Revues indépendantes et PR vers `main` approuvées.
- [ ] Rapport PDF relu, figures et références vérifiées, pagination conforme.
- [ ] ZIP généré, vérifié, extrait et testé dans un environnement neuf.
- [ ] Dépôt officiel du dimanche 6 décembre 2026 à 19 h (Paris) et préparation de la soutenance du 7 décembre 2026.

**Règle de publication :** ne présenter aucun résultat exploratoire, aucune moyenne à deux seeds et aucun test synthétique comme une validation scientifique finale à trois seeds.

## 8. Contrôle de clôture — 5 décembre
La CI de la tête actuelle de la PR #33, commit `b41cc759d4cf2aca14d79e771e93f571c4027cd7`, est réussie : run [47509712161](https://github.com/GemimaOndele/Probabilistic-ML-and-Uncertainty-Quantification-Project./actions/runs/47509712161), job `tests` terminé avec succès. Selon le compte rendu de la PR, `pytest`, `check_environment.py`, le contrôle combiné des sources épinglées #34/#35/#36, la démonstration synthétique hors ligne, la vérification des supports et la publication de l'artefact ont réussi. Cette CI valide le checkout de la PR, pas une fusion Git réelle ni les résultats scientifiques.

Le contrôle interbranches inclut les sources épinglées #34, #35 et #36 dans un seul arbre temporaire, en plus de la matrice baseline isolée et des tests de compatibilité historique. Les recouvrements différents restent refusés. Ce contrôle ne fusionne aucune branche et ne vérifie pas les conflits hors src/tests/scripts (workflow, README, résultats) ; une CI après les fusions autorisées reste obligatoire. La PR expérimentale #37 reste ouverte et doit être revue séparément ; conserver ses artefacts. Aucun entraînement supplémentaire ni validation scientifique n'est revendiqué par ce contrôle.
