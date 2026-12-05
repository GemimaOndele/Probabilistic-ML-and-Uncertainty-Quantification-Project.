# Exécution de l'intégration et préparation de livraison

**Version de référence — 4 décembre 2026.** Les commandes ci-dessous décrivent les contrats de la branche d'intégration. Vérifier les chemins et les options du checkout final avant exécution.

## 1. Environnement commun

Depuis la racine du dépôt :

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m pip freeze > results/environment.txt
```

L'environnement commun documenté est Python 3.11, PyTorch 2.5.1, torchvision 0.20.1 et NumPy 2.3.5. Utiliser un environnement propre pour la recette de livraison. Ne pas installer en parallèle les dépendances alternatives des branches spécialisées.

## 2. Vérification du socle et des interfaces interbranches

**Preuve CI vérifiée le 5 décembre 2026 :** le commit `a0cabefacb84f2bafff01ee1a7b401261657165a` a passé le run [47497380479](https://github.com/GemimaOndele/Probabilistic-ML-and-Uncertainty-Quantification-Project./actions/runs/47497380479). Le job `tests` est terminé avec succès, y compris `pip check`, `compileall`, `pytest`, le contrôle d'environnement, les tests combinés des sources scientifiques épinglées #34/#35/#36 et la génération de la démonstration hors ligne. Cette preuve concerne la tête de la PR #33 ; elle ne remplace pas une CI sur l'arbre final après fusion Git réelle ni la validation des expériences scientifiques.

```bash
python -m pytest tests -q
python scripts/check_cross_branch.py --output results/integration-check.json
```

Le contrôle interbranches utilise des révisions scientifiques explicitement fixées dans le script et peut tester les sources non intégrées dans un espace temporaire. Lorsqu'une source est déjà ancêtre de HEAD, le contrôle utilise le checkout intégré plutôt que de réinjecter une ancienne copie. Le rapport JSON distingue les modes de contrôle. Toute mise à jour des révisions sources doit être suivie d'une nouvelle exécution.

Ce contrôle vérifie les contrats et les cas synthétiques. Il ne réalise pas une fusion Git, ne résout pas les conflits et ne prouve pas la qualité scientifique des modèles. Après les vraies fusions, relancer la CI directement sur l'arbre intégré de `dev`.

La CI de la PR #33 (run 47311933262) a rapporté 157 tests du checkout, 184 tests de la matrice probabiliste et 160 tests de la matrice baseline. Ces ensembles peuvent se recouvrir. La PR #34 a également un run rapporté à 97 tests réussis et la PR #36 un run à 71 tests réussis. Les preuves et leurs statuts doivent être reconsultés sur GitHub au moment de la livraison.

## 3. Contrat du modèle et des checkpoints

L'architecture commune retenue dans les dernières révisions examinées est SimpleCNN. Les chemins déterministe et MC doivent instancier exactement la même classe de modèle. Pour chaque seed, les deux modes utilisent le même checkpoint, les mêmes prétraitements, les mêmes indices et le même ordre de classes.

Le chargement des poids doit rester strict :

```python
model.load_state_dict(checkpoint_state_dict, strict=True)
```

Ne pas ignorer les clés manquantes ou inattendues et ne pas adapter silencieusement les tenseurs. Les tests de compatibilité sur poids synthétiques ne remplacent pas la vérification des checkpoints originaux. Les artefacts OneDrive du 5 décembre sont signalés comme contenant les checkpoints, historiques et métriques des trois seeds ; les trois checkpoints ont été chargés strictement dans SimpleCNN et leurs manifestes comparés. Cette vérification de fichiers n'est pas une nouvelle inférence sur les images test. Les exports déterministe/MC appariés doivent encore être confirmés sur ces checkpoints.

Pour MC Dropout, conserver le comportement d'évaluation des couches non stochastiques et activer uniquement le Dropout prévu par l'architecture commune. Utiliser T=30 pour le protocole de référence. Vérifier que les sorties ont les formes attendues et varient entre passes stochastiques.

## 4. Précontrôle du dataset et des splits

Le protocole de référence documenté est Fashion-MNIST, split stratifié 48 000 / 6 000 / 6 000 sur le pool d'entraînement, test officiel 10 000, seed de split 42. Les seeds d'entraînement attendues sont 42, 43 et 44.

Après réception du manifeste d'indices et des données locales :

```bash
python -m experiment.preflight --indices CHEMIN_INDICES.json
python -m experiment.preflight --indices CHEMIN_INDICES.json --root data/raw
```

Le contrôle vérifie les tailles, bornes, unicité, couverture du pool et effectifs par classe à partir des labels locaux. Il ne télécharge pas les données.

Après réception des archives de prédictions :

```bash
python -m experiment.preflight \
  --indices CHEMIN_INDICES.json \
  --root data/raw \
  --manifest CHEMIN_PREDICTIONS/manifest.json \
  --config configs/experiment.json
```

Ce contrôle confronte les identifiants globaux ordonnés et les labels aux indices officiels, l'ordre des classes et l'empreinte du manifeste déclarée. Il ne prouve pas à lui seul l'authenticité des checkpoints ou que les données déclarées ont effectivement servi à l'entraînement. Contrôler les empreintes des fichiers, le code, la normalisation et la configuration.

## 5. Évaluation des archives

Une archive de prédiction contient une représentation compatible avec le contrat : logits `[N,K]`, probabilités `[N,K]` ou probabilités MC `[T,N,K]`, labels entiers, identifiants uniques et métadonnées. Les identifiants calibration/test doivent être disjoints. Les métadonnées indiquent dataset, méthode, classes ordonnées, checkpoint, seed d'entraînement et seed de split. Les empreintes SHA-256 sont conservées lorsqu'elles sont disponibles.

Pour l'évaluation individuelle, le module commun expose la commande suivante :

```bash
python -m experiment.evaluate \
  --cal results/calibration.npz \
  --test results/test.npz \
  --metadata results/prediction-metadata.json \
  --output results/evaluation/run-001
```

Le dossier cible doit être nouveau. La température est ajustée uniquement sur calibration ; les labels test ne doivent pas influencer cet ajustement. Les sorties comprennent les métriques et une comparaison. La MI n'est pas applicable à la baseline déterministe. Cette commande ne lance pas l'inférence et ne mesure pas les temps d'entraînement.

Pour l'agrégation multi-seed appariée, utiliser un manifeste versionné qui référence une paire déterministe/MC par seed :

```bash
python -m experiment.batch \
  --manifest CHEMIN_PREDICTIONS/manifest.json \
  --timing CHEMIN_PREDICTIONS/timing.json \
  --output results/evaluation-finale
```

Le batch vérifie les checkpoints appariés, les identifiants, les labels, les classes, les méthodes et le nombre de passes attendu. Il calcule les statistiques prévues par le contrat. Il consomme les mesures de temps fournies par les producteurs ; il ne chronomètre pas lui-même l'inférence ou l'entraînement. Les mesures doivent préciser matériel, batch, effectif, warm-up, nombre de passes et périmètre.

La prédiction conforme n'est pas activée par défaut : elle requiert une calibration indépendante de celle utilisée pour ajuster la température ou une justification méthodologique distincte.

## 6. État des expériences connues

La PR #37 rapporte un workflow terminé pour les seeds 43 et 44. Les accuracies test officielles sont 91,52 % et 91,83 %, et les NLL respectives 0,2423 et 0,2382. Les checkpoints ont été chargés strictement avec SimpleCNN et le hash du manifeste inclus correspond au split associé.

La seed 42 historique (91,37 % d'accuracy et NLL 0,2397 annoncées) reste à vérifier : checkpoint, historique et métriques originales manquent dans les artefacts examinés. Ne pas produire de moyenne à trois seeds avant réception et contrôle de ces fichiers. Les résultats exploratoires issus de l'ancien split 50k/5k/5k ne doivent pas être agrégés avec le protocole commun 48k/6k/6k.

Les sorties MC/Deep Ensembles, OOD/shift et la consolidation finale doivent être évaluées à partir des archives réelles par les responsables scientifiques. Les tests synthétiques et les seuls manifestes ne constituent pas des résultats expérimentaux.

## 7. Construction et vérification de l'archive de livraison

Après validation collective du rapport PDF, des résultats et du commit final, depuis un checkout propre :

```bash
python scripts/build_submission.py \
  --report docs/rapport-final.pdf \
  --artifact results/evaluation-finale/summary.json \
  --artifact results/integration-check.json \
  --artifact results/environment.txt \
  --output /chemin/exterieur/PML-UQ-submission.zip
```

L'option `--artifact` est répétable. Ajouter explicitement les résultats de chaque méthode/seed, manifestes, figures et éléments nécessaires à la reproduction. Le script ajoute le code suivi par Git, la configuration et la documentation, puis génère un manifeste SHA-256. Il refuse notamment un dépôt modifié, une configuration dataset absente, un rapport sans en-tête PDF, l'absence d'artefacts et l'écrasement de la cible.

Vérification indépendante avant extraction :

```bash
python scripts/verify_submission.py \
  /chemin/exterieur/PML-UQ-submission.zip \
  --expected-commit SHA_COMPLET_DU_COMMIT_FINAL
```

Remplacer le SHA par le commit complet de `main` après intégration validée. Extraire ensuite l'archive dans un répertoire neuf, vérifier les fichiers, installer les dépendances et exécuter les commandes de reproduction. Ouvrir le PDF pour vérifier les figures, références et la pagination de 8 à 12 pages hors annexes.

Le générateur et le vérificateur contrôlent l'intégrité de l'archive et son inventaire ; ils ne certifient pas la validité scientifique des résultats, l'authenticité du manifeste ni la pagination du PDF.

## 8. Conditions avant dépôt

- [ ] Checkpoint et manifeste seed 42 récupérés et vérifiés.
- [ ] Baseline trois seeds et paires déterministe/MC disponibles et contrôlées.
- [ ] Évaluation, calibration, incertitude, robustesse/OOD et coûts consolidés.
- [ ] Revues indépendantes terminées et PR autorisées fusionnées dans `dev`.
- [ ] CI exécutée sur l'arbre réel intégré, puis PR `dev` vers `main` validée.
- [ ] Rapport PDF et slides relus ; résultats identiques aux exports.
- [ ] ZIP généré, vérifié, extrait et testé dans un environnement neuf.

Le dépôt est prévu le 5 décembre 2026 et la soutenance le 7 décembre 2026. Le canal et l'heure du dépôt ne sont pas précisés ici ; aucune soumission n'est déclenchée par ces commandes.
