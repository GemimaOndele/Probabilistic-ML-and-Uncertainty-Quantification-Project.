# Exécution de l'intégration et préparation de livraison

## Vérification automatisée des trois branches (#24)
```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
git fetch origin
python scripts/check_cross_branch.py --output results/integration-check.json
```
La commande combine dans un dossier temporaire le code d'intégration courant et les sources scientifiques aux révisions explicitement fixées dans le script : #34 `d78a1e8` et #35 `1909caa`. Elle exécute leurs tests, ceux du socle et des cas de bout en bout sur données synthétiques. Elle ne fusionne aucune branche et ne télécharge aucun dataset. Une modification des sources scientifiques doit être suivie d'une mise à jour des révisions et d'un nouveau contrôle. Les conflits de README, CI, requirements et fichiers __init__ doivent toujours être résolus lors des vraies fusions ; la combinaison de test ne les masque pas dans Git.

La CI de #33 reproduit ce contrôle et publie les sorties ainsi que `pip freeze` dans l'artefact `integration-verification`. Les tests synthétiques ne prouvent ni la qualité d'un modèle entraîné ni la reproductibilité des chiffres publiés par Elias.

## Évaluer les archives réelles (#25)
Cette commande nécessite les modules d'Omar intégrés au dépôt (PR #35), ou leur combinaison locale de test. Depuis la racine :
```bash
python -m experiment.evaluate --cal results/calibration.npz --test results/test.npz --metadata results/prediction-metadata.json --output results/evaluation/run-001
```
Entrées : exactement une représentation `logits` [N,K], `probs` [N,K] ou `mc_probs`/`probs_mc` [T,N,K], labels entiers et `sample_ids` chaînes uniques. Les identifiants calibration/test doivent être globaux et disjoints. La commande ne fabrique aucun identifiant manquant.

Le JSON de métadonnées déclare : `dataset` (nom canonique CIFAR-10 ou Fashion-MNIST), `method` (deterministic/mc_dropout/deep_ensemble), `class_names` ordonnés, `checkpoint_id`, `training_seed` et `split_seed`. Le producteur doit vérifier ces champs contre ses manifestes ; une déclaration manuelle ne prouve pas l'identité du checkpoint.

Sorties : `metrics.json`, `metrics.csv`, `comparison.md`. Le dossier cible doit être nouveau, ce qui évite d'écraser une autre seed. Les empreintes SHA-256 des entrées sont conservées. La température est ajustée uniquement sur calibration ; changer les labels test ne modifie pas la température (test de régression). La MI est non applicable pour la baseline déterministe. Les bins ECE suivent l'implémentation testée d'Omar, intervalles (a,b] avec 0 inclus au premier bin ; cette convention doit être reportée lors de la comparaison avec des outils externes.

La commande ne lance pas la prédiction conforme : cette option requiert une calibration indépendante de celle qui ajuste la température. Elle ne mesure pas le temps d'entraînement ou d'inférence, qui doit provenir des scripts exécutés sur le matériel documenté.

## Construire le ZIP sans déposer le projet (#30–31)
Après validation collective des résultats et du rapport PDF, depuis un checkout propre dont la configuration dataset est validée :
```bash
python scripts/build_submission.py --report docs/rapport-final.pdf --artifact results/evaluation/run-001/metrics.json --artifact results/integration-check.json --artifact results/environment.txt --output /chemin/exterieur/PML-UQ-submission.zip
```
`--artifact` est répétable : inclure explicitement les résultats de chaque méthode/seed, figures et manifestes nécessaires à la reproduction. Le script ajoute le code suivi par Git, les configs et la documentation, ainsi qu'un manifeste SHA-256 et le commit. Il exclut l'historique Git, l'environnement virtuel et les fichiers cachés ; les symlinks et chemins sortant du dépôt sont refusés. Il refuse une configuration sans dataset, un dépôt modifié, un rapport sans en-tête PDF, l'absence d'artefacts et l'écrasement de la cible. L'archive obtenue est déterministe pour les mêmes fichiers et le même commit, et son intégrité ZIP est contrôlée.

Cette commande ne certifie pas que le PDF fait 8–12 pages ou que les résultats sont scientifiquement validés. Ces contrôles collectifs, puis l'exécution depuis une extraction neuve, restent obligatoires avant le dépôt officiel du 5 décembre. Le canal et l'heure exacte du dépôt n'ont pas été fournis ; aucun dépôt n'est effectué automatiquement. Soutenance le 7 décembre.

## Évaluation multi-seed appariée
```bash
python -m experiment.batch --manifest results/manifest-runs.json --output results/evaluation-finale
```
Le manifeste contient `schema_version: 1` et une liste `runs` d'objets avec les chemins `calibration`, `test`, `metadata` relatifs au manifeste. Fournir exactement une paire déterministe/MC pour chaque seed configurée. La commande refuse un dataset non validé, les checkpoints appariés différents, les différences d'identifiants/labels/ordre des classes et les nombres de passes incorrects. Elle produit les exports individuels et `summary.json` (moyennes, écarts-types échantillonnaux et différences appariées). Elle ne lance pas l'entraînement. Les fichiers sources doivent rester inchangés durant l'évaluation.

### CI après intégration progressive
Le contrôle interbranches détecte si une révision scientifique fixée est déjà ancêtre de HEAD. Dans ce cas, il teste le code réellement intégré au checkout, y compris les corrections postérieures, sans réinjecter l'ancienne version. Pour une branche non intégrée, il utilise encore la copie temporaire de la révision fixée. Le JSON indique le mode pour chaque source (`integrated_checkout` ou `pinned_overlay`). Les chevauchements incompatibles restent bloquants. Cette protection ne remplace pas une CI sur le résultat de la vraie fusion Git, ni les tests sur données définitives.

La PR #36 n'est pas encore incluse dans cette combinaison : son `src/models/cnn.py` diverge de #34 et le contrat du checkpoint doit être réconcilié. La CI combinée ne constitue donc pas une validation des quatre branches ni de l'expérience réelle.
