# Recette Elias — MC Dropout T=30 et OOD / distribution shift

## Protocole
- ID : test officiel Fashion-MNIST (10 000 exemples).
- Split commun : manifeste stratifié 48 000 / 6 000 / 6 000, split seed 42.
- Checkpoints : SimpleCNN officiels, seeds d'entraînement 42, 43 et 44.
- MC Dropout : exactement 30 passes ; seul le dropout du classifieur est actif.
- Les exports calibration/test conservent labels, sample IDs, classes, hash du checkpoint/manifeste et chronométrage forward.

## OOD et shifts contrôlés
Le test Fashion-MNIST propre est la référence ID. Quatre familles de shifts sont évaluées à trois sévérités : bruit gaussien (sigma 0,08/0,16/0,24), rotation (10/20/30 degrés), contraste (0,8/0,6/0,4) et flou gaussien (sigma 0,5/1,0/1,5). Les labels Fashion-MNIST restent disponibles pour accuracy, NLL, Brier, ECE-15, entropie prédictive, entropie attendue et MI.

MNIST test est le dataset OOD externe. Ses labels ne sont pas comparés aux dix classes vêtements : il sert uniquement à évaluer la détection OOD avec AUROC, average precision et FPR à 95 % TPR, selon trois scores (entropie prédictive, MI, 1-confiance maximale).

Les corruptions représentent un covariate shift contrôlé ; MNIST est une expérience OOD sémantique distincte. Aucun seuil n'est ajusté sur ces données.

## Exécution et statut des artefacts
Le workflow récupère les checkpoints seeds 43/44 et le manifeste du run baseline 47307793824, télécharge les datasets et produit les exports MC et le résumé OOD/shift. Cette première exécution est partielle (43/44) : le checkpoint seed 42 n'est pas inclus dans cet artefact GitHub. La livraison finale à trois seeds nécessite le kit seed 42 validé par Aminata, et sa copie dérivée doit porter le SHA-256 LF du manifeste ; les poids doivent rester inchangés.

## Limites
Les corruptions sont synthétiques et ne représentent pas tous les shifts réels. MNIST est OOD sémantique mais conserve le format 28×28 niveaux de gris. Les résultats restent spécifiques à SimpleCNN, Fashion-MNIST et au protocole CPU.
