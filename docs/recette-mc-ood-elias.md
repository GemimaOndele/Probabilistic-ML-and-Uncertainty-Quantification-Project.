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

## Exécution et statut des artefacts — mise à jour du 6 décembre 2026

Le workflow GitHub historique récupère uniquement les checkpoints seeds 43/44 et le manifeste du run baseline 47307793824. Il produit donc une campagne partielle à deux seeds, qui ne doit pas être présentée comme le résultat final à trois seeds.

La mise à jour de la PR #33 du 5 décembre indique que les fichiers originaux seed 42, son historique, ses métriques et les manifestes ont été reçus et contrôlés au niveau des fichiers. Les manifestes JSON seed 42 et seeds 43/44 ont les mêmes indices ordonnés ; les différences d'empreinte documentées correspondent à LF/CRLF. Un kit de travail séparé préserve les originaux et contient une copie dérivée du checkpoint 42, sans modification des tenseurs.

**Constat GitHub :** le dépôt ne contient pas le kit original de 5,66 Mo. La PR #33 et les commentaires de coordination attestent qu'il a été préparé et partagé via OneDrive, mais aucun checkpoint seed 42 n'est publié dans le dépôt ni dans l'artefact GitHub 43/44. Le workflow original reste donc limité aux seeds 43/44 ; son statut est désormais `pending_originals_campaign_execution` (les fichiers seed 42 ont été vérifiés en amont, mais le runner de cette PR ne les a pas encore consommés).

**Solution de continuité ajoutée :** `.github/workflows/elias-mc-ood-retrained.yml` permet de lancer depuis GitHub une campagne distincte, entièrement reproductible, en réentraînant les trois seeds 42/43/44 avec le même manifeste officiel, les mêmes hyperparamètres (10 époques, batch 128, Adam 1e-3, weight decay 1e-4, dropout 0,25), puis en produisant les exports déterministes/MC T=30 et les sorties OOD/shift. Le statut des fichiers et des sorties indique explicitement `retrained_github_not_originals` / `retrained_campaign_not_originals`. Cette solution fournit une campagne complète à trois seeds sans le kit OneDrive, mais **ne remplace pas** une évaluation des poids originaux d'Aminata.

Les résultats déjà documentés dans #38 sont également ceux d'une campagne réentraînée par Omar ; ils doivent rester séparés des originaux. La campagne de continuité ajoutée ici n'est pas considérée comme exécutée tant que son workflow manuel n'a pas produit l'artefact `elias-mc-ood-retrained-three-seeds`.

## Limites
Les corruptions sont synthétiques et ne représentent pas tous les shifts réels. MNIST est OOD sémantique mais conserve le format 28×28 niveaux de gris. Les résultats restent spécifiques à SimpleCNN, Fashion-MNIST et au protocole CPU.
