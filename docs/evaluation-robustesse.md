# Évaluation, calibration et robustesse (`src/evaluation`)

Responsable : Omar, branche `feature/evaluation-robustness`. Module en NumPy pur
(matplotlib seulement pour les figures) : il accepte des tableaux NumPy ou des
tenseurs PyTorch, sans dépendre de PyTorch.

## Entrées (contrat technique)
- CNN classique : logits `[N, C]` ou probabilités `[N, C]`.
- MC Dropout / Deep Ensembles : probabilités `[T, N, C]` (une passe ou un membre par T).
- Étiquettes entières `[N]`. Images pour les perturbations : `[N, C, H, W]` ou `[N, H, W]` dans [0, 1], avant normalisation.

## Contenu
| Fichier | Rôle | Issue |
|---|---|---|
| `metrics.py` | Accuracy, NLL, Brier, ECE, MCE, bins de fiabilité, entropie prédictive, entropie attendue, information mutuelle | #19 |
| `calibration.py` | Temperature Scaling ajusté sur le split calibration seul ; diagrammes de fiabilité | #20 |
| `ood.py` | Scores d'incertitude, AUROC, AUPR, FPR@95%TPR | #21 |
| `shift.py` | 7 perturbations × 5 sévérités (bruit, sel-poivre, flou, contraste, luminosité, occlusion, rotation) et évaluation de la dégradation | #21 |
| `conformal.py` | Prédiction conforme split (LAC, APS), couverture, taille des ensembles, couverture par classe | #22 |
| `cost.py`, `report.py` | Temps d'entraînement et d'inférence, export JSON/CSV (méthode, dataset, split, seed), tableau comparatif | #23 |
| `evaluate.py` | Pipeline complet à partir de prédictions `.npz` sauvegardées | #19 à #23 |

## Utilisation
Sauvegarder les prédictions de chaque méthode par split dans un `.npz` contenant `labels`,
`sample_ids` (chaînes uniques, obligatoires si `--conformal-cal` est utilisé) et exactement
une des clés `logits`, `probs`, `mc_probs` ou `probs_mc`, puis :

```bash
python -m src.evaluation.evaluate --method mc_dropout --dataset cifar10 --seed 42 \
    --cal results/predictions/mc_dropout_calibration_temperature.npz \
    --conformal-cal results/predictions/mc_dropout_calibration_conformal.npz \
    --test results/predictions/mc_dropout_test.npz \
    --ood results/predictions/mc_dropout_ood.npz \
    --out results/evaluation/mc_dropout-seed42 --plots
```

Sorties : `<method>_metrics.json` (tout le détail) et `<method>_metrics.csv` avec une ligne
brute et une ligne `+TS`. Les colonnes `ood_<score>_{auroc,aupr,fpr95}` sont calculées sur les
probabilités de la ligne (brutes ou après TS) ; les colonnes `conformal_{lac,aps}_*` figurent
sur la ligne `+TS`, car le conforme est appliqué aux probabilités calibrées. Un seuil conforme
infini est exporté sous la forme `"inf"`. Le tableau Markdown affiché par la commande reprend les mêmes colonnes `ood_*` et
`conformal_*` après les métriques principales.

Robustesse aux perturbations, avec n'importe quelle fonction de prédiction :

```python
from src.evaluation import evaluate_under_shift, summarize_shift, save_csv
rows = evaluate_under_shift(predict_fn, x_test, y_test, seed=42)  # predict_fn -> [N,C] ou [T,N,C]
save_csv([{"method": "mc_dropout", "dataset": "cifar10", "split": "test", "seed": 42, **r} for r in rows],
         "results/evaluation/mc_dropout_shift.csv")
```

## Choix méthodologiques
- ECE à 15 bins de largeur égale (Guo et al., 2017) ; MCE rapportée en complément. L'ECE
  « plug-in » a un biais positif en échantillon fini : sur un petit test (quelques centaines
  d'exemples), une ECE de quelques points peut venir du seul bruit d'échantillonnage. À
  comparer à protocole et taille de test identiques.
- Brier multiclasse (somme sur les classes, entre 0 et 2).
- Information mutuelle = entropie prédictive − entropie attendue (Gal, 2016 ; Depeweg et al., 2018) : nulle pour un modèle déterministe.
- Taux de variation = 1 − f_mode/T, où f_mode est le nombre de passes MC votant pour la classe modale : nul pour un modèle déterministe. Il est distinct de 1 − max p (calculé sur la moyenne des probabilités).
- Temperature Scaling : NLL minimisée sur log T par section dorée dans [0,05 ; 20], sur le split `--cal` uniquement. À partir de logits, la NLL est convexe en β = 1/T (log-somme-exp convexe moins un terme linéaire), donc le minimum trouvé est global. Pour MC Dropout, chaque passe est remise à l'échelle avant la moyenne : la NLL de la moyenne n'est plus garantie convexe, et la section dorée fournit un minimum sur l'intervalle sans garantie de globalité (vérifier `calibration_nll_after` ≤ `calibration_nll_before` dans le JSON).
- OOD : les exemples hors distribution sont la classe positive ; score = 1 − max p, entropie prédictive, entropie attendue ou information mutuelle. Les métriques sont rapportées avant (`ood.raw`) et après Temperature Scaling (`ood.temperature_scaled`) ; l'information mutuelle et le classement par entropie peuvent changer avec T.
- Conforme : seuil = score de rang exact ⌈(n+1)(1−α)⌉ (sans division par n ; seuil infini si ce rang dépasse n), estimé sur un split `--conformal-cal` **indépendant** de celui du Temperature Scaling et du test, sur les probabilités après TS. Sans `--conformal-cal`, le conforme est désactivé. Détails dans la section ci-dessous.

## Références
- Guo, Pleiss, Sun, Weinberger (2017). *On Calibration of Modern Neural Networks*. ICML.
- Gal, Ghahramani (2016). *Dropout as a Bayesian Approximation*. ICML.
- Depeweg et al. (2018). *Decomposition of Uncertainty in Bayesian Deep Learning*. ICML.
- Hendrycks, Gimpel (2017). *A Baseline for Detecting Misclassified and Out-of-Distribution Examples*. ICLR.
- Hendrycks, Dietterich (2019). *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*. ICLR.
- Ovadia et al. (2019). *Can You Trust Your Model's Uncertainty?* NeurIPS.
- Sadinle, Lei, Wasserman (2019). *Least Ambiguous Set-Valued Classifiers*. JASA.
- Romano, Sesia, Candès (2020). *Classification with Valid and Adaptive Coverage*. NeurIPS.
- Angelopoulos, Bates (2021). *A Gentle Introduction to Conformal Prediction*.

## Correctifs de revue et séparation des calibrations
La calibration de température (`--cal`) ne sert plus à ajuster les seuils conformes. Sans `--conformal-cal`, la prédiction conforme est désactivée et le JSON le précise. Pour l'activer, fournir une archive indépendante avec des identifiants `sample_ids` globaux et disjoints des données température et test ; les trois archives doivent porter ces identifiants. La température est figée avant de traiter ce troisième split.

```bash
python -m src.evaluation.evaluate --method mc_dropout --dataset fashion-mnist --seed 42 --cal results/calibration-temperature.npz --test results/test.npz --conformal-cal results/calibration-conformal.npz --out results/evaluation/seed42-run01
```
Les archives acceptent aussi la clé historique `probs_mc` produite par Elias. Plusieurs clés de prédictions simultanées sont refusées. Les probabilités non finies, négatives ou supérieures à un sont rejetées ; les labels doivent être des vecteurs d'entiers. L'identité du checkpoint, le dataset, l'ordre des classes et l'absence de fuite depuis l'entraînement doivent encore être vérifiés dans les manifestes.

Le seuil conforme utilise exactement le score de rang ceil((n+1)(1-alpha)). Si ce rang dépasse n, le seuil est infini et toutes les classes sont retenues. Cela traite notamment les calibrations trop petites pour un niveau de couverture donné. Référence : Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*, annexe D, https://arxiv.org/pdf/2107.07511.

Chaque exécution réserve un nouveau dossier de sortie et refuse son écrasement. Une nouvelle seed ou un nouveau checkpoint doit utiliser un dossier distinct. Ces correctifs changent les seuils ou ensembles conformes antérieurs : les résultats concernés doivent être régénérés après validation du protocole commun.
