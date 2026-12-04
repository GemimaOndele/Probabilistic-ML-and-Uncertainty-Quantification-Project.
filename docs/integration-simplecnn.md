# Intégration de l'architecture commune SimpleCNN

## Décision d'équipe

La baseline déterministe, MC Dropout et les membres des Deep Ensembles utilisent
la même architecture **SimpleCNN**. La version partagée comporte deux couches
convolutives (32 puis 64 filtres), ReLU et MaxPooling, puis une tête dense de
128 neurones, ReLU, Dropout (p=0,25) et une sortie de 10 logits.

Aucune BatchNorm ni Dropout2d n'est ajouté dans la branche probabiliste. Pour
MC Dropout, le modèle est placé en mode évaluation et seule la couche Dropout
de la tête est réactivée. Les poids de la baseline et ceux des membres
d'ensemble ont ainsi la même structure d'état.

Un AdaptiveAvgPool2d(7, 7), sans paramètre, conserve la taille 7x7 de
Fashion-MNIST et permet aussi l'entrée CIFAR-10 32x32 sans modifier la tête
dense. Les résultats officiels de ce projet restent sur Fashion-MNIST.

## Protocole commun

| Paramètre | Valeur |
|---|---:|
| Dataset | Fashion-MNIST |
| Split seed | 42 |
| Seeds d'entraînement | 42, 43, 44 |
| Époques | 10 |
| Batch size | 128 |
| Optimiseur | Adam |
| Learning rate | 0,001 |
| Weight decay | 0,0001 |
| Dropout | 0,25 |
| Loss | Cross-Entropy |
| Sélection du checkpoint | meilleure accuracy validation |

Le manifeste officiel généré par la contribution dataset est
`results/splits/aminata_fashion-mnist_80-10-10_seed42.json`. Le chargeur
probabiliste peut le lire directement : il valide le dataset, la seed, les
effectifs, la partition complète, la stratification et le test officiel
indépendant. Ne pas régénérer le split pour chaque seed.

## Entraînement reproductible

Après avoir placé Fashion-MNIST dans `data/raw` et rendu disponible le
manifeste officiel :

```bash
for seed in 42 43 44; do
  python scripts/train_baseline.py \
    --dataset fashion-mnist \
    --seed "$seed" \
    --split-seed 42 \
    --epochs 10 \
    --batch-size 128 \
    --lr 0.001 \
    --weight-decay 0.0001 \
    --dropout-p 0.25 \
    --indices results/splits/aminata_fashion-mnist_80-10-10_seed42.json
done
```

Les chemins de checkpoints et historiques sont distincts par seed :
`results/checkpoints/baseline_fashion-mnist_seed{seed}.pt` et
`results/train_baseline_fashion-mnist_seed{seed}.json`. Conserver les
artefacts seed 42 déjà validés ; si le checkpoint seed 42 existant a été
entraîné avec une architecture différente, il ne doit pas être utilisé pour
MC Dropout/Deep Ensembles avec SimpleCNN : vérifier son architecture avant
toute inférence.

## Vérifications

```bash
python -m compileall -q src scripts tests
python -m pytest tests -q
```

La CI utilise Python 3.11, PyTorch 2.5.1 CPU, torchvision 0.20.1 et les
dépendances épinglées du projet. Les résultats historiques issus de
DropoutCNN/3 époques restent exploratoires et ne sont pas présentés comme
résultats finaux comparables au protocole commun.

## Compatibilité du checkpoint Aminata et pipeline probabiliste

Le code de `feature/data-baseline` et celui de `feature/probabilistic-models`
exposent maintenant le même `SimpleCNN` et les mêmes clés de `state_dict`.
Les scripts d'inférence chargent les poids avec `strict=True` : une
architecture ou une dimension différente provoque un échec explicite, sans
substitution ni adaptation silencieuse.

Le checkpoint Aminata utilise un schéma de métadonnées différent de celui des
anciens checkpoints d'Elias. `src.data.checkpoint_compat` normalise les deux
formats et récupère, pour le checkpoint Aminata, les tailles validation /
calibration et l'empreinte du manifeste depuis `dataset_metadata`. Le
manifeste stratifié est ensuite relu et contrôlé par `src.data.splits` ; il
n'est pas régénéré. Cette adaptation est couverte par
`tests/test_checkpoint_compat.py`.

Commandes après réception du checkpoint et du manifeste réels :

```bash
INDICES=results/splits/aminata_fashion-mnist_80-10-10_seed42.json
CHECKPOINTS=results/checkpoints/baseline_aminata_fashion-mnist_seed
python scripts/run_mc_dropout.py \
  --indices "$INDICES" \
  --checkpoint "${CHECKPOINTS}42.pt" \
  --num-samples 30
python scripts/run_ensembles.py \
  --indices "$INDICES" \
  --checkpoints "${CHECKPOINTS}42.pt" "${CHECKPOINTS}43.pt" "${CHECKPOINTS}44.pt" \
  --mc-samples 10
python scripts/export_predictions.py \
  --indices "$INDICES" \
  --checkpoint-template "results/checkpoints/baseline_aminata_{dataset}_seed{seed}.pt" \
  --seeds 42 43 44
```

**Limite de validation :** le checkpoint seed 42 réel n'est pas présent dans le
dépôt ni dans l'archive OneDrive fournie. La compatibilité de l'architecture et
du schéma de métadonnées est couverte par le code et les tests CI ; le chargement
strict de l'artefact historique et la production des prédictions officielles
restent à exécuter dès que le fichier `.pt` est transmis. Ne pas annoncer les
résultats historiques comme validés par ce contrôle.