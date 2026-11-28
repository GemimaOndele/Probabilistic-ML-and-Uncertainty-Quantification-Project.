# Démonstration locale des prédictions — ticket #26

L'interface est un fichier HTML autonome qui fonctionne hors ligne, sans serveur ni compte. Elle permet de rechercher un identifiant ou une classe, de filtrer les erreurs et de trier par entropie, information mutuelle ou confiance. Elle affiche les trois classes les plus probables et, si elles sont fournies avec des identifiants correspondants, les images sources.

## Exemple disponible sans dataset
Pour répéter sous Windows, télécharger l’archive de répétition, puis faire un clic droit sur le ZIP et choisir **Extraire tout**. Double-cliquer sur `demo-synthetique.html` pour ouvrir la démo hors ligne. Le deuxième fichier contient le texte de soutenance et se lit aussi directement sur GitHub. [Télécharger les deux supports](https://github.com/GemimaOndele/Probabilistic-ML-and-Uncertainty-Quantification-Project./raw/refs/heads/feature/project-integration/docs/supports-soutenance-gemima.zip) · [Lire la fiche de soutenance](soutenance-contribution-gemima.md)

Après installation du projet :
```bash
python scripts/create_demo_example.py --output-dir results/demo-synthetique
```
Ouvrir `results/demo-synthetique/index.html` dans un navigateur. Le dossier doit être nouveau : les fichiers existants ne sont pas remplacés. Les 12 exemples et leurs probabilités sont synthétiques, issus d'une seed fixe ; la bannière le rappelle clairement. Ils n'établissent aucune performance scientifique et ne valident pas le choix d'un dataset.

Une copie de cet exemple est fournie dans `docs/demo-synthetique.html` pour consultation directe. Les fixtures sources peuvent être régénérées avec la commande ci-dessus.

## Utiliser les prédictions finales
```bash
python -m experiment.demo --predictions results/predictions/test.npz --metadata results/prediction-metadata.json --output results/demo-reelle/index.html
```
Le lecteur utilise le même contrat d'archives que l'intégration : `logits` [N,K], `probs` [N,K] ou `mc_probs`/`probs_mc` [T,N,K]. `labels` et `sample_ids` sont affichés lorsqu'ils sont fournis. Le JSON de métadonnées peut fournir `dataset`, `method` et `class_names`, ces derniers dans l'ordre des colonnes de probabilités.

L'accuracy et la confiance moyennes portent sur toute l'archive ; jusqu'à 100 exemples sont rendus dans la table, dans l'ordre initial de l'archive avant tri interactif. Ajuster `--max-examples` entre 1 et 500 si nécessaire. Une sélection réduite dans cette interface n'est pas une analyse statistique de l'incertitude.

## Ajouter les images
Ajouter `--images results/images/test.npz`. L'archive doit contenir `images` de forme [N,H,W] (gris) ou [N,H,W,3/4] (couleur), valeurs dans [0,1] avant normalisation du modèle, et `sample_ids` dans exactement le même ordre que les prédictions. Le programme refuse une correspondance d'identifiants incorrecte. Les images sont intégrées au HTML, sans chargement externe.

Avec une seule passe, l'information mutuelle est indiquée comme non estimée. La provenance et l'ordre des classes doivent toujours être vérifiés dans les manifestes ; l'interface visualise les valeurs fournies sans certifier leur origine.
