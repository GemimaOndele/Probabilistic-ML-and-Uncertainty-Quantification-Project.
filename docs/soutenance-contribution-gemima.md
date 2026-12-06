# Soutenance — préparation de la contribution de Gémima

Durée collective prévue : 10 minutes. Soutenance le 7 décembre 2026. Ce document prépare la partie architecture/intégration ; il distingue les validations logicielles des résultats scientifiques et les checkpoints originaux de la campagne réentraînée.

## Répartition proposée à confirmer en équipe
| Temps | Intervenant proposé | Sujet |
|---|---|---|
| 0:00–1:00 | Gémima | Problématique, objectif et organisation |
| 1:00–3:00 | Aminata | Dataset retenu, splits et CNN commun |
| 3:00–5:00 | Elias | MC Dropout, décomposition de l'incertitude, ensemble si retenu |
| 5:00–7:00 | Omar | Calibration, robustesse, résultats et coûts |
| 7:00–9:00 | Gémima | Intégration, démonstration et reproductibilité |
| 9:00–10:00 | Équipe | Limites et conclusion commune |

La répartition et les transitions restent des propositions. Les métriques et figures doivent venir des expériences finales, après validation des données et du protocole.

## Introduction — environ 45 secondes
« Dans ce projet, nous cherchons à répondre à une question simple : au-delà de la classe prédite, comment savoir quand un modèle de vision risque de se tromper ? Nous comparons une prédiction déterministe à plusieurs passes de Monte Carlo Dropout, en conservant le même réseau et le même checkpoint pour cette comparaison. Nous évaluons séparément la classification, la calibration et l'utilité de l'incertitude. Mon rôle a été de définir le cadre commun et de rendre les contributions de l'équipe compatibles, testables et reproductibles. »

## Ma partie intégration — environ 90 secondes
« Nous avons séparé le code en quatre ensembles : données, modèles, incertitude et évaluation. Chaque module échange des tenseurs ou des archives suivant un contrat commun. Une prédiction MC contient plusieurs distributions par image, mais aussi ses labels et ses identifiants. C'est essentiel pour vérifier que nous comparons bien les mêmes images et que les jeux de calibration et de test ne se chevauchent pas.

J'ai ajouté une commande d'évaluation qui relie ces archives aux modules de l'équipe. Elle ajuste la température sur les données de calibration, puis mesure les performances sur le test. La prédiction conforme nécessite sa propre calibration indépendante ; elle ne doit pas réutiliser les images ayant servi à régler la température.

Pour vérifier les interfaces avant les fusions, nous exécutons les tests des trois branches dans une combinaison temporaire, à partir de révisions précises. Les tests vérifient notamment que le dropout varie entre les passes, que BatchNorm conserve ses statistiques et qu'un changement des labels test ne modifie pas la température. Ces tests logiciels ne démontrent pas la qualité du modèle : ils démontrent le comportement du code dans les cas testés.

Enfin, chaque exécution conserve sa configuration et ses empreintes de fichiers. L'outil de livraison assemble le code, le rapport et les résultats explicitement choisis, puis vérifie l'intégrité du ZIP. Le 5 décembre, les trois checkpoints OneDrive originaux et leurs manifestes ont été contrôlés ; les empreintes des manifestes diffèrent uniquement par CRLF/LF. Cette vérification a chargé les poids strictement, mais n'a pas relancé l'inférence sur les images test. Les chiffres détaillés de la PR #38 proviennent d'une campagne réentraînée distincte : il faut garder les deux provenances séparées. »

## Démonstration — environ 30 secondes
1. Ouvrir la page HTML locale préparée avec `experiment.demo` avant de prendre la parole.
2. Montrer une prédiction et les probabilités des trois classes les plus probables.
3. Trier par entropie puis information mutuelle et activer « Erreurs uniquement ».
4. Expliquer qu'une seule passe ne permet pas d'estimer l'information mutuelle MC.
5. Pour l'exemple fourni aujourd'hui, préciser explicitement : « Ces données sont synthétiques et servent à présenter l'interface. » Remplacer par un export réel traçable uniquement après validation des expériences.

## Questions à préparer
| Question | Réponse de préparation |
|---|---|
| Pourquoi le même checkpoint ? | Pour isoler l'effet du mode d'inférence déterministe ou MC dans cette comparaison. |
| Pourquoi des identifiants ? | Pour vérifier l'ordre des images, les correspondances et les chevauchements déclarés entre splits. |
| Qu'est-ce que prouvent les tests ? | Le comportement du code et des interfaces dans les cas contrôlés ; pas la validité de toutes les hypothèses scientifiques. |
| Pourquoi une calibration conforme indépendante ? | La température est déjà un paramètre ajusté sur sa calibration ; le score conforme doit ensuite être calibré sur des données réservées indépendantes. |
| Peut-on appeler ces résultats définitifs ? | Il faut préciser la campagne. Les métriques des checkpoints originaux ont été relues depuis leurs fichiers, sans nouvelle inférence test ; les tableaux détaillés de #38 proviennent d'une campagne réentraînée. Ne pas les mélanger. |

## État GitHub au 6 décembre 2026\n\nLa PR #33 a été fusionnée dans `dev` le 6 décembre. Les contributions #36 et #37 ont ensuite été fusionnées ; le run CI 47685759560 sur `dev` est réussi. La campagne du workflow #37 archive les seeds 43/44 ; le contrôle des checkpoints originaux seed 42 est documenté séparément dans le kit OneDrive et ne doit pas être confondu avec cet artefact.\n\n## Avant la répétition
- Statut vérifié le 6 décembre : PR #33 fusionnée dans `dev` (CI du merge run 47679596027 réussie), puis #36 et #37 fusionnées ; la CI de `dev` après la fusion de #37 est verte (run 47685759560). Ces contrôles valident le logiciel et les tests exécutés, pas à eux seuls les résultats scientifiques.
- Remplacer l'exemple synthétique par l'archive validée, ou garder une mention explicite de son caractère illustratif.
- Vérifier le nom du dataset, les seeds, le nombre de passes, le matériel, les durées et les chiffres des slides.
- Préparer une copie locale du HTML et une capture de secours ; tester l'ouverture hors ligne.
- Faire une répétition chronométrée et confirmer la répartition de parole avec le groupe.
- La PR #33 est bien fusionnée. Les PR #36 et #37 le sont également ; les PR #34 et #38 restent à traiter selon leurs propres revues et validations.
