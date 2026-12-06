# Contribution de Gémima — architecture, intégration et reproductibilité

**Mise à jour : 6 décembre 2026.** Ce document décrit ma contribution technique et l'état de clôture vérifié dans GitHub. Il distingue les contrôles logiciels, les résultats scientifiques et le dépôt officiel des livrables.

## 1. Périmètre de ma contribution

Ma contribution porte sur l'organisation du dépôt, l'architecture d'intégration, les contrats entre modules, l'environnement logiciel commun, les contrôles automatisés, la reproductibilité et la préparation de la livraison. Elle comprend également la coordination des dépendances entre les branches spécialisées, la préparation d'une démonstration locale et le support de ma partie de la soutenance.

Le travail est réparti entre quatre axes : données et baseline CNN (Aminata), modèles probabilistes et exports MC Dropout (Elias), calibration/évaluation/OOD/robustesse (Omar), intégration et livraison (Gémima). Les branches spécialisées sont intégrées dans `dev` après revue ; `main` est réservé à la version validée pour livraison.

## 2. Architecture et contrats communs

Le flux expérimental sépare les données d'entraînement, de validation, de calibration et de test. Le modèle expose des logits de forme `[N,K]`. La prédiction déterministe fournit une distribution par image ; MC Dropout fournit `T` distributions de forme `[T,N,K]`.

Une comparaison déterministe/MC valide doit conserver le même checkpoint, les mêmes exemples dans le même ordre, les mêmes labels et le même ordre des classes. Les exports conservent donc les identifiants d'échantillons et les métadonnées nécessaires à leur traçabilité.

Les contrats et contrôles vérifient notamment :
- les dimensions attendues, les valeurs finies et la normalisation des probabilités ;
- les labels entiers, les identifiants uniques et l'ordre des classes ;
- la séparation entre calibration et test ;
- les seeds, les méthodes, les identifiants et les empreintes SHA-256 des artefacts ;
- l'absence d'écrasement des résultats d'une campagne par une autre.

L'adaptateur d'archives prend en charge la clé historique `probs_mc` et la normalise vers `mc_probs` sans modifier les valeurs. Le batch d'évaluation contrôle les chemins des artefacts référencés et publie les résultats seulement après la réussite complète du traitement.

## 3. Environnement et validation logicielle

L'environnement de référence du dépôt est Python 3.11, PyTorch 2.5.1, torchvision 0.20.1 et NumPy 2.3.5. La CI commune et les dépendances racine sont conservées afin d'éviter des environnements incompatibles entre branches.

La contribution d'intégration inclut des tests unitaires des contrats et des contrôles de compatibilité interbranches. Les tests isolés ou combinés temporairement contrôlent les interfaces ; ils ne remplacent ni une fusion Git réelle ni une expérience scientifique sur les données finales.

État des contrôles GitHub au 6 décembre 2026 :
- La PR #33 (socle d'intégration) est fusionnée dans `dev`.
- Les PR #35, #36 et #37 sont également fusionnées dans `dev`.
- La PR #34 (modèles probabilistes) est synchronisée avec `dev`, sa CI est verte sur le commit `dea6bee`, mais les demandes de modifications d'Aminata/Omar doivent être explicitement réexaminées sur cette tête ; aucun nouvel avis indépendant levant ces demandes n'est enregistré.
- La PR #38 (évaluation finale) est ouverte. Sa CI est verte sur `f55d695` (run 47686151270) et Gémima a approuvé la contribution après contrôle des fichiers et de la provenance. La fusion reste dépendante de #34 et de la confirmation de compatibilité demandée à Elias/Aminata.
- La PR #39 (validation multi-seed et support de soutenance) est ouverte. Sa CI est verte sur `a8c2d90` (run 47686581610) ; 172 tests pytest et les contrôles interbranches sont rapportés. Aucune revue indépendante n'est encore enregistrée.
- La PR #40 propose l'intégration de `dev` vers `main`. Au contrôle du 6 décembre, `dev` est 93 commits en avance et 0 en retard sur `main`, la comparaison ne signale pas de conflit de merge et la CI de la tête `9f3c24d` est verte (run 47686681666). La PR reste en brouillon, à juste titre tant que les PR dépendantes ne sont pas validées et intégrées.

Les nombres de tests issus de différentes matrices peuvent se recouvrir ; ils ne doivent pas être additionnés comme s'il s'agissait d'un ensemble unique de tests.

## 4. Architecture CNN et traçabilité des checkpoints

L'architecture commune retenue est `SimpleCNN`, partagée par la baseline et les modules probabilistes. Les chargements de checkpoints utilisent le mode strict afin de refuser des tenseurs incompatibles. En mode MC, seul le dropout prévu est réactivé pour l'inférence stochastique.

Les artefacts originaux OneDrive des seeds 42, 43 et 44 ont été contrôlés au niveau des fichiers et chargés strictement dans `SimpleCNN`. Les manifestes décrivent les mêmes indices ordonnés ; leurs empreintes brutes diffèrent en raison des fins de ligne CRLF/LF. Cette différence de représentation ne doit pas être interprétée comme une différence de split. La vérification initiale des checkpoints et des métriques enregistrées ne constituait pas, à elle seule, une nouvelle inférence sur les images de test.

La PR #38 publie désormais une campagne `originaux-onedrive` distincte de la campagne réentraînée. Les résultats publiés pour les checkpoints originaux comprennent notamment une accuracy CNN moyenne rapportée de 91,57 %, une accuracy MC de 91,60 %, une accuracy Deep Ensemble de 92,32 %, une AUROC MI MC de 0,872 et un ECE déterministe passant de 0,0171 à 0,0055 après Temperature Scaling. Ces chiffres doivent être cités avec leur provenance et leur protocole, sans les confondre avec la campagne réentraînée de contrôle.

## 5. Évaluation et limites scientifiques

La chaîne d'évaluation distingue la performance de classification, la calibration et la détection OOD/shift. La température est ajustée sur la validation ; les mesures conformes LAC/APS utilisent un split de calibration indépendant. MC Dropout estime l'incertitude à partir de plusieurs passes ; l'information mutuelle est calculée à partir de l'entropie de la moyenne prédictive et de l'entropie moyenne des passes.

Les campagnes originales et réentraînées doivent rester séparées dans les tableaux, les figures, les archives et le rapport. Une CI verte démontre que les contrôles logiciels exécutés ont réussi ; elle ne prouve pas à elle seule la validité scientifique des résultats, l'absence de biais ni la généralisation à d'autres jeux de données. Les limites liées au dataset, au coût CPU, au nombre de membres de l'ensemble et au protocole OOD doivent rester explicites.

## 6. Reproductibilité et livraison

La préparation de livraison s'appuie sur une liste explicite de fichiers, des empreintes SHA-256, un inventaire de l'archive et une vérification indépendante. Le ZIP V2 et le rapport PDF V2 ont été transmis au groupe WhatsApp le 6 décembre 2026. L'issue #31 indique que le dépôt sur la plateforme du professeur et l'accusé de réception ne sont pas encore confirmés. La transmission au groupe ne doit donc pas être présentée comme une preuve de dépôt officiel.

Le ZIP fourni dans cette conversation contient le document de consignes, un document technique et un classeur de sources ; il ne correspond pas au ZIP V2 de livraison ni au kit de checkpoints originaux. Les éléments scientifiques de livraison doivent être vérifiés à partir de l'archive V2 et des artefacts publiés dans #38.

## 7. Partie de soutenance

Ma partie explique comment les contributions de l'équipe ont été rendues compatibles et vérifiables :
1. architecture modulaire et contrats de données ;
2. correspondance stricte entre prédictions, labels, identifiants et checkpoints ;
3. contrôles automatiques de provenance, d'intégrité et de séparation des splits ;
4. tests unitaires et contrôles interbranches ;
5. préparation d'une démonstration locale et d'une archive reproductible.

Je dois distinguer clairement la validation logicielle de la validation scientifique. La démonstration HTML synthétique sert uniquement à expliquer l'interface si aucun export réel validé n'est chargé. Les chiffres expérimentaux présentés à l'oral doivent provenir des résultats publiés avec une provenance explicite.

## 8. Actions de clôture restantes

- Obtenir une nouvelle revue indépendante sur #34 et confirmer que les demandes de modifications sont levées sur le HEAD actuel.
- Obtenir la confirmation de compatibilité d'Elias/Aminata pour #38, puis intégrer #34 avant #38.
- Obtenir une revue indépendante de #39, puis intégrer les corrections documentaires et multi-seed.
- Relancer et vérifier la CI de `dev` après chaque fusion.
- Relire le diff complet `dev` → `main`, vérifier les artefacts versionnés, puis sortir #40 du brouillon uniquement lorsque les dépendances sont validées.
- Confirmer le dépôt officiel sur la plateforme du professeur et conserver l'accusé de réception dans l'issue #31.
- Vérifier le PDF final (8 à 12 pages hors annexes), les références, les figures, les slides et la répétition de soutenance.

**Conclusion.** Le socle d'intégration et les contrôles logiciels sont publiés et la branche `dev` est prête techniquement pour une intégration contrôlée. La clôture complète reste conditionnée par les revues indépendantes, l'intégration ordonnée des PR, la validation documentaire finale et la preuve du dépôt officiel.
