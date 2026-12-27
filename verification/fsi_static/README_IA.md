# Consignes IA — vérification FSI statique

## Contrat

- Toujours travailler dans un dossier créé par `mktemp`; aucun `.msh`,
  checkpoint ou VTK de cette campagne n'est versionné.
- Garder `PYTHONDONTWRITEBYTECODE=1` afin que le smoke ne laisse pas de cache
  Python dans les dossiers de vérification versionnés.
- Générer le fluide directement depuis
  `meshes/naca2412_high_angle_multiblock.geo`, mais générer le solide par
  `cases/naca_structure/generate_mesh.sh`. Ce script reste la frontière
  officielle vers la source structurelle.
- Passer le fichier fluide généré comme quatrième argument du script solide.
  Ne pas régénérer indépendamment un contour supposé équivalent : la campagne
  doit exercer la reprise littérale et sa vérification à tolérance nulle.
- Garder `angle_degrees=0`, `wake_angle_offset_degrees=25` et
  `resolution_factor=1` des deux côtés. Une autre combinaison est une nouvelle
  campagne à auditer.
- Garder `-nt 1` pour la génération du fluide afin de limiter les variations de
  numérotation entre exécutions.
- Ne jamais activer `--live` dans CTest. Le checkpoint doit provenir d'un temps
  strictement positif mais très court et d'un nombre de pas borné.
- Tester le défaut incrémental de `pde_fsi`, sans passer
  `--absolute-pressure` ou `--pressure-reference`.
- Comparer les champs bruts du VTK, pas le texte de la sortie console ni une
  image ParaView.

## Invariance en épaisseur

Pour le modèle plan homogène actif, doubler l'épaisseur multiplie à la fois la
rigidité et les forces de tranche par deux. Les forces nodales VTK doivent donc
doubler, tandis que déplacement, déformation, contrainte et von Mises restent
invariants dans une tolérance compatible avec le critère du CG et l'arrondi.

Ne pas assouplir cette tolérance pour masquer une multiplication manquante ou
double. Si le préconditionneur ou le critère CG change, mesurer d'abord l'écart
sur les sorties Release, Debug et sanitizers, puis justifier toute évolution.

## Limites

Ce test est un smoke d'intégration, pas un benchmark physique. Il ne doit pas
être prolongé jusqu'à un régime aérodynamique établi. Toute évolution vers une
FSI bidirectionnelle exige de nouveaux oracles pour le transfert de déplacement,
le mouvement de maillage, la relaxation et la convergence d'interface.
