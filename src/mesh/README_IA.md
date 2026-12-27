# Consignes IA — maillage

## Fichiers

- API : `include/pde/mesh/mesh.hpp`
- Implémentation : `src/mesh/mesh.cpp`
- Tests : sections topologie/import de `tests/pde_tests.cpp`

## Invariants à préserver

- `Index` reste un identifiant compact 32 bits et `invalid_index` l'unique
  sentinelle.
- Les cellules sont réorientées dans le sens trigonométrique.
- La normale d'une face pointe vers l'extérieur de son propriétaire.
- Une face intérieure a exactement deux cellules et une étiquette frontière
  nulle ; une face frontière a une voisine invalide et un tag non nul.
- Les aires et longueurs sont strictement positives et finies.
- Les moments `Mxx/Mxy/Myy` sont des moyennes surfaciques centrales, ont les
  unités d'une longueur au carré et restent cohérents avec aire et centroïde.
- Les tableaux actifs restent SoA/CSR ; les conteneurs imbriqués sont permis
  uniquement pendant la construction.
- Un maillage non-manifold ou incohérent est refusé avec un diagnostic, jamais
  réparé silencieusement.
- Les métriques de qualité restent indépendantes du solveur et ne modifient
  jamais le maillage. Une distribution vide est signalée par `count == 0`.
- Ne pas mélanger la qualité native des triangles et celle des quadrilatères
  dans un score unique. Ne pas rejeter une anisotropie sans vérifier son
  alignement paroi/sillage et son expansion.
- La skewness est adimensionnée par la longueur de la face ; l'expansion est
  le rapport des épaisseurs effectives `A / longueur_face`, donc le rapport des
  aires de deux cellules qui partagent cette face.
- Tout maximum ou minimum critique ajouté à la sortie conserve son identifiant
  compact, sa position et sa valeur. Les égalités gardent la première entité
  afin de préserver la reproductibilité.

## Pour modifier ce composant

Ajouter un test positif minimal et un test de rejet pour toute nouvelle
topologie. Pour éléments courbes, 3D, périodicité ou partitionnement, documenter
d'abord les nouveaux invariants dans `docs/ARCHITECTURE.md`.

Lancer Debug et ASan/UBSan. Exécuter aussi un import d'un maillage historique
hors dépôt si la construction des faces change.
