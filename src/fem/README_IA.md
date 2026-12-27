# Consignes IA — FEM

## Frontière du composant

- Garder le backend FEM distinct des opérateurs volumes finis. Le couplage
  actif passe par des charges et conditions d'interface explicites, jamais par
  un accès mutuel aux implémentations internes ; toute extension conserve cette
  frontière.
- Ne pas créer de hiérarchie virtuelle « EDP générale ». Extraire un service
  commun uniquement après deux usages vérifiés.
- Les en-têtes publics vivent sous `include/pde/fem/`, les implémentations sous
  `src/fem/` et les oracles quantitatifs sous `tests/`.

## Invariants numériques

- Le vecteur global est SoA : `ux(node)=node`, `uy(node)=node_count+node`.
- La matrice locale P2 reste ordonnée `[ux1,uy1,...,ux6,uy6]` ; le scatter
  effectue la conversion. Le P1 oracle garde son ordre à six degrés de liberté.
- La convention de cisaillement est l'allongement ingénieur `gamma_xy`, donc
  `D33=G`.
- Stress plan et strain plan sont des choix explicites. Ne jamais sélectionner
  l'un d'eux depuis un nom de fichier ou une valeur implicite.
- Exiger `E>0`, `t>0`, `-1<nu<0.5` et des données finies. Ne pas remplacer une
  aire, une diagonale ou une courbure invalide par un plancher silencieux.
- `TriangleP2Space` crée un seul nœud de milieu par arête topologique, avec les
  sommets d'origine en tête et les milieux indexés dans l'ordre déterministe
  des faces. Ne jamais dupliquer un milieu entre deux triangles.
- Le P2 actif emploie une géométrie affine droite, une quadrature de degré deux
  pour `B^T D B` et la règle de Dunavant degré cinq pour le chargement
  volumique. Toute arête courbe exige un jacobien par point et de nouveaux
  oracles ; ne pas déplacer seulement le milieu sans changer la quadrature.
- Les triangles ont une aire strictement résolue, trois modes rigides et une
  matrice symétrique semi-définie positive avant contraintes.
- Le CSR garde des colonnes strictement croissantes, uniques et une structure
  symétrique. L'ordre cellules → ddl locaux ne change pas entre exécutions.
- Appliquer toutes les contraintes de Dirichlet en lot. Refuser doublons,
  valeurs non finies et rang inférieur à trois des contraintes rigides sur
  chaque composante connexe.
- Le CG est réservé aux matrices SPD. Rejeter diagonale non positive,
  asymétrie, courbure non positive ou valeur non finie. Recalculer le résidu
  vrai avant toute annonce de convergence.
- Le backend reçoit un second membre déjà exprimé en force de la tranche. Il
  ne soustrait aucune pression et ne multiplie aucune charge par l'épaisseur ;
  la rigidité emploie seulement l'épaisseur constitutive du matériau.

## Workflow de modification

1. Écrire l'identité analytique ou l'invariant avant le code.
2. Ajouter un test élémentaire et un test global lorsque le scatter change.
3. Vérifier séparément stress plan et strain plan lorsque `D` change.
4. Exécuter compilation stricte Debug et Release, puis ASan/UBSan.
5. Pour un nouvel élément, ajouter patch test, modes rigides, énergie et étude
   de convergence ; son simple assemblage ne prouve aucun ordre.
6. Documenter explicitement locking, conditionnement et topologies non prises
   en charge.

## Interdictions

- Pas de matrice globale dense dans le chemin de production.
- Pas de conteneur associatif, allocation ou recherche textuelle dans une
  boucle d'application matrice-vecteur.
- Pas d'inversion explicite de la matrice globale.
- Pas de pseudo-convergence après `maximum_iterations`.
- Pas de déclaration « élasticité 2D validée » sur le seul patch affine : les
  benchmarks de convergence et de contraintes restent nécessaires.
