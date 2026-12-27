# Noyau éléments finis 2D

Ce composant introduit un premier backend FEM autonome pour l'élasticité
linéaire isotrope 2D en petites déformations. Il ne partage aucune formule
avec le solveur volumes finis compressible et ne réalise lui-même aucun
couplage CFD.

## Périmètre actif

- triangles de Lagrange P2 à six nœuds et deux déplacements par nœud ; le
  maillage triangulaire linéaire d'entrée est enrichi par un milieu partagé
  pour chaque arête unique ;
- backend P1/CST conservé comme oracle de régression ;
- contraintes planes et déformations planes sélectionnées explicitement ;
- matériau homogène isotrope, module de Young, coefficient de Poisson et
  épaisseur constants ;
- rigidité P2 intégrée exactement sur géométrie affine par la quadrature à
  trois points de degré deux ;
- force volumique constante P2 cohérente par quadrature de Dunavant degré cinq ;
- assemblage global complet en CSR, colonnes triées et ordre reproductible ;
- stockage global SoA : bloc de tous les déplacements `x`, puis bloc de tous
  les déplacements `y` ;
- élimination de Dirichlet symétrique, y compris pour des valeurs non nulles ;
- contrôle préalable des trois mouvements rigides sur chaque composante
  connexe du maillage ;
- gradient conjugué séquentiel avec préconditionneur de Jacobi, résidu vrai
  avant déclaration de convergence et statut explicite à la limite
  d'itérations ;
- déformation et contrainte P2 évaluables en tout point, échantillonnées au
  centroïde pour le post-traitement cellulaire actuel.

La convention de Voigt est
`[epsilon_xx, epsilon_yy, gamma_xy]`, avec
`gamma_xy = du/dy + dv/dx`. Le coefficient de cisaillement de la matrice
constitutive vaut donc `G`, sans facteur deux supplémentaire.

## Assemblage et contraintes

Le motif CSR est construit une seule fois depuis la connectivité, puis chaque
cellule est dispersée dans un ordre fixe. La moitié supérieure de la matrice
élémentaire est calculée puis recopiée : la symétrie locale, puis globale, est
bit à bit sur une plateforme donnée.

L'élimination de Dirichlet corrige d'abord toutes les lignes libres avec la
matrice originale, annule lignes et colonnes imposées, puis conserve la
diagonale originale comme échelle de l'équation contrainte. Cette échelle évite
d'introduire une diagonale unité sans dimension au milieu de rigidités pouvant
valoir plusieurs gigapascals. Pour calculer les réactions, le client doit
conserver la matrice et le second membre avant élimination.

## Vérification actuelle

`tests/fem_linear_elasticity_tests.cpp` impose notamment :

- les matrices constitutives analytiques en contraintes et déformations planes ;
- les 36 coefficients exacts du triangle P1 oracle ;
- la topologie des milieux partagés, les modes rigides et la reproduction
  exacte d'un déplacement quadratique par le P2 ;
- symétrie et reproductibilité bit à bit du CSR ;
- équilibre intérieur, énergie, déplacement et déformation d'un patch affine
  non symétrique, avec un nœud intérieur libre, dans les deux hypothèses
  planes ;
- la solution exacte d'un système SPD 2x2 par CG ;
- une condition de Dirichlet non nulle ;
- les rejets de matériaux, triangles, topologies, CSR, contraintes et systèmes
  non SPD invalides ;
- une solution manufacturée sur quatre raffinements, avec ordres L2 observés
  `2.873/2.962` pour le déplacement et `1.975/1.998` pour la déformation.

## Ordre observé et modèle d'aile

Le P2 actif atteint sur la solution manufacturée lisse ses taux attendus
`O(h^3)` pour le déplacement L2 et `O(h^2)` pour la déformation. La géométrie
reste toutefois affine : les milieux sont exactement ceux des arêtes droites,
ce qui préserve la conformité avec l'interface FV mais ne représente pas une
peau courbe d'ordre deux. Une singularité d'encastrement, un bord de fuite ou
une régularité géométrique insuffisante peut abaisser les taux ; le benchmark
d'aile reste donc distinct de la preuve manufacturée.

Cette section 2D possède seulement `ux,uy`. Elle ne peut représenter ni la
flexion hors plan ni la torsion suivant l'envergure, quelle que soit la finesse
du maillage. Pour l'aile tridimensionnelle, la cible est :

1. un continuum 3D quadratique pour l'oracle local de déplacement et de
   contrainte, où la torsion résulte naturellement des trois déplacements ;
2. une coque de Reissner–Mindlin résistante au verrouillage pour les ailes
   minces et les calculs de production ;
3. un élément de poutre de Timoshenko seulement comme modèle réduit et
   benchmark des efforts globaux de flexion/cisaillement/torsion.

Le modèle de poutre ne remplacera pas le continuum ou la coque pour les
concentrations de contrainte. Un ordre polynomial supérieur à deux ne sera
envisagé qu'après qualification de P2 et mesure du coût mémoire/solveur.

## Limites assumées

Le module fournit un chargement volumique constant P2, mais pas encore de
tractions de Neumann génériques, matrice de masse, dynamique, plasticité,
grandes transformations, matériau hétérogène, éléments quadrilatéraux, arêtes
courbes ou préconditionneur parallèle. La formulation en déplacement peut
subir du verrouillage volumique lorsque `nu` approche `0.5` ; la campagne
actuelle ne qualifie pas ce régime quasi incompressible.

Les scripts historiques du prototype `Projet_FEM/1D` ont servi à
retrouver les contrats élément → assemblage → réduction de Dirichlet. Leurs
matrices globales denses, solveurs directs, dépendances de visualisation et
duplications n'ont pas été repris.

## Intégration active

`src/fem/csr_matrix.cpp` et `src/fem/linear_elasticity.cpp` font partie de
`pde_core`; `pde_fem_linear_elasticity_tests` est enregistré dans CTest.
L'exécutable `pde_fsi` consomme cette API après que le composant `coupling` a
construit les forces nodales. Il est seul responsable de convertir les charges
CFD par unité d'envergure en forces de tranche avec l'épaisseur.

Cette intégration ne change pas la frontière du module : `fem` ne lit aucun
checkpoint, ne recherche aucun nom physique Gmsh et ne connaît pas la pression
de référence ou le déplacement du fluide. Une traction de Neumann générale
devra être ajoutée comme chargement FEM vérifié, pas comme dépendance vers le
solveur compressible.
