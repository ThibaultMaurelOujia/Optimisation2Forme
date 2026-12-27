# API de couplage

Le premier contrat actif transfère les forces intégrées des faces volumes
finis vers les nœuds d'une interface FEM P2 conforme. Il conserve la résultante
et le moment par construction. Il ne déforme pas encore le maillage fluide.

`transfer_conformal_wall_loads` reçoit le maillage fluide, ses `WallFaceLoad`,
le maillage structurel, une sélection éventuelle de tags structurels et une
tolérance en coordonnées. Une sélection vide désigne toutes les arêtes de bord
du solide. Chaque arête structurelle sélectionnée doit correspondre à une et
une seule face fluide chargée, indépendamment de l'ordre de ses extrémités. Une
face absente, supplémentaire, dupliquée ou au-delà de la tolérance est refusée.

Pour une suite d'instantanés sur les mêmes maillages,
`build_conformal_interface_map` prépare cette recherche une seule fois. La
surcharge de transfert qui reçoit ce cache vérifie ensuite que les mêmes faces
arrivent dans le même ordre déterministe, puis applique directement les paires
d'arêtes. La conservation reste contrôlée à chaque chargement.

Le chemin de production distribue la force intégrée d'une face avec les poids
P2 cohérents `[1/6,2/3,1/6]` aux deux extrémités et au nœud de milieu. Le point
d'application pondéré reste exactement le milieu de l'arête : résultante et
moment en `z` sont conservés à l'arrondi et à la tolérance géométrique près.
Le transfert P1 moitié-moitié reste disponible comme oracle. Le résultat
publie les deux bilans, l'écart maximal des extrémités et le nombre d'arêtes
appariées.

Les forces restent par unité d'envergure `[N/m]`. Le composant ne choisit pas
de pression ambiante, ne multiplie pas par l'épaisseur et n'assemble pas la
structure. `pde_fsi` retire éventuellement une pression uniforme avant cet
appel, puis convertit les forces nodales en `[N]` pour sa tranche FEM.

Les tests couvrent le cas coïncident conservatif, la réutilisation exacte du
cache sur deux chargements, une translation analytique, une interface décalée
et une sélection partielle. La campagne NACA r1/r2
vérifie séparément que `Interface + Clamp` du solide coïncide avec `Airfoil` du
fluide. Ces preuves ne constituent pas un couplage bidirectionnel.
