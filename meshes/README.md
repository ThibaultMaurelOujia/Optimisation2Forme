# Cas de maillage

## Référence aérodynamique NACA 2412

`naca2412_multiblock.geo` est le maillage aérodynamique de référence. Sa
topologie reprend le principe du maillage historique construit à la main : des
blocs quadrangulaires suivent le profil et prolongent leurs lignes dans le
sillage. Il ne s'agit donc pas d'un domaine circulaire rempli de triangles
non structurés.

Le domaine contient huit surfaces transfinies et recombinées : un bloc de nez,
deux blocs sur chaque face du profil, deux blocs extérieurs de sillage et un
bloc central de sillage. Les interfaces sont conformes et le résultat contient
100 % de quadrilatères. La géométrie corrige en même temps les fragilités des
anciens fichiers :

- loi de cambrure NACA 2412 complète et épaisseur portée par la normale à la
  ligne de cambrure ;
- rotation autour du quart de corde ;
- bord de fuite d'épaisseur finie, avec deux sommets distincts et une face de
  fermeture classée `Airfoil` ;
- premier pas aval court et raccordé au bloc central de sillage, sans grand
  rectangle accroché à toute la hauteur du bord de fuite ;
- dimensions extérieures et sillage horizontal historiques restaurés et figés.

Les groupes physiques exportés sont `Farfield`, `Outlet`, `Airfoil` et
`Fluid`.

## Intérieur solide conforme au profil

`naca2412_profile.inc.geo` est désormais la source unique du contour : loi
NACA, points des six courbes, bord de fuite fini, nombres d'intervalles et
progressions tangentielles. Les deux domaines fluides et
`naca2412_solid.geo` l'incluent ; aucune de ces trois sources ne recopie la
formule du profil. Le solide autonome couvre la référence de base
(`angle_degrees=-2.5`) et la construction brute du cas forte incidence, dont
le profil est horizontal (`angle_degrees=0`) avant sa rotation finale.

Le solide utilise des triangles linéaires non structurés avec cinq passes de
lissage intérieur Gmsh : contrairement au domaine fluide, aucune direction
privilégiée ni géométrie de longeron n'est encore définie à l'intérieur de la
section. Pour un élément FEM triangulaire, la régularité des angles prime sur
une « orthogonalité » de type volumes finis. L'union des groupes `Interface` et
`Clamp` reproduit tout le contour `Airfoil`; le groupe surfacique est
`Structure` et `Clamp` bloque provisoirement le segment de nez.

Deux chemins sont volontairement distingués. Le `.geo` solide autonome
réévalue les mêmes splines et reste utile au développement ; deux maillages
Gmsh indépendants diffèrent encore de `6,44e-12` à `2,89e-11` corde à cause de
leur reprojection numérique. Pour le couplage, `generate_mesh.sh` lit le MSH
fluide et reconstruit le solide depuis chacune de ses arêtes `Airfoil`, avec les
mêmes doubles et une ligne P1 par face. Ce chemin garantit donc zéro écart de
coordonnée **et** la même connectivité arête par arête, sans projection dans le
code de couplage.

Les deux commandes reproductibles et la limite physique de ce blocage sont
documentées dans
[`cases/naca_structure`](../cases/naca_structure/README.md). La conformité et
la qualité des triangles se vérifient avec
[`verification/naca_structure`](../verification/naca_structure/README.md).

Gmsh 4.15.2 et l'audit du projet donnent les résultats suivants. Une rotation
rigide ne change pas ces métriques : les variantes `base` et `high-angle`
partagent donc les mêmes valeurs.

| métrique solide | niveau 1 | niveau 2 |
| --- | ---: | ---: |
| triangles | 726 | 2 884 |
| nœuds de contour | 122 | 244 |
| arêtes de contour communes | 122 | 244 |
| qualité triangle min / p01 | 0,493 / 0,744 | 0,425 / 0,872 |
| angle minimal min / p01 | 21,35° / 35,50° | 14,76° / 38,80° |
| aspect par moments p95 / max | 1,654 / 3,794 | 1,444 / 4,487 |
| non-orthogonalité interne p95 / max | 10,32° / 51,01° | 7,78° / 47,39° |
| expansion interne p95 / max | 1,477 / 3,060 | 1,327 / 5,397 |
| écart maximal nœuds/extrémités d'arêtes | 0 / 0 | 0 / 0 |

Les deux niveaux conformes exacts passent `gmsh -check` sans nœud, élément ou
entité isolé ou dupliqué. Le maximum d'expansion du niveau 2 est un défaut
localisé au bord de fuite fini ; le p95 s'améliore sous raffinement, mais ce
maximum devra être traité par un bloc interne dédié avant de qualifier de
grandes déformations ou une analyse structurelle de production.

## Référence figée et variante spécialisée

Dans `naca2412_multiblock.geo`, les stations extérieures restent à `x=1.6` et
`x=3`, avec `y=+-1`. La ligne centrale du sillage part du milieu analytique du
bord de fuite et reste horizontale ; sa demi-hauteur à la sortie vaut `0.002`.
En forme libre, `wall_resolution_factor` peut raffiner le contour et le
sillage indépendamment de la direction normale. Le réglage se fait depuis
`--wall-resolution` et concerne uniquement la géométrie multibloc de référence.
Le profil et la résolution demeurent paramétriques pour l'optimisation et le
raffinement, mais aucun paramètre de forte incidence ne peut incliner la sortie
de ce fichier.

`naca2412_high_angle_multiblock.geo` est une source distincte réservée au cas
de démonstration à `20/25/30°`. Elle porte explicitement
`wake_angle_offset_degrees`, `farfield_half_height`, `outlet_x`,
`wake_half_height`, `wake_transition_fraction` et
`global_rotation_degrees`. Une évolution de cette
variante ne doit jamais être reportée implicitement dans la référence.

## Génération reproductible

Les maillages générés restent hors du dépôt. Le niveau rapide emploie
`resolution_factor=1` :

```sh
gmsh -2 meshes/naca2412_multiblock.geo \
  -setnumber resolution_factor 1 \
  -format msh41 \
  -o /private/tmp/pde-naca2412-multiblock-fast.msh
```

Le niveau moyen double le nombre d'intervalles dans les deux directions avec
`resolution_factor=2` :

```sh
gmsh -2 meshes/naca2412_multiblock.geo \
  -setnumber resolution_factor 2 \
  -format msh41 \
  -o /private/tmp/pde-naca2412-multiblock-medium.msh
```

Le rapport total de progression est maintenu lorsque
`resolution_factor` change. Cette propriété permet de raffiner sans modifier
la forme du stretching.

Après compilation, les deux niveaux se contrôlent en une commande :

```sh
./build/release/pde_mesh_quality \
  --mesh /private/tmp/pde-naca2412-multiblock-fast.msh \
  --mesh /private/tmp/pde-naca2412-multiblock-medium.msh \
  --flow-angle 0 \
  --chord 1 \
  --wake-half-height 0.01
```

`gmsh -check /private/tmp/pde-naca2412-multiblock-fast.msh` complète ce
diagnostic en recherchant notamment les entités dupliquées ou isolées.

## Qualité de référence

Les valeurs suivantes ont été mesurées avec Gmsh 4.15.2 et
`pde_mesh_quality`. Elles constituent une référence de non-régression, pas une
validation de la solution aérodynamique.

| métrique | rapide (`1`) | moyen (`2`) |
| --- | ---: | ---: |
| cellules quadrangulaires | 10 176 (100 %) | 40 704 (100 %) |
| qualité quadrilatère minimale / p01 | 0,542 / 0,783 | 0,535 / 0,792 |
| non-orthogonalité interne p95 / max | 18,72° / 55,57° | 18,66° / 56,90° |
| skewness interne p95 / max | 0,01128 / 0,8498 | 0,00526 / 0,4278 |
| expansion normale p95 / max | 1,202 / 1,859 | 1,094 / 1,818 |
| non-orthogonalité de paroi p95 / max | 8,46° / 11,73° | 10,22° / 15,79° |
| support aval au bord de fuite | 0,004180 corde | 0,002093 corde |
| alignement du sillage central p95 / max | 2,67° / 5,32° | 3,10° / 6,11° |

La demi-hauteur `0.01` isole le sillage mince raccordé au bord de fuite. Avec
la fenêtre générale par défaut (`0.15` corde), la statistique inclut aussi les
cellules étirées normalement dans les deux grands blocs extérieurs et ne
mesure donc plus l'alignement du seul sillage central.

Après extraction de la définition commune du profil, les maillages fluides
base et forte incidence aux niveaux 1 et 2 restent identiques octet par octet
aux sorties antérieures. Le test d'intégration verrouille en plus les comptes
`10 176/40 704` et six points sentinelles des stations aval.

## Variante à forte incidence

Le cas [`cases/naca_high_angle`](../cases/naca_high_angle/README.md) emploie
exclusivement `naca2412_high_angle_multiblock.geo`. Il construit d'abord le
profil horizontal et le sillage à `+alpha`, puis tourne rigidement tous les
points de `-alpha` autour du quart de corde. Le profil final est donc à
`-alpha`, le sillage et le courant sont horizontaux, de gauche à droite, et
l'incidence relative reste `+alpha`. Sa configuration auditée est :

```text
farfield_half_height=1.1, outlet_x=3,
wake_half_height=0.006,
wake_transition_fraction=0.7/0.6/0.5,
global_rotation_degrees=-20/-25/-30,
flow_angle=0 pour alpha=20°/25°/30°.
```

Gmsh 4.15.2, `gmsh -check` et `pde_mesh_quality` ont été exécutés pour
`alpha=20°`, `25°`, `30°` et `resolution_factor=1`, `2`. Une rotation rigide
conserve les métriques du domaine montant antérieur. Les six maillages
gardent exactement 10 176/40 704 cellules, huit blocs et 100 % de
quadrilatères ; aucune entité dupliquée ou isolée n'a été détectée.

| incidence | niveau | qualité min / p01 | non-ortho interne p95 / max | expansion p95 / max |
| ---: | ---: | ---: | ---: | ---: |
| 20° | 1 | 0,499 / 0,736 | 20,91° / 58,66° | 1,206 / 2,931 |
| 20° | 2 | 0,492 / 0,748 | 20,89° / 59,86° | 1,096 / 2,890 |
| 25° | 1 | 0,499 / 0,736 | 23,96° / 58,66° | 1,206 / 2,931 |
| 25° | 2 | 0,492 / 0,748 | 23,96° / 59,86° | 1,096 / 2,890 |
| 30° | 1 | 0,499 / 0,736 | 28,07° / 58,66° | 1,206 / 2,932 |
| 30° | 2 | 0,492 / 0,748 | 28,10° / 59,86° | 1,096 / 2,890 |

| incidence | niveau | non-ortho paroi p95 / max | support aval BF | alignement sillage p95 / max |
| ---: | ---: | ---: | ---: | ---: |
| 20° | 1 | 18,91° / 23,90° | 0,004644 | 3,96° / 9,95° |
| 20° | 2 | 19,02° / 23,94° | 0,002328 | 4,41° / 36,05° |
| 25° | 1 | 19,79° / 28,89° | 0,004934 | 4,36° / 11,17° |
| 25° | 2 | 19,89° / 28,94° | 0,002474 | 4,90° / 41,10° |
| 30° | 1 | 19,69° / 33,89° | 0,005299 | 4,50° / 11,18° |
| 30° | 2 | 19,78° / 33,93° | 0,002659 | 5,14° / 45,99° |

Le p95 d'alignement reste inférieur à `5.2°` et le support aval est divisé par
environ deux au raffinement. Au niveau 2, le p99 reste inférieur à `9.3°` : les
maxima d'alignement sont donc des valeurs isolées et ne doivent pas remplacer
les quantiles dans l'interprétation du sillage. La non-orthogonalité interne
p95 dépasse en revanche le seuil général de `20°` jusqu'à `28.10°`. La
non-orthogonalité de paroi p95 reste sous `19.9°`. Cette
exception est documentée pour le démonstrateur à forte incidence, mais interdit de présenter
ces maillages comme une validation aérodynamique de production.

La face verticale qui ferme le bord de fuite est une vraie paroi. Elle rend le
maximum global de la métrique « axe principal/tangente » peu représentatif ;
le p95 des faces de profil est inférieur à 0,5° au niveau rapide. Cette
exception géométrique doit être analysée séparément, jamais supprimée du
rapport.

Une image ou une simulation sur un seul niveau ne qualifie pas le cas. Les
forces, le raccord de pression au bord de fuite, les résidus et leur évolution
avec le raffinement doivent être comparés quantitativement. Le protocole est
décrit dans
[`verification/naca/README.md`](../verification/naca/README.md).

## Maillage triangulaire de diagnostic

`naca2412_unstructured.geo` est conservé uniquement comme maillage de
diagnostic et comme topologie différente pour une future étude d'indépendance.
Il n'est pas le maillage aérodynamique de production : son domaine circulaire
et ses triangles non alignés ne doivent pas remplacer le multibloc pour
diagnostiquer le bord de fuite, calculer les efforts de référence ou valider
une convergence.
