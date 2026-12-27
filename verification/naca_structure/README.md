# Vérification de l'interface fluide–structure NACA

Cette campagne vérifie une propriété géométrique et topologique précise :
l'union des groupes solides `Interface` et `Clamp` doit reproduire les nœuds
**et** les arêtes du groupe fluide `Airfoil`.

La campagne complète base/forte incidence aux niveaux 1 et 2 se lance par :

```sh
./verification/naca_structure/run_validation.sh
```

Le script lit volontairement les fichiers MSH 2.2 et 4.1 ASCII avec la seule
bibliothèque standard Python. Il exerce deux preuves complémentaires : le
`.geo` solide indépendant doit rester proche du fluide grâce à la source
commune ; le solide de couplage, dérivé du MSH fluide arête par arête, doit
avoir un écart nul. Il contrôle aussi l'absence d'arête physique dupliquée, la
partition complète du contour, le caractère manifold et non dégénéré de la
triangulation, puis rapporte la qualité normalisée
`4 sqrt(3) A / somme(l_i^2)`.
Quatre régressions unitaires imposent en plus l'acceptation d'une interface
exacte et le rejet d'un nœud déplacé, d'une arête dupliquée ou d'une
connectivité différente sur les mêmes points.

Exemple pour la référence de base au niveau 1 :

```sh
gmsh -2 meshes/naca2412_multiblock.geo \
  -setnumber resolution_factor 1 \
  -setnumber angle_degrees -2.5 \
  -format msh41 -o /private/tmp/pde-naca-fluid-base-r1.msh

python3 verification/naca_structure/generate_conformal_solid.py \
  --fluid /private/tmp/pde-naca-fluid-base-r1.msh \
  --output /private/tmp/pde-naca-solid-base-r1.msh \
  --gmsh gmsh \
  --angle-degrees -2.5 \
  --resolution-factor 1

python3 verification/naca_structure/validate_solid_interface.py \
  --fluid /private/tmp/pde-naca-fluid-base-r1.msh \
  --solid /private/tmp/pde-naca-solid-base-r1.msh \
  --tolerance 0
```

Le générateur emploie `--algorithm 6 --smoothing-steps 5` par défaut. Les
passes de lissage ne déplacent pas le contour copié ; la conformité nulle est
revalidée après Gmsh. L'installation atomique refuse désormais
`qualité_min<0.4` ou `p01<0.7`. Ces options existent pour reproduire l'audit,
pas pour changer silencieusement le maillage d'un cas.

`analyze_relative_resolution.py` complète cette preuve en lisant aussi les
quadrilatères fluides. Pour chaque arête de peau, il mesure le pas tangentiel,
la hauteur moyenne de la première cellule fluide et l'altitude du triangle
structurel adjacent ; il compare ensuite r1 et r2 :

```sh
python3 verification/naca_structure/analyze_relative_resolution.py \
  --coarse-fluid /private/tmp/coarse-fluid.msh \
  --coarse-solid /private/tmp/coarse-solid.msh \
  --fine-fluid /private/tmp/fine-fluid.msh \
  --fine-solid /private/tmp/fine-solid.msh
```

Les deux variantes donnent les mêmes rapports fin/grossier : cellules fluide
`4.000`, triangles structure `3.972`, arêtes `2.000`, pas tangentiel médian
`0.499` et taille intérieure structurelle médiane `0.522`. Le pas normal solide
vaut environ sept fois celui du fluide près paroi. Cette différence est
attendue : l'élasticité homogène n'a pas de couche limite visqueuse. Elle ne
justifie pas un raffinement structurel de peau supplémentaire, en particulier
près du `Clamp` singulier.

La même vérification doit être exécutée avec `resolution_factor=2`, puis avec
`angle_degrees=0` et `naca2412_high_angle_multiblock.geo`. Une égalité des
interfaces ne valide ni un modèle de matériau, ni une formulation FEM. Le
transfert conservatif actif possède désormais ses propres oracles C++ dans
`tests/fluid_structure_coupling_tests.cpp`; il vérifie bijection, force et
moment sur des interfaces minimales indépendantes de cette campagne. Les deux
preuves sont complémentaires et ne constituent toujours pas une validation
mécanique du NACA.

La tolérance par défaut `5e-11` corde ne concerne que les deux générations
indépendantes depuis les `.geo`. Elle couvre la reprojection des nœuds
transfinis sur les mêmes splines par Gmsh ; l'écart observé va de `6,44e-12` à
`2,89e-11` corde. Le chemin de couplage n'utilise pas cette marge : il exige
`--tolerance 0` et la même connectivité après bijection des nœuds.

La campagne exécutée avec Gmsh 4.15.2 produit :

| variante | niveau | nœuds / arêtes | écart `.geo` indépendant | triangles exacts | écart exact | qualité exacte min / p01 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 1 | 122 / 122 | 2,27e-11 | 726 | 0 | 0,493 / 0,744 |
| base | 2 | 244 / 244 | 6,44e-12 | 2 884 | 0 | 0,425 / 0,872 |
| forte incidence | 1 | 122 / 122 | 2,89e-11 | 726 | 0 | 0,493 / 0,744 |
| forte incidence | 2 | 244 / 244 | 6,70e-12 | 2 884 | 0 | 0,425 / 0,872 |

Ces valeurs qualifient uniquement la géométrie, la topologie et la qualité
élémentaire des maillages générés. L'ordre de convergence FEM, le choix du
support `Clamp`, les contraintes et le déplacement exigent des benchmarks
structurels séparés.
