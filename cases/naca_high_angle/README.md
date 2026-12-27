# NACA 2412 à forte incidence — démonstrateur visuel

Ce cas rend l'incidence directement lisible en inclinant le profil. L'incidence par
défaut vaut `25°`; seules les valeurs auditées `20°`, `25°` et `30°` sont
acceptées. Le fichier `naca2412_high_angle_multiblock.geo` est distinct du
maillage initial, qui conserve ainsi sa sortie verticale et son sillage
horizontal. La variante garde la même topologie à huit surfaces transfinies,
les mêmes nombres d'intervalles et 100 % de quadrilatères. Elle est générée
avec `angle_degrees=0` et `wake_angle_offset_degrees=+alpha`, puis reçoit à la
toute fin `global_rotation_degrees=-alpha` autour du quart de corde. Cette
dernière opération ne change ni la topologie ni les métriques : elle rend le
sillage horizontal et place le profil à `-alpha`.

La convention exécutée est volontairement simple : pour `alpha=25°`, la
vitesse lointaine vaut `(U,0)`. L'air arrive de la gauche, tandis que la corde
descend de `25°` vers la droite ; dans le repère du profil, le courant possède
donc l'angle `+25°` et attaque son dessous. C'est la configuration demandée
pour représenter une aile qui cherche à monter à une incidence suffisamment
forte pour séparer. Le cas passe directement `--flow-angle 0`.

```sh
./cases/naca_high_angle/run.sh 25 0.06 vorticity
```

Arguments : incidence en degrés, temps final absolu en secondes, puis champ
temps réel. Le cas accepte tous les champs effectivement exposés par le
visualiseur de `pde_solve` : `pressure`, `cp`, `density`, `mach`, `speed`,
`schlieren`, `schlieren-dark` et `vorticity`. Par exemple, la pression brute
et le coefficient de pression s'affichent avec :

```sh
./cases/naca_high_angle/run.sh 25 0.06 pressure
./cases/naca_high_angle/run.sh 25 0.06 cp
```

Le script accepte aussi :

```sh
PDE_REYNOLDS=20000 PDE_MACH=0.15 PDE_RESOLUTION_FACTOR=1 PDE_SGS_MODEL=none \
  ./cases/naca_high_angle/run.sh 30 0.08 schlieren
```

Le domaine dédié emploie par défaut :

```text
PDE_FARFIELD_HALF_HEIGHT=1.1
PDE_OUTLET_X=3.0
PDE_WAKE_HALF_HEIGHT=0.006
PDE_WAKE_ANALYSIS_HALF_HEIGHT=0.01
```

La demi-hauteur du sillage est trois fois celle du réglage historique. Avant
la rotation finale, la sortie est construite dans la normale au futur courant et la station extérieure de
raccord est tournée suivant le facteur audité propre à chaque incidence pour
éviter de concentrer toute la déformation dans un seul bloc. Le script choisit
automatiquement `PDE_WAKE_TRANSITION_FRACTION=0.7`, `0.6` ou `0.5` à `20°`,
`25°` ou `30°`; une variable d'environnement explicite peut encore le
remplacer pour un essai non audité. Chaque lancement exécute `gmsh -check` et
`pde_mesh_quality` avant le solveur. Les paramètres géométriques font partie
du nom du maillage et du checkpoint : changer le domaine ne peut donc pas
réutiliser silencieusement un ancien calcul.

Le checkpoint `cfgv4-rotated` est propre aux réglages
incidence/Re/Mach/résolution/rampe.
Relancer la même commande avec un temps final supérieur reprend exactement le
calcul au lieu de repartir de zéro. `PDE_LIVE=0` désactive la fenêtre ; le VTK
final contient toujours `density_gradient_magnitude` et `vorticity`.

La rampe depuis le repos est désactivée par défaut (`PDE_STARTUP_TIME=0`). Sur
la configuration descendante antérieure, la valeur `0.01` injectait un front
depuis tout le farfield : à `t=1e-3`, 100 % des cellules du centile supérieur
de `|omega|` se trouvaient dans sa bande extérieure et le domaine était encore
presque au repos. Sur la configuration actuelle géométriquement équivalente, le démarrage uniforme
direct est resté numériquement stable, avec des états admissibles, jusqu'à
`t=1e-3` dans le smoke Release. Pour un transitoire initial plus physique,
préférer ensuite un warm-start convergé à une rampe imposée depuis le bord
lointain.

Le réglage par défaut est volontairement un Navier–Stokes laminaire 2D à
Reynolds modéré, afin de faire apparaître une séparation et un lâcher
tourbillonnaire sans prétendre reproduire un essai industriel. Il ne constitue
ni une validation du décrochage, ni une DNS, ni une LES physique. À faible
Mach, le Schlieren de densité peut être discret ; la vorticité est généralement
le diagnostic le plus lisible. Une conclusion physique demanderait notamment
un balayage d'incidence, la convergence de `CL/CD`, deux raffinements et une
résolution adaptée de la couche limite et de l'envergure 3D.

`PDE_SGS_MODEL=vreman` active le chemin SGS déjà présent. En 2D, il reste un
test de fermeture et non une LES physique : une LES crédible de décrochage
demande un domaine 3D, une résolution pariétale ou un modèle de paroi, une
entrée turbulente et des statistiques convergées.

Les six maillages tournés `20°/25°/30°` aux résolutions `1/2` ont passé la vérification
de cohérence Gmsh sans doublon ni entité isolée. Ils contiennent
10 176/40 704 quadrilatères. La qualité minimale vaut `0.499/0.492`, la qualité
p01 `0.736/0.748`, l'expansion maximale reste sous `2.94`, la
non-orthogonalité de paroi p95 sous `19.9°` et l'alignement du sillage p95 sous
`5.2°`. Le support aval du bord de fuite est divisé par environ
deux au raffinement.

La non-orthogonalité interne p95 augmente néanmoins de `20.9°` à `28.1°` entre
20° et 30° ; ce compromis est documenté dans
[`meshes/README.md`](../../meshes/README.md). Le cas est donc un démonstrateur
géométriquement audité et un smoke CFD, pas une validation quantitative du
décrochage. Une telle validation demanderait encore convergence temporelle,
indépendance de maillage, résolution pariétale, domaine 3D et comparaison à
des données de référence.
