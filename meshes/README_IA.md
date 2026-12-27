# Consignes IA — maillages de cas

## Invariant de référence

Pour le NACA 2412, `naca2412_multiblock.geo` est la source de vérité du
maillage aérodynamique. Sa topologie est dérivée du maillage historique
construit à la main, notamment du découpage transfini utilisé pour
l'optimisation de forme, mais sa géométrie a été recalculée proprement.

- référence historique à cinq blocs :
  `mesh/naca_2D.geo` dans le prototype `NS_2D_Rho_FV` ;
- référence historique à bord de fuite fini :
  [naca_2D_shape_0.geo du prototype Optimisation2Forme](https://github.com/ThibaultMaurelOujia/Optimisation2Forme/blob/438f5cd/mesh_opti/naca_2D_shape_0.geo).

Ces fichiers servent à comprendre l'intention du découpage, jamais à recopier
leurs erreurs de formule, leurs déplacements manuels ou leurs coordonnées de
sillage codées en dur.

La source active doit rester composée de huit blocs conformes et de 100 % de
quadrilatères :

1. un bloc autour du nez ;
2. deux blocs sur l'extrados ;
3. deux blocs sur l'intrados ;
4. deux blocs extérieurs dans le sillage ;
5. un bloc central dans le sillage.

Le squelette de `naca2412_multiblock.geo` est un invariant de référence : les
stations aval restent verticales à `x=1.6` et `x=3`, le farfield à `y=+-1` et
le sillage central horizontal avec une demi-hauteur `0.002`. Le test Gmsh
d'intégration verrouille ces coordonnées et les comptes des deux raffinements.

Le bord de fuite a une épaisseur finie. Ses sommets supérieur et inférieur
sont distincts et reliés par une face de fermeture physique `Airfoil`. Le bloc
central part de cette face ; il ne faut ni rabattre les deux sommets en une
cuspide, ni créer une première cellule aval longue et haute.

`naca2412_unstructured.geo` est seulement un cas de diagnostic et une
topologie alternative pour une étude d'indépendance. Ne jamais le présenter
comme maillage de production ou comme remplaçant du multibloc sans validation
quantitative préalable.

`naca2412_profile.inc.geo` est l'unique source paramétrique du contour commun :
loi NACA, six courbes, bord de fuite fini, nombres d'intervalles et
progressions transfinies tangentielles. Les deux domaines fluides et
`naca2412_solid.geo` doivent l'inclure ; ne jamais recopier sa formule ou ses
distributions dans un fichier appelant.

Le `.geo` solide autonome vérifie que deux générations indépendantes depuis la
source commune restent conformes dans la tolérance documentée. Le solide de
couplage est plus strict : `cases/naca_structure/generate_mesh.sh` doit le
dériver du MSH fluide réellement associé au checkpoint. Chaque nœud et chaque
arête `Airfoil` sont alors repris exactement, et la validation s'exécute avec
une tolérance nulle. Toute modification du contour ou de sa discrétisation
exige la campagne complète `verification/naca_structure/run_validation.sh` sur
la référence et la forte incidence aux niveaux `1` et `2`. `Clamp` au nez est
seulement une condition de Dirichlet 2D provisoire, pas un modèle d'emplanture
tridimensionnelle.

## Modification sûre

Avant toute modification :

1. lire `meshes/README.md`, `docs/NUMERICS.md` et les limites NACA dans
   `STATUS.md` ;
2. identifier le bloc, la courbe et la métrique que le changement doit
   améliorer ;
3. générer au minimum `resolution_factor=1` et `2` sous `/private/tmp` ;
4. exécuter `gmsh -check` puis `pde_mesh_quality` sur les deux niveaux ;
5. comparer les métriques au tableau de référence de `meshes/README.md` ;
6. seulement ensuite lancer le cas aérodynamique et comparer les observables
   physiques.

Ne jamais versionner les `.msh`, `.vtk`, images ou sorties volumineuses. Les
écrire sous `/private/tmp/pde-*`.

Préserver les noms physiques `Farfield`, `Outlet`, `Airfoil` et `Fluid`, ou
adapter explicitement et dans le même changement la configuration des
conditions limites. Les courbes internes aux blocs ne sont pas des frontières
physiques.

Toute modification de profil doit conserver :

- la loi NACA par morceaux, y compris la branche aval de la cambrure ;
- l'épaisseur calculée dans la normale à la ligne de cambrure ;
- la rotation autour du quart de corde ;
- les deux points du bord de fuite fini et sa face de fermeture ;
- la continuité topologique des lignes de paroi vers le sillage central.

`resolution_factor` multiplie les nombres d'intervalles, pas les rapports
totaux de progression. Une famille de maillages doit donc conserver la même
distribution adimensionnelle et réduire approximativement de moitié le
support aval du bord de fuite entre les niveaux `1` et `2`.

## Construction inclinée, rotation finale et forte incidence

La variante forte incidence doit rester dans le fichier distinct
`naca2412_high_angle_multiblock.geo`. Ne jamais ajouter ses paramètres de
déformation aval à `naca2412_multiblock.geo`, ni faire pointer le script du cas
spécialisé vers la référence. Les huit surfaces, les nombres d'intervalles et
les groupes physiques restent toutefois les mêmes afin de comparer les deux
familles explicitement.

L'angle du sillage est
`angle_degrees + wake_angle_offset_degrees`. Sa ligne centrale doit partir du
milieu réel du bord de fuite et la section de sortie doit être normale à cette
ligne. `farfield_half_height` mesure la demi-hauteur extérieure,
`wake_half_height` celle du bloc central et `outlet_x` l'abscisse du centre de
sortie. `wake_transition_fraction` tourne partiellement la station extérieure
`x=1.6` pour répartir la déformation entre les blocs de profil et de sillage.
`global_rotation_degrees` s'applique seulement après toutes ces constructions,
autour du quart de corde global `x=0.75`. Il doit rester nul pour l'oracle brut
et valoir `-alpha` dans le cas exécuté.

La configuration vérifiée du cas `cases/naca_high_angle` est limitée à :

```text
angle_degrees=0
wake_angle_offset_degrees=+20, +25 ou +30
farfield_half_height=1.1
outlet_x=3
wake_half_height=0.006
wake_transition_fraction=0.7, 0.6 ou 0.5 pour 20°, 25° ou 30°
global_rotation_degrees=-20, -25 ou -30
resolution_factor=1 ou 2
```

Le solveur reçoit `--flow-angle 0` : `ux>0`, `uy=0`. Le profil tourné à
`-alpha` conserve donc l'incidence relative `+alpha`, tandis que le sillage
est horizontal. Le test Gmsh doit continuer à comparer chaque nœud avant et
après transformation pour prouver qu'aucune autre déformation n'est ajoutée.

Pour ces six combinaisons, exécuter systématiquement `gmsh -check` puis
`pde_mesh_quality` avec `--flow-angle 0` et
`--wake-half-height 0.01`. Les résultats de référence sont dans
`meshes/README.md`. Une autre incidence ou un autre réglage de domaine est un
nouveau cas non audité, même si Gmsh réussit à écrire un fichier.

Le domaine forte incidence accepte une exception dédiée au seuil général de
non-orthogonalité interne p95 : il atteint `28.10°` à `30°`, tandis que le
maximum reste sous `60°`, la qualité p01 au-dessus de `0.73`, la
non-orthogonalité de paroi p95 sous `19.9°`, l'expansion maximale sous `2.94`
et l'alignement de sillage p95 sous `5.2°`. Cette exception suffit pour un
démonstrateur diagnostique, pas pour une qualification aérodynamique.

## Lissage et critères de refus

Le réglage de référence est `smoothing_steps=0`. Le lissage laplacien de Gmsh
peut éloigner la première rangée de centres de la normale à la paroi, même si
l'image paraît plus douce. Ne pas activer le lissage par défaut sans un audit
avant/après de la non-orthogonalité, de la skewness, de l'expansion et de
l'alignement paroi/sillage sur les deux niveaux.

Cette interdiction concerne le maillage fluide multibloc. Le maillage solide
triangulaire dérivé emploie cinq passes mesurées : les sommets de contour
restent exacts et ses métriques avant/après sont consignées dans
`meshes/README.md`. Toute autre valeur exige la même comparaison aux deux
raffinements.

Refuser une modification qui, sans justification physique et étude dédiée :

- ne produit plus 100 % de quadrilatères ou introduit un jacobien invalide ;
- dégrade la qualité quadrilatère sous 0,2 au minimum ou 0,5 au p01 ;
- dépasse 20° au p95 ou 60° au maximum de non-orthogonalité interne ;
- dépasse 20° au p95 ou 45° au maximum de non-orthogonalité de paroi ;
- dépasse 0,25 au p95 ou 1 au maximum de skewness interne ;
- dépasse 1,3 au p95 ou 2 au maximum d'expansion normale ;
- désaligne le sillage de plus de 10° au p95 par rapport au courant ;
- augmente le premier support aval au bord de fuite ou empêche sa décroissance
  sous raffinement.

Le maximum d'alignement axe principal/tangente sur la petite face verticale du
bord de fuite doit être rapporté séparément : cette face n'a pas la même
tangente que l'extrados et l'intrados. Ne jamais masquer ce point en excluant
silencieusement la face de l'analyse.

Une bonne image de maillage ne suffit pas. Une modification n'est acceptée que
si la topologie, les métriques géométriques, le calcul à `t=5e-3` et la tendance
au raffinement racontent la même histoire.
