# Exécutable `pde_solve`

La CLI assemble un maillage, les propriétés physiques, les conditions limites,
l'opérateur et l'intégrateur, puis écrit une solution VTK. Elle fournit un cas
de démonstration et un chemin d'intégration, pas une définition normative des
schémas.

OpenMP est actif par défaut dans une compilation standard. `--threads <n>`
l'impose pour ce processus et `--threads 1` force l'oracle séquentiel. Avec la
valeur par défaut `0`, une variable `OMP_NUM_THREADS` existante est conservée ;
sans cette variable, macOS emploie automatiquement les cœurs de performance du
processeur et les autres plateformes gardent le choix du runtime. Ce réglage ne
modifie pas le manifest physique d'un checkpoint et peut donc changer entre
deux segments d'un restart strict.

Le restart strict restaure depuis le manifest v2 le gaz, l'état amont, le
transport, le SGS, la rampe, le CFL et la longueur de référence qui normalise
`CL/CD`. Une option de configuration, y compris `--reference-length`, est donc
refusée avec `--restart`; `--warm-start` est le mode explicite pour changer ces
valeurs. Le manifest v1 est refusé en restart strict parce qu'il ne stockait
pas la longueur de référence et qu'aucune valeur ne peut être déduite sans
ambiguïté. Son champ conservatif reste récupérable par warm-start.

Dès que `--checkpoint <fichier>` est présent, `pde_solve` maintient aussi par
défaut `<fichier>-furthest` avant l'extension. `--checkpoint-record <fichier>`
permet de placer ce record ailleurs. Le checkpoint normal est toujours remplacé
par l'état courant ; le record ne l'est que si le nouvel état atteint un temps
supérieur, ou davantage de pas au même temps. On peut donc relancer un état
ancien sans perdre le point le plus avancé. Les deux écritures sont atomiques et
un record corrompu ou incompatible est refusé plutôt qu'écrasé.

Le visualiseur nécessite SFML 3 dans la configuration par défaut.
L'option `--live` ouvre la fenêtre. À la fin du calcul, le solveur indique le
nombre d'images affichées. Il dessine directement les cellules non structurées,
applique une échelle explicite propre à chaque diagnostic, trace le contour du
domaine et superpose un échantillon de vecteurs de vitesse.

Les champs `schlieren`, `schlieren-dark` et `vorticity` réutilisent les
gradients primitifs P2 non limités du solveur. Les deux Schlieren affichent la
même grandeur brute `|grad(rho)|`. `schlieren` reproduit la vue historique :
normalisation par le maximum global de l'image, amplification par racine
carrée et palette noir -> bleu électrique -> blanc sur fond noir. Le bleu pur
est atteint à `|grad(rho)|/max = 0.49` et seul le maximum devient blanc.
`schlieren-dark` conserve la variante monochrome : échelle robuste au
percentile 98, fond blanc et gradients forts en noir avec un contraste
exponentiel. La vorticité suit la convention
`omega_z = dv/dx - du/dy`. Son affichage trie les magnitudes, fixe
`s=q90(|omega|)` et `L=q99,5(|omega|)`, puis emploie la compression signée
`asinh(omega/s)/asinh(L/s)`. Le garde-fou `s>=L/256` traite les champs presque
partout irrotationnels. La palette divergente reste bleu négatif, blanc nul et
rouge positif ; les valeurs au-delà de `L` sont les seules saturées. Cette
transformation ne modifie ni la vorticité P2 brute ni le VTK, et aucune
interpolation nodale n'est appliquée. Ces diagnostics construisent leurs
stencils et buffers une fois ; aucune allocation n'est faite à chaque image.
La vorticité est généralement plus lisible que le Schlieren pour repérer une
séparation à faible Mach, où les variations de densité restent petites.

Le champ `cp` affiche le coefficient de pression
`(p - p_inf)/(rho_inf |u_inf|^2/2)` construit avec l'état de référence cible de
la simulation. Contrairement aux grandeurs brutes, il emploie volontairement
une échelle fixe `[-1, 1]` : les couleurs restent ainsi comparables entre deux
instants et une surpression modérée n'est pas artificiellement saturée par une
échelle percentile. Une vitesse de référence nulle est refusée explicitement.
Les charges emploient la même longueur de référence que celle stockée dans le
checkpoint ; un export strict après reprise conserve donc exactement la
normalisation initiale.

Les vecteurs sont placés sur une grille régulière en coordonnées écran, puis
conservés uniquement si leur ancre appartient réellement à une cellule fluide.
La cellule qui contient l'ancre fournit la vitesse : aucune flèche n'est donc
dessinée hors du domaine ou à l'intérieur d'un obstacle tel que le profil. La
densité s'adapte à la taille de la fenêtre et au nombre de cellules. Leur
longueur est normalisée par le percentile 95 des vitesses échantillonnées, et
leur forme pleine avec contour contrasté conserve une taille lisible
indépendamment de l'échelle physique du maillage. L'échantillonnage est
déterministe et n'est recalculé qu'à la création de la vue ou lors d'un
redimensionnement.

Il s'agit d'un diagnostic qualitatif pour repérer rapidement une mauvaise
orientation, une onde aberrante ou une divergence. Il ne remplace ni les
résidus, ni les normes d'erreur, ni les bilans de conservation.

Avec `--live-solid-mesh`, la même fenêtre dessine aussi l'intérieur du solide
et colore chaque triangle par `von_mises`. La structure utilise une palette
séquentielle violet sombre → orange → jaune pâle, volontairement différente de
la palette fluide. Le titre publie séparément les deux plages. Le maillage
fluide reste non déformé et les flèches continuent d'être échantillonnées
uniquement dans ses cellules.

À chaque image effectivement affichée, `pde_solve` extrait les charges du flux
de paroi actif, retire par défaut `p_inf`, puis résout un équilibre structurel
statique. `StaticFsiProblem` prépare une seule fois la bijection conforme, la
rigidité et les contraintes `Clamp`; le CG suivant repart du déplacement de
l'image précédente. Les options matériau sont préfixées par `--live-solid-`.
`--live-solid-output` écrit l'instantané structurel final. Cette séquence
quasi-statique n'est ni une dynamique structurelle ni une FSI bidirectionnelle.

# Support Gmsh pour la famille NACA multibloc

`pde_app_support` expose le runner employé par les évaluations de forme.
Il reçoit des paramètres typés — cambrure maximale, position de cambrure,
épaisseur relative, angle géométrique et facteur de résolution — puis lance
Gmsh sans interpréteur de commandes, avec `posix_spawn` sous Unix et
`CreateProcessW` sous Windows. Les bornes restent celles de la géométrie `.geo`.

Chaque appel exige un chemin de sortie nouveau et explicite. Il impose une
sortie ASCII MSH 4.1 déterministe à un thread, vérifie le code retour du
processus, importe immédiatement le fichier avec `GmshReader`, valide le
`Mesh2d` et refuse toute cellule non quadrangulaire. Ce support ne constitue
pas à lui seul une optimisation : il fournit la frontière sûre et testable
entre un vecteur de conception et un maillage candidat.

Le contrat distingue deux échecs. `GmshExecutionError` couvre le lancement,
l'attente, un code retour non nul, un signal et l'absence de sortie : il est
fatal. `NacaMeshValidationError` signifie que Gmsh a terminé et écrit un
fichier, mais que le maillage importé est invalide ou non quadrangulaire : ce
candidat seulement peut être déclaré infaisable.

# Exécutable `pde_optimize_naca`

Le [mode libre](../docs/SHAPE_OPTIMIZATION.md#déformation-libre) construit
un seul multibloc de référence. `free_form_profile` calcule les déplacements
et reconstruit les métriques du maillage. `free_form_output` écrit des fichiers
MSH et CSV neufs. L'observateur CFD reçoit les échantillons calculés par le
moniteur stationnaire. L'observateur L-BFGS fournit uniquement les points
acceptés à l'interface de suivi.

`--backend cpu` utilise par défaut le solveur plan. `--backend volume-cpu`
et `--backend cuda` utilisent le même [opérateur sur une couche](../docs/VOLUME.md#optimiser-un-profil-sur-une-couche).
En mode `cuda`, la carte NVIDIA exécute la marche en temps de chaque forme.
Le CPU contrôle la convergence et pilote L-BFGS. La résolution du système
adjoint reste sur CPU par défaut. L'option `--adjoint-backend cuda`
l'exécute sur GPU avec `--backend cuda --gradient-method adjoint`.
Le fichier `adjoint_backend.txt` identifie le mode du système linéaire.
Une compilation sans CUDA refuse explicitement le choix `cuda`. Le fichier
`backend.txt` identifie le solveur CFD dans le dossier du calcul.

Cette commande lance l'optimisation Navier–Stokes compressible de la famille
multibloc avec le gradient par différences finies totales.

```sh
./build/release/pde_optimize_naca \
  --work-directory "$(mktemp -d)/run" \
  --resolution 0.5 \
  --max-iterations 5 \
  --max-evaluations 80
```

Le choix `--gradient-method adjoint` active l'adjoint discret stationnaire.
C'est le défaut avec `--free-form`. La famille NACA à trois paramètres
utilise par défaut `--gradient-method finite-difference`.

Les trois coordonnées optimisées sont la cambrure maximale `m`, sa position
`p` et l'épaisseur `t`. Elles sont transformées affinement dans `[0,1]^3` à
partir des bornes physiques `[0,0.06]`, `[0.2,0.7]` et `[0.08,0.18]`. Chaque
valeur scalaire régénère le maillage, reconstruit un solveur NS à viscosité
constante et repart de l'état amont uniforme. Aucun warm-start entre formes
n'est activé : une interpolation conservative vérifiée reste à concevoir avant
de pouvoir le faire sans changer l'objectif discret.

Le solveur explicite s'arrête uniquement après une fenêtre complète qui
satisfait le seuil de résidu adimensionné et la stabilité de `CL/CD`. Les
charges viennent du flux de paroi actif. L'objectif vaut

```text
J = CD + w (CL - CL_cible)^2.
```

Contrairement à la convention souple de `pde_solve`, cette boucle exige les
trois mots physiques entiers `Airfoil`, `Farfield` et `Outlet`, comparés hors
casse. Un groupe inconnu ou une face de bord sans nom est une erreur fatale de
géométrie, pas une forme infaisable que l'optimiseur pourrait contourner.

Les deux méthodes fournissent le gradient total dans les coordonnées
normalisées au L-BFGS borné et à sa recherche d'Armijo. Les différences finies
totales d'ordre deux résolvent l'écoulement pour les formes perturbées. L'adjoint
résout le système transposé du résidu stationnaire et évalue ses dérivées
partielles numériquement. Il conserve au plus un état direct pour partager la
valeur et le gradient du candidat accepté. `--fd-step` règle le pas de forme
dans `[0,1]^3` dans les deux modes, avec `1e-2` par défaut. Les critères
stationnaires du calcul direct s'appliquent à chaque candidat dans les deux
modes. Pour calculer un gradient adjoint, la norme résiduelle maximale du
dernier état direct doit également être inférieure ou égale à `1e-6`.

Une non-convergence du calcul direct ou un `NacaMeshValidationError` après une
exécution Gmsh réussie est une infaisabilité récupérable. Une non-convergence du
système adjoint et les erreurs internes du solveur, d'entrée/sortie ou de
processus restent fatales.

Avant le solveur, `analyze_mesh_quality` impose par défaut les barrières
conservatrices suivantes : qualité native quadrangulaire minimale `0.2`,
non-orthogonalité intérieure maximale `75°`, skewness maximale `2` et rapport
d'expansion voisin maximal `3`. La topologie, la connectivité et les tags
doivent aussi rester exactement identiques à ceux de la première évaluation.

L'audit automatique au niveau `0.5`, profil non tourné, accepte le profil de
référence (`qmin=0.555`, `nonorth=53.0°`, `skew=1.60`, `expansion=1.93`) ainsi
que les deux extrémités de l'axe `m` et l'épaisseur haute. Il classe
explicitement infaisables les huit coins des bornes, les deux extrémités de
`p` et l'épaisseur basse : leurs rapports d'expansion atteignent `3.30` à
`4.46`, ou leur skewness dépasse `2`. Les bornes m/p/t décrivent donc la
famille géométrique générable ; la barrière de qualité définit le sous-domaine
effectivement admissible au solveur.

Le dossier de travail doit être neuf et situé sous le répertoire temporaire
du système. Il
contient `evaluations.csv`, un maillage et un historique stationnaire CSV par
évaluation, puis `optimization_history.csv` et `result.csv` lorsque
l'optimiseur termine. Le mode adjoint ajoute `adjoint.csv`, avec compteurs de
calcul, itérations et résidu pour suivre la résolution du système transposé.
Dans `result.csv`, `gradient_m_norm`, `gradient_p_norm`
et `gradient_t_norm` désignent explicitement les dérivées par rapport aux
coordonnées normalisées de `[0,1]^3`. Le budget `--max-evaluations` compte
les résolutions stationnaires directes. Les perturbations de forme à état
figé sont comptées dans `adjoint.csv`. Les limites `--max-steps`,
`--max-iterations` et `--max-line-search` bornent aussi le coût. Ce
chemin d'intégration ne qualifie pas encore un optimum aérodynamique : une
étude de maillage et une comparaison publiée restent obligatoires.

Le code de sortie vaut `0` uniquement pour `converged_projected_gradient`.
Un arrêt `stagnated_step`, `maximum_iterations` ou `line_search_failed`
conserve tous ses CSV mais retourne `3`; le budget épuisé retourne `2` et une
erreur de configuration ou d'exécution retourne `1`.

# Exécutable `pde_transfer_checkpoint`

```sh
./build/release/pde_transfer_checkpoint \
  --input /private/tmp/grossier.pdechk \
  --mesh /private/tmp/fin.msh \
  --output /private/tmp/fin.pdechk
```

L'exécutable lit le maillage et les moyennes du checkpoint source, prolonge les
quatre composantes conservatives vers le maillage cible, puis écrit un
checkpoint autonome qui conserve gaz, manifest, temps et nombre de pas. La
sortie publie les deux aires, les donneurs de repli, les replis physiques, le
facteur de positivité et l'erreur maximale des moyennes. La sortie ne peut pas
écraser le checkpoint source.

Le transfert préserve l'uniforme bit à bit et atteint l'ordre L2 deux sur le
champ manufacturé actif. Il conserve les moyennes globales, pas encore les
intégrales locales de chaque superposition de cellules. Le restart sur le
maillage cible reste strict : `pde_solve --mesh fin.msh --restart fin.pdechk`.

# Exécutable `pde_fsi`

Cette commande réalise le premier couplage statique à sens unique CFD → FEM :

```sh
./build/release/pde_fsi \
  --fluid-checkpoint /private/tmp/mon-calcul.pdechk \
  --solid-mesh /private/tmp/pde-naca-solid-high-angle-r1.msh \
  --output /private/tmp/pde-fsi-high-angle-r1.vtk \
  --young-modulus 70e9 \
  --poisson-ratio 0.33 \
  --thickness 1 \
  --plane-stress
```

`pde_fsi` accepte lui aussi `--threads <n>`. Le produit CSR du système P2 est
parallèle à partir de 4 096 inconnues ; les réductions du CG restent dans leur
ordre séquentiel pour conserver exactement le même nombre d'itérations et le
même résidu. Sur le cas NACA r2 de 12 026 inconnues, distribuer aussi les
réductions et mises à jour du CG a été mesuré plus lent (`0.79 s` à un thread,
`0.84 s` à six) et n'est donc pas activé.

`--plane-strain` sélectionne l'autre hypothèse 2D. Les options du CG sont
`--cg-relative-tolerance`, `--cg-absolute-tolerance` et
`--cg-maximum-iterations`; la conformité géométrique se règle avec
`--interface-tolerance`.

L'orchestrateur restaure le checkpoint et son manifest, recrée les conditions
limites CFD par la même convention de noms que `pde_solve`, puis extrait une
charge par face depuis le flux de paroi actif. Par défaut, il retire la
pression lointaine stockée dans le checkpoint : la structure est supposée déjà
équilibrée à l'ambiante. `--pressure-reference <Pa>` choisit une autre pression
équilibrée. `--absolute-pressure` conserve la pression totale et correspond à
une structure de référence sous vide ; cette option est mutuellement exclusive
avec la précédente.

Le maillage structurel d'entrée doit contenir uniquement des triangles
géométriques linéaires. Le solveur les enrichit automatiquement en P2 à six
nœuds, avec un milieu partagé par arête. Toutes ses arêtes de bord sont
appariées une à une aux faces fluides chargées, dans la
tolérance demandée ; une interface partielle, décalée ou dupliquée est refusée.
La force intégrée de chaque arête est répartie avec les poids P2
`[1/6,2/3,1/6]` à ses extrémités et son milieu, ce qui conserve résultante et
moment. Le groupe physique nommé exactement
`Clamp` impose `ux=uy=0` à ses nœuds. Son absence ou un blocage insuffisant des
modes rigides est une erreur.

Les forces CFD sont en N/m. Elles sont multipliées par `--thickness` pour
former les forces de la tranche en N ; cette même épaisseur est déjà incluse
dans la rigidité `t A B^T D B`. Le VTK écrit aux nœuds `displacement` et
`transferred_force`, puis par cellule `strain_xx`, `strain_yy`,
`engineering_shear_xy`, `stress_xx`, `stress_yy`, `stress_xy` et `von_mises`.
Une non-convergence du CG est fatale et n'écrit pas une pseudo-solution.

Un smoke réel sur le checkpoint forte incidence horizontal et le solide niveau
1 dérivé de son MSH a apparié exactement 122 arêtes, assemblé 726 triangles et
bloqué 25 nœuds. Le mode incrémental par défaut a convergé en 346 itérations,
avec un résidu vrai `4.5557e-8`, `max|u|=6.12914e-5 m` et
`von Mises max=2.91296e6 Pa`. Ces résultats prouvent le câblage et les unités ;
ils ne constituent ni un benchmark structurel, ni une solution FSI convergée.

Le chemin ne déforme pas le maillage fluide et ne réinjecte pas le déplacement.
Il ne contient ni ALE, ni itération/relaxation d'interface, ni dynamique,
grandes déformations, plasticité ou contact. Le `Clamp` de nez du cas NACA est
un support artificiel 2D, pas une emplanture d'aile.

# Exécutable `pde_mesh_quality`

Cette commande compare plusieurs fichiers Gmsh avec les métriques exactes du
`Mesh2d` actif, sans SFML ni bibliothèque d'analyse supplémentaire :

```sh
./build/release/pde_mesh_quality \
  --mesh /chemin/ancien.msh \
  --mesh /chemin/candidat.msh \
  --chord 1 \
  --flow-angle 0
```

La sortie sépare triangles et quadrilatères, puis affiche les percentiles des
angles, de la qualité native, de la non-orthogonalité, de la skewness et de
l'expansion. Les frontières nommées `Wall`, `Airfoil` ou `Paroi` activent les
mesures de pas normal/tangentiel, de bord de fuite et d'alignement. La zone de
sillage vaut par défaut deux cordes de long et `±0.15` corde autour du bord de
fuite ; elle se règle avec `--wake-length` et `--wake-half-height`.

L'alignement n'est calculé que lorsque le rapport d'aspect dépasse `1.5` par
défaut. La commande donne aussi la fraction de cellules qui satisfait ce
critère : elle ne prétend pas attribuer une direction fiable à un triangle
presque isotrope.

Les minima de qualité et maxima de défaut affichent l'identifiant de cellule
ou de face, les nœuds concernés, les cellules adjacentes et les coordonnées du
centre. Ils peuvent ainsi être retrouvés directement dans Gmsh ou ParaView au
lieu d'être seulement signalés par une valeur globale.

## Organisation des exécutables

- `volume/` propose les [solveurs extrudés](../docs/VOLUME.md).

- `flow/` contient les entrées CFD 2D et couplage statique, ainsi que la configuration.
- `optimization/` rassemble le profil libre, Gmsh, l’adjoint et la CLI NACA.
- `viewer/` contient l’affichage SFML et son échantillonnage.
- `utilities/` fournit la qualité de maillage et le transfert de checkpoints.
- `common/` partage l’analyse des arguments et la validation des chemins.

Les API réutilisables restent dans `include/pde/` et les calculs dans `src/`.
Les exécutables gardent leurs noms et leurs chemins de sortie.
