# README IA

## Volumes extrudés

Lire [le guide](docs/VOLUME.md) avant de travailler sur les cibles
`pde_flow3d` et `pde_elasticity3d`. Les recettes historiques décrivent
le chemin plan. Le code volumique a son propre groupe CTest `volume`.

## Mission courante

Stabiliser le solveur compressible 2D et qualifier le premier backend FEM sans
élargir prématurément le périmètre. La priorité n'est pas d'ajouter rapidement
des équations : elle est d'obtenir des chaînes maillage → opérateur → solveur →
validation mesurables, déterministes et réutilisables. Le couplage statique
CFD → FEM actuel est un second usage concret de l'infrastructure, pas encore
une FSI bidirectionnelle.

## Ordre de lecture

1. `AGENTS.md`
2. `README.md`
3. `STATUS.md`
4. `docs/README.md`
5. `docs/NUMERICS.md`
6. `docs/ARCHITECTURE.md`
7. `docs/ROADMAP.md`
8. `SUIVI_AVANCEMENT.md`
9. Les `README.md` et `README_IA.md` du composant modifié

## Protocole de reprise après perte de contexte

Ce protocole doit permettre à un nouvel agent de reprendre le projet sans
connaître la conversation qui l'a créé.

### 1. Établir l'état réel

1. Vérifier le dossier courant avec `pwd`.
2. Lire complètement les documents de l'ordre de lecture ci-dessus.
3. Exécuter `git status --short --branch` si `.git` existe. Ne jamais écraser
   les changements inconnus : ils appartiennent à l'utilisateur.
4. Lister les fichiers actifs hors `build/` et repérer les consignes locales.
5. Considérer `STATUS.md` comme la borne supérieure des capacités prouvées.
   Une ligne de `docs/ROADMAP.md` n'est jamais une fonctionnalité active.

### 2. Rétablir la baseline

Exécuter avant de modifier le code :

```sh
cmake --preset debug
cmake --build --preset debug
ctest --preset debug --output-on-failure
./tools/clang_format.sh --check
```

Si la baseline échoue, diagnostiquer et consigner l'échec avant d'ajouter une
fonctionnalité. Ne pas adapter un test uniquement pour faire disparaître un
échec numérique.

### 3. Borner le changement

1. Nommer un seul composant principal : `mesh`, `physics`, `numerics`, `fem`,
   `coupling`, `optimization`, `io`, `app`, `tests` ou documentation.
2. Lire les deux README locaux de ce composant.
3. Écrire le critère de réussite avant le code : invariant, solution exacte,
   cas manufacturé, test de rejet ou mesure de performance.
4. Identifier les documents qui devront être synchronisés.

### 4. Implémenter et vérifier

- Ajouter les tests avec le code.
- Garder les boucles chaudes sur des tableaux compacts et hors parsing/config.
- Préserver le comportement déterministe.
- Exécuter Debug puis les validations locales décrites dans le composant.
- Exécuter Release et sanitizers pour parsing, topologie, mémoire,
  parallélisme ou changement numérique transversal.
- Pour une optimisation, conserver une preuve d'équivalence et mesurer avant
  et après sur le même cas.

### 5. Transmettre

Mettre à jour `STATUS.md` si la capacité ou la limite change, puis
`SUIVI_AVANCEMENT.md` avec la preuve réellement exécutée. La réponse finale
doit distinguer : implémenté, testé, validé quantitativement et encore futur.

## Carte rapide des composants

- `include/pde/` : API C++ publique et types partagés ;
- `include/pde/core/parallel.hpp` : contrôle minimal du runtime OpenMP, sans
  politique numérique ni dépendance de la CLI ;
- `src/mesh/` : topologie et géométrie compactes ;
- `src/physics/` : lois physiques indépendantes du maillage ;
- `src/numerics/` : reconstruction, flux de faces et intégration temporelle ;
- `src/fem/` : CSR, Dirichlet, CG-Jacobi, P1 oracle et élasticité linéaire P2 ;
- `include/pde/coupling/` et `src/coupling/` : transfert conforme des charges
  de faces FV vers les forces nodales FEM, sans résoudre l'un des deux modèles ;
- `src/optimization/` : objectifs, différences finies totales, optimisation
  bornée et géométries indépendants du solveur ; le raccord NACA/NS vit dans
  `app/naca_optimization.*` et `app/stationary_flow_adjoint.*`, avec
  différences finies totales ou adjoint stationnaire ;
- `src/io/` : import Gmsh, export VTK et enveloppe binaire autonome des
  checkpoints ;
- `app/` : orchestration CLI, jamais de formule numérique cachée ;
- `app/flow/pde_fsi.cpp` : restauration CFD, pression de référence, transfert,
  contraintes `Clamp`, résolution FEM et VTK du couplage statique à sens unique ;
- `app/static_fsi.*` : problème structurel préparé partagé par `pde_fsi` et la
  vue couplée ; il met en cache matrice contrainte, interface et dernier état CG ;
- `app/live_viewer.*` : diagnostic SFML optionnel, observateur du solveur sans
  autorité sur l'état numérique ;
- `tests/` : oracles, fixtures minimales et futures campagnes de vérification ;
- `meshes/` : sources Gmsh légères ; les `.msh` générés restent hors dépôt ;
- `cases/naca_structure/` : solide dérivé exactement du MSH fluide d'origine
  et lancement du couplage depuis son checkpoint, sans modifier le fluide ;
- `verification/naca/` : mesure objective du support du pic de bord de fuite ;
- `verification/naca_structure/` : conformité fluide/solide et qualité des
  maillages structurels NACA sur deux raffinements ;
- `verification/fsi_static/` : smoke bout en bout avec checkpoint réel, VTK et
  invariance dimensionnelle sous doublement de l'épaisseur ;
- `docs/` : architecture, méthodes actives, hiérarchie et roadmap.

## Invariant de maillage aérodynamique

Le cas NACA de référence est `meshes/naca2412_multiblock.geo`. Il reprend la
logique du maillage historique construit à la main : blocs transfinis, quadrilatères
alignés à la paroi, lignes prolongées dans un bloc central de sillage et bord
de fuite fini. La forte incidence emploie obligatoirement le fichier distinct
`meshes/naca2412_high_angle_multiblock.geo` et ne doit jamais déformer cette
référence. `meshes/naca2412_unstructured.geo` reste un contre-exemple de
diagnostic et une future topologie d'indépendance ; ne pas le promouvoir comme
référence simplement parce qu'il est plus facile à générer.

Dans le cas spécialisé exécuté, construire d'abord le sillage à `+alpha`, puis
appliquer uniquement la rotation rigide finale `global_rotation_degrees=-alpha`
autour du quart de corde. Le solveur reçoit `--flow-angle 0` : `ux>0`, `uy=0`.
Le profil est ainsi à `-alpha`, le courant arrive de gauche et l'incidence
relative reste `+alpha`. Le test d'intégration doit continuer à prouver que la
transformation finale est rigide. Ne pas reporter ce paramètre dans le
maillage de référence.

Avant de modifier le NACA, lire intégralement `meshes/README.md` et
`meshes/README_IA.md`. Générer les niveaux `resolution_factor=1` et `2`, puis
contrôler Gmsh, `pde_mesh_quality` et le `Cp` à `t=5e-3`. Un changement n'est
pas une amélioration si le rendu paraît plus lisse mais dégrade la paroi, le
sillage ou la tendance au raffinement. Le lissage Gmsh reste désactivé par
défaut : il n'est réactivé qu'après une comparaison quantitative.

## Références historiques

- `NS_2D_Rho_FV` (prototype CFD historique) : import Gmsh, HLLC,
  reconstruction, viscosité, conditions limites et cas NACA ;
- [prototype historique Optimisation2Forme](https://github.com/ThibaultMaurelOujia/Optimisation2Forme/tree/438f5cd)
  : référence conceptuelle pour les chemins direct et adjoint stationnaires,
  qui utilisent aujourd'hui l'opérateur volumes finis du projet actuel ;
- `Projet_FEM/1D` : premiers cas poutres FEM utilisés pour
  retrouver les contrats élément, assemblage et contraintes ; le backend actif
  a été réécrit en CSR/P1 et ne reprend pas les solveurs denses historiques ;
- `Place` et `Tower_Project` : références de discipline documentaire, de
  reconstruction incrémentale et de validation, pas de conception numérique.

Ne pas recopier les anciens dossiers. Ils mélangent géométrie, champs,
affichage, configuration et calcul, emploient des conteneurs dynamiques dans
les objets chauds et conservent des états intermédiaires par arête. Le nouveau
code doit extraire le contrat mathématique utile et le réimplémenter sur les
tableaux compacts actifs.

## Prochaine tâche recommandée

Ajouter une campagne de vérification numérique reproductible :

1. vortex isentropique périodique sur trois raffinements pour mesurer l'ordre ;
2. tube à choc de Sod pour la robustesse HLLC/limiteur ;
3. Couette et Poiseuille pour les flux visqueux et les parois ;
4. écoulement NACA inviscide sur la famille multibloc actuelle, résidus,
   coefficients intégrés et comparaison publiée ; ne pas juger le bord de
   fuite depuis sa couleur seule.

Pour le backend FEM, conserver la solution manufacturée P2 sur au moins trois
raffinements et ajouter séparément un cantilever publié avec erreur d'énergie.
Le patch affine vérifie l'assemblage, mais ne remplace pas ces campagnes. Avant tout couplage
bidirectionnel, qualifier ensuite le transfert de déplacement, le mouvement de
maillage et la convergence d'interface sur un cas de référence.

OpenMP est désormais le backend partagé actif. Conserver le résultat
séquentiel comme oracle, le découpage `static`, l'ordre local des sommes et le
test bit à bit 1/4 threads. Toute nouvelle boucle parallèle exige une mesure
Release avant/après et ASan/UBSan. SIMD, MPI ou GPU restent interdits avant un
profil qui les justifie et leurs propres oracles.

## Interdictions de reprise

- Ne pas recopier un ancien `src/` ou convertir mécaniquement le prototype.
- Ne pas déclarer Navier–Stokes « validé » parce qu'un pas ne plante pas.
- Ne pas confondre ordre nominal et ordre observé.
- Ne pas ajouter une abstraction générale avant deux usages concrets.
- Ne pas cacher un cas non supporté derrière une valeur par défaut silencieuse.
- Ne pas optimiser sans baseline Release reproductible.
- Ne pas introduire SFML ou une autre API graphique dans `pde_core`.
