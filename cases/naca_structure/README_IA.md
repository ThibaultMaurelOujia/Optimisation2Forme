# Consignes IA — cas structurel NACA

Ce dossier dérive le solide du contour `Airfoil` du MSH fluide d'origine. La
définition paramétrique commune vit uniquement dans
`meshes/naca2412_profile.inc.geo`; `meshes/naca2412_solid.geo` sert de contrôle
autonome de cette source. `run_coupled.sh` relie un checkpoint au solveur
`pde_fsi`, mais ne prouve qu'un couplage statique à sens unique.

Invariants à préserver :

- `base` passe `angle_degrees=-2.5`, comme la source fluide de référence ;
- `high-angle` autonome passe `angle_degrees=0`; le lanceur décroché passe
  explicitement `PDE_SOLID_ANGLE_DEGREES=-alpha` pour retrouver le nez du MSH
  tourné ;
- `Interface + Clamp` partitionne tout le contour solide sans recouvrement ;
- les sorties générées restent sous `/private/tmp/pde-*` par défaut ;
- chaque génération est suivie de `gmsh -check` ;
- le générateur vérifie avant installation l'identité des coordonnées et des
  arêtes avec une tolérance nulle ;
- `run_coupled.sh` exige le MSH réellement associé au checkpoint : par défaut
  même préfixe et extension `.msh`, ou `PDE_FLUID_MESH` explicite. Il ne doit
  jamais régénérer silencieusement un autre fluide ;
- `run_live_coupled.sh` garde par défaut pression, vecteurs et von Mises dans
  une seule fenêtre, mais expose séparément champ fluide, champ structurel et
  activation des vecteurs ; il passe par le même `generate_mesh.sh` avec le
  MSH fluide courant ;
- l'affichage couplé prépare une fois interface, rigidité, `Clamp` et géométrie
  graphique. Il ne refait que charges, CG et le champ structurel demandé aux
  images rendues ;
- le facteur de résolution déclaré doit reproduire le nombre d'arêtes attendu
  du contour ; le noyau doit refuser toute interface non conforme ;
- le script conserve le défaut incrémental de `pde_fsi`, soit
  `p_ref=p_inf` du checkpoint. Toute variante absolue ou autre référence doit
  être explicite dans la commande et dans le compte rendu ;
- les charges CFD restent en N/m jusqu'à `pde_fsi`, qui les multiplie une seule
  fois par l'épaisseur de la tranche ;
- ne jamais appeler cette chaîne « FSI bidirectionnelle » tant que le
  déplacement ne déforme pas le maillage fluide et que la CFD n'est pas
  réitérée.

Après toute évolution de la loi NACA ou des distributions transfinies, générer
les deux variantes aux niveaux 1 et 2, puis exécuter intégralement
`verification/naca_structure/run_validation.sh`. La campagne doit vérifier à
la fois les `.geo` indépendants dans leur tolérance et les solides dérivés avec
zéro écart de nœud et d'arête. Ne jamais affirmer qu'un rendu Gmsh démontre la
conformité de l'interface.
