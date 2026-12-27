# Vérification bout en bout du couplage statique

Cette campagne teste la chaîne exécutable complète sans réutiliser un résultat
préexistant :

1. Gmsh génère dans un dossier temporaire le fluide NACA forte incidence au
   niveau 1 ;
2. `cases/naca_structure/generate_mesh.sh` reprend littéralement le contour de
   ce fichier fluide et génère le solide correspondant ;
3. `pde_solve` effectue un pas physique très court, sans visualisation, puis
   écrit un checkpoint autonome ;
4. `pde_fsi` lit ce checkpoint en pression incrémentale par défaut et résout le
   même solide avec les épaisseurs `t=1` et `t=2` ;
5. un validateur Python utilisant uniquement la bibliothèque standard vérifie
   les deux VTK.

Lancer manuellement après compilation Release :

```sh
./verification/fsi_static/run_validation.sh
```

Les chemins peuvent être imposés, ce que fait CTest :

```sh
PDE_GMSH=/chemin/vers/gmsh \
PDE_PYTHON=/chemin/vers/python3 \
PDE_SOLVER=/chemin/vers/pde_solve \
PDE_FSI=/chemin/vers/pde_fsi \
./verification/fsi_static/run_validation.sh
```

`PDE_KEEP_ARTIFACTS=1` conserve le dossier temporaire en cas de diagnostic.
Sinon, il est supprimé à la fin, succès ou échec.

## Oracles

Le validateur refuse un fichier absent, vide, tronqué, non fini ou incomplet.
Il impose :

- le format VTK legacy ASCII et une topologie exclusivement P2 à six nœuds,
  de type `VTK_QUADRATIC_TRIANGLE=22` ;
- les vecteurs nodaux `displacement` et `transferred_force` ;
- les sept champs cellulaires de déformation, contrainte et von Mises ;
- une géométrie et une connectivité identiques pour `t=1` et `t=2` ;
- des forces, déplacements et contraintes non triviaux ;
- `force(t=2) = 2 force(t=1)` ;
- déplacements, déformations, contraintes et von Mises invariants lorsque
  l'épaisseur double.

La dernière propriété vérifie le contrat dimensionnel du modèle 2D : les
charges CFD en N/m sont multipliées par `t`, et la rigidité FEM contient le
même facteur `t`.

Le générateur structurel exécute en amont son propre oracle à tolérance nulle :
chaque nœud et chaque segment de `Interface + Clamp` doit provenir exactement
du contour `Airfoil` du fichier fluide créé par ce test.

## Portée

Le temps CFD vaut seulement `1e-7 s`; le but est d'exercer le câblage et un
chargement non trivial, pas de converger l'écoulement. Cette campagne ne valide
donc ni les efforts aérodynamiques, ni le support de nez `Clamp`, ni un modèle
structurel d'aile. Elle reste statique et à sens unique, sans transfert de
déplacement, ALE, dynamique ou convergence d'interface.
