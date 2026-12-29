# Hiérarchie documentaire

Ce dossier sépare ce qui existe, la manière dont cela fonctionne et ce qui est
prévu. En cas de reprise sans contexte, lire d'abord les documents racine
indiqués dans `README_IA.md`.

## Volumes extrudés

[Guide](VOLUME.md) · [Flux compressibles](VOLUME_FLUX.md) · [Solide](ELASTICITY3D.md)

- [Compilation GPU et comparaison CPU/CUDA](BENCHMARK_VOLUME.md)

## Sources normatives

1. [`NUMERICS.md`](NUMERICS.md) définit les équations, schémas et conditions
   limites effectivement actifs.
2. [`ARCHITECTURE.md`](ARCHITECTURE.md) définit les couches, responsabilités et
   règles de performance.
3. [`../STATUS.md`](../STATUS.md) inventorie les preuves et limites courantes.
4. [`ROADMAP.md`](ROADMAP.md) ordonne les travaux futurs ; elle n'est jamais une
   preuve d'implémentation.
5. [`../SUIVI_AVANCEMENT.md`](../SUIVI_AVANCEMENT.md) conserve les jalons et
   validations réellement exécutés.

## Documentation locale

Le [guide Windows](WINDOWS.md) décrit la compilation CMake commune avec Visual Studio,
les tests avec Gmsh et la variante WSL2.

| Composant | Carte humaine | Consignes de reprise |
|---|---|---|
| API publique | [`include/pde/README.md`](../include/pde/README.md) | [`include/pde/README_IA.md`](../include/pde/README_IA.md) |
| Maillage | [`src/mesh/README.md`](../src/mesh/README.md) | [`src/mesh/README_IA.md`](../src/mesh/README_IA.md) |
| Physique | [`src/physics/README.md`](../src/physics/README.md) | [`src/physics/README_IA.md`](../src/physics/README_IA.md) |
| Numérique | [`src/numerics/README.md`](../src/numerics/README.md) | [`src/numerics/README_IA.md`](../src/numerics/README_IA.md) |
| Éléments finis | [`src/fem/README.md`](../src/fem/README.md) | [`src/fem/README_IA.md`](../src/fem/README_IA.md) |
| Couplage CFD/FEM | [`include/pde/coupling/README.md`](../include/pde/coupling/README.md) | [`include/pde/coupling/README_IA.md`](../include/pde/coupling/README_IA.md) |
| Optimisation | [`docs/SHAPE_OPTIMIZATION.md`](SHAPE_OPTIMIZATION.md) et [`src/optimization/README.md`](../src/optimization/README.md) | [`src/optimization/README_IA.md`](../src/optimization/README_IA.md) |
| Entrées/sorties | [`src/io/README.md`](../src/io/README.md) | [`src/io/README_IA.md`](../src/io/README_IA.md) |
| Exécutable | [`app/README.md`](../app/README.md) | [`app/README_IA.md`](../app/README_IA.md) |
| Maillages de cas | [`meshes/README.md`](../meshes/README.md) | [`meshes/README_IA.md`](../meshes/README_IA.md) |
| Cas structurel NACA | [`cases/naca_structure/README.md`](../cases/naca_structure/README.md) | [`cases/naca_structure/README_IA.md`](../cases/naca_structure/README_IA.md) |
| Tests | [`tests/README.md`](../tests/README.md) | [`tests/README_IA.md`](../tests/README_IA.md) |
| Vérification des gradients | [`verification/gradients/README.md`](../verification/gradients/README.md) | Les limites et commandes sont dans le même document. |
| Diagnostic NACA | [`verification/naca/README.md`](../verification/naca/README.md) | Le protocole refuse de conclure depuis une image seule. |
| Interface NACA fluide–structure | [`verification/naca_structure/README.md`](../verification/naca_structure/README.md) | La campagne distingue conformité géométrique et validation mécanique. |
| Couplage statique bout en bout | [`verification/fsi_static/README.md`](../verification/fsi_static/README.md) | [`verification/fsi_static/README_IA.md`](../verification/fsi_static/README_IA.md) |
| Acoustique 3D structurée | [`acoustics3d/README.md`](../acoustics3d/README.md) | [`acoustics3d/README_IA.md`](../acoustics3d/README_IA.md) |

La carte humaine explique les responsabilités. Le fichier `README_IA.md`
local décrit les invariants à préserver, les fichiers concernés, les tests à
ajouter et les commandes à exécuter.

## Règle de synchronisation

Une modification mathématique met au minimum à jour `NUMERICS.md`, ses tests
et `STATUS.md`. Une modification de frontières entre couches met à jour
`ARCHITECTURE.md` et les README locaux concernés. Une capacité future reste
uniquement dans `ROADMAP.md` jusqu'à ce qu'elle possède une preuve exécutable.
