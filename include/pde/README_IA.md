# Consignes IA — API publique

## Contrat

Les en-têtes publics exposent des contrats et des types compacts. Ils ne
doivent pas faire remonter Gmsh, VTK, la CLI ou une dépendance externe dans le
noyau numérique.

## Règles

- Conserver les sens de dépendance `core → mesh → fem`,
  `core/mesh/physics → numerics`, puis `numerics + mesh → coupling → app`.
  `fem` et `numerics` ne s'incluent jamais mutuellement ; seul
  l'orchestrateur assemble leur résultat par le contrat de couplage.
- Éviter les inclusions transitives accidentelles ; chaque en-tête inclut ce
  qu'il utilise.
- Réserver les implémentations denses aux `.cpp`, sauf templates et petites
  fonctions `constexpr`/`inline`.
- Ne pas figer une abstraction « EDP générale » avant deux implémentations
  concrètes et testées.
- Toute rupture d'API doit mettre à jour les appelants, les README locaux et
  `docs/ARCHITECTURE.md` dans le même changement.
- Les unités font partie des contrats publics : `WallFaceLoad` et le transfert
  conforme restent par unité d'envergure. La conversion vers la force d'une
  tranche FEM ne doit pas être cachée dans `fem` ou `coupling`.
- `core/parallel.hpp` reste une façade mince sur le runtime. Ne pas y déplacer
  de boucle numérique, de parsing CLI ni de politique propre à un cas.
- Une API de couplage ne peut ignorer une face non appariée. Toute future
  projection non conforme doit posséder son propre type, ses mesures de
  conservation et ses tests ; elle ne remplace pas silencieusement le contrat
  conforme actif.

## Validation

Compiler tous les consommateurs avec les avertissements en erreurs :

```sh
cmake --build --preset debug
ctest --preset debug --output-on-failure
```
