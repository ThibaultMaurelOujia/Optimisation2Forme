# Exemple de prétraitement acoustique

Cette pièce fictive contient un obstacle. Une variante ajoute un panneau sur
une paroi. Python 3 suffit pour vérifier et discrétiser la scène.

Depuis la racine du dépôt, sous macOS ou WSL2 :

```sh
example_dir=acoustics3d/cases/bedroom
output_dir=$(mktemp -d)
python3 "$example_dir/generate_bedroom_model.py" \
  --scene "$example_dir/room_example.scene.json" \
  --scenarios "$example_dir/room_example.scenarios.json" \
  --scenario panels --spacing 0.10 --output-dir "$output_dir"
```

Le dossier temporaire contient l'aperçu `room_panels.geo`, le contrôle
`room_panels_voxels.vtk` et les tableaux `.u16` décrits par `metadata.json`.
Le binaire `pde_acoustics` ne charge pas encore ce format.

Pour produire une image avec le programme `pvbatch` de ParaView :

```sh
pvbatch "$example_dir/render_bedroom_preview.py" \
  --input "$output_dir/room_panels_voxels.vtk" \
  --output "$output_dir/room_panels.png"
```

Dans un clone neuf, le générateur choisit automatiquement les deux JSON
d'exemple et place les sorties par défaut dans le dossier temporaire du
système. Une installation qui contient la scène locale et son catalogue
privilégie cette paire. Les deux options de chemin permettent de choisir une
autre scène à tout moment. `--check-only` valide les entrées sans rien écrire.
