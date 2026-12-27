# Consignes IA — cas NACA multiniveau

- r1 signifie `resolution_factor=1` et r2 `resolution_factor=2`. Ne pas
  interpréter la demande « quatre fois plus fin » comme un facteur linéaire 4 :
  ce serait environ seize fois plus de cellules en 2D.
- Ne jamais régénérer le solide depuis un profil parallèle lorsqu'un MSH fluide
  existe. `generate_mesh.sh` doit recevoir ce MSH et reprendre exactement son
  groupe `Airfoil`.
- La géométrie `base` reste `naca2412_multiblock.geo` avec son orientation
  historique. La forte incidence reste dans son `.geo` distinct et applique
  seulement ses paramètres audités 20/25/30 degrés.
- Avant d'accepter un niveau, exécuter Gmsh check, `pde_mesh_quality`, la
  conformité à tolérance nulle et `analyze_relative_resolution.py`.
- Le checkpoint r2 est toujours produit par `pde_transfer_checkpoint`, jamais
  par copie d'indices ou simple plus-proche voisin. Conserver ses statistiques
  de moyennes, géométrie et positivité dans la sortie utilisateur.
- Un checkpoint r2 existant est autoritaire pour une reprise ordinaire.
  `PDE_FRESH_START=1` et `PDE_RETRANSFER=1` sont les seules demandes explicites
  qui autorisent sa réinitialisation.
- Le calcul structurel actif est P2, mais le MSH reste triangulaire linéaire :
  les milieux partagés sont créés dans `TriangleP2Space`. Ne pas demander à
  Gmsh un ordre géométrique 2 sans avoir d'abord qualifié la conformité courbe
  avec le maillage FV.
- Ne pas ajouter une couche de peau structurelle par analogie avec le fluide.
  L'ajouter seulement pour un observable mécanique et une étude de convergence
  qui montrent son utilité ; le `Clamp` actuel crée une singularité artificielle.
