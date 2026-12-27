SetFactory("Built-in");

// Maillage 2D de l'intérieur solide du profil NACA utilisé par les deux
// familles fluides. La loi géométrique, les six courbes, le bord de fuite
// fini et les distributions transfinies de l'interface proviennent de
// naca2412_profile.inc.geo, partagé avec les deux domaines fluides.
//
// Le domaine solide reste triangulé : une topologie quadrangulaire régulière
// à travers le nez et le bord de fuite exigerait des blocs internes ou une
// géométrie de longerons qui n'est pas encore définie. Des triangles linéaires
// de bonne qualité donnent ici une interface conforme au solveur fluide et un
// premier support non ambigu pour l'élasticité 2D.
DefineConstant[
  resolution_factor = {1.0, Min 0.5, Max 4.0, Step 0.5,
                       Name "Maillage/facteur de résolution"},
  angle_degrees = {-2.5, Min -20.0, Max 20.0, Step 0.5,
                   Name "Profil/incidence géométrique"},
  maximum_camber = {0.02, Min 0.0, Max 0.06, Step 0.002,
                    Name "Profil/cambrure maximale"},
  camber_position = {0.4, Min 0.2, Max 0.7, Step 0.02,
                     Name "Profil/position de cambrure"},
  thickness_ratio = {0.12, Min 0.08, Max 0.18, Step 0.005,
                     Name "Profil/épaisseur relative"},
  leading_edge_split_fraction = {0.07, Min 0.03, Max 0.15, Step 0.01,
                                 Name "Maillage/coupure du bloc de nez"},
  forward_total_ratio = {3.0, Min 1.0, Max 12.0, Step 0.5,
                         Name "Maillage/rapport tangentiel avant"},
  interior_size = {0.02, Min 0.0025, Max 0.1, Step 0.0025,
                   Name "Maillage/taille intérieure de référence"},
  smoothing_steps = {0, Choices{0, 5, 10, 20},
                     Name "Maillage/itérations de lissage"}
];

If (resolution_factor <= 0.0)
  Error("resolution_factor doit être strictement positif");
  Exit 1;
EndIf
If (interior_size <= 0.0)
  Error("interior_size doit être strictement positif");
  Exit 1;
EndIf

Include "naca2412_profile.inc.geo";

solid_loop = newll;
Curve Loop(solid_loop) = {
  airfoil_nose,
  airfoil_upper_forward, airfoil_upper_aft,
  airfoil_trailing_edge,
  airfoil_lower_aft, airfoil_lower_forward
};
solid_surface = news;
Plane Surface(solid_surface) = {solid_loop};

// La source incluse impose déjà la discrétisation tangentielle commune :
// Interface + Clamp coïncide arête par arête avec Airfoil pour les mêmes
// paramètres et le même resolution_factor.

// Le nez est le support bloqué provisoire. Le reste de la peau est
// l'interface mobile. Cette partition évite qu'une même entité Gmsh porte
// deux conditions essentielles différentes ; leur union est le contour
// Airfoil complet du fluide.
Physical Curve("Clamp") = {airfoil_nose};
Physical Curve("Interface") = {
  airfoil_upper_forward, airfoil_upper_aft,
  airfoil_trailing_edge,
  airfoil_lower_aft, airfoil_lower_forward
};
Physical Surface("Structure") = {solid_surface};

Mesh.Algorithm = 6;
Mesh.MeshSizeMin = 0.25 * interior_size / resolution_factor;
Mesh.MeshSizeMax = interior_size / resolution_factor;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeFromCurvature = 1;
Mesh.MeshSizeExtendFromBoundary = 1;
Mesh.ElementOrder = 1;
Mesh.MshFileVersion = 4.1;
Mesh.Binary = 0;
Mesh.Smoothing = smoothing_steps;
