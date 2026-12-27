SetFactory("Built-in");

// Variante multi-bloc réservée aux démonstrateurs à forte incidence.
// Les huit surfaces sont transfinies et recombinées : le corps, la paroi et
// le sillage restent alignés, sans cellule non structurée ajoutée au hasard.
// Ses déformations aval ne doivent jamais être reportées dans la source de
// référence naca2412_multiblock.geo.
DefineConstant[
  resolution_factor = {1.0, Min 0.5, Max 4.0, Step 0.5,
                       Name "Maillage/facteur de résolution"},
  angle_degrees = {0.0, Min -20.0, Max 20.0, Step 0.5,
                   Name "Profil/incidence géométrique"},
  wake_angle_offset_degrees = {25.0, Min -45.0, Max 45.0, Step 0.5,
                               Name "Sillage/décalage angulaire"},
  maximum_camber = {0.02, Min 0.0, Max 0.06, Step 0.002,
                    Name "Profil/cambrure maximale"},
  camber_position = {0.4, Min 0.2, Max 0.7, Step 0.02,
                     Name "Profil/position de cambrure"},
  thickness_ratio = {0.12, Min 0.08, Max 0.18, Step 0.005,
                     Name "Profil/épaisseur relative"},
  wake_half_height = {0.006, Min 0.002, Max 0.08, Step 0.002,
                      Name "Sillage/demi-hauteur à la sortie"},
  farfield_half_height = {1.1, Min 0.5, Max 4.0, Step 0.25,
                          Name "Domaine/demi-hauteur"},
  outlet_x = {3.0, Min 1.8, Max 8.0, Step 0.25,
              Name "Domaine/abscisse de sortie"},
  wake_transition_fraction = {0.6, Min 0.0, Max 1.0, Step 0.1,
                              Name "Sillage/rotation de la station de raccord"},
  global_rotation_degrees = {0.0, Min -45.0, Max 45.0, Step 0.5,
                             Name "Domaine/rotation rigide finale"},
  inlet_bump_coefficient = {0.5, Min 0.05, Max 5.0, Step 0.05,
                            Name "Maillage/regroupement de l'entrée"},
  normal_total_ratio = {70.0, Min 10.0, Max 200.0, Step 10.0,
                        Name "Maillage/rapport normal extérieur-paroi"},
  wake_total_ratio = {10.0, Min 2.0, Max 50.0, Step 1.0,
                      Name "Maillage/rapport longitudinal du sillage"},
  forward_total_ratio = {3.0, Min 1.0, Max 12.0, Step 0.5,
                         Name "Maillage/rapport tangentiel avant"},
  leading_edge_split_fraction = {0.07, Min 0.03, Max 0.15, Step 0.01,
                                 Name "Maillage/coupure du bloc de nez"},
  smoothing_steps = {0, Choices{0, 5, 10, 20},
                     Name "Maillage/itérations de lissage"}
];

If (farfield_half_height <= 0.0)
  Error("farfield_half_height doit être strictement positif");
  Exit 1;
EndIf
If (resolution_factor <= 0.0)
  Error("resolution_factor doit être strictement positif");
  Exit 1;
EndIf
If (wake_half_height <= 0.0)
  Error("wake_half_height doit être strictement positif");
  Exit 1;
EndIf
If (outlet_x <= 1.6)
  Error("outlet_x doit être strictement supérieur à la station extérieure x=1.6");
  Exit 1;
EndIf
If (wake_transition_fraction < 0.0)
  Error("wake_transition_fraction doit appartenir à [0,1]");
  Exit 1;
EndIf
If (wake_transition_fraction > 1.0)
  Error("wake_transition_fraction doit appartenir à [0,1]");
  Exit 1;
EndIf

Include "naca2412_profile.inc.geo";

If (profile_max_y >= farfield_half_height)
  Error("le profil atteint ou dépasse le farfield supérieur");
  Exit 1;
EndIf
If (profile_min_y <= -farfield_half_height)
  Error("le profil atteint ou dépasse le farfield inférieur");
  Exit 1;
EndIf

// Le milieu réel du bord de fuite est le point de cambrure à x/c=1 : les
// décalages d'épaisseur opposés de ses deux sommets s'annulent exactement.
// La ligne centrale du sillage part de ce milieu et suit l'angle du profil
// augmenté du décalage demandé. Avant la rotation rigide finale, un profil
// horizontal et un décalage +25 deg produisent donc un sillage montant. Le cas
// exécutable applique ensuite -25 deg à tous les points : sillage horizontal,
// profil incliné et courant gauche-droite.
trailing_edge_center_x = profile_origin_x + angle_pivot +
                         Cos(angle) * (chord - angle_pivot);
trailing_edge_center_y = profile_origin_y +
                         Sin(angle) * (chord - angle_pivot);
wake_angle = (angle_degrees + wake_angle_offset_degrees) * Pi / 180.0;
wake_tangent_x = Cos(wake_angle);
wake_tangent_y = Sin(wake_angle);
wake_normal_x = -wake_tangent_y;
wake_normal_y = wake_tangent_x;
wake_streamwise_length = outlet_x - trailing_edge_center_x;
If (wake_streamwise_length <= 0.0)
  Error("la sortie doit être située en aval du centre du bord de fuite");
  Exit 1;
EndIf
If (wake_half_height >= farfield_half_height)
  Error("wake_half_height doit rester inférieur à farfield_half_height");
  Exit 1;
EndIf
wake_center_outlet_y = trailing_edge_center_y +
                       Tan(wake_angle) * wake_streamwise_length;
wake_upper_outlet_x = outlet_x + wake_half_height * wake_normal_x;
wake_upper_outlet_y = wake_center_outlet_y + wake_half_height * wake_normal_y;
wake_lower_outlet_x = outlet_x - wake_half_height * wake_normal_x;
wake_lower_outlet_y = wake_center_outlet_y - wake_half_height * wake_normal_y;
aligned_trailing_center_y = trailing_edge_center_y +
                            Tan(wake_angle) *
                            (1.6 - trailing_edge_center_x);
aligned_outer_upper_trailing_x = 1.6 +
                                 farfield_half_height * wake_normal_x;
aligned_outer_upper_trailing_y = aligned_trailing_center_y +
                                 farfield_half_height * wake_normal_y;
aligned_outer_lower_trailing_x = 1.6 -
                                 farfield_half_height * wake_normal_x;
aligned_outer_lower_trailing_y = aligned_trailing_center_y -
                                 farfield_half_height * wake_normal_y;

// Squelette extérieur du fichier historique : deux stations à x=0.4 et
// x=1.6 et une entrée courbe passant par x=0. La section de sortie est normale
// au sillage. Les valeurs dédiées par défaut H=1.1 et x=3 agrandissent
// légèrement la hauteur de la référence horizontale.
outer_upper_leading = newp;
Point(outer_upper_leading) = {0.4, farfield_half_height, 0, 1.0};
outer_lower_leading = newp;
Point(outer_lower_leading) = {0.4, -farfield_half_height, 0, 1.0};
outer_upper_middle = newp;
Point(outer_upper_middle) = {0.9, farfield_half_height, 0, 1.0};
outer_lower_middle = newp;
Point(outer_lower_middle) = {0.9, -farfield_half_height, 0, 1.0};
outer_upper_trailing = newp;
Point(outer_upper_trailing) = {
  1.6 + wake_transition_fraction *
        (aligned_outer_upper_trailing_x - 1.6),
  farfield_half_height + wake_transition_fraction *
                         (aligned_outer_upper_trailing_y - farfield_half_height),
  0, 1.0
};
outer_lower_trailing = newp;
Point(outer_lower_trailing) = {
  1.6 + wake_transition_fraction *
        (aligned_outer_lower_trailing_x - 1.6),
  -farfield_half_height + wake_transition_fraction *
                          (aligned_outer_lower_trailing_y + farfield_half_height),
  0, 1.0
};
outer_upper_outlet = newp;
Point(outer_upper_outlet) = {
  outlet_x + farfield_half_height * wake_normal_x,
  wake_center_outlet_y + farfield_half_height * wake_normal_y,
  0, 1.0
};
outer_lower_outlet = newp;
Point(outer_lower_outlet) = {
  outlet_x - farfield_half_height * wake_normal_x,
  wake_center_outlet_y - farfield_half_height * wake_normal_y,
  0, 1.0
};
outer_inlet_middle = newp;
Point(outer_inlet_middle) = {0.0, 0.0, 0, 1.0};

upper_wake_outlet = newp;
Point(upper_wake_outlet) = {
  wake_upper_outlet_x, wake_upper_outlet_y, 0, 1.0
};
lower_wake_outlet = newp;
Point(lower_wake_outlet) = {
  wake_lower_outlet_x, wake_lower_outlet_y, 0, 1.0
};

inlet_curve = newl;
Spline(inlet_curve) = {
  outer_lower_leading, outer_inlet_middle, outer_upper_leading
};
outer_upper_forward = newl;
Line(outer_upper_forward) = {outer_upper_leading, outer_upper_middle};
outer_upper_aft = newl;
Line(outer_upper_aft) = {outer_upper_middle, outer_upper_trailing};
outer_lower_forward = newl;
Line(outer_lower_forward) = {outer_lower_leading, outer_lower_middle};
outer_lower_aft = newl;
Line(outer_lower_aft) = {outer_lower_middle, outer_lower_trailing};
outer_upper_wake = newl;
Line(outer_upper_wake) = {outer_upper_trailing, outer_upper_outlet};
outer_lower_wake = newl;
Line(outer_lower_wake) = {outer_lower_trailing, outer_lower_outlet};

upper_leading_connector = newl;
Line(upper_leading_connector) = {outer_upper_leading, upper_join};
upper_middle_connector = newl;
Line(upper_middle_connector) = {outer_upper_middle, upper_middle};
upper_trailing_connector = newl;
Line(upper_trailing_connector) = {
  outer_upper_trailing, upper_trailing_edge
};
lower_leading_connector = newl;
Line(lower_leading_connector) = {outer_lower_leading, lower_join};
lower_middle_connector = newl;
Line(lower_middle_connector) = {outer_lower_middle, lower_middle};
lower_trailing_connector = newl;
Line(lower_trailing_connector) = {
  outer_lower_trailing, lower_trailing_edge
};

upper_wake_curve = newl;
Line(upper_wake_curve) = {upper_trailing_edge, upper_wake_outlet};
lower_wake_curve = newl;
Line(lower_wake_curve) = {lower_trailing_edge, lower_wake_outlet};
upper_outlet = newl;
Line(upper_outlet) = {outer_upper_outlet, upper_wake_outlet};
center_outlet = newl;
Line(center_outlet) = {upper_wake_outlet, lower_wake_outlet};
lower_outlet = newl;
Line(lower_outlet) = {outer_lower_outlet, lower_wake_outlet};

nose_loop = newll;
Curve Loop(nose_loop) = {
  upper_leading_connector, -airfoil_nose,
  -lower_leading_connector, inlet_curve
};
nose_surface = news;
Plane Surface(nose_surface) = {nose_loop};

upper_forward_loop = newll;
Curve Loop(upper_forward_loop) = {
  outer_upper_forward, upper_middle_connector,
  -airfoil_upper_forward, -upper_leading_connector
};
upper_forward_surface = news;
Plane Surface(upper_forward_surface) = {upper_forward_loop};

upper_aft_loop = newll;
Curve Loop(upper_aft_loop) = {
  outer_upper_aft, upper_trailing_connector,
  -airfoil_upper_aft, -upper_middle_connector
};
upper_aft_surface = news;
Plane Surface(upper_aft_surface) = {upper_aft_loop};

lower_forward_loop = newll;
Curve Loop(lower_forward_loop) = {
  outer_lower_forward, lower_middle_connector,
  airfoil_lower_forward, -lower_leading_connector
};
lower_forward_surface = news;
Plane Surface(lower_forward_surface) = {lower_forward_loop};

lower_aft_loop = newll;
Curve Loop(lower_aft_loop) = {
  outer_lower_aft, lower_trailing_connector,
  airfoil_lower_aft, -lower_middle_connector
};
lower_aft_surface = news;
Plane Surface(lower_aft_surface) = {lower_aft_loop};

upper_wake_loop = newll;
Curve Loop(upper_wake_loop) = {
  outer_upper_wake, upper_outlet,
  -upper_wake_curve, -upper_trailing_connector
};
upper_wake_surface = news;
Plane Surface(upper_wake_surface) = {upper_wake_loop};

lower_wake_loop = newll;
Curve Loop(lower_wake_loop) = {
  outer_lower_wake, lower_outlet,
  -lower_wake_curve, -lower_trailing_connector
};
lower_wake_surface = news;
Plane Surface(lower_wake_surface) = {lower_wake_loop};

center_wake_loop = newll;
Curve Loop(center_wake_loop) = {
  airfoil_trailing_edge, lower_wake_curve,
  -center_outlet, -upper_wake_curve
};
center_wake_surface = news;
Plane Surface(center_wake_surface) = {center_wake_loop};

// Les intervalles et progressions du contour viennent de l'include commun.
// Les nombres ci-dessous concernent uniquement la direction normale et le sillage.
normal_intervals = Ceil(32 * resolution_factor);
wake_intervals = Ceil(96 * resolution_factor);
wake_cross_intervals = trailing_edge_intervals;

outer_wake_total_ratio = 2.0;
normal_progression = normal_total_ratio^(-1.0 / (normal_intervals - 1));
wake_progression = wake_total_ratio^(1.0 / (wake_intervals - 1));
outer_wake_progression =
  outer_wake_total_ratio^(1.0 / (wake_intervals - 1));

// La courbe extérieure est beaucoup plus longue que le nez du profil. Une
// distribution symétrique resserrée aux deux extrémités évite les sauts de
// taille avec les blocs supérieur et inférieur sans sous-résoudre le BA.
Transfinite Curve {inlet_curve} =
  nose_intervals + 1 Using Bump inlet_bump_coefficient;
Transfinite Curve {
  outer_upper_forward, outer_lower_forward
} = forward_intervals + 1 Using Progression forward_progression;
Transfinite Curve {
  outer_upper_aft, outer_lower_aft
} = aft_intervals + 1 Using Progression aft_progression;
Transfinite Curve {
  upper_leading_connector, upper_middle_connector,
  upper_trailing_connector, lower_leading_connector,
  lower_middle_connector, lower_trailing_connector,
  upper_outlet, lower_outlet
} = normal_intervals + 1 Using Progression normal_progression;
Transfinite Curve {
  upper_wake_curve, lower_wake_curve
} = wake_intervals + 1 Using Progression wake_progression;
// Le même nombre de nœuds garantit la conformité. Une progression plus douce
// au farfield évite cependant de créer des cellules très courtes à y=+-1
// uniquement parce que le sillage doit être fin au voisinage du profil.
Transfinite Curve {outer_upper_wake, outer_lower_wake} =
  wake_intervals + 1 Using Progression outer_wake_progression;
Transfinite Curve {center_outlet} =
  wake_cross_intervals + 1 Using Progression 1.0;

Transfinite Surface {nose_surface} = {
  outer_upper_leading, upper_join, lower_join, outer_lower_leading
};
Transfinite Surface {upper_forward_surface} = {
  outer_upper_leading, outer_upper_middle, upper_middle, upper_join
};
Transfinite Surface {upper_aft_surface} = {
  outer_upper_middle, outer_upper_trailing,
  upper_trailing_edge, upper_middle
};
Transfinite Surface {lower_forward_surface} = {
  outer_lower_leading, outer_lower_middle, lower_middle, lower_join
};
Transfinite Surface {lower_aft_surface} = {
  outer_lower_middle, outer_lower_trailing,
  lower_trailing_edge, lower_middle
};
Transfinite Surface {upper_wake_surface} = {
  outer_upper_trailing, outer_upper_outlet,
  upper_wake_outlet, upper_trailing_edge
};
Transfinite Surface {lower_wake_surface} = {
  outer_lower_trailing, outer_lower_outlet,
  lower_wake_outlet, lower_trailing_edge
};
Transfinite Surface {center_wake_surface} = {
  upper_trailing_edge, lower_trailing_edge,
  lower_wake_outlet, upper_wake_outlet
};

Recombine Surface {
  nose_surface,
  upper_forward_surface, upper_aft_surface,
  lower_forward_surface, lower_aft_surface,
  upper_wake_surface, lower_wake_surface, center_wake_surface
};

// Seules les vraies frontières sont physiques. Les raccords entre blocs ne
// doivent jamais être exportés comme conditions limites.
Physical Curve("Farfield") = {
  inlet_curve,
  outer_upper_forward, outer_upper_aft,
  outer_lower_forward, outer_lower_aft,
  outer_upper_wake, outer_lower_wake
};
Physical Curve("Outlet") = {
  upper_outlet, center_outlet, lower_outlet
};
Physical Curve("Airfoil") = {
  airfoil_nose,
  airfoil_upper_forward, airfoil_upper_aft,
  airfoil_trailing_edge,
  airfoil_lower_aft, airfoil_lower_forward
};
Physical Surface("Fluid") = {
  nose_surface,
  upper_forward_surface, upper_aft_surface,
  lower_forward_surface, lower_aft_surface,
  upper_wake_surface, lower_wake_surface, center_wake_surface
};

// Transformation volontairement placée après la construction complète. Le
// cas de décrochage applique -alpha ici : le sillage redevient horizontal,
// le profil prend l'angle -alpha et un courant horizontal conserve exactement
// la même incidence relative. Le pivot au quart de corde garde l'aile au même
// emplacement visuel. Avec la valeur par défaut nulle, le maillage historique
// de cette variante reste strictement inchangé.
global_rotation_angle = global_rotation_degrees * Pi / 180.0;
Rotate {{0, 0, 1}, {0.75, 0, 0}, global_rotation_angle} {
  Point{:};
}

Mesh.ElementOrder = 1;
Mesh.MshFileVersion = 4.1;
Mesh.Binary = 0;
Mesh.Smoothing = smoothing_steps;
