// Source unique du contour NACA 4 chiffres employé par les maillages fluides
// et solide. Le fichier appelant doit définir resolution_factor,
// angle_degrees, maximum_camber, camber_position, thickness_ratio,
// leading_edge_split_fraction et forward_total_ratio avant cet Include.
//
// Ce fichier crée les six courbes du profil et leur discrétisation
// tangentielle transfinie. Toute évolution de la loi ou des progressions doit
// donc être faite ici, puis vérifiée sur les couples fluide/solide base et
// forte incidence aux niveaux 1 et 2.

chord = 1.0;
profile_origin_x = 0.5;
profile_origin_y = 0.0;
angle = angle_degrees * Pi / 180.0;
angle_pivot = 0.25;

// Ces stations géométriques pilotent les splines indépendamment du nombre
// d'éléments demandé sur leur frontière.
geometry_nose_intervals = 32;
geometry_forward_intervals = 48;
geometry_aft_intervals = 80;
geometry_forward_end = geometry_nose_intervals + geometry_forward_intervals;
geometry_interval_count = geometry_forward_end + geometry_aft_intervals;

upper_points[] = {};
lower_points[] = {};
profile_min_y = 1.e22;
profile_max_y = -1.e22;
For index In {0:geometry_interval_count}
  If (index <= geometry_nose_intervals)
    local_fraction = index / geometry_nose_intervals;
    fraction = leading_edge_split_fraction *
               0.5 * (1.0 - Cos(Pi * local_fraction));
  ElseIf (index <= geometry_forward_end)
    local_fraction = (index - geometry_nose_intervals) /
                     geometry_forward_intervals;
    fraction = leading_edge_split_fraction +
               (camber_position - leading_edge_split_fraction) *
               0.5 * (1.0 - Cos(Pi * local_fraction));
  Else
    local_fraction = (index - geometry_forward_end) /
                     geometry_aft_intervals;
    fraction = camber_position + (1.0 - camber_position) *
               0.5 * (1.0 - Cos(Pi * local_fraction));
  EndIf

  If (fraction <= camber_position)
    camber = maximum_camber / camber_position^2 *
             (2.0 * camber_position * fraction - fraction^2);
    camber_slope = 2.0 * maximum_camber / camber_position^2 *
                   (camber_position - fraction);
  Else
    camber = maximum_camber / (1.0 - camber_position)^2 *
             ((1.0 - 2.0 * camber_position) +
              2.0 * camber_position * fraction - fraction^2);
    camber_slope = 2.0 * maximum_camber /
                   (1.0 - camber_position)^2 *
                   (camber_position - fraction);
  EndIf

  // Le coefficient -0.1015 conserve le bord de fuite historique fini. Les
  // deux sommets distincts et la face de fermeture évitent une cuspide et
  // rendent possible le bloc central quadrangulaire du sillage.
  half_thickness = 5.0 * thickness_ratio *
                   (0.2969 * Sqrt(fraction) - 0.1260 * fraction -
                    0.3516 * fraction^2 + 0.2843 * fraction^3 -
                    0.1015 * fraction^4);
  normal_angle = Atan(camber_slope);

  upper_x = fraction - half_thickness * Sin(normal_angle);
  upper_y = camber + half_thickness * Cos(normal_angle);
  lower_x = fraction + half_thickness * Sin(normal_angle);
  lower_y = camber - half_thickness * Cos(normal_angle);

  rotated_upper_x = profile_origin_x + angle_pivot +
                    Cos(angle) * (upper_x - angle_pivot) -
                    Sin(angle) * upper_y;
  rotated_upper_y = profile_origin_y +
                    Sin(angle) * (upper_x - angle_pivot) +
                    Cos(angle) * upper_y;
  rotated_lower_x = profile_origin_x + angle_pivot +
                    Cos(angle) * (lower_x - angle_pivot) -
                    Sin(angle) * lower_y;
  rotated_lower_y = profile_origin_y +
                    Sin(angle) * (lower_x - angle_pivot) +
                    Cos(angle) * lower_y;

  If (rotated_upper_y < profile_min_y)
    profile_min_y = rotated_upper_y;
  EndIf
  If (rotated_lower_y < profile_min_y)
    profile_min_y = rotated_lower_y;
  EndIf
  If (rotated_upper_y > profile_max_y)
    profile_max_y = rotated_upper_y;
  EndIf
  If (rotated_lower_y > profile_max_y)
    profile_max_y = rotated_lower_y;
  EndIf

  If (index == 0)
    leading_edge = newp;
    Point(leading_edge) = {rotated_upper_x, rotated_upper_y, 0, 1.0};
    upper_points[] += {leading_edge};
    lower_points[] += {leading_edge};
  Else
    upper_point = newp;
    Point(upper_point) = {rotated_upper_x, rotated_upper_y, 0, 1.0};
    lower_point = newp;
    Point(lower_point) = {rotated_lower_x, rotated_lower_y, 0, 1.0};
    upper_points[] += {upper_point};
    lower_points[] += {lower_point};
  EndIf
EndFor

upper_join = upper_points[geometry_nose_intervals];
lower_join = lower_points[geometry_nose_intervals];
upper_middle = upper_points[geometry_forward_end];
lower_middle = lower_points[geometry_forward_end];
upper_trailing_edge = upper_points[geometry_interval_count];
lower_trailing_edge = lower_points[geometry_interval_count];

leading_curve_points[] = {};
For index In {geometry_nose_intervals:0:-1}
  leading_curve_points[] += {lower_points[index]};
EndFor
For index In {1:geometry_nose_intervals}
  leading_curve_points[] += {upper_points[index]};
EndFor
airfoil_nose = newl;
Spline(airfoil_nose) = {leading_curve_points[]};

upper_forward_points[] = {};
For index In {geometry_nose_intervals:geometry_forward_end}
  upper_forward_points[] += {upper_points[index]};
EndFor
airfoil_upper_forward = newl;
Spline(airfoil_upper_forward) = {upper_forward_points[]};

upper_aft_points[] = {};
For index In {geometry_forward_end:geometry_interval_count}
  upper_aft_points[] += {upper_points[index]};
EndFor
airfoil_upper_aft = newl;
Spline(airfoil_upper_aft) = {upper_aft_points[]};

lower_aft_points[] = {};
For index In {geometry_interval_count:geometry_forward_end:-1}
  lower_aft_points[] += {lower_points[index]};
EndFor
airfoil_lower_aft = newl;
Spline(airfoil_lower_aft) = {lower_aft_points[]};

lower_forward_points[] = {};
For index In {geometry_forward_end:geometry_nose_intervals:-1}
  lower_forward_points[] += {lower_points[index]};
EndFor
airfoil_lower_forward = newl;
Spline(airfoil_lower_forward) = {lower_forward_points[]};

airfoil_trailing_edge = newl;
Line(airfoil_trailing_edge) = {
  upper_trailing_edge, lower_trailing_edge
};

// Nombres d'intervalles et rapports totaux partagés. Le raffinement multiplie
// les intervalles ; la racine conserve la même transformation géométrique.
// En forme libre, on peut raffiner la paroi indépendamment des couches
// normales. Sans paramètre explicite, les nombres historiques sont inchangés.
tangential_factor = resolution_factor;
If (Exists(wall_resolution_factor))
  tangential_factor = Max(resolution_factor, wall_resolution_factor);
EndIf
nose_intervals = Ceil(24 * tangential_factor);
forward_intervals = Ceil(16 * tangential_factor);
aft_intervals = Ceil(32 * tangential_factor);
trailing_edge_intervals = Ceil(2 * resolution_factor);

aft_total_ratio = 6.0;
forward_progression = forward_total_ratio^(1.0 / (forward_intervals - 1));
aft_progression = aft_total_ratio^(-1.0 / (aft_intervals - 1));

Transfinite Curve {airfoil_nose} =
  nose_intervals + 1 Using Progression 1.0;
Transfinite Curve {
  airfoil_upper_forward, -airfoil_lower_forward
} = forward_intervals + 1 Using Progression forward_progression;
Transfinite Curve {
  airfoil_upper_aft, -airfoil_lower_aft
} = aft_intervals + 1 Using Progression aft_progression;
Transfinite Curve {airfoil_trailing_edge} =
  trailing_edge_intervals + 1 Using Progression 1.0;
