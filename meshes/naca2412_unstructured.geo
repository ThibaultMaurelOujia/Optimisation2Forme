SetFactory("Built-in");

// Maillage triangulaire de diagnostic : NACA 2412 fermé, rotation au quart de
// corde, frontière lointaine circulaire et raffinement continu du sillage.
// La référence aérodynamique active est naca2412_multiblock.geo ; ce fichier
// sert uniquement à comparer une topologie indépendante.
DefineConstant[
  mesh_scale = {1.0, Min 0.5, Max 4.0, Step 0.5, Name "Maillage/échelle"},
  surface_point_count = {120, Min 40, Max 400, Step 20, Name "Maillage/points par face"},
  angle_degrees = {-2.5, Min -20, Max 20, Step 0.5, Name "Profil/incidence géométrique"}
];

chord = 1.0;
maximum_camber = 0.02;
camber_position = 0.4;
thickness_ratio = 0.12;
angle = angle_degrees * Pi / 180.0;
pivot = 0.25;

upper_points[] = {};
lower_points[] = {};
For index In {0:surface_point_count}
  beta = Pi * index / surface_point_count;
  fraction = 0.5 * (1.0 - Cos(beta));
  If (fraction <= camber_position)
    camber = maximum_camber / camber_position^2 *
             (2.0 * camber_position * fraction - fraction^2);
    camber_slope = 2.0 * maximum_camber / camber_position^2 *
                   (camber_position - fraction);
  Else
    camber = maximum_camber / (1.0 - camber_position)^2 *
             ((1.0 - 2.0 * camber_position) + 2.0 * camber_position * fraction -
              fraction^2);
    camber_slope = 2.0 * maximum_camber / (1.0 - camber_position)^2 *
                   (camber_position - fraction);
  EndIf
  half_thickness = 5.0 * thickness_ratio *
                   (0.2969 * Sqrt(fraction) - 0.1260 * fraction -
                    0.3516 * fraction^2 + 0.2843 * fraction^3 -
                    0.1036 * fraction^4);
  normal_angle = Atan(camber_slope);

  upper_x = fraction - half_thickness * Sin(normal_angle);
  upper_y = camber + half_thickness * Cos(normal_angle);
  lower_x = fraction + half_thickness * Sin(normal_angle);
  lower_y = camber - half_thickness * Cos(normal_angle);

  rotated_upper_x = pivot + Cos(angle) * (upper_x - pivot) - Sin(angle) * upper_y;
  rotated_upper_y = Sin(angle) * (upper_x - pivot) + Cos(angle) * upper_y;
  rotated_lower_x = pivot + Cos(angle) * (lower_x - pivot) - Sin(angle) * lower_y;
  rotated_lower_y = Sin(angle) * (lower_x - pivot) + Cos(angle) * lower_y;

  If (index == 0)
    leading_edge = newp;
    Point(leading_edge) = {rotated_upper_x, rotated_upper_y, 0, 0.004 * mesh_scale};
    upper_points[] += {leading_edge};
    lower_points[] += {leading_edge};
  ElseIf (index == surface_point_count)
    trailing_edge = newp;
    Point(trailing_edge) = {rotated_upper_x, rotated_upper_y, 0, 0.003 * mesh_scale};
    upper_points[] += {trailing_edge};
    lower_points[] += {trailing_edge};
  Else
    upper_point = newp;
    Point(upper_point) = {rotated_upper_x, rotated_upper_y, 0, 0.008 * mesh_scale};
    upper_points[] += {upper_point};
    lower_point = newp;
    Point(lower_point) = {rotated_lower_x, rotated_lower_y, 0, 0.008 * mesh_scale};
    lower_points[] += {lower_point};
  EndIf
EndFor

upper_curve = newl;
Spline(upper_curve) = {upper_points[]};
lower_curve = newl;
Spline(lower_curve) = {lower_points[]};
airfoil_loop = newll;
Curve Loop(airfoil_loop) = {upper_curve, -lower_curve};

farfield_radius = 8.0 * chord;
farfield_center = newp;
Point(farfield_center) = {pivot, 0, 0, 0.5 * mesh_scale};
farfield_east = newp;
Point(farfield_east) = {pivot + farfield_radius, 0, 0, 0.5 * mesh_scale};
farfield_north = newp;
Point(farfield_north) = {pivot, farfield_radius, 0, 0.5 * mesh_scale};
farfield_west = newp;
Point(farfield_west) = {pivot - farfield_radius, 0, 0, 0.5 * mesh_scale};
farfield_south = newp;
Point(farfield_south) = {pivot, -farfield_radius, 0, 0.5 * mesh_scale};

farfield_curve_1 = newl;
Circle(farfield_curve_1) = {farfield_east, farfield_center, farfield_north};
farfield_curve_2 = newl;
Circle(farfield_curve_2) = {farfield_north, farfield_center, farfield_west};
farfield_curve_3 = newl;
Circle(farfield_curve_3) = {farfield_west, farfield_center, farfield_south};
farfield_curve_4 = newl;
Circle(farfield_curve_4) = {farfield_south, farfield_center, farfield_east};
farfield_loop = newll;
Curve Loop(farfield_loop) = {
  farfield_curve_1, farfield_curve_2, farfield_curve_3, farfield_curve_4
};

fluid_surface = news;
Plane Surface(fluid_surface) = {farfield_loop, airfoil_loop};

Field[1] = Distance;
Field[1].CurvesList = {upper_curve, lower_curve};
Field[1].Sampling = 300;
Field[2] = Threshold;
Field[2].InField = 1;
Field[2].SizeMin = 0.006 * mesh_scale;
Field[2].SizeMax = 0.5 * mesh_scale;
Field[2].DistMin = 0.03;
Field[2].DistMax = 2.0;
Field[2].StopAtDistMax = 1;

Field[3] = Box;
Field[3].VIn = 0.018 * mesh_scale;
Field[3].VOut = 0.5 * mesh_scale;
Field[3].XMin = 0.75;
Field[3].XMax = 5.0;
Field[3].YMin = -0.22;
Field[3].YMax = 0.18;
Field[3].Thickness = 0.15;

Field[4] = Min;
Field[4].FieldsList = {2, 3};
Background Field = 4;

Mesh.Algorithm = 6;
Mesh.Smoothing = 10;
Mesh.CharacteristicLengthFromPoints = 1;
Mesh.CharacteristicLengthFromCurvature = 1;
Mesh.CharacteristicLengthExtendFromBoundary = 0;
Mesh.MshFileVersion = 4.1;
Mesh.Binary = 0;

Physical Curve("Farfield") = {
  farfield_curve_1, farfield_curve_2, farfield_curve_3, farfield_curve_4
};
Physical Curve("Airfoil") = {upper_curve, lower_curve};
Physical Surface("Fluid") = {fluid_surface};
