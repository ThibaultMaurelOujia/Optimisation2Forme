// Petit canal laminaire de vérification du gradient stationnaire.
// Les paramètres déplacent la paroi inférieure à extrémités fixes.
DefineConstant[
  maximum_camber = {0.02}, camber_position = {0.4}, thickness_ratio = {0.12},
  angle_degrees = {0}, resolution_factor = {0.5}, global_rotation_degrees = {0}
];

Point(1) = {0, 0, 0};
Point(2) = {1, 0, 0};
Point(3) = {1, 0.45, 0};
Point(4) = {0, 0.45, 0};
Point(5) = {0.19, 0.006 + 0.12 * thickness_ratio, 0};
Point(6) = {camber_position, 0.015 + 0.65 * maximum_camber, 0};
Point(7) = {0.81, 0.01 + 0.04 * camber_position, 0};

Spline(1) = {1, 5, 6, 7, 2};
Line(2) = {2, 3};
Line(3) = {3, 4};
Line(4) = {4, 1};
Curve Loop(1) = {1, 2, 3, 4};
Plane Surface(1) = {1};

Transfinite Curve {1, 3} = 13;
Transfinite Curve {2, 4} = 7;
Transfinite Surface {1};
Recombine Surface {1};

Physical Curve("Airfoil") = {1};
Physical Curve("Farfield") = {3, 4};
Physical Curve("Outlet") = {2};
Physical Surface("Fluid") = {1};
