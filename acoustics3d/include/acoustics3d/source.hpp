#pragma once

#include <cstddef>
#include <vector>

namespace acoustics3d {

// Excitation de Ricker limitée en bande. La valeur retournée est un
// incrément de pression par pas ; l'amplitude absolue n'affecte pas les RT
// d'un modèle linéaire.
[[nodiscard]] std::vector<double> make_ricker_source(double time_step, double duration,
                                                     double center_frequency,
                                                     double peak_pressure_increment = 1.0);

}  // namespace acoustics3d
