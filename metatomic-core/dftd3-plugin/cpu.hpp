#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "./dftd3.hpp"
#include "./tables.hpp"

namespace dftd3 {

/// One entry of the full pair list: the vector from atom `first` to atom
/// `second` (including the cell shift), in Bohr
struct Pair {
    int32_t first;
    int32_t second;
    std::array<double, 3> vector;
    double distance;
};

/// DFT-D3 contribution for one system, in Hartree and Bohr
struct SystemD3 {
    double energy = 0.0;
    /// dE/dr, `(n_atoms, 3)`
    std::vector<double> gradient;
    /// dE/d(strain) as (xx, yy, zz, xy, xz, yz)
    std::array<double, 6> strain = {};
};

/// Compute the DFT-D3(BJ) energy and its gradients for one system on CPU, in
/// f64. `types` is the atomic number of each atom, all of them in `tables`,
/// `pairs` is a full pair list without self pairs, and `volume` the cell volume
/// in Bohr^3 (only used with `options.tail`).
SystemD3 compute_cpu(
    const ElementTables& tables,
    const Dftd3Options& options,
    const std::vector<int32_t>& types,
    const std::vector<Pair>& pairs,
    double volume
);

} // namespace dftd3
