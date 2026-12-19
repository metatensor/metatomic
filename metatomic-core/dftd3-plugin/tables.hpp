#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace dftd3 {

/// Number of reference coordination numbers per element after padding (the
/// tables have up to 7)
constexpr size_t MP = 8;

/// Grimme's DFT-D3 reference tables, in atomic units, reduced to a set of
/// elements. The tables are embedded in the plugin from the npz shipped with
/// `metatomic_torch.DFTD3` (created by `scripts/create-dftd3-params-npz.py`).
struct ElementTables {
    /// Reduce the embedded tables to the elements in `atomic_numbers`, which
    /// must be sorted and without duplicates (this throws otherwise)
    explicit ElementTables(const std::vector<int32_t>& atomic_numbers);

    /// atomic number -> element index, -1 for elements not in this set
    std::vector<int32_t> lookup;
    size_t n_elements;
    /// sqrt(<r^4> / <r^2>) values, `(n_elements,)`
    std::vector<double> r4r2;
    /// reference coordination numbers, `(n_elements, MP)`, -1 for absent
    /// references
    std::vector<double> cn_ref;
    /// reference C6 coefficients, `(n_elements, n_elements, MP, MP)`, 0 for
    /// absent references
    std::vector<double> c6;
};

/// Covalent radii of all elements, indexed by atomic number (index 0 is
/// unused). The coordination numbers use them on CPU and CUDA devices.
const std::vector<double>& covalent_radii();

} // namespace dftd3
