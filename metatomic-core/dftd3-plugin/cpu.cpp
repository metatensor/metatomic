// DFT-D3(BJ) on the CPU, in f64, looping over the entries of the full pair list.
//
// The energy, with `d = |r_ij|` and the sum over pairs with `d <= cutoff`:
//
//     E      = -sum_{i<j} C6_ij * (s6 / (d^6 + R0^6) + s8 * Q_ij / (d^8 + R0^8))   [+ E_tail]
//     Q_ij   = 3 * r4r2_i * r4r2_j                    (C8_ij = Q_ij * C6_ij)
//     R0     = a1 * sqrt(Q_ij) + a2
//     C6_ij  = sum_{m,k} w_i^m * w_j^k * C6ref(e_i, e_j, m, k)
//     w_i^m  = exp(-4 (CN_i - CNref_i^m)^2) / sum_m' exp(-4 (CN_i - CNref_i^m')^2)
//     CN_i   = sum_{j, d <= cn_cutoff} 1 / (1 + exp(-16 (rcov_i + rcov_j) / d + 16))
//     E_tail = -sum_{e,f} sum_{m,k} W_e^m W_f^k C6ref(e, f, m, k) * (k6 + 3 k8 r4r2_e r4r2_f)
//
// with `W_e^m` the sum of `w_i^m` over the atoms of element `e`,
// `k6 = 2 pi s6 / (3 V cutoff^3)` and `k8 = 2 pi s8 / (5 V cutoff^5)`. Where
// each part is computed:
//
// - `count_term`: one term of `CN_i` and its derivative in `d`;
// - `compute_cpu`, in order: `CN_i`; `w_i^m`, `dw_i^m/dCN_i` and the
//   half-contracted `a[i, e, k] = sum_m w_i^m C6ref(e_i, e, m, k)`; `E_tail`
//   (only with `tail`); the two-body energy and its explicit `d`-gradient; the
//   gradient through `CN` (`dE/dw * dw/dCN * dCN/dr`);
// - `add_strain`: accumulates each pair's `-0.5 * s * r ⊗ r` into the strain
//   derivative.

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "./cpu.hpp"

using namespace dftd3;

namespace {

/// DFT-D3 counting function and its derivative in `d`, with the exponent
/// clamped to avoid overflows
std::pair<double, double> count_term(double d, double rc) {
    auto raw = -16.0 * (rc / d - 1.0);
    auto term = 1.0 / (1.0 + std::exp(std::min(raw, 100.0)));
    auto dterm = raw <= 100.0 ? -term * (1.0 - term) * 16.0 * rc / (d * d) : 0.0;
    return {term, dterm};
}

void add_strain(std::array<double, 6>& strain, double s, const std::array<double, 3>& v) {
    auto h = -0.5 * s;
    strain[0] += h * v[0] * v[0];
    strain[1] += h * v[1] * v[1];
    strain[2] += h * v[2] * v[2];
    strain[3] += h * v[0] * v[1];
    strain[4] += h * v[0] * v[2];
    strain[5] += h * v[1] * v[2];
}

} // namespace

SystemD3 dftd3::compute_cpu(
    const ElementTables& tables,
    const Dftd3Options& options,
    const std::vector<int32_t>& types,
    const std::vector<Pair>& pairs,
    double volume
) {
    auto n_atoms = types.size();
    auto n_elements = tables.n_elements;
    const auto& rcov = covalent_radii();

    auto element = std::vector<size_t>(n_atoms);
    for (size_t i = 0; i < n_atoms; i++) {
        element[i] = static_cast<size_t>(tables.lookup[static_cast<size_t>(types[i])]);
    }

    auto cn = std::vector<double>(n_atoms, 0.0);
    for (const auto& pair: pairs) {
        if (pair.distance <= options.cn_cutoff) {
            auto i = static_cast<size_t>(pair.first);
            auto j = static_cast<size_t>(pair.second);
            cn[i] += count_term(pair.distance, rcov[static_cast<size_t>(types[i])] + rcov[static_cast<size_t>(types[j])]).first;
        }
    }

    // weights, dw/dCN and projections a[i, e] = w_i C(e_i, e)
    auto w = std::vector<double>(n_atoms * MP, 0.0);
    auto dw = std::vector<double>(n_atoms * MP, 0.0);
    auto a = std::vector<double>(n_atoms * n_elements * MP, 0.0);
    for (size_t i = 0; i < n_atoms; i++) {
        auto e_i = element[i];
        const auto* refs = &tables.cn_ref[e_i * MP];

        auto diff = std::array<double, MP>{};
        auto log_max = std::numeric_limits<double>::lowest();
        for (size_t m = 0; m < MP; m++) {
            diff[m] = cn[i] - refs[m];
            if (refs[m] >= 0.0) {
                log_max = std::max(log_max, -4.0 * diff[m] * diff[m]);
            }
        }

        auto weights = std::array<double, MP>{};
        auto norm = 0.0;
        for (size_t m = 0; m < MP; m++) {
            weights[m] = refs[m] >= 0.0 ? std::exp(-4.0 * diff[m] * diff[m] - log_max) : 0.0;
            norm += weights[m];
        }

        auto mean_dlog = 0.0;
        for (size_t m = 0; m < MP; m++) {
            weights[m] /= norm;
            mean_dlog += weights[m] * -8.0 * diff[m];
        }

        for (size_t m = 0; m < MP; m++) {
            w[i * MP + m] = weights[m];
            dw[i * MP + m] = weights[m] * (-8.0 * diff[m] - mean_dlog);
        }

        for (size_t e = 0; e < n_elements; e++) {
            const auto* table = &tables.c6[(e_i * n_elements + e) * MP * MP];
            for (size_t k = 0; k < MP; k++) {
                auto sum = 0.0;
                for (size_t m = 0; m < MP; m++) {
                    sum += weights[m] * table[m * MP + k];
                }
                a[(i * n_elements + e) * MP + k] = sum;
            }
        }
    }

    // analytic tail beyond the pair cutoff, and its dE/dw per element
    auto tail_energy = 0.0;
    auto tail_dw = std::vector<double>(n_elements * MP, 0.0);
    if (options.tail) {
        const auto pi = std::acos(-1.0);
        auto k6 = 2.0 * pi / (3.0 * volume * std::pow(options.cutoff, 3)) * options.s6;
        auto k8 = 2.0 * pi / (5.0 * volume * std::pow(options.cutoff, 5)) * options.s8;

        auto summed = std::vector<double>(n_elements * MP, 0.0);
        for (size_t i = 0; i < n_atoms; i++) {
            for (size_t m = 0; m < MP; m++) {
                summed[element[i] * MP + m] += w[i * MP + m];
            }
        }

        for (size_t e = 0; e < n_elements; e++) {
            for (size_t m = 0; m < MP; m++) {
                auto g = 0.0;
                for (size_t f = 0; f < n_elements; f++) {
                    auto scale = k6 + 3.0 * k8 * tables.r4r2[e] * tables.r4r2[f];
                    for (size_t k = 0; k < MP; k++) {
                        g += scale * tables.c6[((e * n_elements + f) * MP + m) * MP + k] * summed[f * MP + k];
                    }
                }
                tail_energy -= summed[e * MP + m] * g;
                tail_dw[e * MP + m] = -2.0 * g;
            }
        }
    }

    auto result = SystemD3();
    result.energy = tail_energy;
    result.gradient = std::vector<double>(3 * n_atoms, 0.0);
    for (size_t c = 0; c < 3; c++) {
        result.strain[c] -= tail_energy;
    }

    // two-body terms: each physical pair appears in rows i and j of the full list
    auto gw = std::vector<double>(n_atoms * MP, 0.0);
    for (const auto& pair: pairs) {
        if (pair.distance > options.cutoff) {
            continue;
        }
        auto i = static_cast<size_t>(pair.first);
        auto j = static_cast<size_t>(pair.second);
        auto e_i = element[i];
        auto e_j = element[j];
        auto d = pair.distance;

        auto c6 = 0.0;
        for (size_t m = 0; m < MP; m++) {
            c6 += a[(i * n_elements + e_j) * MP + m] * w[j * MP + m];
        }

        auto qq = 3.0 * tables.r4r2[e_i] * tables.r4r2[e_j];
        auto r0 = options.a1 * std::sqrt(qq) + options.a2;
        auto r0_6 = std::pow(r0, 6);
        auto d6 = std::pow(d, 6);
        auto t6 = 1.0 / (d6 + r0_6);
        auto t8 = 1.0 / (d6 * d * d + r0_6 * r0 * r0);
        auto de_dc6 = options.s6 * t6 + options.s8 * qq * t8;
        auto de_dd_over_c6 = -6.0 * options.s6 * d6 / d * t6 * t6 - 8.0 * options.s8 * qq * d6 * d * t8 * t8;
        result.energy -= 0.5 * c6 * de_dc6;

        auto s = c6 * de_dd_over_c6 / d;
        for (size_t c = 0; c < 3; c++) {
            result.gradient[3 * i + c] += s * pair.vector[c];
        }
        add_strain(result.strain, s, pair.vector);

        for (size_t m = 0; m < MP; m++) {
            gw[i * MP + m] -= de_dc6 * a[(j * n_elements + e_i) * MP + m];
        }
    }

    // chain rule through the coordination numbers
    auto grad_cn = std::vector<double>(n_atoms, 0.0);
    for (size_t i = 0; i < n_atoms; i++) {
        for (size_t m = 0; m < MP; m++) {
            grad_cn[i] += (gw[i * MP + m] + tail_dw[element[i] * MP + m]) * dw[i * MP + m];
        }
    }

    for (const auto& pair: pairs) {
        if (pair.distance > options.cn_cutoff) {
            continue;
        }
        auto i = static_cast<size_t>(pair.first);
        auto j = static_cast<size_t>(pair.second);
        auto dterm = count_term(pair.distance, rcov[static_cast<size_t>(types[i])] + rcov[static_cast<size_t>(types[j])]).second;
        auto s = -(grad_cn[i] + grad_cn[j]) * dterm / pair.distance;
        for (size_t c = 0; c < 3; c++) {
            result.gradient[3 * i + c] += s * pair.vector[c];
        }
        add_strain(result.strain, s, pair.vector);
    }

    return result;
}
