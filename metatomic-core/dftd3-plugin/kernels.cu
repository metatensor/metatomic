// DFT-D3(BJ) two-body energy, forces and strain derivative, compiled at
// runtime with NVRTC (through gpu-lite), see `cuda.cpp`.
//
// Pair lists are full lists given by the engine (vectors r_j - r_i + S.cell in
// the model's length unit, scaled to Bohr here), grouped into CSR rows by first
// atom. One warp per atom row, so the physics kernels need no atomics. The CN
// pass is the only one reading the engine's list: it writes a compact copy of
// each row (j and the vector in Bohr) for the later passes. Per-atom element
// indexes `e` refer to tables reduced to the elements present in the system:
// reference CNs padded with -1 and C6 references padded with 0 to DFTD3_MP
// slots; covalent radii are indexed by atomic number, since the CN pass runs
// before the host knows which elements are present.

// the declarations are already in front of this file when compiling with NVRTC
#ifndef DFTD3_KERNELS_CUH
#include "kernels.cuh"
#endif

#define WARP 32
#define FULL_MASK 0xffffffffu

template <typename T>
__device__ T warp_sum(T value) {
    for (int offset = WARP / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

////////////////////////////////////////////////////////////////////////////////
// CSR rows from the pair list samples (first_atom, second_atom, a, b, c)
////////////////////////////////////////////////////////////////////////////////

// atomic number -> element index; execute_model has already checked the types against the capabilities
__global__ void d3_elements(const int* types, int n, const int* lookup, int* element) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        element[i] = lookup[types[i]];
    }
}

// flags[1 + Z] = 1 for the atomic numbers Z present in the system (flags[0]: the list is not sorted)
__global__ void d3_present(const int* types, int n, int* flags) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && types[i] > 0 && types[i] <= DFTD3_MAX_Z) {
        flags[1 + types[i]] = 1;
    }
}

// rows of a list taken as sorted by first atom: rowptr[a] = first pair with first_atom >= a, by
// binary search (n + 1 threads). d3_cn checks that every entry is in its row.
__global__ void d3_rows_search(const int* samples, i64 n_pairs, int n, int* rowptr) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a > n) {
        return;
    }
    i64 lo = 0, hi = n_pairs;
    if (a == n) {
        lo = n_pairs;
    } else if (a > 0) {
        while (lo < hi) {
            i64 mid = (lo + hi) / 2;
            if (samples[5 * mid] < a) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
    }
    rowptr[a] = (int)lo;
}

// counting sort for unsorted lists: counts in rowptr[1..n], then d3_scan, then d3_fill
__global__ void d3_count(const int* samples, i64 n_pairs, int* rowptr) {
    i64 p = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (p < n_pairs) {
        atomicAdd(&rowptr[samples[5 * p] + 1], 1);
    }
}

// inclusive scan of rowptr[0..=n] in place, one block of 1024 threads
__global__ void d3_scan(int* rowptr, int n) {
    __shared__ int carry;
    __shared__ int partial[1024];
    if (threadIdx.x == 0) {
        carry = 0;
    }
    __syncthreads();
    for (int base = 0; base <= n; base += blockDim.x) {
        int i = base + threadIdx.x;
        partial[threadIdx.x] = i <= n ? rowptr[i] : 0;
        __syncthreads();
        for (int offset = 1; offset < blockDim.x; offset *= 2) {
            int value = threadIdx.x >= offset ? partial[threadIdx.x - offset] : 0;
            __syncthreads();
            partial[threadIdx.x] += value;
            __syncthreads();
        }
        if (i <= n) {
            rowptr[i] = partial[threadIdx.x] + carry;
        }
        __syncthreads();
        if (threadIdx.x == blockDim.x - 1) {
            carry += partial[threadIdx.x];
        }
        __syncthreads();
    }
}

__global__ void d3_fill(const int* samples, i64 n_pairs, const int* rowptr, int* cursor, int* perm) {
    i64 p = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    if (p < n_pairs) {
        int first = samples[5 * p];
        perm[rowptr[first] + atomicAdd(&cursor[first], 1)] = (int)p;
    }
}

////////////////////////////////////////////////////////////////////////////////
// Shared pieces
////////////////////////////////////////////////////////////////////////////////

// entry `index` of compact row i: the start segment, then the end one
template <typename T>
__device__ D3Entry<T> d3_compact(const D3Entry<T>* entries, const int* rowptr, const int* counts, int i, int index) {
    int front = counts[2 * i];
    return entries[index < front ? rowptr[i] + index : rowptr[i + 1] - counts[2 * i + 1] + index - front];
}

// number of entries of compact row i a pass reads: both segments if its cutoff is the larger
__device__ int d3_compact_size(const int* counts, int i, bool whole) {
    return whole ? counts[2 * i] + counts[2 * i + 1] : counts[2 * i];
}

// D3 counting function 1 / (1 + exp(-16 (r_cov / d - 1))) and its d-derivative, clamped as metatomic does
template <typename T>
__device__ void d3_count_term(T d, T rc, T& term, T& dterm) {
    T raw = T(-16.0) * (rc / d - T(1.0));
    term = T(1.0) / (T(1.0) + exp(raw < T(100.0) ? raw : T(100.0)));
    dterm = raw <= T(100.0) ? -term * (T(1.0) - term) * T(16.0) * rc / (d * d) : T(0.0);
}

// strain derivative of a radial pair term with dE/dr_i = s v: dE/deps = -s v v^T / 2 per full-list entry
template <typename T>
__device__ void d3_add_strain(T* strain, T s, T x, T y, T z) {
    T h = T(-0.5) * s;
    strain[0] += h * x * x;
    strain[1] += h * y * y;
    strain[2] += h * z * z;
    strain[3] += h * x * y;
    strain[4] += h * x * z;
    strain[5] += h * y * z;
}

////////////////////////////////////////////////////////////////////////////////
// Physics
////////////////////////////////////////////////////////////////////////////////

// CN, and the compact copy of row i: entries within both cutoffs (0 < d <= min) at the start of
// the row (counts[2 i] of them), the others within one cutoff (d <= max) at its end
// (counts[2 i + 1]), the rest dropped. The pass with the larger cutoff reads both segments, the
// other the start only. For a list taken as sorted (perm == nullptr), sets flags[0] if an entry is
// not in its row: with rows covering the list in order, that is exactly an unsorted list.
template <typename In, typename T>
__global__ void d3_cn(
    const int* rowptr, const int* perm, const int* samples, const In* vectors, int n,
    const int* types, const T* rcov_z, T scale, T cn_cutoff, T pair_cutoff,
    T* cn, D3Entry<T>* entries, int* counts, int* flags
) {
    int i = blockIdx.x * DFTD3_ROWS_PER_BLOCK + threadIdx.x / WARP;
    int lane = threadIdx.x % WARP;
    if (i >= n) {
        return;
    }
    int start = rowptr[i], end = rowptr[i + 1];
    if (end < start) {
        if (lane == 0) {
            atomicMax(flags, 1);
        }
        return;
    }
    T rcov_i = rcov_z[types[i]];
    T sum = T(0.0);
    int front = 0, back = 0;
    bool misplaced = false;
    unsigned below = (1u << lane) - 1;
    for (int base = start; base < end; base += WARP) {
        int k = base + lane;
        bool in_front = false, in_back = false;
        D3Entry<T> entry;
        if (k < end) {
            i64 p = perm == nullptr ? k : perm[k];
            misplaced |= perm == nullptr && samples[5 * p] != i;
            entry.j = samples[5 * p + 1];
            entry.x = (T)vectors[3 * p] * scale;
            entry.y = (T)vectors[3 * p + 1] * scale;
            entry.z = (T)vectors[3 * p + 2] * scale;
            T d = sqrt(entry.x * entry.x + entry.y * entry.y + entry.z * entry.z);
            if (d > T(0.0)) {
                if (d <= cn_cutoff) {
                    T term, dterm;
                    d3_count_term(d, rcov_i + rcov_z[types[entry.j]], term, dterm);
                    sum += term;
                }
                in_front = d <= pair_cutoff && d <= cn_cutoff;
                in_back = !in_front && (d <= pair_cutoff || d <= cn_cutoff);
            }
        }
        unsigned front_mask = __ballot_sync(FULL_MASK, in_front);
        unsigned back_mask = __ballot_sync(FULL_MASK, in_back);
        if (in_front) {
            entries[start + front + __popc(front_mask & below)] = entry;
        }
        if (in_back) {
            entries[end - 1 - back - __popc(back_mask & below)] = entry;
        }
        front += __popc(front_mask);
        back += __popc(back_mask);
    }
    sum = warp_sum(sum);
    misplaced = __any_sync(FULL_MASK, misplaced);
    if (lane == 0) {
        cn[i] = sum;
        counts[2 * i] = front;
        counts[2 * i + 1] = back;
        if (misplaced) {
            atomicMax(flags, 1);
        }
    }
}

// Gaussian weights over the reference CNs with a log-sum-exp normalisation (k_3 = 4), dw/dCN,
// and the projections a[i, e] = w_i C(e_i, e), one thread per atom
template <typename T>
__global__ void d3_prep(
    const T* cn, const int* element, const T* cn_ref, const T* c6, int n, int n_elements,
    T* w_out, T* dw_out, T* a_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    int e_i = element[i];
    T diff[DFTD3_MP], w[DFTD3_MP], log_max = T(-1e30);
    for (int m = 0; m < DFTD3_MP; m++) {
        diff[m] = cn[i] - cn_ref[e_i * DFTD3_MP + m];
        if (cn_ref[e_i * DFTD3_MP + m] >= T(0.0)) {
            log_max = fmax(log_max, T(-4.0) * diff[m] * diff[m]);
        }
    }
    T norm = T(0.0);
    for (int m = 0; m < DFTD3_MP; m++) {
        w[m] = cn_ref[e_i * DFTD3_MP + m] >= T(0.0) ? exp(T(-4.0) * diff[m] * diff[m] - log_max) : T(0.0);
        norm += w[m];
    }
    T mean_dlog = T(0.0);
    for (int m = 0; m < DFTD3_MP; m++) {
        w[m] /= norm;
        mean_dlog += w[m] * T(-8.0) * diff[m];
    }
    for (int m = 0; m < DFTD3_MP; m++) {
        w_out[i * DFTD3_MP + m] = w[m];
        dw_out[i * DFTD3_MP + m] = w[m] * (T(-8.0) * diff[m] - mean_dlog);
    }
    for (int e = 0; e < n_elements; e++) {
        const T* table = c6 + (e_i * n_elements + e) * DFTD3_MP * DFTD3_MP;
        for (int k = 0; k < DFTD3_MP; k++) {
            T sum = T(0.0);
            for (int m = 0; m < DFTD3_MP; m++) {
                sum += w[m] * table[m * DFTD3_MP + k];
            }
            a_out[(i * n_elements + e) * DFTD3_MP + k] = sum;
        }
    }
}

// Analytic tail beyond the pair cutoff of a homogeneous system, one block of 1024 threads:
// E = -sum_ab W_a C_ab W_b (k6 + 3 k8 Q_a Q_b), W_a the summed weights of element a;
// t[a] = dE/dw_i for atoms of element a. Thread c then computes column c = (element, slot) of t.
template <typename T>
__global__ void d3_tail(
    const T* w, const int* element, const T* c6, const T* r4r2, int n, int n_elements, T k6, T k8,
    T* t_out, T* energy_out
) {
    __shared__ T summed[DFTD3_MAX_Z * DFTD3_MP];
    __shared__ T g[DFTD3_MAX_Z * DFTD3_MP];
    __shared__ T partial[1024];
    int c = threadIdx.x;
    int columns = n_elements * DFTD3_MP;
    // summed[e, m] = sum of w[i, m] over atoms of element e: blockDim / DFTD3_MP lanes of atoms per slot m
    int lanes = blockDim.x / DFTD3_MP;
    for (int e = 0; e < n_elements; e++) {
        T sum = T(0.0);
        for (int i = c / DFTD3_MP; i < n; i += lanes) {
            sum += element[i] == e ? w[i * DFTD3_MP + c % DFTD3_MP] : T(0.0);
        }
        partial[c] = sum;
        __syncthreads();
        if (c < DFTD3_MP) {
            T total = T(0.0);
            for (int lane = 0; lane < lanes; lane++) {
                total += partial[lane * DFTD3_MP + c];
            }
            summed[e * DFTD3_MP + c] = total;
        }
        __syncthreads();
    }
    if (c < columns) {
        int a = c / DFTD3_MP, m = c % DFTD3_MP;
        T sum = T(0.0);
        for (int b = 0; b < n_elements; b++) {
            T scale = k6 + T(3.0) * k8 * r4r2[a] * r4r2[b];
            const T* table = c6 + (a * n_elements + b) * DFTD3_MP * DFTD3_MP;
            for (int k = 0; k < DFTD3_MP; k++) {
                sum += scale * table[m * DFTD3_MP + k] * summed[b * DFTD3_MP + k];
            }
        }
        g[c] = sum;
        t_out[c] = T(-2.0) * sum;
    }
    __syncthreads();
    if (c == 0) {
        T energy = T(0.0);
        for (int k = 0; k < columns; k++) {
            energy -= summed[k] * g[k];
        }
        *energy_out = energy;
    }
}

// two-body energy, dE/dr_i at fixed CN, strain derivative at fixed CN and dE/dCN_i (including
// the tail's dE/dw). a[i, e] = w_i C(e_i, e): C6_ij = a[i, e_j] . w_j and dC6_ij/dw_i = a[j, e_i].
template <typename T>
__global__ void d3_pair_terms(
    const int* rowptr, const int* counts, const D3Entry<T>* entries, bool whole, int n,
    const int* element, const T* w, const T* dw, const T* a, const T* tail_dw, const T* r4r2, int n_elements,
    T a1, T a2, T s6, T s8,
    T* energy, T* grad, T* strain, T* grad_cn
) {
    int i = blockIdx.x * DFTD3_ROWS_PER_BLOCK + threadIdx.x / WARP;
    int lane = threadIdx.x % WARP;
    if (i >= n) {
        return;
    }
    int e_i = element[i];
    T r4r2_i = r4r2[e_i];
    T e_sum = T(0.0), gx = T(0.0), gy = T(0.0), gz = T(0.0);
    T s_local[6] = {T(0.0), T(0.0), T(0.0), T(0.0), T(0.0), T(0.0)};
    T gw[DFTD3_MP];
    for (int m = 0; m < DFTD3_MP; m++) {
        gw[m] = T(0.0);
    }
    int size = d3_compact_size(counts, i, whole);
    for (int index = lane; index < size; index += WARP) {
        D3Entry<T> entry = d3_compact(entries, rowptr, counts, i, index);
        int j = entry.j;
        T x = entry.x, y = entry.y, z = entry.z;
        T d = sqrt(x * x + y * y + z * z);
        int e_j = element[j];
        const T* a_ij = a + (i * n_elements + e_j) * DFTD3_MP;
        const T* a_ji = a + (j * n_elements + e_i) * DFTD3_MP;
        T c6 = T(0.0);
        for (int m = 0; m < DFTD3_MP; m++) {
            c6 += a_ij[m] * w[j * DFTD3_MP + m];
        }
        T qq = T(3.0) * r4r2_i * r4r2[e_j];
        T r0 = a1 * sqrt(qq) + a2;
        T r0_2 = r0 * r0, r0_6 = r0_2 * r0_2 * r0_2;
        T d2 = d * d, d6 = d2 * d2 * d2;
        T t6 = T(1.0) / (d6 + r0_6), t8 = T(1.0) / (d6 * d2 + r0_6 * r0_2);
        T de_dc6 = s6 * t6 + s8 * qq * t8;
        T de_dd_over_c6 = T(-6.0) * s6 * d6 / d * t6 * t6 - T(8.0) * s8 * qq * d6 * d * t8 * t8;
        e_sum += c6 * de_dc6;
        // the physical pair contributes -c6 de_dc6: dE/dr_i = s v with s = c6 de_dd_over_c6 / d
        T s = c6 * de_dd_over_c6 / d;
        gx += s * x;
        gy += s * y;
        gz += s * z;
        d3_add_strain(s_local, s, x, y, z);
        for (int m = 0; m < DFTD3_MP; m++) {
            gw[m] -= de_dc6 * a_ji[m];
        }
    }
    e_sum = warp_sum(e_sum);
    gx = warp_sum(gx);
    gy = warp_sum(gy);
    gz = warp_sum(gz);
    for (int c = 0; c < 6; c++) {
        s_local[c] = warp_sum(s_local[c]);
    }
    T g_cn = T(0.0);
    for (int m = 0; m < DFTD3_MP; m++) {
        g_cn += (warp_sum(gw[m]) + tail_dw[e_i * DFTD3_MP + m]) * dw[i * DFTD3_MP + m];
    }
    if (lane == 0) {
        energy[i] = T(-0.5) * e_sum;
        grad[3 * i] = gx;
        grad[3 * i + 1] = gy;
        grad[3 * i + 2] = gz;
        for (int c = 0; c < 6; c++) {
            strain[6 * i + c] = s_local[c];
        }
        grad_cn[i] = g_cn;
    }
}

// chain rule through the CN: a pair adds its count to CN_i and CN_j, dL/dd = (g_i + g_j) dterm
template <typename T>
__global__ void d3_cn_backward(
    const int* rowptr, const int* counts, const D3Entry<T>* entries, bool whole, int n,
    const int* types, const T* rcov_z, const T* grad_cn, T* grad, T* strain
) {
    int i = blockIdx.x * DFTD3_ROWS_PER_BLOCK + threadIdx.x / WARP;
    int lane = threadIdx.x % WARP;
    if (i >= n) {
        return;
    }
    T rcov_i = rcov_z[types[i]];
    T g_i = grad_cn[i];
    T gx = T(0.0), gy = T(0.0), gz = T(0.0);
    T s_local[6] = {T(0.0), T(0.0), T(0.0), T(0.0), T(0.0), T(0.0)};
    int size = d3_compact_size(counts, i, whole);
    for (int index = lane; index < size; index += WARP) {
        D3Entry<T> entry = d3_compact(entries, rowptr, counts, i, index);
        int j = entry.j;
        T x = entry.x, y = entry.y, z = entry.z;
        T d = sqrt(x * x + y * y + z * z);
        T term, dterm;
        d3_count_term(d, rcov_i + rcov_z[types[j]], term, dterm);
        T s = -(g_i + grad_cn[j]) * dterm / d;  // dd/dr_i = -v / d
        gx += s * x;
        gy += s * y;
        gz += s * z;
        d3_add_strain(s_local, s, x, y, z);
    }
    gx = warp_sum(gx);
    gy = warp_sum(gy);
    gz = warp_sum(gz);
    for (int c = 0; c < 6; c++) {
        s_local[c] = warp_sum(s_local[c]);
    }
    if (lane == 0) {
        grad[3 * i] += gx;
        grad[3 * i + 1] += gy;
        grad[3 * i + 2] += gz;
        for (int c = 0; c < 6; c++) {
            strain[6 * i + c] += s_local[c];
        }
    }
}

// totals[0] = energy, totals[1..7] = strain derivative (xx, yy, zz, xy, xz, yz), in f64, one block.
// The tail scales as 1 / V at fixed weights: dE_tail/deps = -E_tail on the diagonal.
template <typename T>
__global__ void d3_totals(const T* energy, const T* strain, int n, const T* tail_energy, double* totals) {
    __shared__ double partial[256][7];
    double local[7] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        local[0] += (double)energy[i];
        for (int c = 0; c < 6; c++) {
            local[1 + c] += (double)strain[6 * i + c];
        }
    }
    for (int c = 0; c < 7; c++) {
        partial[threadIdx.x][c] = local[c];
    }
    __syncthreads();
    if (threadIdx.x < 7) {
        double sum = 0.0;
        for (int t = 0; t < blockDim.x; t++) {
            sum += partial[t][threadIdx.x];
        }
        double tail = (double)*tail_energy;
        if (threadIdx.x == 0) {
            sum += tail;
        } else if (threadIdx.x <= 3) {
            sum -= tail;
        }
        totals[threadIdx.x] = sum;
    }
}

////////////////////////////////////////////////////////////////////////////////
// Adding the D3 contribution of system `system` to the wrapped model's outputs
////////////////////////////////////////////////////////////////////////////////

// energy block: values (rows, 1), samples (system)
template <typename In>
__global__ void d3_add_energy(In* values, const int* samples, int rows, int system, const double* totals, double factor) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows && samples[r] == system) {
        values[r] += (In)(totals[0] * factor);
    }
}

// positions gradient: values (rows, 3, 1), samples (sample, system, atom)
template <typename In, typename T>
__global__ void d3_add_positions(In* values, const int* samples, int rows, int system, const T* grad, double factor) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows && samples[3 * r + 1] == system) {
        int atom = samples[3 * r + 2];
        for (int c = 0; c < 3; c++) {
            values[3 * r + c] += (In)((double)grad[3 * atom + c] * factor);
        }
    }
}

// strain gradient: values (rows, 3, 3, 1), samples (sample) indexing the energy block's samples (system)
template <typename In>
__global__ void d3_add_strain_gradient(In* values, const int* samples, int rows, const int* energy_samples, int system, const double* totals, double factor) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows && energy_samples[samples[r]] == system) {
        const int index[9] = {1, 4, 5, 4, 2, 6, 5, 6, 3};
        for (int c = 0; c < 9; c++) {
            values[9 * r + c] += (In)(totals[index[c]] * factor);
        }
    }
}
