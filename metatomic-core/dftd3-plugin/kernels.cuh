// Declarations of the DFT-D3(BJ) CUDA kernels.
//
// This file is included by the host code (`cuda.cpp`), where gpu-lite uses
// the declarations to check the kernel arguments at compile time, and is put in
// front of `kernels.cu` when compiling the kernels at runtime with NVRTC.
//
// Two floating point types are used: `In` is the one of the systems and model
// outputs, and `T` the one DFT-D3 computes in. Per-atom sums use `T`, system
// totals use double.
#ifndef DFTD3_KERNELS_CUH
#define DFTD3_KERNELS_CUH

typedef long long i64;

/// Number of reference coordination numbers per element after padding
#define DFTD3_MP 8
/// DFT-D3 has parameters for atomic numbers 1 to 103
#define DFTD3_MAX_Z 103
/// Number of atoms (one warp each) per block in the kernels working on pair
/// list rows
#define DFTD3_ROWS_PER_BLOCK 4

/// Compact pair list entry: 16 bytes in float, 32 in double, read with vector
/// loads
template <typename T>
struct alignas(4 * sizeof(T)) D3Entry {
    T x, y, z;
    int j;
};

/*============================================================================*/
/*       Rows of the pair list, from the samples (first_atom, second_atom, ...) */
/*============================================================================*/

/// atomic number -> element index in the tables of the system
__global__ void d3_elements(const int* types, int n, const int* lookup, int* element);

/// flags[1 + Z] = 1 for the atomic numbers Z present in the system
__global__ void d3_present(const int* types, int n, int* flags);

/// Rows of a pair list taken as sorted by first atom, by binary search
__global__ void d3_rows_search(const int* samples, i64 n_pairs, int n, int* rowptr);

/// Counting sort for unsorted pair lists: d3_count, then d3_scan, then d3_fill
__global__ void d3_count(const int* samples, i64 n_pairs, int* rowptr);
__global__ void d3_scan(int* rowptr, int n);
__global__ void d3_fill(const int* samples, i64 n_pairs, const int* rowptr, int* cursor, int* perm);

/*============================================================================*/
/*                                  Physics                                   */
/*============================================================================*/

/// Coordination numbers, and the compact copy of the pair list rows
template <typename In, typename T>
__global__ void d3_cn(
    const int* rowptr, const int* perm, const int* samples, const In* vectors, int n,
    const int* types, const T* rcov_z, T scale, T cn_cutoff, T pair_cutoff,
    T* cn, D3Entry<T>* entries, int* counts, int* flags
);

/// Gaussian weights over the reference CNs, their derivative and projections
/// of the C6 table
template <typename T>
__global__ void d3_prep(
    const T* cn, const int* element, const T* cn_ref, const T* c6, int n, int n_elements,
    T* w, T* dw, T* a
);

/// Analytic tail beyond the pair cutoff, one block of 1024 threads
template <typename T>
__global__ void d3_tail(
    const T* w, const int* element, const T* c6, const T* r4r2, int n, int n_elements, T k6, T k8,
    T* t, T* energy
);

/// Two-body energy, gradients at fixed CN, and dE/dCN
template <typename T>
__global__ void d3_pair_terms(
    const int* rowptr, const int* counts, const D3Entry<T>* entries, bool whole, int n,
    const int* element, const T* w, const T* dw, const T* a, const T* tail_dw, const T* r4r2, int n_elements,
    T a1, T a2, T s6, T s8,
    T* energy, T* grad, T* strain, T* grad_cn
);

/// Chain rule through the coordination numbers
template <typename T>
__global__ void d3_cn_backward(
    const int* rowptr, const int* counts, const D3Entry<T>* entries, bool whole, int n,
    const int* types, const T* rcov_z, const T* grad_cn, T* grad, T* strain
);

/// System energy and strain derivative in double, one block of 256 threads
template <typename T>
__global__ void d3_totals(const T* energy, const T* strain, int n, const T* tail_energy, double* totals);

/*============================================================================*/
/*                  Adding DFT-D3 to the wrapped model outputs                */
/*============================================================================*/

template <typename In>
__global__ void d3_add_energy(In* values, const int* samples, int rows, int system, const double* totals, double factor);

template <typename In, typename T>
__global__ void d3_add_positions(In* values, const int* samples, int rows, int system, const T* grad, double factor);

template <typename In>
__global__ void d3_add_strain_gradient(
    In* values, const int* samples, int rows, const int* energy_samples, int system, const double* totals, double factor
);

#endif
