// DFT-D3(BJ) on CUDA devices. The kernels in `kernels.cu` are compiled at
// runtime with NVRTC through gpu-lite, which also loads the CUDA libraries at
// runtime, so the plugin does not need CUDA when it is built.
//
// Everything stays on the device: the only host synchronizations for each
// system read whether the pair list is sorted by first atom and which elements
// are present, plus the cell and pbc when using the tail. The engine's pair
// list is read once, by `d3_cn`, which writes a compact copy for the other
// kernels.

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gpulite/gpulite.hpp>

#include <metatomic.hpp>

#include "./cuda.hpp"
#include "./dftd3.hpp"
#include "./kernels.cuh"

static const unsigned char KERNELS_CUH[] = {
#include "kernels.cuh.inc"
};

static const unsigned char KERNELS_CU[] = {
#include "kernels.cu.inc"
};

using namespace dftd3;

namespace {

/// Number of threads per block for kernels working on one item per thread
constexpr unsigned THREADS = 256;

/// Source of the kernels given to NVRTC: the declarations, then the
/// definitions
const char* kernels_source() {
    static const auto SOURCE = std::string(reinterpret_cast<const char*>(KERNELS_CUH), sizeof(KERNELS_CUH))
        + "\n" + std::string(reinterpret_cast<const char*>(KERNELS_CU), sizeof(KERNELS_CU));
    return SOURCE.c_str();
}

template <typename T> const char* type_name();
template <> const char* type_name<float>() { return "float"; }
template <> const char* type_name<double>() { return "double"; }

/// Get the kernel `name` (including the template arguments) on `device`,
/// compiling it on first use. `Function` is the type of the kernel, used to
/// check the arguments of the launches.
template <typename Function>
gpulite::CachedKernel<Function>* kernel(int32_t device, const std::string& name) {
    auto& factory = gpulite::KernelFactory::instance(device);
    return factory.create<Function>(name, kernels_source(), "dftd3-kernels.cu", {"-std=c++17"});
}

template <typename T>
std::string template_name(const char* name) {
    return std::string(name) + "<" + type_name<T>() + ">";
}

template <typename In, typename T>
std::string template_name(const char* name) {
    return std::string(name) + "<" + type_name<In>() + ", " + type_name<T>() + ">";
}

/// Launch configuration with one thread per item, for `count` items
gpulite::LaunchConfig per_item(size_t count, cudaStream_t stream) {
    auto config = gpulite::LaunchConfig();
    config.gridDim = dim3(static_cast<unsigned>(std::max<size_t>((count + THREADS - 1) / THREADS, 1)));
    config.blockDim = dim3(THREADS);
    config.stream = stream;
    return config;
}

/// Launch configuration with one warp per atom, for `n_atoms` atoms
gpulite::LaunchConfig per_row(size_t n_atoms, cudaStream_t stream) {
    auto config = gpulite::LaunchConfig();
    auto blocks = (n_atoms + DFTD3_ROWS_PER_BLOCK - 1) / DFTD3_ROWS_PER_BLOCK;
    config.gridDim = dim3(static_cast<unsigned>(std::max<size_t>(blocks, 1)));
    config.blockDim = dim3(DFTD3_ROWS_PER_BLOCK * 32);
    config.stream = stream;
    return config;
}

/// Launch configuration with a single block of `threads` threads
gpulite::LaunchConfig single_block(unsigned threads, cudaStream_t stream) {
    auto config = gpulite::LaunchConfig();
    config.gridDim = dim3(1);
    config.blockDim = dim3(threads);
    config.stream = stream;
    return config;
}

/// Set the current device to `device` while this guard is alive. The CUDA
/// runtime allocates memory on the current device, and resolves the default
/// streams to the ones of the current device.
class DeviceGuard {
public:
    explicit DeviceGuard(int32_t device) {
        GPULITE_CUDART_CALL(cudaGetDevice(&previous_));
        if (previous_ != device) {
            GPULITE_CUDART_CALL(cudaSetDevice(device));
        } else {
            previous_ = -1;
        }
    }

    ~DeviceGuard() {
        if (previous_ >= 0) {
            // ignore errors, we can not throw from a destructor
            gpulite::CUDART::instance().cudaSetDevice(previous_);
        }
    }

    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
    DeviceGuard(DeviceGuard&&) = delete;
    DeviceGuard& operator=(DeviceGuard&&) = delete;

private:
    int32_t previous_ = -1;
};

/// Temporary memory on the current device for `count` values of type `T`,
/// allocated and freed in stream order
template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer(size_t count, cudaStream_t stream, bool zeroed = true): stream_(stream) {
        // always allocate something, to give valid pointers to the kernels
        auto bytes = sizeof(T) * std::max<size_t>(count, 1);
        GPULITE_CUDART_CALL(cudaMallocAsync(reinterpret_cast<void**>(&data_), bytes, stream));
        if (zeroed) {
            GPULITE_CUDART_CALL(cudaMemsetAsync(data_, 0, bytes, stream));
        }
    }

    ~DeviceBuffer() {
        if (data_ != nullptr) {
            // ignore errors, we can not throw from a destructor
            gpulite::CUDART::instance().cudaFreeAsync(data_, stream_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    DeviceBuffer(DeviceBuffer&& other) noexcept: stream_(other.stream_), data_(other.data_) {
        other.data_ = nullptr;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            this->~DeviceBuffer();
            stream_ = other.stream_;
            data_ = other.data_;
            other.data_ = nullptr;
        }
        return *this;
    }

    T* data() const {
        return data_;
    }

private:
    cudaStream_t stream_;
    T* data_ = nullptr;
};

template <typename T>
DLDataType dlpack_dtype() {
    return {kDLFloat, static_cast<uint8_t>(8 * sizeof(T)), 1};
}

template <>
DLDataType dlpack_dtype<int32_t>() {
    return {kDLInt, 32, 1};
}

template <>
DLDataType dlpack_dtype<bool>() {
    return {kDLBool, 8, 1};
}

/// A contiguous DLPack tensor on a CUDA device, kept alive (and the data it
/// points to) as long as this view
class DeviceView {
public:
    /// Take ownership of `tensor`, and check that it is a contiguous array of
    /// `T` on `device`
    template <typename T>
    static DeviceView create(DLManagedTensorVersioned* tensor, DLDevice device, const std::string& name) {
        auto view = DeviceView(tensor);
        const auto& dl_tensor = tensor->dl_tensor;
        if (dl_tensor.device.device_type != device.device_type || dl_tensor.device.device_id != device.device_id) {
            throw metatomic::Error("DFT-D3: the " + name + " are not on the same device as the systems' positions");
        }

        auto dtype = dlpack_dtype<T>();
        if (dl_tensor.dtype.code != dtype.code || dl_tensor.dtype.bits != dtype.bits || dl_tensor.dtype.lanes != dtype.lanes) {
            throw metatomic::Error("DFT-D3: the " + name + " do not have the expected dtype");
        }

        if (dl_tensor.strides != nullptr) {
            int64_t expected = 1;
            for (auto dim = dl_tensor.ndim - 1; dim >= 0; dim--) {
                if (dl_tensor.shape[dim] > 1 && dl_tensor.strides[dim] != expected) {
                    throw metatomic::Error("DFT-D3: the " + name + " must be contiguous on CUDA devices");
                }
                expected *= dl_tensor.shape[dim];
            }
        }

        return view;
    }

    ~DeviceView() {
        if (tensor_ != nullptr && tensor_->deleter != nullptr) {
            tensor_->deleter(tensor_);
        }
    }

    DeviceView(const DeviceView&) = delete;
    DeviceView& operator=(const DeviceView&) = delete;
    DeviceView& operator=(DeviceView&&) = delete;

    DeviceView(DeviceView&& other) noexcept: tensor_(other.tensor_) {
        other.tensor_ = nullptr;
    }

    template <typename T>
    T* data() const {
        const auto& dl_tensor = tensor_->dl_tensor;
        return reinterpret_cast<T*>(static_cast<char*>(dl_tensor.data) + dl_tensor.byte_offset);
    }

    int64_t shape(int32_t dim) const {
        return tensor_->dl_tensor.shape[dim];
    }

    /// Whether writing to this view changes the original array
    bool writable() const {
        return (tensor_->flags & (DLPACK_FLAG_BITMASK_READ_ONLY | DLPACK_FLAG_BITMASK_IS_COPIED)) == 0;
    }

private:
    explicit DeviceView(DLManagedTensorVersioned* tensor): tensor_(tensor) {}

    DLManagedTensorVersioned* tensor_;
};

/// DFT-D3 contribution of one system, on the device
template <typename T>
struct DeviceSystemD3 {
    /// dE/dr in Hartree/Bohr, `(n_atoms, 3)`
    DeviceBuffer<T> gradient;
    /// energy, then dE/d(strain) as (xx, yy, zz, xy, xz, yz), in Hartree
    DeviceBuffer<double> totals;
};

/// Everything the computation of one system needs, besides the system itself
template <typename T>
struct DeviceContext {
    int32_t device;
    cudaStream_t stream;
    const Dftd3Options& options;
    /// covalent radii by atomic number
    const T* rcov_z;
    /// conversion factor from the model's length unit to Bohr
    double length_to_bohr;
};

/// Rows of an unsorted pair list, by counting sort: (rowptr, perm)
std::pair<DeviceBuffer<int>, DeviceBuffer<int>> sorted_rows(
    int32_t device,
    cudaStream_t stream,
    const int* samples,
    i64 n_pairs,
    int n_atoms
) {
    // the order inside a row is not reproducible, since the sort uses atomics
    auto rowptr = DeviceBuffer<int>(static_cast<size_t>(n_atoms) + 1, stream);
    auto cursor = DeviceBuffer<int>(static_cast<size_t>(n_atoms), stream);
    auto perm = DeviceBuffer<int>(static_cast<size_t>(n_pairs), stream, false);

    kernel<decltype(d3_count)>(device, "d3_count")->launch(
        per_item(static_cast<size_t>(n_pairs), stream), samples, n_pairs, rowptr.data()
    );
    kernel<decltype(d3_scan)>(device, "d3_scan")->launch(
        single_block(1024, stream), rowptr.data(), n_atoms
    );
    kernel<decltype(d3_fill)>(device, "d3_fill")->launch(
        per_item(static_cast<size_t>(n_pairs), stream), samples, n_pairs,
        static_cast<const int*>(rowptr.data()), cursor.data(), perm.data()
    );

    return {std::move(rowptr), std::move(perm)};
}

/// Compute DFT-D3 for one system. `types`, `samples` and `vectors` are the
/// device arrays of the system and its pair list (vectors in the model's
/// length unit), `volume` is the cell volume in Bohr^3 (only used with the
/// tail). `device_tables` gives the tables for the atomic numbers present in
/// the system.
template <typename In, typename T, typename GetTables>
DeviceSystemD3<T> compute_system(
    const DeviceContext<T>& context,
    GetTables&& device_tables,
    int n_atoms,
    const int* types,
    const int* samples,
    const In* vectors,
    i64 n_pairs,
    double volume
) {
    auto device = context.device;
    auto stream = context.stream;
    const auto& options = context.options;
    auto n = static_cast<size_t>(n_atoms);

    auto scale = static_cast<T>(context.length_to_bohr);
    auto cn_cutoff = static_cast<T>(options.cn_cutoff);
    auto cutoff = static_cast<T>(options.cutoff);

    // rows by binary search, for a list sorted by first atom (`d3_cn` checks
    // that it is)
    auto rowptr = DeviceBuffer<int>(n + 1, stream);
    kernel<decltype(d3_rows_search)>(device, "d3_rows_search")->launch(
        per_item(n + 1, stream), samples, n_pairs, n_atoms, rowptr.data()
    );

    // flags[0]: the list is not sorted by first atom, flags[1 + Z]: atomic
    // number Z is present
    auto flags = DeviceBuffer<int>(2 + DFTD3_MAX_Z, stream);
    kernel<decltype(d3_present)>(device, "d3_present")->launch(
        per_item(n, stream), types, n_atoms, flags.data()
    );

    // CN and the compact rows, read once from the engine's list. `entries` is
    // not initialized: d3_cn writes every entry the other kernels read
    auto cn = DeviceBuffer<T>(n, stream);
    auto entries = DeviceBuffer<D3Entry<T>>(static_cast<size_t>(n_pairs), stream, false);
    auto counts = DeviceBuffer<int>(2 * n, stream);
    auto* cn_kernel = kernel<decltype(d3_cn<In, T>)>(device, template_name<In, T>("d3_cn"));
    cn_kernel->launch(
        per_row(n, stream), static_cast<const int*>(rowptr.data()), static_cast<const int*>(nullptr),
        samples, vectors, n_atoms, types, context.rcov_z, scale, cn_cutoff, cutoff,
        cn.data(), entries.data(), counts.data(), flags.data()
    );

    auto host_flags = std::vector<int>(2 + DFTD3_MAX_Z);
    GPULITE_CUDART_CALL(cudaMemcpyAsync(
        host_flags.data(), flags.data(), sizeof(int) * host_flags.size(), cudaMemcpyDeviceToHost, stream
    ));
    GPULITE_CUDART_CALL(cudaStreamSynchronize(stream));

    if (host_flags[0] != 0) {
        auto sorted = sorted_rows(device, stream, samples, n_pairs, n_atoms);
        rowptr = std::move(sorted.first);
        auto ignored = DeviceBuffer<int>(1, stream);
        cn_kernel->launch(
            per_row(n, stream), static_cast<const int*>(rowptr.data()), static_cast<const int*>(sorted.second.data()),
            samples, vectors, n_atoms, types, context.rcov_z, scale, cn_cutoff, cutoff,
            cn.data(), entries.data(), counts.data(), ignored.data()
        );
    }

    auto present = std::vector<int32_t>();
    for (int32_t z = 1; z <= DFTD3_MAX_Z; z++) {
        if (host_flags[static_cast<size_t>(1 + z)] != 0) {
            present.push_back(z);
        }
    }
    auto tables = device_tables(present);
    auto n_elements = static_cast<int>(tables->n_elements);
    auto lookup = static_cast<const int*>(tables->lookup->data());
    auto r4r2 = static_cast<const T*>(tables->r4r2->data());
    auto cn_ref = static_cast<const T*>(tables->cn_ref->data());
    auto c6 = static_cast<const T*>(tables->c6->data());

    auto element = DeviceBuffer<int>(n, stream);
    kernel<decltype(d3_elements)>(device, "d3_elements")->launch(
        per_item(n, stream), types, n_atoms, lookup, element.data()
    );

    auto mp = static_cast<size_t>(DFTD3_MP);
    auto w = DeviceBuffer<T>(n * mp, stream);
    auto dw = DeviceBuffer<T>(n * mp, stream);
    auto a = DeviceBuffer<T>(n * tables->n_elements * mp, stream);
    kernel<decltype(d3_prep<T>)>(device, template_name<T>("d3_prep"))->launch(
        per_item(n, stream), static_cast<const T*>(cn.data()), static_cast<const int*>(element.data()),
        cn_ref, c6, n_atoms, n_elements, w.data(), dw.data(), a.data()
    );

    auto tail_dw = DeviceBuffer<T>(tables->n_elements * mp, stream);
    auto tail_energy = DeviceBuffer<T>(1, stream);
    if (options.tail) {
        // a single block of 1024 threads, with n_elements * MP <= 103 * 8
        // columns
        auto pi = std::acos(-1.0);
        auto k6 = static_cast<T>(2.0 * pi / (3.0 * volume * std::pow(options.cutoff, 3)) * options.s6);
        auto k8 = static_cast<T>(2.0 * pi / (5.0 * volume * std::pow(options.cutoff, 5)) * options.s8);
        kernel<decltype(d3_tail<T>)>(device, template_name<T>("d3_tail"))->launch(
            single_block(1024, stream), static_cast<const T*>(w.data()), static_cast<const int*>(element.data()),
            c6, r4r2, n_atoms, n_elements, k6, k8, tail_dw.data(), tail_energy.data()
        );
    }

    auto energy = DeviceBuffer<T>(n, stream);
    auto gradient = DeviceBuffer<T>(3 * n, stream);
    auto strain = DeviceBuffer<T>(6 * n, stream);
    auto grad_cn = DeviceBuffer<T>(n, stream);

    // the pass with the larger cutoff reads both segments of the compact rows
    auto pair_whole = options.cutoff >= options.cn_cutoff;
    auto cn_whole = options.cn_cutoff >= options.cutoff;
    kernel<decltype(d3_pair_terms<T>)>(device, template_name<T>("d3_pair_terms"))->launch(
        per_row(n, stream), static_cast<const int*>(rowptr.data()), static_cast<const int*>(counts.data()),
        static_cast<const D3Entry<T>*>(entries.data()), pair_whole, n_atoms,
        static_cast<const int*>(element.data()), static_cast<const T*>(w.data()), static_cast<const T*>(dw.data()),
        static_cast<const T*>(a.data()), static_cast<const T*>(tail_dw.data()), r4r2, n_elements,
        static_cast<T>(options.a1), static_cast<T>(options.a2), static_cast<T>(options.s6), static_cast<T>(options.s8),
        energy.data(), gradient.data(), strain.data(), grad_cn.data()
    );
    kernel<decltype(d3_cn_backward<T>)>(device, template_name<T>("d3_cn_backward"))->launch(
        per_row(n, stream), static_cast<const int*>(rowptr.data()), static_cast<const int*>(counts.data()),
        static_cast<const D3Entry<T>*>(entries.data()), cn_whole, n_atoms, types, context.rcov_z,
        static_cast<const T*>(grad_cn.data()), gradient.data(), strain.data()
    );

    auto totals = DeviceBuffer<double>(7, stream);
    kernel<decltype(d3_totals<T>)>(device, template_name<T>("d3_totals"))->launch(
        single_block(256, stream), static_cast<const T*>(energy.data()), static_cast<const T*>(strain.data()),
        n_atoms, static_cast<const T*>(tail_energy.data()), totals.data()
    );

    return {std::move(gradient), std::move(totals)};
}

/// Copy `count` values from the device to the host, synchronizing `stream`
template <typename T>
std::vector<T> to_host(const T* data, size_t count, cudaStream_t stream) {
    auto host = std::vector<T>(count);
    GPULITE_CUDART_CALL(cudaMemcpyAsync(host.data(), data, sizeof(T) * count, cudaMemcpyDeviceToHost, stream));
    GPULITE_CUDART_CALL(cudaStreamSynchronize(stream));
    return host;
}

template <typename T>
std::unique_ptr<DeviceArray> to_device(int32_t device, const std::vector<T>& values) {
    return std::make_unique<DeviceArray>(device, values.data(), sizeof(T) * values.size());
}

template <typename T>
std::vector<T> convert(const std::vector<double>& values) {
    return std::vector<T>(values.begin(), values.end());
}

} // namespace

//============================================================================//
//                           Tables on the devices                            //
//============================================================================//

DeviceArray::DeviceArray(int32_t device, const void* host, size_t bytes): device_(device) {
    auto guard = DeviceGuard(device);
    GPULITE_CUDART_CALL(cudaMalloc(&data_, std::max<size_t>(bytes, 1)));
    if (bytes != 0) {
        GPULITE_CUDART_CALL(cudaMemcpy(data_, host, bytes, cudaMemcpyHostToDevice));
    }
}

DeviceArray::~DeviceArray() {
    // ignore errors, we can not throw from a destructor. `cudaFree` waits for
    // all the work using this memory to finish.
    auto& cudart = gpulite::CUDART::instance();
    int32_t previous = -1;
    if (cudart.cudaGetDevice(&previous) == cudaSuccess && previous != device_) {
        cudart.cudaSetDevice(device_);
        cudart.cudaFree(data_);
        cudart.cudaSetDevice(previous);
    } else {
        cudart.cudaFree(data_);
    }
}

std::shared_ptr<const DeviceArray> DFTD3::device_radii(int32_t device) {
    auto guard = std::lock_guard<std::mutex>(device_tables_mutex_);
    auto it = device_radii_.find(device);
    if (it != device_radii_.end()) {
        return it->second;
    }

    auto radii = dftd3::covalent_radii();
    auto array = std::shared_ptr<const DeviceArray>(
        options_.fp64 ? to_device(device, radii) : to_device(device, convert<float>(radii))
    );
    device_radii_.emplace(device, array);
    return array;
}

std::shared_ptr<const DeviceTables> DFTD3::device_tables(int32_t device, const std::vector<int32_t>& atomic_numbers) {
    auto host = this->element_tables(atomic_numbers);

    auto guard = std::lock_guard<std::mutex>(device_tables_mutex_);
    auto key = std::make_pair(device, atomic_numbers);
    auto it = device_tables_.find(key);
    if (it != device_tables_.end()) {
        return it->second;
    }

    auto tables = std::make_shared<DeviceTables>();
    tables->n_elements = host->n_elements;
    tables->lookup = to_device(device, host->lookup);
    if (options_.fp64) {
        tables->r4r2 = to_device(device, host->r4r2);
        tables->cn_ref = to_device(device, host->cn_ref);
        tables->c6 = to_device(device, host->c6);
    } else {
        tables->r4r2 = to_device(device, convert<float>(host->r4r2));
        tables->cn_ref = to_device(device, convert<float>(host->cn_ref));
        tables->c6 = to_device(device, convert<float>(host->c6));
    }

    device_tables_.emplace(key, tables);
    return tables;
}

//============================================================================//
//                          DFT-D3 on CUDA devices                            //
//============================================================================//

void DFTD3::add_dftd3_cuda(
    const std::vector<metatomic::System>& systems,
    metatensor::TensorMap& energy,
    const metatomic::Quantity& request,
    double energy_factor,
    std::optional<int64_t> stream
) {
    if (!gpulite::CUDART::loaded() || !gpulite::CUDADriver::loaded() || !gpulite::NVRTC::loaded()) {
        throw metatomic::Error(
            "DFT-D3 could not load the CUDA libraries (libcudart, libcuda and libnvrtc) "
            "needed to run on CUDA devices"
        );
    }

    auto dtype_bits = systems[0].positions()->dl_tensor.dtype.bits;
    if (dtype_bits == 64 && options_.fp64) {
        this->add_dftd3_cuda<double, double>(systems, energy, request, energy_factor, stream);
    } else if (dtype_bits == 64) {
        this->add_dftd3_cuda<double, float>(systems, energy, request, energy_factor, stream);
    } else if (dtype_bits == 32 && options_.fp64) {
        this->add_dftd3_cuda<float, double>(systems, energy, request, energy_factor, stream);
    } else if (dtype_bits == 32) {
        this->add_dftd3_cuda<float, float>(systems, energy, request, energy_factor, stream);
    } else {
        throw metatomic::Error("DFT-D3: unsupported dtype for the systems");
    }
}

template <typename In, typename T>
void DFTD3::add_dftd3_cuda(
    const std::vector<metatomic::System>& systems,
    metatensor::TensorMap& energy,
    const metatomic::Quantity& request,
    double energy_factor,
    std::optional<int64_t> stream
) {
    auto device = systems[0].positions()->dl_tensor.device;
    auto device_id = device.device_id;
    auto device_guard = DeviceGuard(device_id);

    // metatomic streams use the same values as the CUDA runtime: 1 for the
    // legacy default stream, 2 for the per-thread default stream, and the
    // `cudaStream_t` otherwise. Without a stream, all the work is done on the
    // legacy default stream, and finished before returning.
    auto cuda_stream = stream.has_value() ? reinterpret_cast<cudaStream_t>(static_cast<intptr_t>(*stream)) : nullptr;
    // the stream is given when accessing the values of blocks, but not of
    // labels: like metatomic-core, labels values are accessed without a stream,
    // which some array implementations (e.g. labels created from Python) do not
    // support
    const int64_t* stream_ptr = stream.has_value() ? &stream.value() : nullptr;
    auto version = DLPackVersion{DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};

    auto radii = this->device_radii(device_id);
    auto context = DeviceContext<T>{
        device_id,
        cuda_stream,
        options_,
        static_cast<const T*>(radii->data()),
        length_to_bohr_,
    };

    // the arrays used by the kernels, kept alive until they finish
    auto keep_alive = std::vector<DeviceView>();
    auto results = std::vector<DeviceSystemD3<T>>();
    results.reserve(systems.size());
    for (const auto& system: systems) {
        auto n_atoms = system.size();
        if (n_atoms > static_cast<size_t>(INT_MAX)) {
            throw metatomic::Error("DFT-D3: too many atoms for the CUDA implementation");
        }

        auto types = DeviceView::create<int32_t>(system.types().release(), device, "systems' types");

        auto volume = 0.0;
        if (options_.tail) {
            auto cell_view = DeviceView::create<In>(system.cell().release(), device, "systems' cell");
            auto pbc_view = DeviceView::create<bool>(system.pbc().release(), device, "systems' pbc");
            auto pbc = to_host(reinterpret_cast<const uint8_t*>(pbc_view.template data<bool>()), 3, cuda_stream);
            if (!pbc[0] || !pbc[1] || !pbc[2]) {
                throw metatomic::Error("DFT-D3: the tail needs fully periodic systems");
            }
            auto cell = to_host(cell_view.template data<In>(), 9, cuda_stream);
            auto c = [&](size_t i, size_t j) { return static_cast<double>(cell[3 * i + j]); };
            auto determinant = c(0, 0) * (c(1, 1) * c(2, 2) - c(1, 2) * c(2, 1))
                - c(0, 1) * (c(1, 0) * c(2, 2) - c(1, 2) * c(2, 0))
                + c(0, 2) * (c(1, 0) * c(2, 1) - c(1, 1) * c(2, 0));
            volume = std::abs(determinant) * std::pow(length_to_bohr_, 3);
        }

        auto pair_block = system.pairs(pairs_);
        auto pair_samples = pair_block.samples();
        auto pair_samples_array = pair_samples.mts_array();
        auto samples = DeviceView::create<int32_t>(
            pair_samples_array.as_dlpack(device, nullptr, version), device, "pair list samples"
        );
        auto pair_values_array = pair_block.mts_array();
        auto vectors = DeviceView::create<In>(
            pair_values_array.as_dlpack(device, stream_ptr, version), device, "pair list vectors"
        );
        auto n_pairs = static_cast<i64>(vectors.shape(0));

        results.emplace_back(compute_system<In, T>(
            context,
            [&](const std::vector<int32_t>& atomic_numbers) { return this->device_tables(device_id, atomic_numbers); },
            static_cast<int>(n_atoms),
            types.template data<int>(),
            samples.template data<int>(),
            vectors.template data<In>(),
            n_pairs,
            volume
        ));

        keep_alive.push_back(std::move(types));
        keep_alive.push_back(std::move(samples));
        keep_alive.push_back(std::move(vectors));
    }

    auto block = energy.block_by_id(0);
    auto energy_samples_labels = block.samples();
    auto energy_samples_array = energy_samples_labels.mts_array();
    auto energy_samples = DeviceView::create<int32_t>(
        energy_samples_array.as_dlpack(device, nullptr, version), device, "energy samples"
    );
    auto energy_values_array = block.mts_array();
    auto energy_values = DeviceView::create<In>(
        energy_values_array.as_dlpack(device, stream_ptr, version), device, "energy values"
    );
    if (!energy_values.writable()) {
        throw metatomic::Error("DFT-D3: the model outputs can not be modified in place");
    }
    auto energy_rows = static_cast<int>(energy_samples.shape(0));

    const auto& gradients = request.gradients();
    auto requested = [&](metatomic::Gradients gradient) {
        return std::find(gradients.begin(), gradients.end(), gradient) != gradients.end();
    };

    auto add_energy = kernel<decltype(d3_add_energy<In>)>(device_id, template_name<In>("d3_add_energy"));
    for (size_t system = 0; system < results.size(); system++) {
        add_energy->launch(
            per_item(static_cast<size_t>(energy_rows), cuda_stream), energy_values.template data<In>(),
            static_cast<const int*>(energy_samples.template data<int>()), energy_rows, static_cast<int>(system),
            static_cast<const double*>(results[system].totals.data()), energy_factor
        );
    }

    if (requested(metatomic::Gradients::Positions)) {
        // gradients with respect to positions in the model's length unit
        auto positions_factor = energy_factor * length_to_bohr_;
        auto gradient = block.gradient("positions");
        auto gradient_samples_labels = gradient.samples();
        auto gradient_samples_array = gradient_samples_labels.mts_array();
        auto gradient_samples = DeviceView::create<int32_t>(
            gradient_samples_array.as_dlpack(device, nullptr, version), device, "positions gradient samples"
        );
        auto gradient_values_array = gradient.mts_array();
        auto gradient_values = DeviceView::create<In>(
            gradient_values_array.as_dlpack(device, stream_ptr, version), device, "positions gradient values"
        );
        if (!gradient_values.writable()) {
            throw metatomic::Error("DFT-D3: the model outputs can not be modified in place");
        }
        auto rows = static_cast<int>(gradient_samples.shape(0));

        auto add_positions = kernel<decltype(d3_add_positions<In, T>)>(
            device_id, template_name<In, T>("d3_add_positions")
        );
        for (size_t system = 0; system < results.size(); system++) {
            add_positions->launch(
                per_item(static_cast<size_t>(rows), cuda_stream), gradient_values.template data<In>(),
                static_cast<const int*>(gradient_samples.template data<int>()), rows, static_cast<int>(system),
                static_cast<const T*>(results[system].gradient.data()), positions_factor
            );
        }

        keep_alive.push_back(std::move(gradient_samples));
        keep_alive.push_back(std::move(gradient_values));
    }

    if (requested(metatomic::Gradients::Strain)) {
        auto gradient = block.gradient("strain");
        auto gradient_samples_labels = gradient.samples();
        auto gradient_samples_array = gradient_samples_labels.mts_array();
        auto gradient_samples = DeviceView::create<int32_t>(
            gradient_samples_array.as_dlpack(device, nullptr, version), device, "strain gradient samples"
        );
        auto gradient_values_array = gradient.mts_array();
        auto gradient_values = DeviceView::create<In>(
            gradient_values_array.as_dlpack(device, stream_ptr, version), device, "strain gradient values"
        );
        if (!gradient_values.writable()) {
            throw metatomic::Error("DFT-D3: the model outputs can not be modified in place");
        }
        auto rows = static_cast<int>(gradient_samples.shape(0));

        auto add_strain = kernel<decltype(d3_add_strain_gradient<In>)>(
            device_id, template_name<In>("d3_add_strain_gradient")
        );
        for (size_t system = 0; system < results.size(); system++) {
            add_strain->launch(
                per_item(static_cast<size_t>(rows), cuda_stream), gradient_values.template data<In>(),
                static_cast<const int*>(gradient_samples.template data<int>()), rows,
                static_cast<const int*>(energy_samples.template data<int>()), static_cast<int>(system),
                static_cast<const double*>(results[system].totals.data()), energy_factor
            );
        }

        keep_alive.push_back(std::move(gradient_samples));
        keep_alive.push_back(std::move(gradient_values));
    }

    // wait for the kernels before releasing the arrays they use
    GPULITE_CUDART_CALL(cudaStreamSynchronize(cuda_stream));
}
