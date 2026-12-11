#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <locale>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <metatomic.hpp>

#include "./cpu.hpp"
#include "./dftd3.hpp"

//============================================================================//
//                              DFT-D3 options                                //
//============================================================================//

/// Locale-independent parse of a decimal floating-point string (`.` separator).
static double parse_double(const std::string& value, const std::string& name) {
    // std::stod follows LC_NUMERIC; "1.0" then fails on a comma-decimal locale.
    std::istringstream in(value);
    in.imbue(std::locale::classic());
    double result = 0.0;
    in >> std::noskipws >> result;
    if (!in || in.get() != std::char_traits<char>::eof() || !std::isfinite(result)) {
        throw metatomic::Error("DFT-D3 option '" + name + "' must be a finite number, got '" + value + "'");
    }
    return result;
}

Dftd3Options::Dftd3Options(const std::map<std::string, std::string>& options) {
    const std::set<std::string> REQUIRED_KEYS = {"model", "a1", "a2", "s8"};
    const std::set<std::string> OPTIONAL_KEYS = {
        "model_plugin", "model_options", "s6", "cutoff", "cn_cutoff", "tail", "precision",
    };

    for (const auto& item: options) {
        if (REQUIRED_KEYS.count(item.first) == 0 && OPTIONAL_KEYS.count(item.first) == 0) {
            throw metatomic::Error("unknown DFT-D3 option: '" + item.first + "'");
        }
    }

    for (const auto& key: REQUIRED_KEYS) {
        if (options.count(key) == 0) {
            throw metatomic::Error(
                "missing required DFT-D3 option '" + key + "': 'model', 'a1', "
                "'a2', and 's8' must all be provided"
            );
        }
    }

    auto get = [&](const std::string& key, const std::string& default_value) {
        auto it = options.find(key);
        return it == options.end() ? default_value : it->second;
    };

    this->model = options.at("model");
    if (options.count("model_plugin") != 0) {
        this->model_plugin = options.at("model_plugin");
    }
    this->model_options = get("model_options", "{}");

    this->a1 = parse_double(options.at("a1"), "a1");
    this->a2 = parse_double(options.at("a2"), "a2");
    this->s8 = parse_double(options.at("s8"), "s8");
    this->s6 = parse_double(get("s6", "1.0"), "s6");

    this->cutoff = parse_double(get("cutoff", "50.0"), "cutoff");
    this->cn_cutoff = parse_double(get("cn_cutoff", "25.0"), "cn_cutoff");
    if (this->cutoff <= 0.0 || this->cn_cutoff <= 0.0) {
        throw metatomic::Error("DFT-D3 options 'cutoff' and 'cn_cutoff' must be positive");
    }

    auto tail = get("tail", "false");
    if (tail == "true") {
        this->tail = true;
    } else if (tail == "false") {
        this->tail = false;
    } else {
        throw metatomic::Error("DFT-D3 option 'tail' must be 'true' or 'false', got '" + tail + "'");
    }

    auto precision = get("precision", "mixed");
    if (precision == "mixed") {
        this->fp64 = false;
    } else if (precision == "fp64") {
        this->fp64 = true;
    } else {
        throw metatomic::Error("DFT-D3 option 'precision' must be 'mixed' or 'fp64', got '" + precision + "'");
    }
}

//============================================================================//
//                          Accessing arrays data                             //
//============================================================================//

namespace {

/// Read access to a CPU array given through DLPack
template <typename T>
metatensor::DLPackArray<T> cpu_array(metatomic::DLPackTensor tensor, const char* name) {
    if (tensor->dl_tensor.device.device_type != kDLCPU) {
        throw metatomic::Error(std::string("DFT-D3: the systems' ") + name + " are not on CPU, but their positions are");
    }
    return metatensor::DLPackArray<T>(tensor.release());
}

/// Write access to the CPU values of a block, through DLPack
template <typename T>
class WritableValues {
public:
    explicit WritableValues(metatensor::TensorBlock& block) {
        auto array = block.mts_array();
        managed_ = array.as_dlpack({kDLCPU, 0}, nullptr, {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION});
        const auto& tensor = managed_->dl_tensor;

        if (tensor.device.device_type != kDLCPU) {
            this->release();
            throw metatomic::Error("DFT-D3: the model outputs are not on CPU, but the systems are");
        }

        if (tensor.dtype.code != kDLFloat || tensor.dtype.bits != 8 * sizeof(T) || tensor.dtype.lanes != 1) {
            this->release();
            throw metatomic::Error("DFT-D3: the model outputs do not have the same dtype as the systems");
        }

        if (!is_writable(managed_)) {
            this->release();
            throw metatomic::Error("DFT-D3: the model outputs can not be modified in place");
        }

        data_ = reinterpret_cast<T*>(static_cast<char*>(tensor.data) + tensor.byte_offset);
        shape_.assign(tensor.shape, tensor.shape + tensor.ndim);
        if (tensor.strides != nullptr) {
            strides_.assign(tensor.strides, tensor.strides + tensor.ndim);
        } else {
            strides_.resize(static_cast<size_t>(tensor.ndim));
            int64_t stride = 1;
            for (auto dim = tensor.ndim - 1; dim >= 0; dim--) {
                strides_[static_cast<size_t>(dim)] = stride;
                stride *= tensor.shape[dim];
            }
        }
    }

    ~WritableValues() {
        this->release();
    }

    WritableValues(const WritableValues&) = delete;
    WritableValues& operator=(const WritableValues&) = delete;
    WritableValues(WritableValues&&) = delete;
    WritableValues& operator=(WritableValues&&) = delete;

    /// Whether writing to `managed` changes the original array
    static bool is_writable(const DLManagedTensorVersioned* managed) {
        return (managed->flags & (DLPACK_FLAG_BITMASK_READ_ONLY | DLPACK_FLAG_BITMASK_IS_COPIED)) == 0;
    }

    const std::vector<int64_t>& shape() const {
        return shape_;
    }

    template <typename... Index>
    T& operator()(Index... index) {
        static_assert(sizeof...(Index) > 0, "missing index");
        auto indexes = std::array<int64_t, sizeof...(Index)>{static_cast<int64_t>(index)...};
        int64_t offset = 0;
        for (size_t dim = 0; dim < indexes.size(); dim++) {
            offset += indexes[dim] * strides_[dim];
        }
        return data_[offset];
    }

private:
    void release() {
        if (managed_ != nullptr && managed_->deleter != nullptr) {
            managed_->deleter(managed_);
        }
        managed_ = nullptr;
    }

    DLManagedTensorVersioned* managed_ = nullptr;
    T* data_ = nullptr;
    std::vector<int64_t> shape_;
    std::vector<int64_t> strides_;
};

/// Whether the values of `block` can be modified in place, on the device they
/// are stored on
bool block_is_writable(metatensor::TensorBlock& block) {
    auto array = block.mts_array();
    auto* managed = array.as_dlpack(array.device(), nullptr, {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION});
    auto writable = WritableValues<double>::is_writable(managed);
    if (managed->deleter != nullptr) {
        managed->deleter(managed);
    }
    return writable;
}

/// Whether the values and gradients of all blocks in `tensor` can be modified
/// in place
bool tensor_is_writable(metatensor::TensorMap& tensor) {
    for (uintptr_t i = 0; i < tensor.keys().count(); i++) {
        auto block = tensor.block_by_id(i);
        if (!block_is_writable(block)) {
            return false;
        }
        for (const auto& parameter: block.gradients_list()) {
            auto gradient = block.gradient(parameter);
            if (!block_is_writable(gradient)) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

//============================================================================//
//                              DFT-D3 model                                  //
//============================================================================//

static const char* DFTD3_REFERENCE = "DFT-D3: https://doi.org/10.1063/1.3382344";
static const char* BJ_DAMPING_REFERENCE = "Becke-Johnson damping: https://doi.org/10.1002/jcc.21759";
static const char* TABLES_REFERENCE = "simple-dftd3: https://doi.org/10.21105/joss.07169";

DFTD3::DFTD3(Dftd3Options options, metatomic::ExternalModel inner):
    options_(std::move(options)),
    inner_(std::move(inner)),
    capabilities_(inner_.capabilities()),
    length_to_bohr_(metatomic::unit_conversion_factor(capabilities_.length_unit(), "bohr")),
    pairs_(metatomic::PairListOptions::builder()
        .cutoff(std::max(options_.cutoff, options_.cn_cutoff) / length_to_bohr_)
        .full_list(true)
        .strict(false)
        .add_request("DFT-D3")
        .build())
{
    // check that DFT-D3 has parameters for all the atomic types of the model
    dftd3::ElementTables(capabilities_.atomic_types());

    auto has_energy = std::any_of(
        capabilities_.outputs().begin(),
        capabilities_.outputs().end(),
        [](const metatomic::Quantity& output) {
            return output.name() == "energy" && output.sample_kind() == metatomic::SampleKind::System;
        }
    );
    if (!has_energy) {
        throw metatomic::Error("DFT-D3 needs a model with a per-system 'energy' output");
    }

    // keep the devices of the wrapped model DFT-D3 can run on, in the same
    // order of preference
    auto devices = std::vector<metatomic::ModelCapabilities::Device>();
    for (auto device: capabilities_.supported_devices()) {
        if (device == metatomic::ModelCapabilities::Device::CPU || device == metatomic::ModelCapabilities::Device::CUDA) {
            devices.push_back(device);
        }
    }
    if (devices.empty()) {
        throw metatomic::Error("DFT-D3 runs on CPU and CUDA, but the wrapped model supports neither of them");
    }
    capabilities_.set_supported_devices(devices);

    capabilities_.set_interaction_range(std::max(capabilities_.interaction_range(), pairs_.cutoff()));
}

DFTD3::~DFTD3() = default;

metatomic::ModelMetadata DFTD3::metadata() const {
    auto metadata = inner_.metadata();

    auto references = metadata.references();
    auto add_unique = [](const std::vector<std::string>& existing, const std::string& reference) {
        return std::find(existing.begin(), existing.end(), reference) == existing.end();
    };
    for (const auto* reference: {DFTD3_REFERENCE, BJ_DAMPING_REFERENCE}) {
        if (add_unique(references.architecture(), reference)) {
            references.add_architecture(reference);
        }
    }
    if (add_unique(references.implementation(), TABLES_REFERENCE)) {
        references.add_implementation(TABLES_REFERENCE);
    }
    metadata.set_references(std::move(references));

    auto cutoff = std::ostringstream();
    cutoff.imbue(std::locale::classic());
    cutoff << options_.cutoff;
    auto d3_description = "Includes a DFT-D3(BJ) dispersion correction, with a " + cutoff.str() + " Bohr cutoff.";
    if (metadata.description().empty()) {
        metadata.set_description(d3_description);
    } else {
        metadata.set_description(metadata.description() + " " + d3_description);
    }

    return metadata;
}

std::vector<metatomic::PairListOptions> DFTD3::requested_pair_lists(
    const std::vector<metatomic::Quantity>& requested_outputs
) const {
    auto lists = inner_.requested_pair_lists(requested_outputs);
    auto energy_requested = std::any_of(
        requested_outputs.begin(),
        requested_outputs.end(),
        [](const metatomic::Quantity& output) { return output.name() == "energy"; }
    );
    if (energy_requested) {
        lists.push_back(pairs_);
    }
    return lists;
}

std::shared_ptr<const dftd3::ElementTables> DFTD3::element_tables(const std::vector<int32_t>& atomic_numbers) {
    auto guard = std::lock_guard<std::mutex>(element_tables_mutex_);
    auto it = element_tables_.find(atomic_numbers);
    if (it != element_tables_.end()) {
        return it->second;
    }

    auto tables = std::make_shared<const dftd3::ElementTables>(atomic_numbers);
    element_tables_.emplace(atomic_numbers, tables);
    return tables;
}

std::vector<metatensor::TensorMap> DFTD3::execute_inner(
    const std::vector<metatomic::System>& systems,
    std::optional<metatensor::Labels> selected_atoms,
    const std::vector<metatomic::Quantity>& requested_outputs,
    std::optional<int64_t> stream
) {
    auto outputs = inner_.execute_inner(systems, selected_atoms, requested_outputs, stream);
    if (systems.empty()) {
        return outputs;
    }

    for (size_t index = 0; index < requested_outputs.size() && index < outputs.size(); index++) {
        const auto& request = requested_outputs[index];
        if (request.name() != "energy") {
            continue;
        }

        if (request.sample_kind() != metatomic::SampleKind::System || selected_atoms.has_value()) {
            throw metatomic::Error(
                "DFT-D3: only per-system energies without selected_atoms are supported for now"
            );
        }

        // the outputs of execute_inner are in the units declared by the model
        auto energy_unit = std::string();
        for (const auto& output: capabilities_.outputs()) {
            if (output.name() == "energy" && output.sample_kind() == metatomic::SampleKind::System) {
                energy_unit = output.unit();
            }
        }
        auto energy_factor = metatomic::unit_conversion_factor("hartree", energy_unit);

        auto& energy = outputs[index];
        if (!tensor_is_writable(energy)) {
            energy = energy.clone();
        }

        auto positions = systems[0].positions();
        if (positions->dl_tensor.device.device_type == kDLCUDA) {
            this->add_dftd3_cuda(systems, energy, request, energy_factor, stream);
            continue;
        } else if (positions->dl_tensor.device.device_type != kDLCPU) {
            throw metatomic::Error("DFT-D3 only runs on CPU and CUDA devices");
        }

        auto dtype_bits = positions->dl_tensor.dtype.bits;
        if (dtype_bits == 64) {
            this->add_dftd3<double>(systems, energy, request, energy_factor);
        } else if (dtype_bits == 32) {
            this->add_dftd3<float>(systems, energy, request, energy_factor);
        } else {
            throw metatomic::Error("DFT-D3: unsupported dtype for the systems");
        }
    }

    return outputs;
}

template <typename T>
void DFTD3::add_dftd3(
    const std::vector<metatomic::System>& systems,
    metatensor::TensorMap& energy,
    const metatomic::Quantity& request,
    double energy_factor
) {
    auto results = std::vector<dftd3::SystemD3>();
    results.reserve(systems.size());
    for (const auto& system: systems) {
        auto types = cpu_array<int32_t>(system.types(), "types");
        auto n_atoms = types.shape()[0];

        auto atomic_numbers = std::vector<int32_t>(n_atoms);
        for (size_t i = 0; i < n_atoms; i++) {
            atomic_numbers[i] = types(i);
        }
        std::sort(atomic_numbers.begin(), atomic_numbers.end());
        atomic_numbers.erase(std::unique(atomic_numbers.begin(), atomic_numbers.end()), atomic_numbers.end());
        auto tables = this->element_tables(atomic_numbers);

        auto element = std::vector<size_t>(n_atoms);
        for (size_t i = 0; i < n_atoms; i++) {
            element[i] = static_cast<size_t>(tables->lookup[static_cast<size_t>(types(i))]);
        }

        auto volume = 0.0;
        if (options_.tail) {
            auto cell = cpu_array<T>(system.cell(), "cell");
            auto pbc = cpu_array<bool>(system.pbc(), "pbc");
            if (!pbc(0) || !pbc(1) || !pbc(2)) {
                throw metatomic::Error("DFT-D3: the tail needs fully periodic systems");
            }
            auto c = [&](size_t i, size_t j) { return static_cast<double>(cell(i, j)); };
            auto determinant = c(0, 0) * (c(1, 1) * c(2, 2) - c(1, 2) * c(2, 1))
                - c(0, 1) * (c(1, 0) * c(2, 2) - c(1, 2) * c(2, 0))
                + c(0, 2) * (c(1, 0) * c(2, 1) - c(1, 1) * c(2, 0));
            volume = std::abs(determinant) * std::pow(length_to_bohr_, 3);
        }

        auto pair_block = system.pairs(pairs_);
        auto vectors = pair_block.values<T>();
        auto samples = pair_block.samples().values();
        auto n_pairs = vectors.shape()[0];

        auto pairs = std::vector<dftd3::Pair>();
        pairs.reserve(n_pairs);
        for (size_t p = 0; p < n_pairs; p++) {
            auto pair = dftd3::Pair();
            pair.first = samples(p, 0);
            pair.second = samples(p, 1);
            for (size_t x = 0; x < 3; x++) {
                pair.vector[x] = static_cast<double>(vectors(p, x, 0)) * length_to_bohr_;
            }
            pair.distance = std::sqrt(
                pair.vector[0] * pair.vector[0] + pair.vector[1] * pair.vector[1] + pair.vector[2] * pair.vector[2]
            );
            if (pair.distance > 0.0) {
                pairs.push_back(pair);
            }
        }

        results.emplace_back(dftd3::compute_cpu(*tables, options_, element, pairs, volume));
    }

    auto block = energy.block_by_id(0);
    auto energy_samples = block.samples().values();
    auto energy_rows = energy_samples.shape()[0];
    auto system_of_row = [&](size_t row) { return static_cast<size_t>(energy_samples(row, 0)); };

    {
        auto values = WritableValues<T>(block);
        for (size_t row = 0; row < energy_rows; row++) {
            values(row, 0) += static_cast<T>(results[system_of_row(row)].energy * energy_factor);
        }
    }

    const auto& gradients = request.gradients();
    auto requested = [&](metatomic::Gradients gradient) {
        return std::find(gradients.begin(), gradients.end(), gradient) != gradients.end();
    };

    if (requested(metatomic::Gradients::Positions)) {
        // gradients with respect to positions in the model's length unit
        auto positions_factor = energy_factor * length_to_bohr_;
        auto gradient = block.gradient("positions");
        auto samples = gradient.samples().values();
        auto values = WritableValues<T>(gradient);
        for (size_t row = 0; row < samples.shape()[0]; row++) {
            auto system = static_cast<size_t>(samples(row, 1));
            auto atom = static_cast<size_t>(samples(row, 2));
            for (size_t x = 0; x < 3; x++) {
                values(row, x, 0) += static_cast<T>(results[system].gradient[3 * atom + x] * positions_factor);
            }
        }
    }

    if (requested(metatomic::Gradients::Strain)) {
        // (xx, yy, zz, xy, xz, yz) -> row-major 3x3
        const auto INDEX = std::array<size_t, 9>{0, 3, 4, 3, 1, 5, 4, 5, 2};
        auto gradient = block.gradient("strain");
        auto samples = gradient.samples().values();
        auto values = WritableValues<T>(gradient);
        for (size_t row = 0; row < samples.shape()[0]; row++) {
            const auto& strain = results[system_of_row(static_cast<size_t>(samples(row, 0)))].strain;
            for (size_t c = 0; c < 9; c++) {
                values(row, c / 3, c % 3, 0) += static_cast<T>(strain[INDEX[c]] * energy_factor);
            }
        }
    }
}

//============================================================================//
//                             Plugin registration                            //
//============================================================================//

/// Plugin entry point.
static std::unique_ptr<metatomic::BaseModel> load_model(
    const std::string& load_from,
    const std::map<std::string, std::string>& options
) {
    if (load_from != "metatomic-dftd3-model") {
        // not the model this plugin can load
        return nullptr;
    }

    auto dftd3_options = Dftd3Options(options);
    auto inner = metatomic::load_model(
        dftd3_options.model,
        dftd3_options.model_options,
        dftd3_options.model_plugin
    );
    return std::make_unique<DFTD3>(std::move(dftd3_options), std::move(inner));
}

MTA_REGISTER_CXX_PLUGIN("metatomic-dftd3-plugin", load_model);
