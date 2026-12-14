#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <metatomic.hpp>

#include "./cuda.hpp"
#include "./tables.hpp"

/// Options of the DFT-D3 plugin, all given as strings to `mta_load_model`
struct Dftd3Options {
    explicit Dftd3Options(const std::map<std::string, std::string>& options);

    /// `load_from` of the wrapped model
    std::string model;
    /// plugin loading the wrapped model, or `std::nullopt` to try all of them
    std::optional<std::string> model_plugin;
    /// options of the wrapped model, as a JSON object with string values
    std::string model_options;

    /// Becke-Johnson damping parameters, `a2` in Bohr
    double a1;
    double a2;
    double s6;
    double s8;
    /// two-body cutoff, in Bohr
    double cutoff;
    /// coordination number cutoff, in Bohr
    double cn_cutoff;
    /// add the analytic energy beyond `cutoff`, for periodic systems
    bool tail;
    /// compute in double (`"precision": "fp64"`) instead of float
    /// (`"precision": "mixed"`) on CUDA devices. The CPU implementation always
    /// computes in double, and system totals are always summed in double.
    bool fp64;
};

/// A model adding the DFT-D3(BJ) dispersion energy and its gradients (forces,
/// virial) to the `energy` output of another model.
///
/// DFT-D3 needs one full pair list, requested from the engine, and the atomic
/// types of the wrapped model must be atomic numbers. It runs on CPU and CUDA
/// devices.
class DFTD3 final: public metatomic::BaseModel {
public:
    DFTD3(Dftd3Options options, metatomic::ExternalModel inner);
    ~DFTD3() override;

    DFTD3(const DFTD3&) = delete;
    DFTD3& operator=(const DFTD3&) = delete;
    DFTD3(DFTD3&&) = delete;
    DFTD3& operator=(DFTD3&&) = delete;

    metatomic::ModelCapabilities capabilities() const override {
        return capabilities_;
    }

    metatomic::ModelMetadata metadata() const override;

    std::vector<metatomic::PairListOptions> requested_pair_lists(
        const std::vector<metatomic::Quantity>& requested_outputs
    ) const override;

    std::vector<metatomic::Quantity> requested_inputs(
        const std::vector<metatomic::Quantity>& requested_outputs
    ) const override {
        return inner_.requested_inputs(requested_outputs);
    }

    std::vector<metatensor::TensorMap> execute_inner(
        const std::vector<metatomic::System>& systems,
        std::optional<metatensor::Labels> selected_atoms,
        const std::vector<metatomic::Quantity>& requested_outputs,
        std::optional<int64_t> stream
    ) override;

private:
    /// The tables for the atomic numbers present in a system, in any order and
    /// with duplicates
    std::shared_ptr<const dftd3::ElementTables> element_tables(std::vector<int32_t> atomic_numbers);

    /// Add the DFT-D3 energy and requested gradients to `energy` on CPU,
    /// converting energies from Hartree with `energy_factor`
    template <typename T>
    void add_dftd3(
        const std::vector<metatomic::System>& systems,
        metatensor::TensorMap& energy,
        const metatomic::Quantity& request,
        double energy_factor
    );

    /// Same as `add_dftd3`, for systems on a CUDA device. This is implemented
    /// in `cuda.cpp`.
    void add_dftd3_cuda(
        const std::vector<metatomic::System>& systems,
        metatensor::TensorMap& energy,
        const metatomic::Quantity& request,
        double energy_factor,
        std::optional<int64_t> stream
    );

    /// `In` is the floating point type of the systems, `T` the one DFT-D3
    /// computes in
    template <typename In, typename T>
    void add_dftd3_cuda(
        const std::vector<metatomic::System>& systems,
        metatensor::TensorMap& energy,
        const metatomic::Quantity& request,
        double energy_factor,
        std::optional<int64_t> stream
    );

    /// Compute DFT-D3 for one system on `device`, with the kernels running on
    /// `stream` (a `cudaStream_t`). `types`, `samples` and `vectors` are the
    /// device arrays of the system and its pair list (vectors in the model's
    /// length unit), `volume` is the cell volume in Bohr^3 (only used with the
    /// tail). This is implemented in `cuda.cpp`.
    template <typename In, typename T>
    dftd3::DeviceSystemD3<T> compute_system_cuda(
        int32_t device,
        CUstream_st* stream,
        int n_atoms,
        const int* types,
        const int* samples,
        const In* vectors,
        long long n_pairs,
        double volume
    );

    /// The covalent radii by atomic number on a CUDA device, in the floating
    /// point type DFT-D3 computes in
    std::shared_ptr<const dftd3::DeviceArray> device_radii(int32_t device);
    /// The tables for the atomic numbers present in a system on a CUDA device,
    /// in the floating point type DFT-D3 computes in
    std::shared_ptr<const dftd3::DeviceTables> device_tables(int32_t device, const std::vector<int32_t>& atomic_numbers);

    Dftd3Options options_;
    metatomic::ExternalModel inner_;
    metatomic::ModelCapabilities capabilities_;
    /// conversion factor from the model's length unit to Bohr
    double length_to_bohr_;
    /// the full pair list DFT-D3 requests, in the model's length unit
    metatomic::PairListOptions pairs_;

    /// reduced tables for each set of atomic numbers seen so far
    std::mutex element_tables_mutex_;
    std::map<std::vector<int32_t>, std::shared_ptr<const dftd3::ElementTables>> element_tables_;

    /// covalent radii and reduced tables on each CUDA device
    std::mutex device_tables_mutex_;
    std::map<int32_t, std::shared_ptr<const dftd3::DeviceArray>> device_radii_;
    std::map<std::pair<int32_t, std::vector<int32_t>>, std::shared_ptr<const dftd3::DeviceTables>> device_tables_;
};
