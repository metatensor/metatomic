#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <metatomic.hpp>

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
};

/// A model adding the DFT-D3(BJ) dispersion energy and its gradients (forces,
/// virial) to the `energy` output of another model.
///
/// DFT-D3 needs one full pair list, requested from the engine, and the atomic
/// types of the wrapped model must be atomic numbers.
class DFTD3 final: public metatomic::BaseModel {
public:
    DFTD3(Dftd3Options options, metatomic::ExternalModel inner);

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
    /// The tables for the atomic numbers present in a system
    std::shared_ptr<const dftd3::ElementTables> element_tables(const std::vector<int32_t>& atomic_numbers);

    /// Add the DFT-D3 energy and requested gradients to `energy`, in
    /// `energy_unit`
    template <typename T>
    void add_dftd3(
        const std::vector<metatomic::System>& systems,
        metatensor::TensorMap& energy,
        const metatomic::Quantity& request,
        double energy_factor
    );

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
};
