#include <catch.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <metatomic.hpp>
#include <metatensor.hpp>

using namespace metatensor;
using namespace metatomic;
using Catch::Matchers::Contains;

/// Labels with a single dimension `name`, containing the values `[0, count)`
static Labels range_labels(const std::string& name, size_t count) {
    auto values = std::vector<int32_t>(count);
    std::iota(values.begin(), values.end(), 0);
    auto array = DataArrayBase::to_mts_array(
        std::make_unique<SimpleDataArray<int32_t>>(std::vector<uintptr_t>{count, 1}, std::move(values))
    );
    return Labels({name}, std::move(array), assume_unique{});
}

/// A model with a zero energy, used to look at the DFT-D3 energy alone
class ZeroEnergy final: public BaseModel {
public:
    explicit ZeroEnergy(std::vector<ModelCapabilities::Device> devices = {ModelCapabilities::Device::CPU}):
        devices_(std::move(devices)) {}

    ModelCapabilities capabilities() const override {
        auto energy = Quantity::builder()
            .name("energy")
            .unit("eV")
            .sample_kind(SampleKind::System)
            .add_gradient(Gradients::Positions)
            .add_gradient(Gradients::Strain)
            .build();

        return ModelCapabilities::builder()
            .atomic_types({1, 6, 7, 8, 18})
            .interaction_range(0.0)
            .length_unit("Angstrom")
            .supported_devices(devices_)
            .dtype(ModelCapabilities::DType::Float64)
            .add_output(energy)
            .build();
    }

    ModelMetadata metadata() const override {
        return ModelMetadata::builder()
            .name("zero energy")
            .description("A model with zero energy")
            .add_reference("architecture", "zero: https://example.com")
            .build();
    }

    std::vector<PairListOptions> requested_pair_lists(const std::vector<Quantity>&) const override {
        return {};
    }

    std::vector<Quantity> requested_inputs(const std::vector<Quantity>&) const override {
        return {};
    }

    std::vector<TensorMap> execute_inner(
        const std::vector<System>& systems,
        std::optional<Labels> selected_atoms,
        const std::vector<Quantity>& requested_outputs,
        std::optional<int64_t> stream
    ) override {
        (void)selected_atoms;
        (void)stream;

        auto results = std::vector<TensorMap>();
        for (const auto& request: requested_outputs) {
            auto block = TensorBlock(
                std::make_unique<SimpleDataArray<double>>(std::vector<uintptr_t>{systems.size(), 1}),
                range_labels("system", systems.size()),
                {},
                Labels({"energy"}, {{0}})
            );

            for (auto gradient: request.gradients()) {
                if (gradient == Gradients::Positions) {
                    auto samples = std::vector<int32_t>();
                    for (size_t system = 0; system < systems.size(); system++) {
                        for (size_t atom = 0; atom < systems[system].size(); atom++) {
                            auto s = static_cast<int32_t>(system);
                            samples.insert(samples.end(), {s, s, static_cast<int32_t>(atom)});
                        }
                    }
                    auto n_samples = samples.size() / 3;
                    auto samples_array = DataArrayBase::to_mts_array(
                        std::make_unique<SimpleDataArray<int32_t>>(std::vector<uintptr_t>{n_samples, 3}, std::move(samples))
                    );
                    block.add_gradient("positions", TensorBlock(
                        std::make_unique<SimpleDataArray<double>>(std::vector<uintptr_t>{n_samples, 3, 1}),
                        Labels({"sample", "system", "atom"}, std::move(samples_array), assume_unique{}),
                        {Labels({"xyz"}, {{0}, {1}, {2}})},
                        Labels({"energy"}, {{0}})
                    ));
                } else if (gradient == Gradients::Strain) {
                    block.add_gradient("strain", TensorBlock(
                        std::make_unique<SimpleDataArray<double>>(std::vector<uintptr_t>{systems.size(), 3, 3, 1}),
                        range_labels("sample", systems.size()),
                        {Labels({"xyz_1"}, {{0}, {1}, {2}}), Labels({"xyz_2"}, {{0}, {1}, {2}})},
                        Labels({"energy"}, {{0}})
                    ));
                }
            }

            auto blocks = std::vector<TensorBlock>();
            blocks.emplace_back(std::move(block));
            results.emplace_back(Labels({"_"}, {{0}}), std::move(blocks));
        }
        return results;
    }

private:
    std::vector<ModelCapabilities::Device> devices_;
};

/// Load a `ZeroEnergy` model supporting the devices given by `load_from`
static mta_status_t load_zero_energy(const char* load_from, const char* options_json, mta_model_t* model) {
    (void)options_json;
    using Device = ModelCapabilities::Device;
    auto name = std::string(load_from);
    if (name == "zero-energy") {
        *model = BaseModel::to_mta_model(std::make_unique<ZeroEnergy>());
    } else if (name == "zero-energy-all-devices") {
        *model = BaseModel::to_mta_model(std::make_unique<ZeroEnergy>(std::vector<Device>{Device::Metal, Device::CUDA, Device::CPU}));
    } else if (name == "zero-energy-metal") {
        *model = BaseModel::to_mta_model(std::make_unique<ZeroEnergy>(std::vector<Device>{Device::Metal}));
    } else {
        return MTA_UNSUPPORTED_MODEL_ERROR;
    }
    return MTA_SUCCESS;
}

/// Brute-force pair list with the given `options`, for atoms at `positions`
/// in a `cell` (rows are the cell vectors, a zero row is a non-periodic
/// direction)
static TensorBlock brute_force_pairs(
    const std::vector<double>& positions,
    const std::vector<double>& cell,
    const PairListOptions& options
) {
    auto n_atoms = static_cast<int32_t>(positions.size() / 3);
    auto max_shift = [&](size_t abc) {
        auto periodic = cell[3 * abc] != 0.0 || cell[3 * abc + 1] != 0.0 || cell[3 * abc + 2] != 0.0;
        return periodic ? 5 : 0;
    };

    auto samples = std::vector<int32_t>();
    auto vectors = std::vector<double>();
    for (int32_t i = 0; i < n_atoms; i++) {
        for (int32_t j = options.full_list() ? 0 : i; j < n_atoms; j++) {
            for (int32_t a = -max_shift(0); a <= max_shift(0); a++) {
                for (int32_t b = -max_shift(1); b <= max_shift(1); b++) {
                    for (int32_t c = -max_shift(2); c <= max_shift(2); c++) {
                        auto shift = std::make_tuple(a, b, c);
                        if (i == j && (options.full_list() ? shift == std::make_tuple(0, 0, 0) : shift <= std::make_tuple(0, 0, 0))) {
                            continue;
                        }

                        auto d = std::array<double, 3>{};
                        for (size_t x = 0; x < 3; x++) {
                            d[x] = positions[3 * static_cast<size_t>(j) + x] - positions[3 * static_cast<size_t>(i) + x]
                                + a * cell[x] + b * cell[3 + x] + c * cell[6 + x];
                        }

                        if (std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) <= options.cutoff()) {
                            samples.insert(samples.end(), {i, j, a, b, c});
                            vectors.insert(vectors.end(), d.begin(), d.end());
                        }
                    }
                }
            }
        }
    }

    auto n_pairs = vectors.size() / 3;
    auto samples_array = DataArrayBase::to_mts_array(
        std::make_unique<SimpleDataArray<int32_t>>(std::vector<uintptr_t>{n_pairs, 5}, std::move(samples))
    );
    return TensorBlock(
        std::make_unique<SimpleDataArray<double>>(std::vector<uintptr_t>{n_pairs, 3, 1}, std::move(vectors)),
        Labels({"first_atom", "second_atom", "cell_shift_a", "cell_shift_b", "cell_shift_c"}, std::move(samples_array), assume_unique{}),
        {Labels({"xyz"}, {{0}, {1}, {2}})},
        Labels({"distance"}, {{0}})
    );
}

/// Build a system (in Angstrom) with all the pair lists `model` requests to
/// compute `outputs`
static System test_system(
    BaseModel& model,
    const std::vector<Quantity>& outputs,
    const std::vector<int32_t>& types,
    const std::vector<double>& positions,
    const std::vector<double>& cell
) {
    auto n_atoms = types.size();
    auto pbc = std::vector<uint8_t>(3);
    for (size_t abc = 0; abc < 3; abc++) {
        pbc[abc] = static_cast<uint8_t>(cell[3 * abc] != 0.0 || cell[3 * abc + 1] != 0.0 || cell[3 * abc + 2] != 0.0);
    }

    auto types_array = DataArrayBase::to_mts_array(
        std::make_unique<SimpleDataArray<int32_t>>(std::vector<uintptr_t>{n_atoms}, types)
    );
    auto positions_array = DataArrayBase::to_mts_array(
        std::make_unique<SimpleDataArray<double>>(std::vector<uintptr_t>{n_atoms, 3}, positions)
    );
    auto cell_array = DataArrayBase::to_mts_array(
        std::make_unique<SimpleDataArray<double>>(std::vector<uintptr_t>{3, 3}, cell)
    );
    auto pbc_array = DataArrayBase::to_mts_array(
        std::make_unique<SimpleDataArray<bool>>(std::vector<uintptr_t>{3}, std::move(pbc))
    );

    DLDevice cpu = {kDLCPU, 0};
    DLPackVersion version = {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
    auto system = System(
        "Angstrom",
        DLPackTensor(types_array.as_dlpack(cpu, nullptr, version)),
        DLPackTensor(positions_array.as_dlpack(cpu, nullptr, version)),
        DLPackTensor(cell_array.as_dlpack(cpu, nullptr, version)),
        DLPackTensor(pbc_array.as_dlpack(cpu, nullptr, version))
    );

    for (const auto& options: model.requested_pair_lists(outputs)) {
        system.add_pairs(options, brute_force_pairs(positions, cell, options));
    }

    return system;
}

/// Apply the strain to each row of `rows` (`n x 3`), as `r -> r (1 + strain)`
static std::vector<double> deform(std::vector<double> rows, const std::array<double, 9>& strain) {
    for (size_t i = 0; i < rows.size(); i += 3) {
        auto row = std::array<double, 3>{rows[i], rows[i + 1], rows[i + 2]};
        for (size_t xyz_2 = 0; xyz_2 < 3; xyz_2++) {
            for (size_t xyz_1 = 0; xyz_1 < 3; xyz_1++) {
                rows[i + xyz_2] += row[xyz_1] * strain[3 * xyz_1 + xyz_2];
            }
        }
    }
    return rows;
}

static Quantity energy_output(bool strain) {
    auto builder = Quantity::builder()
        .name("energy")
        .unit("eV")
        .sample_kind(SampleKind::System)
        .add_gradient(Gradients::Positions);
    if (strain) {
        builder.add_gradient(Gradients::Strain);
    }
    return builder.build();
}

/// Options for a PBE-D3(BJ) model wrapping `ZeroEnergy`
static nlohmann::json dftd3_options() {
    return {
        {"model", "zero-energy"},
        {"model_plugin", "test-zero-energy"},
        {"a1", "0.4289"},
        {"a2", "4.4407"},
        {"s8", "0.7875"},
    };
}

/// A test system in Angstrom, with its DFT-D3 energy and gradients in Hartree
/// and Bohr, as computed by the previous Rust implementation of DFT-D3
struct ReferenceSystem {
    std::vector<int32_t> types;
    std::vector<double> positions;
    std::vector<double> cell;

    double energy;
    std::vector<std::array<double, 3>> gradient;
    /// (xx, yy, zz, xy, xz, yz)
    std::array<double, 6> strain;
};

/// A water and a methane molecules, with the default cutoffs
static ReferenceSystem molecule() {
    return {
        {8, 1, 1, 6, 1, 1, 1, 1},
        {
            0.000, 0.000, 0.117, 0.000, 0.757, -0.469, 0.000, -0.757, -0.469,
            3.200, 0.100, 0.050, 3.830, 0.990, 0.050, 3.830, -0.790, 0.050,
            2.570, 0.100, 0.940, 2.570, 0.100, -0.840,
        },
        std::vector<double>(9, 0.0),
        -2.42360791511424863e-3,
        {
            {-1.61077060613183556e-4, -4.94334571878682055e-6, 3.57530048869551227e-7},
            {-1.04998734096814573e-4, 2.15002102253313861e-5, -1.65118389646309501e-5},
            {-1.03049372804433749e-4, -2.78017401081974658e-5, -1.59551153218096872e-5},
            {1.44605072794841270e-4, 4.27103819174346073e-6, 1.18800331433498113e-5},
            {4.24597720285021298e-5, 1.40252331274031313e-5, 2.34862498644420150e-6},
            {4.48042441318577688e-5, -1.26282603305158149e-5, 2.47191021945544994e-6},
            {6.80070904648046753e-5, 2.64263956646197523e-6, 3.68866306465516554e-5},
            {6.92489880944259804e-5, 2.93422504656015116e-6, -2.14777747582300454e-5},
        },
        {2.17262858986539114e-3, 1.17479876119739099e-4, 1.30048352852043115e-4, 6.30228766782837675e-5, 1.81563970661892128e-4, 5.06404795097357269e-6},
    };
}

/// Four atoms in a triclinic cell, with `cutoff=20`, `cn_cutoff=15` and the
/// tail
static ReferenceSystem periodic() {
    return {
        {6, 8, 1, 7},
        {0.10, 0.20, 0.30, 1.40, 0.90, 0.60, 2.60, 2.10, 1.90, 3.20, 3.40, 3.10},
        {5.0, 0.0, 0.0, 0.8, 4.6, 0.0, 0.3, 0.5, 4.8},
        -5.56998373904345114e-3,
        {
            {5.58163218585825942e-5, 8.62471006812768492e-5, -5.02474154167034882e-6},
            {-1.62917974950126300e-4, -3.20394723185828952e-5, 6.47492161252567763e-6},
            {4.49300449483840838e-5, 5.93155888080874758e-5, 7.76750474958943745e-5},
            {6.21716081431600282e-5, -1.13523217170781376e-4, -7.91252275667497177e-5},
        },
        {6.86468357458288724e-3, 7.52682268840325439e-3, 7.42589414427688877e-3, -3.95803199435509196e-4, -1.74049009152394432e-4, -4.30574435612397202e-4},
    };
}

/// Check the energy and gradients in `result` (in eV and Angstrom) against
/// `reference` (in Hartree and Bohr)
static void check_reference(TensorMap& result, const ReferenceSystem& reference, bool strain) {
    auto hartree_to_ev = unit_conversion_factor("hartree", "eV");
    auto angstrom_to_bohr = unit_conversion_factor("Angstrom", "bohr");
    auto approx = [](double value) { return Approx(value).epsilon(1e-10).margin(1e-15); };

    auto block = result.block_by_id(0);
    auto values = block.values<double>();
    CHECK(values(0, 0) == approx(reference.energy * hartree_to_ev));

    auto gradient = block.gradient("positions").values<double>();
    for (size_t atom = 0; atom < reference.gradient.size(); atom++) {
        for (size_t x = 0; x < 3; x++) {
            CHECK(gradient(atom, x, 0) == approx(reference.gradient[atom][x] * hartree_to_ev * angstrom_to_bohr));
        }
    }

    if (strain) {
        const auto INDEX = std::array<size_t, 9>{0, 3, 4, 3, 1, 5, 4, 5, 2};
        auto strain_gradient = block.gradient("strain").values<double>();
        for (size_t c = 0; c < 9; c++) {
            CHECK(strain_gradient(0, c / 3, c % 3, 0) == approx(reference.strain[INDEX[c]] * hartree_to_ev));
        }
    }
}

/// Energy computed by `model` for a single system
static double energy(
    BaseModel& model,
    const std::vector<int32_t>& types,
    const std::vector<double>& positions,
    const std::vector<double>& cell
) {
    auto outputs = std::vector<Quantity>{energy_output(false)};
    auto systems = std::vector<System>();
    systems.emplace_back(test_system(model, outputs, types, positions, cell));
    auto result = execute_model(model, systems, std::nullopt, outputs, true);
    auto block = result[0].block_by_id(0);
    auto values = block.values<double>();
    return values(0, 0);
}

TEST_CASE("DFT-D3 plugin") {
    static auto ZERO_ENERGY_PLUGIN = mta_plugin_t{MTA_ABI_VERSION, "test-zero-energy", load_zero_energy};
    mta_register_plugin(ZERO_ENERGY_PLUGIN);
    metatomic::load_plugin(LJ_PLUGIN_PATH);
    metatomic::load_plugin(DFTD3_PLUGIN_PATH);

    SECTION("molecule") {
        auto model = load_model("metatomic-dftd3-model", dftd3_options().dump());

        auto reference = molecule();
        auto outputs = std::vector<Quantity>{energy_output(false)};
        auto systems = std::vector<System>();
        systems.emplace_back(test_system(model, outputs, reference.types, reference.positions, reference.cell));

        auto results = execute_model(model, systems, std::nullopt, outputs, true);
        REQUIRE(results.size() == 1);
        check_reference(results[0], reference, false);
    }

    SECTION("periodic system with the tail") {
        auto options = dftd3_options();
        options["cutoff"] = "20.0";
        options["cn_cutoff"] = "15.0";
        options["tail"] = "true";
        auto model = load_model("metatomic-dftd3-model", options.dump());

        auto reference = periodic();
        const auto& types = reference.types;
        const auto& positions = reference.positions;
        const auto& cell = reference.cell;

        auto outputs = std::vector<Quantity>{energy_output(true)};
        auto systems = std::vector<System>();
        systems.emplace_back(test_system(model, outputs, types, positions, cell));

        auto results = execute_model(model, systems, std::nullopt, outputs, true);
        REQUIRE(results.size() == 1);
        check_reference(results[0], reference, true);

        // finite differences, with the same model
        auto block = results[0].block_by_id(0);
        auto step = 1e-4;

        auto forces = block.gradient("positions").values<double>();
        for (size_t x = 0; x < 3; x++) {
            auto plus = positions;
            auto minus = positions;
            plus[3 + x] += step;
            minus[3 + x] -= step;
            auto finite_difference = (energy(model, types, plus, cell) - energy(model, types, minus, cell)) / (2 * step);
            CHECK(forces(1, x, 0) == Approx(finite_difference).epsilon(1e-6));
        }

        auto strain = block.gradient("strain").values<double>();
        for (size_t c = 0; c < 9; c++) {
            auto deformation = std::array<double, 9>{};
            deformation[c] = step;
            auto plus = energy(model, types, deform(positions, deformation), deform(cell, deformation));
            deformation[c] = -step;
            auto minus = energy(model, types, deform(positions, deformation), deform(cell, deformation));
            CHECK(strain(0, c / 3, c % 3, 0) == Approx((plus - minus) / (2 * step)).epsilon(1e-6));
        }
    }

    SECTION("adds the dispersion to the wrapped model energy") {
        auto lj_options = nlohmann::json{
            {"sigma", "3.4"},
            {"epsilon", "0.0104"},
            {"cutoff", "8.0"},
            {"atomic_type", "18"},
            {"length_unit", "Angstrom"},
            {"energy_unit", "eV"},
        };
        auto lj = load_model("metatomic-lj-model", lj_options.dump(), "metatomic-lj-plugin");

        auto options = dftd3_options();
        options["model"] = "metatomic-lj-model";
        options["model_plugin"] = "metatomic-lj-plugin";
        options["model_options"] = lj_options.dump();
        auto lj_dftd3 = load_model("metatomic-dftd3-model", options.dump());
        auto dftd3 = load_model("metatomic-dftd3-model", dftd3_options().dump());

        auto argon = std::vector<int32_t>{18, 18, 18};
        auto positions = std::vector<double>{0.0, 0.0, 0.0, 3.8, 0.0, 0.0, 1.5, 3.4, 0.2};
        auto cell = std::vector<double>(9, 0.0);
        auto outputs = std::vector<Quantity>{energy_output(false)};

        auto compute = [&](BaseModel& model) {
            auto systems = std::vector<System>();
            systems.emplace_back(test_system(model, outputs, argon, positions, cell));
            auto results = execute_model(model, systems, std::nullopt, outputs, true);
            return std::move(results[0]);
        };

        auto lj_result = compute(lj);
        auto lj_dftd3_result = compute(lj_dftd3);
        auto dftd3_result = compute(dftd3);

        auto total = [](TensorMap& tensor) {
            auto block = tensor.block_by_id(0);
            auto values = block.values<double>();
            return values(0, 0);
        };
        CHECK(total(lj_dftd3_result) == Approx(total(lj_result) + total(dftd3_result)).epsilon(1e-12));

        auto gradient = [](TensorMap& tensor, size_t atom, size_t x) {
            auto block = tensor.block_by_id(0);
            auto values = block.gradient("positions").values<double>();
            return values(atom, x, 0);
        };
        for (size_t atom = 0; atom < 3; atom++) {
            for (size_t x = 0; x < 3; x++) {
                CHECK(gradient(lj_dftd3_result, atom, x) == Approx(
                    gradient(lj_result, atom, x) + gradient(dftd3_result, atom, x)
                ).epsilon(1e-12).margin(1e-15));
            }
        }
    }

    SECTION("capabilities and metadata") {
        auto model = load_model("metatomic-dftd3-model", dftd3_options().dump());

        auto capabilities = model.capabilities();
        auto inner = ZeroEnergy().capabilities();
        CHECK(capabilities.atomic_types() == inner.atomic_types());
        CHECK(capabilities.outputs() == inner.outputs());
        CHECK(capabilities.interaction_range() == Approx(50.0 / unit_conversion_factor("Angstrom", "bohr")));
        CHECK(capabilities.supported_devices() == std::vector<ModelCapabilities::Device>{ModelCapabilities::Device::CPU});

        // DFT-D3 keeps the devices of the wrapped model it can run on
        auto options = dftd3_options();
        options["model"] = "zero-energy-all-devices";
        auto all_devices = load_model("metatomic-dftd3-model", options.dump());
        CHECK(all_devices.capabilities().supported_devices() == std::vector<ModelCapabilities::Device>{
            ModelCapabilities::Device::CUDA,
            ModelCapabilities::Device::CPU,
        });

        auto metadata = model.metadata();
        CHECK(metadata.name() == "zero energy");
        CHECK(metadata.description() == "A model with zero energy Includes a DFT-D3(BJ) dispersion correction, with a 50 Bohr cutoff.");
        CHECK(metadata.references().architecture() == std::vector<std::string>{
            "zero: https://example.com",
            "DFT-D3: https://doi.org/10.1063/1.3382344",
            "Becke-Johnson damping: https://doi.org/10.1002/jcc.21759",
        });
        CHECK(metadata.references().implementation() == std::vector<std::string>{
            "simple-dftd3: https://doi.org/10.21105/joss.07169",
        });

        // DFT-D3 only needs a pair list when computing the energy
        CHECK(model.requested_pair_lists({}).empty());
        auto lists = model.requested_pair_lists({energy_output(false)});
        REQUIRE(lists.size() == 1);
        CHECK(lists[0].full_list());
        CHECK(lists[0].cutoff() == Approx(capabilities.interaction_range()));
    }

    SECTION("loading errors") {
        auto load = [](const nlohmann::json& options) {
            return load_model("metatomic-dftd3-model", options.dump(), "metatomic-dftd3-plugin");
        };

        auto options = dftd3_options();
        options.erase("a1");
        CHECK_THROWS_WITH(load(options), Contains("missing required DFT-D3 option 'a1'"));

        options = dftd3_options();
        options["unknown"] = "1";
        CHECK_THROWS_WITH(load(options), Contains("unknown DFT-D3 option: 'unknown'"));

        options = dftd3_options();
        options["a1"] = "0,4";
        CHECK_THROWS_WITH(load(options), Contains("DFT-D3 option 'a1' must be a finite number, got '0,4'"));

        options = dftd3_options();
        options["tail"] = "yes";
        CHECK_THROWS_WITH(load(options), Contains("DFT-D3 option 'tail' must be 'true' or 'false', got 'yes'"));

        options = dftd3_options();
        options["cn_cutoff"] = "-1";
        CHECK_THROWS_WITH(load(options), Contains("DFT-D3 options 'cutoff' and 'cn_cutoff' must be positive"));

        options = dftd3_options();
        options["precision"] = "fp32";
        CHECK_THROWS_WITH(load(options), Contains("DFT-D3 option 'precision' must be 'mixed' or 'fp64', got 'fp32'"));

        options = dftd3_options();
        options["model"] = "zero-energy-metal";
        CHECK_THROWS_WITH(load(options), Contains("DFT-D3 runs on CPU and CUDA, but the wrapped model supports neither of them"));

        // the atomic types of the wrapped model must be atomic numbers
        options = dftd3_options();
        options["model"] = "metatomic-lj-model";
        options["model_plugin"] = "metatomic-lj-plugin";
        options["model_options"] = nlohmann::json{
            {"sigma", "1.0"}, {"epsilon", "1.0"}, {"cutoff", "3.0"}, {"atomic_type", "0"},
            {"length_unit", "Angstrom"}, {"energy_unit", "eV"},
        }.dump();
        CHECK_THROWS_WITH(load(options), Contains("DFT-D3 needs atomic numbers as atomic types, and has parameters for 1 to 103, got 0"));

        // errors when loading the wrapped model are forwarded
        options = dftd3_options();
        options["model_plugin"] = "not-a-plugin";
        CHECK_THROWS_WITH(load(options), Contains("no plugin named 'not-a-plugin' is registered"));
    }
}
