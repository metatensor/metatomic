// .. _cxx-tutorial-engine:
//
// Loading and running an external model
// =====================================
//
// This tutorial is for developers of simulation engines. It shows how a C++
// engine can load a metatomic model from a plugin at runtime, run it on an
// atomic configuration, and get back the energy and forces. We use the
// Lennard-Jones plugin distributed with metatomic, but the same code works
// with any other plugin and model.

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>

#include <metatensor.hpp>
#include <metatomic.hpp>

// %%
//
// Creating DLPack tensors
// -----------------------
//
// Metatomic takes the atomic data as `DLPack`_ tensors. Here we create them
// from a ``std::vector`` with metatensor's ``SimpleDataArray``. This copies the
// data, the :ref:`C tutorial <c-tutorial-create-system>` shows how to create
// DLPack tensors pointing directly to the engine's own memory instead. Engines
// storing their data in Kokkos views can use ``metatensor::KokkosDataArray``
// from ``metatensor/kokkos.hpp``, which wraps a view without copying it,
// including on GPUs.
//
// .. _DLPack: https://dmlc.github.io/dlpack/latest/

template <typename T>
metatomic::DLPackTensor to_dlpack(
    std::vector<uintptr_t> shape,
    std::vector<typename metatensor::SimpleDataArray<T>::storage_t> data
) {
    auto array = metatensor::DataArrayBase::to_mts_array(
        std::make_unique<metatensor::SimpleDataArray<T>>(
            std::move(shape),
            std::move(data)
        )
    );

    auto device = DLDevice{kDLCPU, 0};
    auto version = DLPackVersion{DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};

    return metatomic::DLPackTensor(array.as_dlpack(device, nullptr, version));
}

// %%

int main() {

// %%
//
// Loading the plugin
// ------------------
//
// :cpp:func:`metatomic::load_plugin` opens a shared library and registers the
// plugin it contains. A real engine would get the path to the plugin from its
// input file. Here, ``LJ_PLUGIN_PATH`` is a string set by the build system of
// this example. Engines do not need to load the plugins distributed with
// metatomic (for Python, TorchScript and legacy models), since
// :cpp:func:`metatomic::load_model` loads them automatically (see
// :ref:`plugin-autoload`).

metatomic::load_plugin(LJ_PLUGIN_PATH);

// %%
//
// Loading the model
// -----------------
//
// :cpp:func:`metatomic::load_model` asks the registered plugins to load a
// model. The first argument says where to load the model from, which is
// usually a file path. The Lennard-Jones plugin recognizes the name
// ``"metatomic-lj-model"``. The second argument is a JSON object with options
// for the plugin, where all values are strings. Here we use parameters for
// argon, with energies in kJ/mol and distances in Angstrom.

auto options = R"({
    "sigma": "3.405",
    "epsilon": "0.997",
    "cutoff": "7.0",
    "atomic_type": "18",
    "length_unit": "Angstrom",
    "energy_unit": "kJ/mol"
})";

auto model = metatomic::load_model("metatomic-lj-model", options);

// %%
//
// Inspecting the model
// --------------------
//
// The :cpp:class:`metatomic::ModelMetadata` describes the model for humans,
// with its name, authors, and references to cite. Engines should show it to
// their users.

std::cout << model.metadata().print() << std::endl;

// %%
//
// The :cpp:class:`metatomic::ModelCapabilities` describe what the model can
// compute and what it needs from the engine. Here we check that the model uses
// ``float64``, the type of our positions and cell, and that it computes the
// energy of each system with its gradient with respect to the positions, which
// gives the forces.

auto capabilities = model.capabilities();
assert(capabilities.dtype() == metatomic::ModelCapabilities::DType::Float64);

auto has_energy = false;
for (const auto& output: capabilities.outputs()) {
    const auto& gradients = output.gradients();
    auto has_positions_gradient = std::find(
        gradients.begin(),
        gradients.end(),
        metatomic::Gradients::Positions
    ) != gradients.end();

    if (output.name() == "energy" &&
        output.sample_kind() == metatomic::SampleKind::System &&
        has_positions_gradient
    ) {
        has_energy = true;
    }
}

assert(has_energy);

// %%
//
// Choosing the outputs
// --------------------
//
// The engine describes the outputs it wants with
// :cpp:class:`metatomic::Quantity`. Here we ask for the total energy of the
// system (``SampleKind::System``), together with its gradient with respect to
// the positions, which gives the forces.
//
// We ask for the energy in eV, while the model computes it in kJ/mol.
// Metatomic converts the outputs to the unit requested by the engine.

auto energy = metatomic::Quantity::builder()
    .name("energy")
    .unit("eV")
    .sample_kind(metatomic::SampleKind::System)
    .add_gradient(metatomic::Gradients::Positions)
    .build();

auto requested_outputs = std::vector<metatomic::Quantity>{energy};

// %%
//
// Some models need more inputs than the types and positions, such as atomic
// charges or masses. The engine finds them with
// :cpp:func:`metatomic::BaseModel::requested_inputs`, and stores them in the
// system with
// :cpp:func:`metatomic::System::add_custom_data`, using the name of the
// quantity. The Lennard-Jones model needs no extra inputs.

auto requested_inputs = model.requested_inputs(requested_outputs);
assert(requested_inputs.empty());

// %%
//
// Creating the system
// -------------------
//
// We now describe the atomic configuration with a
// :cpp:class:`metatomic::System`. Here we use a small cluster of four argon
// atoms, with positions in Angstrom. The cluster is not periodic, so the cell
// is filled with zeros and the periodic boundary conditions are all
// ``false``. The atomic types are integers whose meaning is decided by the
// model, this one was loaded with ``"atomic_type": "18"``.

const size_t n_atoms = 4;

auto types = std::vector<int32_t>(n_atoms, 18);

auto positions = std::vector<double>{
    0.0, 0.0, 0.0,
    3.7, 0.0, 0.0,
    1.8, 3.2, 0.0,
    1.9, 1.1, 3.0,
};

auto cell = std::vector<double>(9, 0.0);

auto pbc = std::vector<uint8_t>{0, 0, 0};

auto system = metatomic::System(
    "Angstrom",
    to_dlpack<int32_t>({n_atoms}, types),
    to_dlpack<double>({n_atoms, 3}, positions),
    to_dlpack<double>({3, 3}, cell),
    to_dlpack<bool>({3}, pbc)
);

// %%
//
// Adding the pair lists
// ---------------------
//
// Most models need a list of all pairs of atoms closer than some cutoff, also
// called a neighbor list, which the engine must compute. The model says which
// pair lists it needs with :cpp:class:`metatomic::PairListOptions`, giving the
// cutoff, and whether the list is full (both ``i-j`` and ``j-i`` pairs) or half
// (only one of them). The cutoff is in the model's length unit, the engine
// converts it to its own unit with :cpp:func:`metatomic::unit_conversion_factor`.
//
// Here we check every pair of atoms, which is fine for a few atoms. Since the
// system is not periodic, all cell shifts are zero. The pairs are stored in a
// metatensor ``TensorBlock``, where each sample gives the two atoms and the
// cell shift, and each value row the vector from the first atom to the second.

auto cutoff_conversion = metatomic::unit_conversion_factor(
    capabilities.length_unit(),
    "Angstrom"
);

for (const auto& pair_options: model.requested_pair_lists(requested_outputs)) {
    auto cutoff = pair_options.cutoff() * cutoff_conversion;

    auto pair_samples = std::vector<int32_t>();
    auto pair_vectors = std::vector<double>();

    for (size_t i = 0; i < n_atoms; i++) {
        for (size_t j = 0; j < n_atoms; j++) {
            if (i == j) {
                continue;
            }

            // a half list keeps only one of the i-j and j-i pairs
            if (!pair_options.full_list() && j < i) {
                continue;
            }

            auto distance_squared = 0.0;
            auto vector = std::array<double, 3>{};
            for (size_t xyz = 0; xyz < 3; xyz++) {
                vector[xyz] = positions[3 * j + xyz] - positions[3 * i + xyz];
                distance_squared += vector[xyz] * vector[xyz];
            }

            if (distance_squared > cutoff * cutoff) {
                continue;
            }

            pair_samples.insert(pair_samples.end(), {
                static_cast<int32_t>(i),
                static_cast<int32_t>(j),
                0, 0, 0,
            });

            pair_vectors.insert(pair_vectors.end(), vector.begin(), vector.end());
        }
    }

    auto n_pairs = pair_vectors.size() / 3;

    auto samples_array = metatensor::DataArrayBase::to_mts_array(
        std::make_unique<metatensor::SimpleDataArray<int32_t>>(
            std::vector<uintptr_t>{n_pairs, 5},
            std::move(pair_samples)
        )
    );

    auto samples = metatensor::Labels(
        {"first_atom", "second_atom", "cell_shift_a", "cell_shift_b", "cell_shift_c"},
        std::move(samples_array),
        metatensor::assume_unique{}
    );

    auto pairs = metatensor::TensorBlock(
        std::make_unique<metatensor::SimpleDataArray<double>>(
            std::vector<uintptr_t>{n_pairs, 3, 1},
            std::move(pair_vectors)
        ),
        std::move(samples),
        {metatensor::Labels({"xyz"}, {{0}, {1}, {2}})},
        metatensor::Labels({"distance"}, {{0}})
    );

    system.add_pairs(pair_options, std::move(pairs));
}

// %%
//
// Running the model
// -----------------
//
// :cpp:func:`metatomic::execute_model` runs the model on a list of systems.
// ``check_consistency`` makes metatomic check the data going in and out of the
// model, which is slower but catches errors while developing the engine
// integration. The last argument is the GPU stream on which the data of the
// systems is ready, and on which the outputs will be ready. ``std::nullopt``
// runs the model synchronously, which is what we want with data on the CPU.

auto systems = std::vector<metatomic::System>();
systems.push_back(std::move(system));

auto outputs = metatomic::execute_model(
    model,
    systems,
    /*selected_atoms=*/std::nullopt,
    requested_outputs,
    /*check_consistency=*/true,
    /*stream=*/std::nullopt
);

// %%
//
// Reading the energy
// ------------------
//
// The outputs are metatensor ``TensorMap``, one for each requested output.
// The energy contains a single block, with one row per system and a single
// column.

auto energy_block = outputs[0].block_by_id(0);
auto energy_values = energy_block.values<double>();

std::cout << "energy: " << energy_values(0, 0) << " eV" << std::endl;

// %%
//
// Reading the forces
// ------------------
//
// The gradient of the energy with respect to the positions is stored inside
// the energy block. Its values have the shape ``(n_gradient_samples, 3, 1)``,
// and its samples tell which system and atom each row belongs to. The forces
// are the opposite of this gradient.

auto gradient = energy_block.gradient("positions");
auto gradient_samples = gradient.samples();
auto gradient_samples_values = gradient_samples.values();
auto gradient_values = gradient.values<double>();

auto forces = std::vector<double>(3 * n_atoms, 0.0);

for (size_t sample = 0; sample < gradient_samples.count(); sample++) {
    auto atom = static_cast<size_t>(gradient_samples_values(sample, 2));

    for (size_t xyz = 0; xyz < 3; xyz++) {
        forces[3 * atom + xyz] = -gradient_values(sample, xyz, 0);
    }
}

// %%
//
// The atoms only interact with each other, so the forces on the whole cluster
// must add up to zero. This is a quick check that we read the forces
// correctly.

for (size_t xyz = 0; xyz < 3; xyz++) {
    auto total_force = 0.0;
    for (size_t atom = 0; atom < n_atoms; atom++) {
        total_force += forces[3 * atom + xyz];
    }

    assert(std::abs(total_force) < 1e-10);
}

// %%

return EXIT_SUCCESS; }
