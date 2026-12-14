// A metatomic plugin loading models exported with the legacy TorchScript-based
// `metatomic.torch.AtomisticModel` API (typically `.pt` files), and running
// them through `metatomic_torch::LegacyModel`.
//
// The supported options are `extensions_directory`, the directory containing
// the TorchScript extensions the model requires, and `device`, the device on
// which to run the model.

#include <memory>
#include <string>
#include <vector>
#include <optional>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>

#include <torch/torch.h>
#include <nlohmann/json.hpp>

#include <metatensor/torch.hpp>

#include <metatomic.hpp>

#include "metatomic/torch/system.hpp"
#include "metatomic/torch/metadata.hpp"
#include "metatomic/torch/legacy/model.hpp"
#include "metatomic/torch/legacy/output.hpp"
#include "metatomic/torch/legacy/capabilities.hpp"

#include "common.hpp"

using namespace metatomic_torch;
using namespace metatomic_torch_plugin;
using metatomic::Gradients;

////////////////////////////////////////////////////////////////////////////////
//////                                                                    //////
//////                             HELPERS                                //////
//////                                                                    //////
////////////////////////////////////////////////////////////////////////////////

/// Deprecated quantity names and their current name
static const std::unordered_map<std::string, std::string> DEPRECATED_NAMES = {
    {"features", "feature"},
    {"non_conservative_forces", "non_conservative_force"},
    {"positions", "position"},
    {"momenta", "momentum"},
    {"masses", "mass"},
    {"velocities", "velocity"},
    {"charges", "charge"},
};

/// metatomic-torch also accepted the deprecated name of these outputs as the
/// name of their properties, metatomic-core only accepts the current one
static const std::unordered_map<std::string, std::string> DEPRECATED_PROPERTIES = {
    {"non_conservative_force", "non_conservative_forces"},
    {"position", "positions"},
    {"momentum", "momenta"},
    {"mass", "masses"},
    {"velocity", "velocities"},
};

/// The legacy API allowed requesting any per-atom output per system; only keep
/// this for the quantities where the per-system value is the sum of the
/// per-atom ones
static const std::unordered_set<std::string> SUMMED_QUANTITIES = {
    "energy", "energy_ensemble", "charge",
};

/// Replace a deprecated base quantity in `name` with its current name
static std::string current_name(const std::string& name) {
    auto it = DEPRECATED_NAMES.find(name.substr(0, name.find('/')));
    return it == DEPRECATED_NAMES.end() ? name : it->second + name.substr(it->first.size());
}

/// Rename the properties of a `block` of the `name` output (and of its
/// gradients) if they use the deprecated name of the quantity
static metatensor_torch::TensorBlock with_current_properties(
    const metatensor_torch::TensorBlock& block,
    const std::string& name
) {
    auto base = name.substr(0, name.find('/'));
    auto deprecated = DEPRECATED_PROPERTIES.find(base);
    if (deprecated == DEPRECATED_PROPERTIES.end()) {
        return block;
    }

    if (block->properties()->names() != std::vector<std::string>{deprecated->second}) {
        return block;
    }

    auto result = torch::make_intrusive<metatensor_torch::TensorBlockHolder>(
        block->values(),
        block->samples(),
        block->components(),
        block->properties()->rename(deprecated->second, base)
    );
    for (const auto& [parameter, gradient]: metatensor_torch::TensorBlockHolder::gradients(block)) {
        result->add_gradient(parameter, with_current_properties(gradient, name));
    }
    return result;
}

/// Rename the properties of all the blocks in `tensor`, the `name` output,
/// if they use the deprecated name of the quantity. All blocks share the same
/// property names, and the blocks of `tensor` are views that can not be put in
/// a new TensorMap, so `tensor` is only re-created when its blocks are renamed.
static metatensor_torch::TensorMap with_current_properties(
    const metatensor_torch::TensorMap& tensor,
    const std::string& name
) {
    auto deprecated = DEPRECATED_PROPERTIES.find(name.substr(0, name.find('/')));
    if (deprecated == DEPRECATED_PROPERTIES.end() || tensor->keys()->count() == 0) {
        return tensor;
    }

    auto blocks = metatensor_torch::TensorMapHolder::blocks(tensor);
    if (blocks[0]->properties()->names() != std::vector<std::string>{deprecated->second}) {
        return tensor;
    }

    auto renamed = std::vector<metatensor_torch::TensorBlock>();
    for (const auto& block: blocks) {
        renamed.push_back(with_current_properties(block, name));
    }
    return torch::make_intrusive<metatensor_torch::TensorMapHolder>(tensor->keys(), std::move(renamed));
}

/// Names of the outputs declared by the model, indexed by their current name.
/// A deprecated name is ignored if the model also declares the current one.
static std::unordered_map<std::string, std::string> legacy_output_names(metatensor_torch::Module& model) {
    auto declared = model.attr("_model_capabilities_outputs_names");
    auto names = std::unordered_map<std::string, std::string>();
    for (const auto& item: declared.toListRef()) {
        const auto& name = item.toStringRef();
        auto current = current_name(name);
        if (current == name || names.count(current) == 0) {
            names[current] = name;
        }
    }
    return names;
}

/// Convert the capabilities of the legacy `model` to metatomic-core, keeping
/// only the outputs declared by the model and their explicit gradients
static metatomic::ModelCapabilities legacy_capabilities(
    metatensor_torch::Module& model,
    const std::unordered_map<std::string, std::string>& legacy_names
) {
    auto capabilities = model.run_method("capabilities").toCustomClass<LegacyModelCapabilitiesHolder>();
    auto all_outputs = capabilities->outputs();

    // AtomisticModel also lists outputs under their deprecated or current
    // names, only keep the names declared by the model, under their current
    // name
    auto declared = model.attr("_model_capabilities_outputs_names");
    auto outputs = std::vector<metatomic::Quantity>();
    for (const auto& item: declared.toListRef()) {
        const auto& name = item.toStringRef();
        auto current = current_name(name);
        if (legacy_names.at(current) != name) {
            continue;
        }

        auto output = all_outputs.at(name);
        auto gradients = std::vector<Gradients>();
        for (const auto& gradient: output->explicit_gradients) {
            gradients.push_back(nlohmann::json(gradient).get<Gradients>());
        }

        auto sample_kinds = std::vector<std::string>{output->sample_kind()};
        auto base = current.substr(0, current.find('/'));
        if (output->sample_kind() == "atom" && SUMMED_QUANTITIES.count(base) != 0) {
            sample_kinds.emplace_back("system");
        }

        for (const auto& sample_kind: sample_kinds) {
            outputs.push_back(metatomic::Quantity::builder()
                .name(current)
                .unit(output->unit())
                .sample_kind(nlohmann::json(sample_kind).get<metatomic::SampleKind>())
                .description(output->description)
                .gradients(gradients)
                .build()
            );
        }
    }

    auto devices = std::vector<metatomic::ModelCapabilities::Device>();
    for (const auto& device: capabilities->supported_devices) {
        // legacy device names that are spelled differently in metatomic
        auto renamed = device == "mps" ? std::string("metal") : device;
        devices.push_back(nlohmann::json(renamed).get<metatomic::ModelCapabilities::Device>());
    }

    auto atomic_types = std::vector<int32_t>();
    for (auto atomic_type: capabilities->atomic_types) {
        atomic_types.push_back(static_cast<int32_t>(atomic_type));
    }

    return metatomic::ModelCapabilities::builder()
        .outputs(std::move(outputs))
        .atomic_types(std::move(atomic_types))
        .interaction_range(capabilities->interaction_range)
        .length_unit(capabilities->length_unit())
        .supported_devices(std::move(devices))
        .dtype(nlohmann::json(capabilities->dtype()).get<metatomic::ModelCapabilities::DType>())
        .build();
}

/// Get the inputs requested by the legacy `model`, as metatomic-core quantities
static std::vector<metatomic::Quantity> legacy_requested_inputs(torch::jit::Module& model) {
    auto requested = model.run_method("requested_inputs", /*use_new_names*/ true);

    auto inputs = std::vector<metatomic::Quantity>();
    for (const auto& item: requested.toGenericDict()) {
        auto input = item.value().toCustomClass<ModelOutputHolder>();
        inputs.push_back(metatomic::Quantity::builder()
            .name(item.key().toStringRef())
            .unit(input->unit())
            .sample_kind(nlohmann::json(input->sample_kind()).get<metatomic::SampleKind>())
            .description(input->description)
            .build()
        );
    }
    return inputs;
}

/// Get the pair lists requested by the legacy `model`
static std::vector<metatomic::PairListOptions> legacy_pair_lists(torch::jit::Module& model) {
    auto result = std::vector<metatomic::PairListOptions>();
    for (const auto& ivalue: model.run_method("requested_neighbor_lists").toListRef()) {
        auto options = ivalue.toCustomClass<PairListOptionsHolder>()->as_metatomic();
        options.add_request("LegacyModel");
        result.push_back(options);
    }
    return result;
}

////////////////////////////////////////////////////////////////////////////////
//////                                                                    //////
//////                         LEGACY MODEL                               //////
//////                                                                    //////
////////////////////////////////////////////////////////////////////////////////

/// Run a model exported with `metatomic.torch.AtomisticModel` (typically a
/// `.pt` file) with `metatomic::execute_model`. This behaves like the Python
/// `metatomic.LegacyModel`.
class LegacyModel final: public metatomic::BaseModel {
public:
    /// Load the model exported at `path`, loading the TorchScript extensions
    /// it requires from `extensions_directory`.
    explicit LegacyModel(
        metatensor_torch::Module model,
        c10::optional<std::string> device
    ):
        module_(model.attr("module").toModule()),
        legacy_names_(legacy_output_names(model)),
        declared_(legacy_capabilities(model, legacy_names_)),
        capabilities_(add_autograd_gradients(declared_)),
        metadata_(model.run_method("metadata").toCustomClass<ModelMetadataHolder>()->as_metatomic()),
        pair_lists_(legacy_pair_lists(model)),
        inputs_(legacy_requested_inputs(model))
    {
        auto capabilities = model.run_method("capabilities").toCustomClass<LegacyModelCapabilitiesHolder>();
        if (capabilities->length_unit().empty()) {
            C10_THROW_ERROR(ValueError,
                "this model does not declare a length unit, and can not be used "
                "with LegacyModel"
            );
        }

        if (device.has_value()) {
            // check that the model and the machine support this device
            pick_device(capabilities->supported_devices, device);
            this->requested_device_ = torch::Device(device.value());

            // the systems are moved to the requested device, so engines can
            // keep them on the CPU even if the model can not run there
            auto devices = capabilities_.supported_devices();
            auto cpu = metatomic::ModelCapabilities::Device::CPU;
            if (std::find(devices.begin(), devices.end(), cpu) == devices.end()) {
                devices.push_back(cpu);
            }
            capabilities_.set_supported_devices(std::move(devices));
        }
    }

    ~LegacyModel() override = default;

    LegacyModel(const LegacyModel&) = delete;
    LegacyModel& operator=(const LegacyModel&) = delete;
    LegacyModel(LegacyModel&&) = default;
    LegacyModel& operator=(LegacyModel&&) = default;

    metatomic::ModelCapabilities capabilities() const override {
        return capabilities_;
    }

    metatomic::ModelMetadata metadata() const override {
        return metadata_;
    }

    std::vector<metatomic::PairListOptions> requested_pair_lists(
        const std::vector<metatomic::Quantity>& requested_outputs
    ) const override {
        (void)requested_outputs;
        return pair_lists_;
    }

    std::vector<metatomic::Quantity> requested_inputs(
        const std::vector<metatomic::Quantity>& requested_outputs
    ) const override {
        (void)requested_outputs;
        return inputs_;
    }

    std::vector<metatensor::TensorMap> execute_inner(
        const std::vector<metatomic::System>& systems,
        std::optional<metatensor::Labels> selected_atoms,
        const std::vector<metatomic::Quantity>& requested_outputs,
        std::optional<int64_t> stream
    ) override;

private:
    /// The `AtomisticModel.module` of the legacy model, which is called
    /// directly: `execute_model` already converts units and checks the
    /// inputs and outputs
    metatensor_torch::Module module_;
    /// Device on which `module_` currently is
    torch::Device device_ = torch::kCPU;
    /// Device on which the model always runs, if the user gave one
    c10::optional<torch::Device> requested_device_;

    /// Names of the outputs as declared by the legacy model, which might be
    /// deprecated, indexed by their current name
    std::unordered_map<std::string, std::string> legacy_names_;

    /// Capabilities of the legacy model, with its explicit gradients only
    metatomic::ModelCapabilities declared_;
    /// Full capabilities of this model, with the gradients computed with
    /// autograd added.
    metatomic::ModelCapabilities capabilities_;
    metatomic::ModelMetadata metadata_;

    /// Pair lists requested by the legacy model, used to add the pairs given
    /// by the engine to the systems
    std::vector<metatomic::PairListOptions> pair_lists_;
    std::vector<metatomic::Quantity> inputs_;
};

/// Split the indices of `outputs` in batches where all names are unique. The
/// legacy API is keyed by name, so the same name requested with different
/// sample kinds needs separate calls.
static std::vector<std::vector<size_t>> unique_name_batches(const std::vector<metatomic::Quantity>& outputs) {
    auto counts = std::unordered_map<std::string, size_t>();
    auto batches = std::vector<std::vector<size_t>>();
    for (size_t i = 0; i < outputs.size(); i++) {
        // the n-th request for a given name goes in the n-th batch
        auto batch = counts[outputs[i].name()]++;
        if (batch == batches.size()) {
            batches.emplace_back();
        }
        batches[batch].push_back(i);
    }
    return batches;
}

std::vector<metatensor::TensorMap> LegacyModel::execute_inner(
    const std::vector<metatomic::System>& systems,
    std::optional<metatensor::Labels> selected_atoms,
    const std::vector<metatomic::Quantity>& requested_outputs,
    std::optional<int64_t> stream
) {
    auto stream_context = StreamContext(
        systems.empty() ? DLDevice{kDLCPU, 0} : systems[0].positions()->dl_tensor.device,
        stream
    );

    auto [inner_outputs, autograd] = split_gradients(declared_, requested_outputs);
    auto positions_gradients = false;
    auto strain_gradients = false;
    for (const auto& gradients: autograd) {
        positions_gradients |= contains(gradients, Gradients::Positions);
        strain_gradients |= contains(gradients, Gradients::Strain);
    }

    // the engine might be running without gradients
    auto enable_grad = torch::AutoGradMode(true);

    auto torch_systems = std::vector<System>();
    auto inputs = std::vector<AutogradInputs>(systems.size());
    for (size_t i = 0; i < systems.size(); i++) {
        torch_systems.push_back(torch_system(
            systems[i], pair_lists_, positions_gradients, strain_gradients, inputs[i]
        ));
    }

    auto systems_device = torch_systems.empty() ? torch::Device(torch::kCPU) : torch_systems[0]->device();
    auto device = requested_device_.value_or(systems_device);
    if (device != systems_device) {
        // autograd can record the move to another device just fine
        for (auto& system: torch_systems) {
            system = system->to(torch::nullopt, device);
        }
    }

    if (device != device_) {
        module_.to(device);
        device_ = device;
    }

    auto torch_selected = c10::optional<metatensor_torch::Labels>();
    if (selected_atoms.has_value()) {
        torch_selected = labels_to_torch(std::move(selected_atoms.value()), device);
    }

    auto legacy_names = std::vector<std::string>();
    for (const auto& request: inner_outputs) {
        auto it = legacy_names_.find(request.name());
        legacy_names.push_back(it == legacy_names_.end() ? request.name() : it->second);
    }

    auto outputs = std::vector<metatensor_torch::TensorMap>(requested_outputs.size());
    for (const auto& batch: unique_name_batches(inner_outputs)) {
        // like AtomisticModel, give the requests to the module as-is: it
        // computes outputs in the declared units, and execute_model converts
        // them
        auto legacy_outputs = c10::Dict<std::string, ModelOutput>();
        for (auto i: batch) {
            const auto& request = inner_outputs[i];
            auto gradients = std::vector<std::string>();
            for (auto gradient: request.gradients()) {
                gradients.push_back(nlohmann::json(gradient).get<std::string>());
            }

            legacy_outputs.insert(legacy_names[i], torch::make_intrusive<ModelOutputHolder>(
                /*quantity*/ "",
                request.unit(),
                nlohmann::json(request.sample_kind()).get<std::string>(),
                std::move(gradients),
                request.description()
            ));
        }

        auto values = module_.forward({
            c10::List<System>(torch_systems), legacy_outputs, torch_selected,
        }).toGenericDict();

        for (auto i: batch) {
            const auto& name = legacy_names[i];
            if (!values.contains(name)) {
                C10_THROW_ERROR(ValueError,
                    "the model did not compute the requested '" + name + "' output"
                );
            }
            outputs[i] = with_current_properties(
                values.at(name).toCustomClass<metatensor_torch::TensorMapHolder>(),
                requested_outputs[i].name()
            );
            if (device != systems_device) {
                outputs[i] = outputs[i]->to(torch::nullopt, systems_device);
            }
        }
    }

    auto results = finalize_outputs(outputs, autograd, torch_systems, inputs);

    stream_context.finish();

    return results;
}

////////////////////////////////////////////////////////////////////////////////
//////                                                                    //////
//////                             PLUGIN                                 //////
//////                                                                    //////
////////////////////////////////////////////////////////////////////////////////

/// Check if `path` is a file exported by `AtomisticModel` with metatomic-torch
/// v0.1, from its `metatomic-version` record.
///
/// This should be kept in sync with the code for automatically loading plugins
/// in `metatomic-core/src/plugin/autoload.rs`
static bool is_legacy_model(const std::string& path) {
    try {
        auto reader = caffe2::serialize::PyTorchStreamReader(path);
        if (!reader.hasRecord("extra/metatomic-version")) {
            return false;
        }

        auto [data, size] = reader.getRecord("extra/metatomic-version");
        auto version = std::string(static_cast<const char*>(data.get()), size);
        return version.rfind("0.1.", 0) == 0;
    } catch (const std::exception&) {
        // not a file, or not a TorchScript archive
        return false;
    }
}

static std::unique_ptr<metatomic::BaseModel> load_model(
    const std::string& load_from,
    const std::map<std::string, std::string>& options
) {
    if (!is_legacy_model(load_from)) {
        return nullptr;
    }

    auto extensions_directory = c10::optional<std::string>();
    auto device = c10::optional<std::string>();
    for (const auto& [name, value]: options) {
        if (name == "device") {
            device = value;
        } else if (name == "extensions_directory") {
            extensions_directory = value;
        } else {
            throw metatomic::Error("unknown option for metatomic-torch models: '" + name + "'");
        }
    }

    auto model = load_atomistic_model(load_from, std::move(extensions_directory));

    return std::make_unique<LegacyModel>(model, device);
}

MTA_REGISTER_CXX_PLUGIN("legacy", load_model);
