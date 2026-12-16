// A metatomic plugin loading models defined with `metatomic.torch.TorchScriptModel`
// and exported with `TorchScriptModel.save()` (typically `.pt` files).
//
// The model behaves like it does in Python: gradients of the outputs with
// respect to positions and strain are computed with autograd, and the model
// runs on the device of the systems, unless a `device` option is given.
//
// The plugin handles two options: `extensions_directory`, the directory
// containing the TorchScript extensions the model requires, and `device`, the
// device on which to run the model. All other options are given to the
// `set_options()` method of the model.

#include <stdexcept>
#include <memory>
#include <string>
#include <vector>
#include <optional>
#include <algorithm>

#include <torch/torch.h>
#include <torch/script.h>
#include <torch/cuda.h>
#include <torch/mps.h>
#include <caffe2/serialize/inline_container.h>

#include <nlohmann/json.hpp>

#include <metatensor/torch.hpp>

#include <metatomic.hpp>

#include "metatomic/torch/system.hpp"
#include "metatomic/torch/metadata.hpp"
#include "metatomic/torch/misc.hpp"

#include "common.hpp"

using namespace metatomic_torch;
using namespace metatomic_torch_plugin;
using metatomic::Gradients;

/// Convert `quantities` to the corresponding TorchScript class
static c10::List<Quantity> quantities_to_torch(const std::vector<metatomic::Quantity>& quantities) {
    auto result = c10::List<Quantity>();
    for (const auto& quantity: quantities) {
        result.push_back(torch::make_intrusive<QuantityHolder>(quantity));
    }
    return result;
}

/// Run a model exported with `metatomic.torch.TorchScriptModel.save()` through
/// `metatomic::execute_model`. This behaves like the Python `TorchScriptModel`
/// when executed with `metatomic.execute_model`.
class TorchScriptModel final: public metatomic::BaseModel {
public:
    /// Wrap the TorchScript `model`, which must have been exported by
    /// `TorchScriptModel.save()`. If `device` is given, the model always runs
    /// on this device, the systems are moved to it, and the outputs are moved
    /// back to the device of the systems.
    explicit TorchScriptModel(metatensor_torch::Module model, std::optional<std::string> device):
        module_(std::move(model)),
        declared_(module_.run_method("capabilities").toCustomClass<ModelCapabilitiesHolder>()->as_metatomic()),
        capabilities_(add_autograd_gradients(declared_)),
        metadata_(module_.run_method("metadata").toCustomClass<ModelMetadataHolder>()->as_metatomic())
    {
        if (!device.has_value()) {
            return;
        }

        auto torch_device = torch::Device(torch::kCPU);
        try {
            torch_device = torch::Device(device.value());
        } catch (const c10::Error&) {
            C10_THROW_ERROR(ValueError, "invalid device '" + device.value() + "'");
        }

        // check that both the model and the machine support this device
        using Device = metatomic::ModelCapabilities::Device;
        auto metatomic_device = Device::CPU;
        auto available = true;
        if (torch_device.is_cpu()) {
            metatomic_device = Device::CPU;
        } else if (torch_device.is_cuda()) {
            metatomic_device = Device::CUDA;
            available = torch::cuda::is_available();
        } else if (torch_device.is_mps()) {
            metatomic_device = Device::Metal;
            available = torch::mps::is_available();
        } else {
            C10_THROW_ERROR(ValueError,
                "unsupported device '" + device.value() + "', expected a 'cpu', "
                "'cuda' or 'mps' device"
            );
        }

        auto devices = capabilities_.supported_devices();
        auto name = nlohmann::json(metatomic_device).get<std::string>();
        if (std::find(devices.begin(), devices.end(), metatomic_device) == devices.end()) {
            auto supported = std::string();
            for (auto supported_device: devices) {
                if (!supported.empty()) {
                    supported += ", ";
                }
                supported += nlohmann::json(supported_device).get<std::string>();
            }

            C10_THROW_ERROR(ValueError,
                "the model does not support the '" + name + "' device, "
                "it supports " + supported
            );
        }

        if (!available) {
            C10_THROW_ERROR(ValueError,
                "the '" + name + "' device is not available on this machine"
            );
        }

        requested_device_ = torch_device;
        module_.to(torch_device);
        device_ = requested_device_.value();

        // the systems are moved to the requested device, so engines can keep
        // them on the CPU even if the model can not run there
        auto cpu = metatomic::ModelCapabilities::Device::CPU;
        if (std::find(devices.begin(), devices.end(), cpu) == devices.end()) {
            devices.push_back(cpu);
        }
        capabilities_.set_supported_devices(std::move(devices));
    }

    ~TorchScriptModel() override = default;

    TorchScriptModel(const TorchScriptModel&) = delete;
    TorchScriptModel& operator=(const TorchScriptModel&) = delete;
    TorchScriptModel(TorchScriptModel&&) = default;
    TorchScriptModel& operator=(TorchScriptModel&&) = default;

    metatomic::ModelCapabilities capabilities() const override {
        return capabilities_;
    }

    metatomic::ModelMetadata metadata() const override {
        return metadata_;
    }

    std::vector<metatomic::PairListOptions> requested_pair_lists(
        const std::vector<metatomic::Quantity>& requested_outputs
    ) const override {
        // the model only sees the gradients it computes explicitly
        auto inner_outputs = split_gradients(declared_, requested_outputs).first;

        auto requested = module_.run_method("requested_pair_lists", quantities_to_torch(inner_outputs));

        auto result = std::vector<metatomic::PairListOptions>();
        for (const auto& options: requested.toListRef()) {
            result.push_back(options.toCustomClass<PairListOptionsHolder>()->as_metatomic());
        }
        return result;
    }

    std::vector<metatomic::Quantity> requested_inputs(
        const std::vector<metatomic::Quantity>& requested_outputs
    ) const override {
        auto inner_outputs = split_gradients(declared_, requested_outputs).first;

        auto requested = module_.run_method("requested_inputs", quantities_to_torch(inner_outputs));

        auto result = std::vector<metatomic::Quantity>();
        for (const auto& input: requested.toListRef()) {
            result.push_back(input.toCustomClass<QuantityHolder>()->as_metatomic());
        }
        return result;
    }

    std::vector<metatensor::TensorMap> execute_inner(
        const std::vector<metatomic::System>& systems,
        std::optional<metatensor::Labels> selected_atoms,
        const std::vector<metatomic::Quantity>& requested_outputs,
        std::optional<int64_t> stream
    ) override;

private:
    /// The TorchScript module exported by `TorchScriptModel.save()`. This is
    /// mutable since `run_method()` is not `const`.
    mutable metatensor_torch::Module module_;
    /// Device on which `module_` currently is
    torch::Device device_ = torch::kCPU;
    /// Device on which the model always runs, if the user gave one
    std::optional<torch::Device> requested_device_;

    /// Capabilities declared by the model, with its explicit gradients only
    metatomic::ModelCapabilities declared_;
    /// Full capabilities of this model, with the gradients computed with
    /// autograd added.
    metatomic::ModelCapabilities capabilities_;
    metatomic::ModelMetadata metadata_;
};

std::vector<metatensor::TensorMap> TorchScriptModel::execute_inner(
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
            systems[i], systems[i].known_pairs(), positions_gradients, strain_gradients, inputs[i]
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

    auto torch_selected = std::optional<metatensor_torch::Labels>();
    if (selected_atoms.has_value()) {
        torch_selected = labels_to_torch(std::move(selected_atoms.value()), device);
    }

    auto values = module_.forward({
        c10::List<System>(torch_systems), torch_selected, quantities_to_torch(inner_outputs),
    }).toList();

    if (values.size() != requested_outputs.size()) {
        C10_THROW_ERROR(ValueError,
            "the model returned " + std::to_string(values.size()) + " outputs, "
            "but " + std::to_string(requested_outputs.size()) + " were requested"
        );
    }

    auto outputs = std::vector<metatensor_torch::TensorMap>();
    for (const auto& value: values) {
        auto output = value.get().toCustomClass<metatensor_torch::TensorMapHolder>();
        if (device != systems_device) {
            output = output->to(torch::nullopt, systems_device);
        }
        outputs.push_back(std::move(output));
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

/// Read the `extra/<name>` record of the TorchScript archive in `reader`
static std::string read_extra_record(
    caffe2::serialize::PyTorchStreamReader& reader,
    const std::string& name
) {
    auto [data, size] = reader.getRecord("extra/" + name);
    return std::string(static_cast<const char*>(data.get()), size);
}

/// Parse the major and minor version numbers from `version`, returning
/// `std::nullopt` if they can not be parsed.
static std::optional<std::pair<int, int>> major_minor(const std::string& version) {
    try {
        size_t end = 0;
        auto major = std::stoi(version, &end);
        if (end >= version.size() || version[end] != '.') {
            return std::nullopt;
        }

        auto minor = std::stoi(version.substr(end + 1));
        return std::make_pair(major, minor);
    } catch (const std::logic_error&) {
        // `std::invalid_argument` or `std::out_of_range`
        return std::nullopt;
    }
}

/// Check if `path` is a file exported by `TorchScriptModel`, from its
/// `metatomic-version` record.
///
/// This should be kept in sync with the code for automatically loading plugins
/// in `metatomic-core/src/plugin/autoload.rs`
static bool is_torchscript_model(const std::string& path) {
    try {
        auto reader = caffe2::serialize::PyTorchStreamReader(path);

        // Files exported by `TorchScriptModel` record the version of
        // metatomic-torch used to export them. Files exported by
        // `AtomisticModel` always use a 0.1 version, and are handled by the
        // legacy plugin.
        if (!reader.hasRecord("extra/metatomic-version")) {
            return false;
        }

        auto recorded_version = read_extra_record(reader, "metatomic-version");
        auto version = major_minor(recorded_version);

        if (!version.has_value() || version.value() == std::make_pair(0, 1)) {
            return false;
        }

        // this looks like a TorchScript model with the new API, we check the
        // version to send a warning if the user is running a more recent
        // version of metatomic-torch than the one used to export the model.
        //
        // versions with the same major number (and the same minor number for 0.x
        // versions) are compatible
        auto current_version = metatomic_torch::version();
        auto current = major_minor(current_version).value();
        auto compatible = current.first == version->first && (
            current.first != 0 || current.second == version->second
        );
        if (!compatible) {
            TORCH_WARN(
                "the model at '", path, "' was exported with metatomic-torch v",
                recorded_version, ", which is not compatible with the current version (v",
                current_version, "); proceed at your own risk."
            );
        }

        return true;
    } catch (const std::exception&) {
        // not a file, or not a TorchScript archive
        return false;
    }
}

static std::unique_ptr<metatomic::BaseModel> load_model(
    const std::string& load_from,
    const std::map<std::string, std::string>& options
) {
    if (!is_torchscript_model(load_from)) {
        return nullptr;
    }

    auto extensions_directory = std::optional<std::string>();
    auto device = std::optional<std::string>();
    auto model_options = c10::Dict<std::string, std::string>();
    for (const auto& [name, value]: options) {
        if (name == "device") {
            device = value;
        } else if (name == "extensions_directory") {
            extensions_directory = value;
        } else {
            model_options.insert(name, value);
        }
    }

    load_model_extensions(load_from, extensions_directory);

    auto model = torch::jit::Module();
    try {
        model = torch::jit::load(load_from);
    } catch (const std::exception& e) {
        auto error = std::string(e.what());
        auto missing_extension = (
            error.find("Unknown type name '__torch__.torch.classes.") != std::string::npos ||
            error.find("Unknown builtin op") != std::string::npos
        );
        if (!missing_extension) {
            throw;
        }

        auto extra = std::string();
        if (extensions_directory) {
            extra = "Make sure that all extensions are available in the "
                    "extensions directory you provided.";
        } else {
            extra = "Make sure to provide the path to the extensions directory "
                    "if your extensions are not installed system-wide.";
        }

        throw std::runtime_error(
            "failed to load the model at '" + load_from + "': " + error + "\n"
            "This is likely due to missing TorchScript extensions.\n" + extra
        );
    }

    for (const auto* name: {"capabilities", "metadata", "requested_pair_lists", "requested_inputs", "_raw_set_options"}) {
        if (!model.find_method(name).has_value()) {
            C10_THROW_ERROR(ValueError,
                std::string("the model at '") + load_from + "' does not define a '" +
                name + "' method, it was likely not exported with "
                "metatomic.torch.TorchScriptModel"
            );
        }
    }

    // `_raw_set_options` contains the `set_options()` defined by subclasses of
    // `TorchScriptModel`, or a default implementation rejecting all options.
    // This is called before creating `TorchScriptModel`, since the capabilities
    // of the model can depend on the options.
    model.run_method("_raw_set_options", model_options);

    return std::make_unique<TorchScriptModel>(metatensor_torch::Module(std::move(model)), std::move(device));
}

MTA_REGISTER_CXX_PLUGIN("torchscript", load_model);
