#include <memory>
#include <string>
#include <vector>
#include <numeric>
#include <optional>
#include <algorithm>
#include <functional>

#include <torch/torch.h>
#include <torch/cuda.h>
#include <torch/mps.h>
#include <c10/core/Stream.h>
#include <c10/core/StreamGuard.h>
#include <nlohmann/json.hpp>

#include <metatensor/torch.hpp>

#include <metatomic.hpp>

#include "metatomic/torch/system.hpp"

#include "common.hpp"

using namespace metatomic_torch;
using metatomic::Gradients;

namespace metatomic_torch_plugin {

// Conversions from metatensor (core) to metatensor-torch. `to()` gives blocks
// storing torch tensors, sharing the data of the original arrays when they are
// already on `device`. Autograd needs these for the pairs: metatensor-torch
// reads other arrays through a new tensor every time.
//
// The original blocks can be views of the pairs and custom data owned by the
// engine's systems, with no torch parent to keep alive. The engine keeps these
// systems alive during the whole `execute_model` call, and the systems given to
// the models do not outlive `execute_inner`.

metatensor_torch::Labels labels_to_torch(metatensor::Labels labels, torch::Device device) {
    auto result = torch::make_intrusive<metatensor_torch::LabelsHolder>(std::move(labels));
    return result->device() == device ? result : result->to(device);
}

metatensor_torch::TensorBlock block_to_torch(metatensor::TensorBlock block, torch::Device device) {
    auto result = torch::make_intrusive<metatensor_torch::TensorBlockHolder>(std::move(block), torch::IValue());
    return result->to(torch::nullopt, device);
}

metatensor_torch::TensorMap tensor_to_torch(metatensor::TensorMap tensor, torch::Device device) {
    auto result = torch::make_intrusive<metatensor_torch::TensorMapHolder>(std::move(tensor));
    return result->to(torch::nullopt, device);
}

/// Convert all the metatensor-torch `labels` to metatensor-core
static std::vector<metatensor::Labels> labels_to_core(const std::vector<metatensor_torch::Labels>& labels) {
    auto result = std::vector<metatensor::Labels>();
    for (const auto& entry: labels) {
        result.push_back(entry->as_metatensor());
    }
    return result;
}

/// Create a block with `values`, `samples` and the labels of `block`,
/// `new_components` being added before the components of `block`.
static metatensor::TensorBlock block_with_values(
    torch::Tensor values,
    const metatensor::Labels& samples,
    std::vector<metatensor::Labels> new_components,
    const metatensor_torch::TensorBlock& block
) {
    for (auto& component: labels_to_core(block->components())) {
        new_components.push_back(std::move(component));
    }

    return metatensor::TensorBlock(
        std::make_unique<metatensor_torch::TorchDataArray>(std::move(values)),
        samples,
        new_components,
        block->properties()->as_metatensor()
    );
}

/// Convert `block` and its gradients to metatensor-core, detaching all values
/// from the computational graph.
static metatensor::TensorBlock block_to_core(const metatensor_torch::TensorBlock& block) {
    auto result = block_with_values(block->values().detach(), block->samples()->as_metatensor(), {}, block);
    for (const auto& [parameter, gradient]: metatensor_torch::TensorBlockHolder::gradients(block)) {
        result.add_gradient(parameter, block_to_core(gradient));
    }
    return result;
}

bool supports_autograd(const metatomic::Quantity& quantity) {
    if (quantity.sample_kind() != metatomic::SampleKind::System) {
        return false;
    }

    const auto& name = quantity.name();
    if (name.find("::") != std::string::npos) {
        return true;
    }

    auto base_name = name.substr(0, name.find('/'));
    return base_name == "energy"
        || base_name == "energy_ensemble"
        || base_name == "energy_uncertainty"
        || base_name == "feature";
}

bool contains(const std::vector<Gradients>& gradients, Gradients gradient) {
    return std::find(gradients.begin(), gradients.end(), gradient) != gradients.end();
}

/// Find the output in `capabilities` with the same name and sample kind as
/// `request`, if any
static std::optional<metatomic::Quantity> find_output(
    const metatomic::ModelCapabilities& capabilities,
    const metatomic::Quantity& request
) {
    for (const auto& output: capabilities.outputs()) {
        if (output.name() == request.name() && output.sample_kind() == request.sample_kind()) {
            return output;
        }
    }
    return std::nullopt;
}

metatomic::ModelCapabilities add_autograd_gradients(metatomic::ModelCapabilities capabilities) {
    auto outputs = std::vector<metatomic::Quantity>();
    for (auto output: capabilities.outputs()) {
        auto gradients = output.gradients();
        if (supports_autograd(output)) {
            for (auto gradient: {Gradients::Positions, Gradients::Strain}) {
                if (!contains(gradients, gradient)) {
                    gradients.push_back(gradient);
                }
            }
        }

        output.set_gradients(std::move(gradients));
        outputs.emplace_back(std::move(output));
    }

    capabilities.set_outputs(std::move(outputs));
    return capabilities;
}

/// Count the backward calls needed to compute all the gradients with
/// autograd, to only keep the computational graph alive until the last of
/// them.
class BackwardCalls {
public:
    BackwardCalls(
        const std::vector<metatensor_torch::TensorMap>& outputs,
        const std::vector<std::vector<Gradients>>& gradients
    ) {
        // this must match the calls to `torch::autograd::grad` in
        // `autograd_gradients()`
        for (size_t i = 0; i < outputs.size(); i++) {
            if (gradients[i].empty()) {
                continue;
            }

            for (const auto& block: metatensor_torch::TensorMapHolder::blocks(outputs[i])) {
                auto values = block->values();
                if (values.requires_grad()) {
                    // one call for each entry along the components and properties
                    auto shape = values.sizes().slice(1);
                    remaining_ += std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<>());
                }
            }
        }
    }

    /// Register a new backward call, and check if the graph should be kept
    /// alive after it.
    bool retain_graph() {
        remaining_ -= 1;
        return remaining_ > 0;
    }

private:
    int64_t remaining_ = 0;
};

std::pair<std::vector<metatomic::Quantity>, std::vector<std::vector<Gradients>>> split_gradients(
    const metatomic::ModelCapabilities& declared,
    const std::vector<metatomic::Quantity>& requested_outputs
) {
    auto inner_outputs = std::vector<metatomic::Quantity>();
    auto autograd = std::vector<std::vector<Gradients>>();
    for (auto request: requested_outputs) {
        auto output = find_output(declared, request);
        auto explicit_gradients = std::vector<Gradients>();
        auto autograd_gradients = std::vector<Gradients>();
        for (auto gradient: request.gradients()) {
            if (output.has_value() && contains(output->gradients(), gradient)) {
                explicit_gradients.push_back(gradient);
            } else {
                autograd_gradients.push_back(gradient);
            }
        }

        if (!autograd_gradients.empty() && !supports_autograd(request)) {
            C10_THROW_ERROR(ValueError,
                "gradients of '" + request.name() + "' with sample kind '" +
                nlohmann::json(request.sample_kind()).get<std::string>() + "' can not be computed with autograd"
            );
        }

        request.set_gradients(std::move(explicit_gradients));
        inner_outputs.emplace_back(std::move(request));
        autograd.push_back(std::move(autograd_gradients));
    }

    return {std::move(inner_outputs), std::move(autograd)};
}

System torch_system(
    const metatomic::System& system,
    const std::vector<metatomic::PairListOptions>& pair_lists,
    bool positions_gradients,
    bool strain_gradients,
    AutogradInputs& inputs
) {
    // tensors sharing the data of the engine's system through DLPack
    auto view = SystemHolder::view_from_metatomic(
        metatomic::System::unsafe_view_from_ptr(system.as_mta_system_t()),
        torch::IValue()
    );

    auto positions = view->positions();
    auto cell = view->cell();
    if (positions_gradients) {
        positions = positions.detach().requires_grad_(true);
        inputs.positions = positions;
    }

    if (strain_gradients) {
        inputs.strain = torch::eye(3, positions.options().requires_grad(true));
        positions = positions.matmul(inputs.strain);
        cell = cell.matmul(inputs.strain);
    }

    // metatomic-core does not allow adding pairs to the engine's system, so the
    // model gets a new system, sharing the same data
    auto result = torch::make_intrusive<SystemHolder>(
        view->length_unit(), view->types(), positions, cell, view->pbc()
    );

    for (const auto& options: pair_lists) {
        auto pairs = block_to_torch(system.pairs(options), view->device());
        if (positions_gradients || strain_gradients) {
            register_autograd_neighbors(result, pairs, /*check_consistency*/ false);
        }
        result->add_pairs(torch::make_intrusive<PairListOptionsHolder>(options), pairs);
    }

    for (const auto& name: system.known_custom_data()) {
        result->add_custom_data(name, tensor_to_torch(system.custom_data(name), view->device()));
    }

    return result;
}

/// Compute the `gradients` of the per-system `block` with respect to the
/// positions and/or strain of `systems`, using autograd.
///
/// The gradients are computed separately for each entry along the components
/// and properties of `block`, but simultaneously for all samples, since each
/// system has a single sample and the different systems are independent.
static std::map<std::string, metatensor::TensorBlock> autograd_gradients(
    const metatensor_torch::TensorBlock& block,
    const std::vector<Gradients>& gradients,
    const std::vector<System>& systems,
    const std::vector<AutogradInputs>& inputs,
    BackwardCalls& backward_calls
) {
    auto values = block->values();
    auto systems_column = block->samples()->column("system").to(torch::kCPU, torch::kInt64).contiguous();
    auto sample_systems = std::vector<int64_t>(
        systems_column.data_ptr<int64_t>(),
        systems_column.data_ptr<int64_t>() + systems_column.numel()
    );
    auto n_samples = values.size(0);
    // shape of the components and properties, shared with the gradients
    auto values_shape = values.sizes().slice(1).vec();
    auto flat_values = values.reshape({n_samples, -1});

    auto do_positions = contains(gradients, Gradients::Positions);
    auto do_strain = contains(gradients, Gradients::Strain);

    // inputs for autograd, for all the systems
    auto positions = std::vector<torch::Tensor>();
    auto strain = std::vector<torch::Tensor>();
    for (const auto& system_inputs: inputs) {
        if (do_positions) {
            positions.push_back(system_inputs.positions);
        }
        if (do_strain) {
            strain.push_back(system_inputs.strain);
        }
    }

    // a single backward call computes the gradients w.r.t. both
    auto parameters = positions;
    parameters.insert(parameters.end(), strain.begin(), strain.end());

    // all_grads[i][column] is the gradient of `flat_values[:, column]` w.r.t. parameters[i]
    auto all_grads = std::vector<std::vector<torch::Tensor>>(parameters.size());
    for (int64_t column = 0; column < flat_values.size(1); column++) {
        auto grads = std::vector<torch::Tensor>(parameters.size());
        if (values.requires_grad()) {
            auto retain_graph = backward_calls.retain_graph();
            if (!parameters.empty()) {
                grads = torch::autograd::grad(
                    {flat_values.index({torch::indexing::Slice(), column}).sum()},
                    parameters,
                    /*grad_outputs*/ {},
                    retain_graph,
                    /*create_graph*/ false,
                    /*allow_unused*/ true
                );
            }
        }

        for (size_t i = 0; i < parameters.size(); i++) {
            all_grads[i].push_back(grads[i].defined() ? grads[i].detach() : torch::zeros_like(parameters[i]));
        }
    }

    // stack the different components & properties as the last dimensions
    auto stacked = std::vector<torch::Tensor>();
    for (size_t i = 0; i < parameters.size(); i++) {
        auto shape = parameters[i].sizes().vec();
        shape.insert(shape.end(), values_shape.begin(), values_shape.end());
        if (all_grads[i].empty()) {
            stacked.push_back(torch::zeros(shape, values.options()));
        } else {
            stacked.push_back(torch::stack(all_grads[i], -1).reshape(shape));
        }
    }

    auto n_positions = static_cast<std::ptrdiff_t>(positions.size());
    auto positions_grads = std::vector<torch::Tensor>(stacked.begin(), stacked.begin() + n_positions);
    auto strain_grads = std::vector<torch::Tensor>(stacked.begin() + n_positions, stacked.end());

    auto gradient_shape = [&](std::vector<int64_t> shape) {
        shape.insert(shape.end(), values_shape.begin(), values_shape.end());
        return shape;
    };

    // labels using the data of `values` directly, without a copy
    auto labels_from_torch = [](const std::vector<std::string>& names, torch::Tensor values) {
        return metatensor::Labels(
            names,
            metatensor::DataArrayBase::to_mts_array(
                std::make_unique<metatensor_torch::TorchDataArray>(std::move(values))
            ),
            metatensor::assume_unique{}
        );
    };

    auto results = std::map<std::string, metatensor::TensorBlock>();
    auto int32_on_device = torch::TensorOptions().dtype(torch::kInt32).device(values.device());
    if (do_positions) {
        auto n_grad_samples = int64_t{0};
        for (auto system: sample_systems) {
            n_grad_samples += systems[static_cast<size_t>(system)]->size();
        }

        auto grad_samples = torch::empty({n_grad_samples, 3}, torch::kInt32);
        auto grad_samples_data = grad_samples.accessor<int32_t, 2>();
        auto grad_values = std::vector<torch::Tensor>();
        auto grad_sample = int64_t{0};
        for (int64_t sample = 0; sample < n_samples; sample++) {
            auto system = sample_systems[static_cast<size_t>(sample)];
            for (int64_t atom = 0; atom < systems[static_cast<size_t>(system)]->size(); atom++) {
                grad_samples_data[grad_sample][0] = static_cast<int32_t>(sample);
                grad_samples_data[grad_sample][1] = static_cast<int32_t>(system);
                grad_samples_data[grad_sample][2] = static_cast<int32_t>(atom);
                grad_sample += 1;
            }
            grad_values.push_back(positions_grads[static_cast<size_t>(system)]);
        }

        results.emplace("positions", block_with_values(
            grad_values.empty() ? torch::zeros(gradient_shape({0, 3}), values.options()) : torch::cat(grad_values),
            labels_from_torch({"sample", "system", "atom"}, grad_samples.to(values.device())),
            {labels_from_torch({"xyz"}, torch::arange(3, int32_on_device).reshape({-1, 1}))},
            block
        ));
    }

    if (do_strain) {
        auto grad_values = std::vector<torch::Tensor>();
        for (auto system: sample_systems) {
            grad_values.push_back(strain_grads[static_cast<size_t>(system)]);
        }

        results.emplace("strain", block_with_values(
            grad_values.empty() ? torch::zeros(gradient_shape({0, 3, 3}), values.options()) : torch::stack(grad_values),
            labels_from_torch({"sample"}, torch::arange(n_samples, int32_on_device).reshape({-1, 1})),
            {
                labels_from_torch({"xyz_1"}, torch::arange(3, int32_on_device).reshape({-1, 1})),
                labels_from_torch({"xyz_2"}, torch::arange(3, int32_on_device).reshape({-1, 1})),
            },
            block
        ));
    }

    return results;
}

StreamContext::StreamContext(DLDevice device, std::optional<int64_t> stream): device_(device), stream_(stream) {
    if (device.device_type == kDLCUDA && stream.has_value()) {
        auto torch_device = torch::Device(torch::kCUDA, static_cast<c10::DeviceIndex>(device.device_id));
        if (stream.value() == 1) {
            // legacy default stream, which is also torch's default stream
            guard_.emplace(c10::Stream(c10::Stream::DEFAULT, torch_device));
        } else {
            // torch represents external CUDA streams (created outside of
            // torch) with the value of the `cudaStream_t` pointer as stream
            // id, this is what `c10::cuda::getStreamFromExternal` does.
            // Using it directly allows this code to work without linking
            // to torch's CUDA libraries.
            guard_.emplace(c10::Stream(c10::Stream::UNSAFE, torch_device, stream.value()));
        }
    } else if (device.device_type == kDLMetal) {
        metatomic::stream_synchronize(device, stream);
    }
}

void StreamContext::finish() {
    if (device_.device_type == kDLCUDA && !stream_.has_value()) {
        // only synchronize if the engine did not give a stream
        torch::cuda::synchronize(device_.device_id);
    } else if (device_.device_type == kDLMetal) {
        // always synchronize, since torch can not use a Metal command queue
        // it does not own
        torch::mps::synchronize();
    }
}

std::vector<metatensor::TensorMap> finalize_outputs(
    const std::vector<metatensor_torch::TensorMap>& outputs,
    const std::vector<std::vector<Gradients>>& gradients,
    const std::vector<System>& systems,
    const std::vector<AutogradInputs>& inputs
) {
    auto backward_calls = BackwardCalls(outputs, gradients);
    auto results = std::vector<metatensor::TensorMap>();
    for (size_t i = 0; i < outputs.size(); i++) {
        auto blocks = std::vector<metatensor::TensorBlock>();
        for (const auto& block: metatensor_torch::TensorMapHolder::blocks(outputs[i])) {
            auto new_block = block_to_core(block);
            if (!gradients[i].empty()) {
                for (auto& [parameter, gradient]: autograd_gradients(
                    block, gradients[i], systems, inputs, backward_calls
                )) {
                    new_block.add_gradient(parameter, std::move(gradient));
                }
            }
            blocks.push_back(std::move(new_block));
        }

        results.emplace_back(outputs[i]->keys()->as_metatensor(), std::move(blocks));
    }

    return results;
}

}
