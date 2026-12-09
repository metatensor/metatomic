// Code shared by the metatomic plugins defined in metatomic-torch: conversions
// between metatensor and metatensor-torch, gradients computed with autograd
// and handling of streams.
//
// This behaves like `metatomic.TorchModel` in Python, and the code in
// `metatomic/_model/_shared_torch_utils.py`.

#ifndef METATOMIC_TORCH_PLUGIN_COMMON_HPP
#define METATOMIC_TORCH_PLUGIN_COMMON_HPP

#include <vector>
#include <utility>
#include <optional>

#include <torch/torch.h>
#include <c10/core/StreamGuard.h>

#include <metatensor/torch.hpp>

#include <metatomic.hpp>

#include "metatomic/torch/system.hpp"

namespace metatomic_torch_plugin {

/// Convert `labels` to metatensor-torch, on `device`
metatensor_torch::Labels labels_to_torch(metatensor::Labels labels, torch::Device device);

/// Convert `block` to metatensor-torch, with values and labels on `device`
metatensor_torch::TensorBlock block_to_torch(metatensor::TensorBlock block, torch::Device device);

/// Convert `tensor` to metatensor-torch, with values and labels on `device`
metatensor_torch::TensorMap tensor_to_torch(metatensor::TensorMap tensor, torch::Device device);

/// Can the gradients of `quantity` be computed with autograd? This is the case
/// for per-system energies and custom quantities, as in Python's TorchModel.
bool supports_autograd(const metatomic::Quantity& quantity);

/// Is `gradient` one of the `gradients`?
bool contains(const std::vector<metatomic::Gradients>& gradients, metatomic::Gradients gradient);

/// Get a copy of `capabilities`, where the gradients that can be computed with
/// autograd are added to the outputs.
metatomic::ModelCapabilities add_autograd_gradients(metatomic::ModelCapabilities capabilities);

/// Split `requested_outputs` between the gradients computed by the model and
/// the ones computed with autograd, using the capabilities `declared` by the
/// model. This returns the requests to give to the model, and the gradients to
/// compute with autograd for each output.
std::pair<std::vector<metatomic::Quantity>, std::vector<std::vector<metatomic::Gradients>>> split_gradients(
    const metatomic::ModelCapabilities& declared,
    const std::vector<metatomic::Quantity>& requested_outputs
);

/// Tensors used as inputs for autograd in a single system
struct AutogradInputs {
    torch::Tensor positions;
    torch::Tensor strain;
};

/// Create a `System` sharing all its data with `system`, using torch tensors.
/// The `pair_lists` of `system` are added to the new system. The positions and
/// cell are set up to compute the corresponding gradients with autograd, and
/// the inputs for autograd are stored in `inputs`.
metatomic_torch::System torch_system(
    const metatomic::System& system,
    const std::vector<metatomic::PairListOptions>& pair_lists,
    bool positions_gradients,
    bool strain_gradients,
    AutogradInputs& inputs
);

/// Convert the `outputs` of a model to metatensor-core, adding the gradients
/// computed with autograd. `gradients[i]` contains the gradients to compute for
/// `outputs[i]`, w.r.t. the `inputs` of all `systems`.
std::vector<metatensor::TensorMap> finalize_outputs(
    const std::vector<metatensor_torch::TensorMap>& outputs,
    const std::vector<std::vector<metatomic::Gradients>>& gradients,
    const std::vector<metatomic_torch::System>& systems,
    const std::vector<AutogradInputs>& inputs
);

/// Make the torch code running while this object is alive follow the contract
/// of `execute_inner` for `stream` (see `mta_execute_model`), for systems on
/// `device`. `finish()` must be called once all the work has been submitted.
///
/// On CUDA, the torch code runs with `stream` as the current torch stream. If
/// there is no stream, `finish()` waits for all the work to finish. Torch can
/// not use a Metal command queue it does not own, so on MPS this waits for the
/// work on `stream` to finish before running the code, and `finish()` waits for
/// the work submitted by torch to finish.
class StreamContext {
public:
    StreamContext(DLDevice device, std::optional<int64_t> stream);

    void finish();

private:
    DLDevice device_;
    std::optional<int64_t> stream_;
    std::optional<c10::StreamGuard> guard_;
};

}

#endif
