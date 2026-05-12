"""
:py:class:`SymmetrizedModel`, which averages another model's outputs over a finite
O(3) quadrature. The wrapped model is evaluated on rotated and inverted copies of
each system, and the results are transformed back to the input frame to build the
O(3) average together with the equivariance diagnostics of the requested outputs.
"""

import warnings
from typing import Dict, List, Optional, Tuple

import metatensor.torch as mts
import torch
from metatensor.torch import Labels, TensorBlock, TensorMap, dtype_name
from metatensor.torch.learn import nn

from .. import (
    ModelCapabilities,
    ModelOutput,
    NeighborListOptions,
    System,
    register_autograd_neighbors,
)
from .._quantities import (
    MAX_ANGULAR_MOMENTUM_PER_CATEGORY,
    QUANTITIES_WITH_GRADIENTS,
    STANDARD_QUANTITY_CATEGORIES,
    current_quantity_name,
)
from ..model import (
    AtomisticModel,
    ModelInterface,
)
from ._clebsch_gordan import calculate_cg_coefficients
from ._decompose import decompose_quantity
from ._projections import (
    character_projection_coefficients_from_batch,
    character_projection_tensormap_from_cosets,
)
from ._quadrature import choose_quadrature, get_rotation_quadrature
from ._transformations import (
    O3Transformations,
    max_o3_lambda_in_tensor,
    transform_systems_batched,
    transform_tensormap_batched,
)
from ._utils import (
    copy_tensormap_info,
    group_samples_by_rotated_copy,
    map_selected_atoms_to_rotated_copies,
    restore_input_system_to_samples,
    validate_integer,
)
from ._wigner import RandomRotations


def _check_o3_lambda_limit(
    tensor: TensorMap,
    tensor_description: str,
    max_angular_momentum: int,
    limit_name: str,
) -> None:
    """Check a TensorMap's spherical component ranks against one limit."""
    tensor_max_o3_lambda = max_o3_lambda_in_tensor(tensor)
    if tensor_max_o3_lambda > max_angular_momentum:
        raise ValueError(
            f"{tensor_description} contains o3_lambda={tensor_max_o3_lambda}, "
            f"exceeding {limit_name}={max_angular_momentum}"
        )


def _parse_output_request(requested_name: str) -> Tuple[str, str]:
    """Return the underlying output name and requested calculation."""
    variance_prefix = "o3::variance::"
    character_projection_prefix = "o3::character_projection::"
    unsymmetrized_suffix = "/unsymmetrized"

    if requested_name.startswith(variance_prefix):
        source_name = requested_name[len(variance_prefix) :]
        calculation = "variance"
    elif requested_name.startswith(character_projection_prefix):
        source_name = requested_name[len(character_projection_prefix) :]
        calculation = "character_projection"
    elif requested_name.startswith("o3::"):
        raise ValueError(
            f"requested output '{requested_name}' uses the 'o3::' prefix "
            "reserved by SymmetrizedModel, but is neither a variance nor a "
            "character-projection request"
        )
    elif requested_name.endswith(unsymmetrized_suffix):
        source_name = requested_name[: len(requested_name) - len(unsymmetrized_suffix)]
        calculation = "direct"
    else:
        source_name = requested_name
        calculation = "average"

    if len(source_name) == 0:
        raise ValueError(
            f"requested output '{requested_name}' does not identify an "
            "underlying model output"
        )

    return source_name, calculation


def _group_output_requests(
    outputs: Dict[str, ModelOutput],
) -> Tuple[
    Dict[str, str],
    Dict[str, str],
    Dict[str, str],
    Dict[str, str],
    Dict[str, str],
]:
    """Group public requests by underlying output and calculation.

    The returned dictionaries map each source name to the exact spelling the
    caller requested it under.
    """
    source_sample_kinds: Dict[str, str] = {}
    average_names: Dict[str, str] = {}
    direct_names: Dict[str, str] = {}
    variance_names: Dict[str, str] = {}
    character_projection_names: Dict[str, str] = {}

    for requested_name, output in outputs.items():
        source_name, calculation = _parse_output_request(requested_name)
        sample_kind = output.sample_kind
        if source_name in source_sample_kinds:
            previous_sample_kind = source_sample_kinds[source_name]
            if sample_kind != previous_sample_kind:
                raise ValueError(
                    f"all requests derived from '{source_name}' must use the same "
                    f"sample_kind; got '{previous_sample_kind}' and '{sample_kind}'"
                )
        else:
            source_sample_kinds[source_name] = sample_kind

        if calculation == "average":
            average_names[source_name] = requested_name
        elif calculation == "direct":
            direct_names[source_name] = requested_name
        elif calculation == "variance":
            variance_names[source_name] = requested_name
        else:
            character_projection_names[source_name] = requested_name

    return (
        source_sample_kinds,
        average_names,
        direct_names,
        variance_names,
        character_projection_names,
    )


def _infer_max_angular_momentum(
    names: Dict[str, ModelOutput],
    kind: str,
    argument: str,
) -> int:
    """Guess an angular-momentum limit from standard quantity names."""
    max_angular_momentum = 0
    found_standard = False
    custom_names: List[str] = []
    for name in names.keys():
        quantity = current_quantity_name(name).split("/", 1)[0]
        if quantity == "feature":
            # features are not an irreducible representation of O(3): they are
            # passed through unchanged and never rotated back
            found_standard = True
            continue
        if quantity not in STANDARD_QUANTITY_CATEGORIES:
            # a custom name says nothing about its angular momenta, so it is
            # skipped: if it turns out to carry a larger one and is requested,
            # _check_o3_lambda_limit rejects it at forward time, naming the limit
            custom_names.append(name)
            continue
        found_standard = True
        category = STANDARD_QUANTITY_CATEGORIES[quantity]
        max_angular_momentum = max(
            max_angular_momentum, MAX_ANGULAR_MOMENTUM_PER_CATEGORY[category]
        )

    if not found_standard and len(custom_names) != 0:
        raise ValueError(
            f"no standard quantities were found among the {kind}s "
            f"{custom_names}, please set {argument} explicitly"
        )

    return max_angular_momentum


def _reduce_weighted_centered_batch(
    tensor: TensorMap,
    weights: torch.Tensor,
    input_system_index: int,
    reference: Optional[TensorMap],
    compute_second_moments: bool,
) -> Tuple[
    TensorMap,
    Optional[TensorMap],
    Optional[TensorMap],
    TensorMap,
]:
    """Accumulate one rotation batch's weighted moments, centered on a reference.

    Centering on the first rotated copy keeps both terms of ``E[X^2] - E[X]^2``
    of the order of the variation itself, so their subtraction does not lose
    significant digits to cancellation when the mean response is large.
    """
    n_rotated_copies = weights.numel()
    centered_first_moment_blocks: List[TensorBlock] = []
    second_moment_blocks: List[TensorBlock] = []
    absolute_second_moment_blocks: List[TensorBlock] = []
    reference_blocks: List[TensorBlock] = []

    for key, block in tensor.items():
        values, sample_names, sample_values = group_samples_by_rotated_copy(
            block, n_rotated_copies
        )
        if reference is None:
            # clone so the reference does not keep the full batch tensor alive
            reference_values = values[0].clone()
        else:
            reference_values = reference.block(key).values
            matching_shape = reference_values.dim() + 1 == values.dim()
            if matching_shape:
                for axis in range(reference_values.dim()):
                    if reference_values.size(axis) != values.size(axis + 1):
                        matching_shape = False
            if not matching_shape:
                raise ValueError(
                    "reference and batch block shapes do not match: reference is "
                    f"{list(reference_values.shape)}, batch is {list(values.shape)}"
                )
        centered_values = values - reference_values.unsqueeze(0)

        batch_weights = weights.to(
            dtype=centered_values.dtype,
            device=centered_values.device,
        )
        weight_shape = [centered_values.shape[0]] + [1] * (centered_values.ndim - 1)
        centered_first_moment_values = torch.sum(
            batch_weights.view(weight_shape) * centered_values,
            dim=0,
        )

        samples = restore_input_system_to_samples(
            sample_names,
            sample_values,
            input_system_index,
            device=block.samples.values.device,
        )
        centered_first_moment_blocks.append(
            TensorBlock(
                values=centered_first_moment_values,
                samples=samples,
                components=block.components,
                properties=block.properties,
            )
        )

        if compute_second_moments:
            squared_norms = centered_values**2
            if len(block.components) != 0:
                n_components = 1
                for component in block.components:
                    n_components *= len(component)
                squared_norms = squared_norms.reshape(
                    centered_values.shape[0],
                    centered_values.shape[1],
                    n_components,
                    centered_values.shape[-1],
                ).sum(dim=2)
            moment_weight_shape = [squared_norms.shape[0]] + [1] * (
                squared_norms.ndim - 1
            )
            second_moment_values = torch.sum(
                batch_weights.view(moment_weight_shape) * squared_norms,
                dim=0,
            )
            absolute_second_moment_values = torch.sum(
                torch.abs(batch_weights).view(moment_weight_shape) * squared_norms,
                dim=0,
            )
            second_moment_blocks.append(
                TensorBlock(
                    values=second_moment_values,
                    samples=samples,
                    components=[],
                    properties=block.properties,
                )
            )
            absolute_second_moment_blocks.append(
                TensorBlock(
                    values=absolute_second_moment_values,
                    samples=samples,
                    components=[],
                    properties=block.properties,
                )
            )
        if reference is None:
            reference_blocks.append(
                TensorBlock(
                    values=reference_values,
                    samples=samples,
                    components=block.components,
                    properties=block.properties,
                )
            )

    if reference is None:
        reference = TensorMap(tensor.keys, reference_blocks)

    second_moment: Optional[TensorMap] = None
    absolute_second_moment: Optional[TensorMap] = None
    if compute_second_moments:
        second_moment = TensorMap(tensor.keys, second_moment_blocks)
        absolute_second_moment = TensorMap(
            tensor.keys,
            absolute_second_moment_blocks,
        )

    return (
        TensorMap(tensor.keys, centered_first_moment_blocks),
        second_moment,
        absolute_second_moment,
        reference,
    )


def _add_tensormap_contribution(
    accumulator: Dict[str, TensorMap],
    output_name: str,
    contribution: TensorMap,
) -> None:
    """Add a TensorMap contribution to the running sum for one output."""
    if output_name in accumulator:
        accumulator[output_name] = mts.add(accumulator[output_name], contribution)
    else:
        accumulator[output_name] = contribution


def _component_norm_squared(tensor: TensorMap) -> TensorMap:
    """Return squared values summed over all component axes."""
    blocks: List[TensorBlock] = []
    for block in tensor.blocks():
        values = block.values.square()
        if len(block.components) != 0:
            values = values.flatten(start_dim=1, end_dim=-2).sum(dim=1)
        blocks.append(
            TensorBlock(
                values=values,
                samples=block.samples,
                components=[],
                properties=block.properties,
            )
        )
    return TensorMap(tensor.keys, blocks)


def _clamp_roundoff_negative_diagnostic(
    tensor: TensorMap,
    scale: TensorMap,
    *,
    n_grid_points: int,
    quantity: str,
    max_angular_momentum_grid: int,
) -> TensorMap:
    """Clamp round-off negatives and reject invalid or materially negative values.

    The variance and character projections are non-negative by construction, but
    the finite quadrature evaluates them as differences of large accumulated
    sums, so exact zeros come out as tiny values of either sign. Values within
    the accumulated round-off bound (estimated from ``scale``) are clamped to
    zero; more negative values mean the quadrature did not resolve the response,
    which is reported instead of silently returned.
    """
    blocks: List[TensorBlock] = []
    for key, block in tensor.items():
        scale_values = scale.block(key).values
        if bool(torch.any(~torch.isfinite(block.values)).item()):
            raise ValueError(f"O(3) {quantity} is not finite for block {key.print()}")
        if bool(torch.any(~torch.isfinite(scale_values)).item()):
            raise ValueError(
                f"round-off scale of the O(3) {quantity} is not finite for "
                f"block {key.print()}"
            )

        # TorchScript does not support torch.finfo; use the IEEE-754 values for
        # the floating-point dtypes supported by metatomic models.
        if block.values.dtype == torch.float64:
            epsilon = 2.220446049250313e-16
            tiny = 2.2250738585072014e-308
        elif block.values.dtype == torch.float32:
            epsilon = 1.1920928955078125e-07
            tiny = 1.1754943508222875e-38
        else:
            raise TypeError(
                "O(3) diagnostics require float32 or float64 values, got "
                f"{dtype_name(block.values.dtype)}"
            )

        n_epsilon = n_grid_points * epsilon
        gamma = n_epsilon / (1.0 - n_epsilon)
        tolerance = (
            64.0
            * gamma
            * torch.clamp(
                scale_values,
                min=tiny,
            )
        )
        if bool(torch.any(block.values < -tolerance).item()):
            raise ValueError(
                f"finite O(3) {quantity} is materially negative; the quadrature "
                "does not resolve this response. Increase max_angular_momentum_grid "
                f"above {max_angular_momentum_grid} and check convergence"
            )

        blocks.append(
            TensorBlock(
                values=torch.clamp(block.values, min=0.0),
                samples=block.samples,
                components=block.components,
                properties=block.properties,
            )
        )
    return TensorMap(tensor.keys, blocks)


def _variance_from_centered_moments(
    centered_first_moment: TensorMap,
    centered_second_moment: TensorMap,
    absolute_centered_second_moment: TensorMap,
    *,
    n_grid_points: int,
    max_angular_momentum_grid: int,
) -> TensorMap:
    """Compute a validated component-summed variance from centered moments."""
    centered_first_moment_norm_squared = _component_norm_squared(centered_first_moment)
    variance = mts.subtract(
        centered_second_moment,
        centered_first_moment_norm_squared,
    )
    roundoff_scale = mts.add(
        absolute_centered_second_moment,
        centered_first_moment_norm_squared,
    )
    return _clamp_roundoff_negative_diagnostic(
        variance,
        roundoff_scale,
        n_grid_points=n_grid_points,
        quantity="variance",
        max_angular_momentum_grid=max_angular_momentum_grid,
    )


def _mean_variance_over_components(
    variance: TensorMap,
    component_layout: TensorMap,
) -> TensorMap:
    """Average component-summed variance over each block's components."""
    # both maps were built from the same moments earlier in this forward
    assert variance.keys == component_layout.keys

    blocks: List[TensorBlock] = []
    for key, block in variance.items():
        assert len(block.components) == 0

        layout_block = component_layout.block(key)
        assert (
            layout_block.samples == block.samples
            and layout_block.properties == block.properties
        )

        n_components = 1
        for component in layout_block.components:
            n_components *= len(component)

        blocks.append(
            TensorBlock(
                values=block.values / n_components,
                samples=block.samples,
                components=[],
                properties=block.properties,
            )
        )

    return TensorMap(variance.keys, blocks)


def _differentiable_system(
    system: System,
    positions: torch.Tensor,
    strain: torch.Tensor,
) -> System:
    """Copy ``system`` with ``positions``, and positions and cell strained by
    ``strain``."""
    differentiable = System(
        types=system.types,
        positions=positions @ strain,
        cell=system.cell.detach() @ strain,
        pbc=system.pbc,
    )
    for options in system.known_neighbor_lists():
        neighbors = system.get_neighbor_list(options)
        neighbors = TensorBlock(
            values=neighbors.values.detach(),
            samples=neighbors.samples,
            components=neighbors.components,
            properties=neighbors.properties,
        )
        register_autograd_neighbors(differentiable, neighbors)
        differentiable.add_neighbor_list(options, neighbors)
    for name in system.known_data():
        differentiable.add_data(
            name, system.get_data(name), _private_warn_on_deprecated=False
        )
    return differentiable


def _add_explicit_gradients(
    tensor: TensorMap,
    positions_gradients: List[torch.Tensor],
    strain_gradients: List[torch.Tensor],
    parameters: List[str],
    input_system_index: int,
) -> TensorMap:
    """Attach the requested explicit gradients to the blocks of ``tensor``."""
    device = tensor.device
    xyz = torch.arange(3, dtype=torch.int32, device=device).reshape(-1, 1)
    blocks: List[TensorBlock] = []
    for block_index, block in enumerate(tensor.blocks()):
        result = TensorBlock(
            values=block.values,
            samples=block.samples,
            components=block.components,
            properties=block.properties,
        )
        # gradient values are flattened over the block components and properties
        value_shape = list(block.values.shape[1:])
        for parameter in parameters:
            if parameter == "positions":
                n_atoms = positions_gradients[block_index].shape[0]
                values = positions_gradients[block_index].reshape(
                    [n_atoms, 3] + value_shape
                )
                samples_values = torch.zeros(
                    (n_atoms, 3), dtype=torch.int32, device=device
                )
                samples_values[:, 1] = input_system_index
                samples_values[:, 2] = torch.arange(n_atoms, device=device)
                samples = Labels(
                    ["sample", "system", "atom"], samples_values, assume_unique=True
                )
                components = [Labels(["xyz"], xyz)]
            else:
                values = strain_gradients[block_index].reshape([1, 3, 3] + value_shape)
                samples = Labels(
                    ["sample"], torch.zeros((1, 1), dtype=torch.int32, device=device)
                )
                components = [Labels(["xyz_1"], xyz), Labels(["xyz_2"], xyz)]
            result.add_gradient(
                parameter,
                TensorBlock(
                    values=values,
                    samples=samples,
                    components=components + block.components,
                    properties=block.properties,
                ),
            )
        blocks.append(result)
    return TensorMap(tensor.keys, blocks)


class _SystemSums:
    """Quadrature sums over the operations already evaluated for one group of
    operations of an input System, and the positions and strain its explicit
    gradients are taken with respect to."""

    def __init__(self, positions: torch.Tensor, strain: torch.Tensor):
        self.positions = positions
        self.strain = strain
        # weighted sums of the positions and strain gradients of each block of the
        # averages, flattened over the block components and properties
        self.positions_gradients: Dict[str, List[torch.Tensor]] = {}
        self.strain_gradients: Dict[str, List[torch.Tensor]] = {}
        self.average_references: Dict[str, TensorMap] = {}
        self.average_first_moments: Dict[str, TensorMap] = {}
        self.variance_references: Dict[str, TensorMap] = {}
        self.variance_first_moments: Dict[str, TensorMap] = {}
        self.variance_second_moments: Dict[str, TensorMap] = {}
        self.variance_absolute_second_moments: Dict[str, TensorMap] = {}
        self.proper_character_coefficients: Dict[str, TensorMap] = {}
        self.improper_character_coefficients: Dict[str, TensorMap] = {}


def _select_copies(tensor: TensorMap, start: int, stop: int) -> TensorMap:
    """Select the samples of the Systems ``start:stop`` of a model call, numbered
    from zero."""
    blocks: List[TensorBlock] = []
    for block in tensor.blocks():
        system_column = block.samples.names.index("system")
        system = block.samples.column("system")
        selected = (system >= start) & (system < stop)
        sample_values = block.samples.values[selected]
        sample_values[:, system_column] -= start
        blocks.append(
            TensorBlock(
                values=block.values[selected],
                samples=Labels(block.samples.names, sample_values),
                components=block.components,
                properties=block.properties,
            )
        )
    return TensorMap(tensor.keys, blocks)


def _accumulate_gradients(
    backrotated_outputs: List[Dict[str, TensorMap]],
    weights: List[torch.Tensor],
    chunk_systems: List[int],
    sums: Dict[int, _SystemSums],
):
    """Add the positions and strain gradients of the weighted sums of
    ``backrotated_outputs`` over the copies of each chunk of one model call to the
    sums of the chunk's System, freeing the graph of the call.

    Each System only depends on its own positions and strain, so the gradients of
    all the Systems of the call are computed together, from the sum of the
    targets with the same output name, block, and entry.
    """
    slots: Dict[str, int] = {}
    slot_targets: List[torch.Tensor] = []
    slot_names: List[str] = []
    slot_blocks: List[int] = []
    slot_entries: List[int] = []
    for chunk_index, outputs in enumerate(backrotated_outputs):
        system_sums = sums[chunk_systems[chunk_index]]
        for name, tensor in outputs.items():
            targets: List[torch.Tensor] = []
            for block in tensor.blocks():
                copy_weights = weights[chunk_index][block.samples.column("system")]
                copy_weights = copy_weights.reshape(
                    [-1] + [1] * (block.values.dim() - 1)
                )
                targets.append((copy_weights * block.values).sum(dim=0).reshape(-1))

            if name not in system_sums.positions_gradients:
                positions = system_sums.positions
                system_sums.positions_gradients[name] = [
                    torch.zeros(
                        list(positions.shape) + [target.shape[0]],
                        dtype=positions.dtype,
                        device=positions.device,
                    )
                    for target in targets
                ]
                system_sums.strain_gradients[name] = [
                    torch.zeros(
                        (3, 3, target.shape[0]),
                        dtype=positions.dtype,
                        device=positions.device,
                    )
                    for target in targets
                ]

            for block_index, target in enumerate(targets):
                # outputs that do not depend on the inputs have zero gradients
                if not target.requires_grad:
                    continue
                for entry in range(target.shape[0]):
                    slot = name + "/" + str(block_index) + "/" + str(entry)
                    if slot in slots:
                        slot_index = slots[slot]
                        slot_targets[slot_index] = (
                            slot_targets[slot_index] + target[entry]
                        )
                    else:
                        slots[slot] = len(slot_targets)
                        slot_targets.append(target[entry])
                        slot_names.append(name)
                        slot_blocks.append(block_index)
                        slot_entries.append(entry)

    systems: List[int] = []
    inputs: List[torch.Tensor] = []
    for chunk_index, system_index in enumerate(chunk_systems):
        if len(backrotated_outputs[chunk_index]) != 0 and system_index not in systems:
            systems.append(system_index)
            inputs.append(sums[system_index].positions)
            inputs.append(sums[system_index].strain)

    # the graph is only kept alive until the last gradient of the call
    for slot_index, target in enumerate(slot_targets):
        gradients = torch.autograd.grad(
            [target],
            inputs,
            retain_graph=slot_index + 1 < len(slot_targets),
            allow_unused=True,
        )
        name = slot_names[slot_index]
        block_index = slot_blocks[slot_index]
        entry = slot_entries[slot_index]
        for system_position, system_index in enumerate(systems):
            positions_gradients = sums[system_index].positions_gradients[name]
            strain_gradients = sums[system_index].strain_gradients[name]
            # Systems can have different blocks, without this entry
            if (
                block_index >= len(positions_gradients)
                or entry >= positions_gradients[block_index].shape[-1]
            ):
                continue
            positions_gradient = gradients[2 * system_position]
            strain_gradient = gradients[2 * system_position + 1]
            if positions_gradient is not None:
                positions_gradients[block_index][..., entry] += positions_gradient
            if strain_gradient is not None:
                strain_gradients[block_index][..., entry] += strain_gradient


class SymmetrizedModel(nn.Module):
    """
    Wrap a model with finite-quadrature O(3) averaging and equivariance
    diagnostics.

    Requesting an output declared by the wrapped model returns its O(3)
    average, evaluated over rotated and inverted copies of the input and
    transformed back to the input frame. Requests named
    ``o3::variance::<name>`` return the component-averaged equivariance
    variance of the ``<name>`` output and, when ``max_angular_momentum_character`` is
    set, ``o3::character_projection::<name>`` requests return its unnormalized
    squared character-projection contributions. Outputs whose blocks carry no
    recognized component labels are not rotated back, so their variance
    measures the deviation from invariance only. The definition of these
    quantities, their TensorMap representation, and convergence guidance for
    the quadrature are documented in :ref:`symmetrized-model`.

    Requests named ``<name>/unsymmetrized`` return the ``<name>`` output of the wrapped
    model, evaluated once on the input systems without averaging.

    When an input requires gradients, differentiating an averaged result
    through PyTorch autograd retains the source-model activations from all
    quadrature batches; ``batch_size`` does not bound their total size. Use
    :py:func:`torch.inference_mode` or :py:func:`torch.no_grad` when derivatives
    are not required. Alternatively, averages of per-system outputs (such as
    ``energy``) can be requested with explicit ``"positions"`` and ``"strain"``
    gradients: these are computed with autograd and accumulated one batch at a
    time, so that ``batch_size`` bounds the memory usage. The values of such
    requests are not differentiable with respect to the inputs.

    :param model: underlying :py:class:`ModelInterface`. The :py:meth:`wrap` method
        obtains this module from :py:attr:`AtomisticModel.module`.
    :param max_angular_momentum_target: maximum angular momentum that can be transformed
        back to the input frame when an average or variance of an
        already-spherical output is requested. Cartesian outputs and
        character-only requests are not limited by this value.
    :param max_angular_momentum_input: maximum angular momentum that can be rotated in
        already-spherical custom System data. The default of zero still allows
        Cartesian custom inputs. The ``ModelOutput`` declarations returned by a
        model's ``requested_inputs()`` do not specify which angular momenta
        may occur in the corresponding TensorMaps, so this limit must be
        supplied before export for all required Wigner-D matrices to be
        serialized.
    :param max_angular_momentum_character: maximum angular momentum included in
        character projections. ``None`` disables character-projection outputs; zero
        enables the scalar (``o3_lambda = 0``) contribution only.
    :param max_angular_momentum_grid: quadrature integration degree. If ``None``, use
        the larger of ``2 * max_angular_momentum_target + 1`` and
        ``2 * max_angular_momentum_character`` when character projections are enabled.
        An explicit value must be non-negative and no larger than the highest available
        Lebedev order, 131; a value below ``2 * max_angular_momentum_character`` is
        rejected. Zero replaces the grid by the identity, so that the outputs are only
        averaged over the inversion.
    :param include_inversion: if ``False``, average over the proper rotations only,
        i.e. over SO(3) instead of O(3), without character projections.
    :param random_transformation: if ``True``, compute the averages in a frame
        transformed by a random operation, sampled uniformly from the global PyTorch
        random number generator at every evaluation. The operation is a rotation,
        composed with the inversion with probability 1/2 if ``include_inversion`` is
        ``True``: the inversion is then sampled instead of averaged over, without
        character projections.
    :param batch_size: positive number of transformed systems evaluated in one call to
        ``model``. The transformed copies of several input systems share the same
        call. The default is 32.
    """

    max_angular_momentum_character: Optional[int]
    _requested_inputs: Dict[str, ModelOutput]
    _requested_neighbor_lists: List[NeighborListOptions]
    _source_outputs: Dict[str, ModelOutput]

    def __init__(
        self,
        model: ModelInterface,
        *,
        max_angular_momentum_target: int,
        max_angular_momentum_input: int = 0,
        max_angular_momentum_character: Optional[int] = None,
        max_angular_momentum_grid: Optional[int] = None,
        include_inversion: bool = True,
        random_transformation: bool = False,
        batch_size: int = 32,
    ):
        super().__init__()

        self._model = model
        self._requested_inputs = {}
        self._requested_neighbor_lists = []
        self._source_outputs = {}
        self.max_angular_momentum_target = validate_integer(
            "max_angular_momentum_target", max_angular_momentum_target, 0
        )
        self.max_angular_momentum_input = validate_integer(
            "max_angular_momentum_input", max_angular_momentum_input, 0
        )
        if max_angular_momentum_character is not None:
            max_angular_momentum_character = validate_integer(
                "max_angular_momentum_character", max_angular_momentum_character, 0
            )
        self.max_angular_momentum_character = max_angular_momentum_character
        self.batch_size = validate_integer("batch_size", batch_size, 1)
        self.include_inversion = include_inversion
        self.random_transformation = random_transformation

        if self.max_angular_momentum_character is not None and (
            not include_inversion or random_transformation
        ):
            raise ValueError(
                "character projections require averaging over the inversion, with "
                "include_inversion=True and random_transformation=False"
            )
        # the improper operations are evaluated separately from the proper ones,
        # unless the inversion is sampled at random
        self._n_cosets = 2 if include_inversion and not random_transformation else 1

        if max_angular_momentum_grid is None:
            max_angular_momentum_grid = 2 * self.max_angular_momentum_target + 1
            if self.max_angular_momentum_character is not None:
                max_angular_momentum_grid = max(
                    max_angular_momentum_grid,
                    2 * self.max_angular_momentum_character,
                )
        else:
            max_angular_momentum_grid = validate_integer(
                "max_angular_momentum_grid", max_angular_momentum_grid, 0
            )
        if (
            self.max_angular_momentum_character is not None
            and max_angular_momentum_grid < 2 * self.max_angular_momentum_character
        ):
            raise ValueError(
                "max_angular_momentum_grid must be at least twice "
                "max_angular_momentum_character"
            )
        self.max_angular_momentum_grid = max_angular_momentum_grid

        device = torch.device("cpu")
        dtype = torch.float64
        for parameter in model.parameters():
            device = parameter.device
            dtype = parameter.dtype
            break
        else:
            for buffer in model.buffers():
                device = buffer.device
                dtype = buffer.dtype
                break

        if self.max_angular_momentum_grid == 0:
            # a single point integrates constants exactly
            rotation_matrices = torch.eye(3, dtype=dtype, device=device).unsqueeze(0)
            rotation_weights = torch.ones(1, dtype=dtype, device=device)
        else:
            lebedev_order, n_rotations = choose_quadrature(
                self.max_angular_momentum_grid
            )
            rotations, weights = get_rotation_quadrature(
                lebedev_order,
                n_rotations,
            )
            rotation_matrices = torch.from_numpy(rotations).to(
                dtype=dtype,
                device=device,
            )
            rotation_weights = torch.from_numpy(weights).to(
                dtype=dtype,
                device=device,
            )

        max_angular_momentum_wigner = max(
            self.max_angular_momentum_input,
            self.max_angular_momentum_target,
            0
            if self.max_angular_momentum_character is None
            else self.max_angular_momentum_character,
        )
        self._max_angular_momentum_wigner = max_angular_momentum_wigner

        # a single module holding all the rotations, sliced into batches in forward:
        # TorchScript unrolls loops over a ModuleList, which would inline a copy of
        # the wrapped model for every batch
        self._transformations = O3Transformations(
            rotation_matrices,
            max_angular_momentum_wigner,
        )
        self.register_buffer("_rotation_weights", rotation_weights)
        self._random_rotations = RandomRotations(max_angular_momentum_wigner).to(
            dtype=dtype,
            device=device,
        )

        # `nn.Module` moves metatensor buffers to the dtype and device of this helper
        # tensor, which is created with the default dtype. Make sure it uses the dtype
        # of the model, otherwise `self.to(device)` would also change the dtype of the
        # metatensor buffers. Workaround for https://github.com/metatensor/metatensor/pull/1206,
        # to remove once it is merged and released.
        self._mts_helper = self._mts_helper.to(dtype=dtype, device=device)

        # Clebsch-Gordan coefficients used to decompose Cartesian matrices
        self.register_buffer(
            "_cg_coefficients",
            calculate_cg_coefficients(2, dtype=dtype, device=device),
            persistent=False,
        )

    @staticmethod
    def wrap(
        model: AtomisticModel,
        *,
        max_angular_momentum_target: Optional[int] = None,
        max_angular_momentum_input: Optional[int] = None,
        max_angular_momentum_character: Optional[int] = None,
        max_angular_momentum_grid: Optional[int] = None,
        include_inversion: bool = True,
        random_transformation: bool = False,
        batch_size: int = 32,
    ) -> AtomisticModel:
        """
        Wrap an exported model with O(3) averaging and diagnostics.

        The returned model retains every output declared by ``model`` under its
        original name. Requesting such an output evaluates its O(3) average (SO(3)
        average if ``include_inversion`` is ``False``). Additional outputs named
        ``o3::variance::<name>`` provide the component-averaged equivariance
        variance, unless the identity is the only operation. If
        ``max_angular_momentum_character`` is set, ``o3::character_projection::<name>``
        outputs provide squared character projections through that angular momentum.
        Finally, the ``unsymmetrized`` variants of every output,
        ``<name>/unsymmetrized``, evaluate ``model`` without averaging.

        If ``model`` is itself a wrapper created by this function, the model inside
        it is wrapped again with the new settings, so that the averaging of a saved
        wrapper can be changed.

        The original metadata, requested inputs, neighbor lists, dtype, and compatible
        capabilities are preserved. Per-system averages of energy and custom outputs
        also offer explicit ``"positions"`` and ``"strain"`` gradients, which
        simulation engines such as :py:class:`~metatomic_ase.MetatomicCalculator`
        use when available.

        Constructing a wrapper requires SciPy 1.15 or newer for its Lebedev
        quadrature. SciPy is not required to evaluate a wrapper that has
        already been saved.

        :param model: the :py:class:`AtomisticModel` to wrap
        :param max_angular_momentum_target: maximum angular momentum accepted in
            already-spherical model outputs requested for averaging or variance.
            When ``None``, it is guessed as the largest angular momentum of the
            standard quantities declared by ``model``; non-standard outputs are
            skipped, and an explicit value is required if ``model`` declares
            outputs but none of them is a standard quantity.
        :param max_angular_momentum_input: maximum angular momentum accepted in custom
            System data. When ``None``, it is guessed the same way from the
            quantities in ``model.requested_inputs()``.
        :param max_angular_momentum_character: maximum angular momentum in character
            projections, or ``None`` to disable them
        :param max_angular_momentum_grid: quadrature integration degree, selected
            automatically when ``None``. Zero uses the identity only.
        :param include_inversion: if ``False``, average over SO(3) instead of O(3)
        :param random_transformation: if ``True``, compute the averages in a new random
            frame at every evaluation, sampling the inversion instead of averaging over
            it
        :param batch_size: number of transformed Systems evaluated in one model call
        """
        if not isinstance(model, AtomisticModel):
            raise TypeError(f"model must be an AtomisticModel, got '{type(model)}'")

        capabilities = model.capabilities()
        module = model.module
        # private field: the as-declared output names, deliberately without the
        # deprecation aliases added by the public accessors
        source_outputs = {
            name: capabilities.outputs[name]
            for name in model._model_capabilities_outputs_names
        }
        if isinstance(module, SymmetrizedModel) or (
            isinstance(module, torch.jit.RecursiveScriptModule)
            and module.original_name == "SymmetrizedModel"
        ):
            source_outputs = module._source_outputs
            module = module._model

        if max_angular_momentum_target is None:
            max_angular_momentum_target = _infer_max_angular_momentum(
                source_outputs,
                "output",
                "max_angular_momentum_target",
            )
        if max_angular_momentum_input is None:
            max_angular_momentum_input = _infer_max_angular_momentum(
                model.requested_inputs(use_new_names=True),
                "input",
                "max_angular_momentum_input",
            )

        wrapper = SymmetrizedModel(
            module,
            max_angular_momentum_target=max_angular_momentum_target,
            max_angular_momentum_input=max_angular_momentum_input,
            max_angular_momentum_character=max_angular_momentum_character,
            max_angular_momentum_grid=max_angular_momentum_grid,
            include_inversion=include_inversion,
            random_transformation=random_transformation,
            batch_size=batch_size,
        )
        group = "O(3)" if include_inversion else "SO(3)"
        variance_group = "O(3)" if wrapper._n_cosets == 2 else "SO(3)"

        outputs: Dict[str, ModelOutput] = {}
        for name, source_output in source_outputs.items():
            if name.startswith("o3::"):
                raise ValueError(
                    "the wrapped model output '"
                    + name
                    + "' uses a prefix reserved by SymmetrizedModel"
                )
            if name.endswith("/unsymmetrized"):
                raise ValueError(
                    "the wrapped model output '"
                    + name
                    + "' uses the 'unsymmetrized' variant reserved by SymmetrizedModel"
                )

            average_description = group + " average of the '" + name + "' output."
            unsymmetrized_description = "The '" + name + "' output, without averaging."
            if source_output.description != "":
                average_description += " " + source_output.description
                unsymmetrized_description += " " + source_output.description
            explicit_gradients: List[str] = []
            # custom outputs, containing "::", are free to define gradients, and
            # only atom pair outputs can not be requested per system
            quantity = current_quantity_name(name).split("/", 1)[0]
            if source_output.sample_kind != "atom_pair" and (
                quantity in QUANTITIES_WITH_GRADIENTS or "::" in quantity
            ):
                explicit_gradients = ["positions", "strain"]
            outputs[name] = ModelOutput(
                unit=source_output.unit,
                sample_kind=source_output.sample_kind,
                explicit_gradients=explicit_gradients,
                description=average_description,
            )
            outputs[name + "/unsymmetrized"] = ModelOutput(
                unit=source_output.unit,
                sample_kind=source_output.sample_kind,
                explicit_gradients=explicit_gradients,
                description=unsymmetrized_description,
            )

            squared_unit = ""
            if source_output.unit != "":
                squared_unit = "(" + source_output.unit + ")^2"
            if wrapper._has_variance():
                outputs["o3::variance::" + name] = ModelOutput(
                    unit=squared_unit,
                    sample_kind=source_output.sample_kind,
                    explicit_gradients=[],
                    description=(
                        variance_group
                        + " equivariance variance of the '"
                        + name
                        + "' output for each sample, averaged over components."
                    ),
                )
            if max_angular_momentum_character is not None:
                outputs["o3::character_projection::" + name] = ModelOutput(
                    unit=squared_unit,
                    sample_kind=source_output.sample_kind,
                    explicit_gradients=[],
                    description=(
                        "Unnormalized squared O(3) character-projection "
                        "contributions of the '"
                        + name
                        + "' output, resolved by chi_lambda and chi_sigma."
                    ),
                )

        # private field: the as-declared inputs, deliberately without deprecation
        # aliases
        wrapper._requested_inputs = {
            name: requested_input
            for name, requested_input in model._requested_inputs.items()
        }
        wrapper._source_outputs = source_outputs
        # copy the options: constructing the AtomisticModel below mutates them by
        # adding requestors and setting the length unit
        for options in model.requested_neighbor_lists():
            copied_options = NeighborListOptions(
                options.cutoff,
                options.full_list,
                options.strict,
            )
            for requestor in options.requestors():
                copied_options.add_requestor(requestor)
            wrapper._requested_neighbor_lists.append(copied_options)
        new_capabilities = ModelCapabilities(
            outputs=outputs,
            atomic_types=capabilities.atomic_types,
            interaction_range=capabilities.interaction_range,
            length_unit=capabilities.length_unit,
            supported_devices=capabilities.supported_devices,
            dtype=capabilities.dtype,
        )
        # the dtype of the quadrature buffers follows the parameters of the model, use
        # the declared one instead for models without parameters
        dtype = torch.float32 if capabilities.dtype == "float32" else torch.float64
        return AtomisticModel(
            wrapper.to(dtype=dtype).eval(),
            model.metadata(),
            capabilities=new_capabilities,
        )

    def _has_variance(self) -> bool:
        """Whether there is more than one operation to compute variances over."""
        return self._n_cosets == 2 or self.max_angular_momentum_grid != 0

    def requested_neighbor_lists(self) -> List[NeighborListOptions]:
        """Return the neighbor lists requested by the wrapped model."""
        return self._requested_neighbor_lists

    def requested_inputs(self) -> Dict[str, ModelOutput]:
        """Return the custom System data requested by the wrapped model."""
        return self._requested_inputs

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels],
    ) -> Dict[str, TensorMap]:
        """Evaluate the requested O(3) averages and diagnostics."""
        if len(outputs) == 0:
            empty: Dict[str, TensorMap] = {}
            return empty
        if len(systems) == 0:
            # the metadata of the outputs (keys, sample and property labels) only
            # becomes known by evaluating the wrapped model on at least one
            # system, so there is no way to build correctly-labelled empty results
            raise ValueError("SymmetrizedModel requires at least one System")

        (
            source_sample_kinds,
            average_names,
            direct_names,
            variance_names,
            character_projection_names,
        ) = _group_output_requests(outputs)
        if (
            len(character_projection_names) != 0
            and self.max_angular_momentum_character is None
        ):
            raise ValueError(
                "max_angular_momentum_character must be set to request "
                "character projections"
            )
        if len(variance_names) != 0 and not self._has_variance():
            raise ValueError(
                "variances require more than one operation, they can not be "
                "requested with max_angular_momentum_grid=0 unless "
                "include_inversion=True and random_transformation=False"
            )

        any_explicit_gradients = False
        for requested_name, output in outputs.items():
            if len(output.explicit_gradients) == 0:
                continue
            _, calculation = _parse_output_request(requested_name)
            is_per_system_output = (
                calculation == "average" or calculation == "direct"
            ) and output.sample_kind == "system"
            if not is_per_system_output:
                raise ValueError(
                    "explicit gradients are only supported for per-system outputs, "
                    f"not for '{requested_name}'"
                )
            any_explicit_gradients = True

        integration_dtype = self._transformations.dtype
        if integration_dtype != torch.float64:
            if integration_dtype != torch.float32:
                raise TypeError(
                    "SymmetrizedModel integration buffers must use float32 or "
                    f"float64, got {dtype_name(integration_dtype)}"
                )
            warnings.warn(
                "SymmetrizedModel is running in float32; averages and "
                "diagnostics will be less accurate",
                stacklevel=2,
            )

        if any_explicit_gradients and not torch.is_grad_enabled():
            raise ValueError(
                "explicit gradients are computed with autograd and can not be "
                "requested when it is disabled, e.g. by torch.no_grad() or "
                "torch.inference_mode()"
            )

        for system in systems:
            work_dtype = system.positions.dtype
            work_device = system.positions.device
            if work_dtype != torch.float32 and work_dtype != torch.float64:
                raise TypeError(
                    "SymmetrizedModel requires float32 or float64 Systems, got "
                    f"{dtype_name(work_dtype)}"
                )
            if work_dtype != integration_dtype:
                raise TypeError(
                    "SymmetrizedModel and input Systems must use the same dtype; got "
                    f"{dtype_name(work_dtype)} systems and "
                    f"{dtype_name(integration_dtype)} quadrature"
                )
            if (
                self._transformations.device != work_device
                or self._rotation_weights.device != work_device
            ):
                raise ValueError(
                    "SymmetrizedModel and input Systems must use the same device"
                )

        source_outputs: Dict[str, ModelOutput] = {}
        for names in [
            average_names,
            direct_names,
            variance_names,
            character_projection_names,
        ]:
            for source_name in names:
                source_outputs[source_name] = ModelOutput(
                    sample_kind=source_sample_kinds[source_name],
                )

        average_gradient_parameters: Dict[str, List[str]] = {}
        for source_name, requested_name in average_names.items():
            explicit_gradients = outputs[requested_name].explicit_gradients
            if len(explicit_gradients) != 0:
                average_gradient_parameters[source_name] = explicit_gradients
        direct_gradient_parameters: Dict[str, List[str]] = {}
        for source_name, requested_name in direct_names.items():
            explicit_gradients = outputs[requested_name].explicit_gradients
            if len(explicit_gradients) != 0:
                direct_gradient_parameters[source_name] = explicit_gradients

        averaged_systems = systems
        improper = torch.zeros(
            len(systems), dtype=torch.bool, device=self._rotation_weights.device
        )
        inverse_matrices: Optional[torch.Tensor] = None
        inverse_wigner: List[torch.Tensor] = []
        n_averaged_names = (
            len(average_names) + len(variance_names) + len(character_projection_names)
        )
        if self.random_transformation and n_averaged_names != 0:
            matrices, wigner = self._random_rotations.sample(len(systems))
            if self.include_inversion:
                improper = torch.rand(len(systems), device=improper.device) < 0.5
                matrices = torch.where(improper.reshape(-1, 1, 1), -matrices, matrices)
            averaged_systems = transform_systems_batched(
                systems, matrices, wigner, improper
            )
            inverse_matrices = matrices.transpose(1, 2)
            for wigner_matrices in wigner:
                inverse_wigner.append(wigner_matrices.transpose(1, 2))

        per_output_results = self._evaluate_systems(
            systems,
            averaged_systems,
            source_outputs,
            average_names,
            direct_names,
            variance_names,
            character_projection_names,
            average_gradient_parameters,
            direct_gradient_parameters,
            selected_atoms,
        )

        results: Dict[str, TensorMap] = {}
        for requested_name, system_results in per_output_results.items():
            results[requested_name] = mts.join(
                system_results,
                "samples",
                different_keys="union",
            )

        if inverse_matrices is not None:
            # variances and character projections are invariant, only the
            # averages are transformed back to the input frame
            for requested_name in average_names.values():
                results[requested_name] = transform_tensormap_batched(
                    results[requested_name],
                    inverse_matrices,
                    inverse_wigner,
                    improper,
                    None,
                )

        return results

    def _transform_back(
        self,
        tensor: TensorMap,
        is_improper: bool,
        start: int,
        stop: int,
        direct: bool,
    ) -> TensorMap:
        """Transform outputs of the operations ``start:stop`` to the input frame."""
        if direct:
            return tensor
        return self._transformations.inverse_transform_tensormap(
            tensor, None, is_improper, start, stop
        )

    def _evaluate_systems(
        self,
        systems: List[System],
        averaged_systems: List[System],
        source_outputs: Dict[str, ModelOutput],
        average_names: Dict[str, str],
        direct_names: Dict[str, str],
        variance_names: Dict[str, str],
        character_projection_names: Dict[str, str],
        average_gradient_parameters: Dict[str, List[str]],
        direct_gradient_parameters: Dict[str, List[str]],
        selected_atoms: Optional[Labels],
    ) -> Dict[str, List[TensorMap]]:
        """
        Stream the quadrature of all ``averaged_systems`` through the model, together
        with the untransformed ``systems`` for the outputs in ``direct_names``, with
        the operations of consecutive Systems sharing calls of ``batch_size`` copies.

        Return the results of each System, in order.
        """
        work_dtype = systems[0].positions.dtype
        work_device = systems[0].positions.device

        for system in systems:
            for data_name in system.known_data():
                _check_o3_lambda_limit(
                    system.get_data(data_name),
                    f"custom input '{data_name}'",
                    self.max_angular_momentum_input,
                    "max_angular_momentum_input",
                )

        n_cosets = self._n_cosets
        n_rotations = self._transformations.matrices.size(0)
        n_averaged_names = (
            len(average_names) + len(variance_names) + len(character_projection_names)
        )

        # every System contributes up to two groups of operations, each with its own
        # quadrature sums: the untransformed System for the outputs in direct_names,
        # and the transformed copies for the other outputs
        group_systems: List[int] = []
        group_direct: List[bool] = []
        group_offsets: List[int] = [0]
        for system_index in range(len(systems)):
            if len(direct_names) != 0:
                group_systems.append(system_index)
                group_direct.append(True)
                group_offsets.append(group_offsets[-1] + 1)
            if n_averaged_names != 0:
                group_systems.append(system_index)
                group_direct.append(False)
                group_offsets.append(group_offsets[-1] + n_cosets * n_rotations)

        results: Dict[str, List[TensorMap]] = {}
        for names in [
            average_names,
            direct_names,
            variance_names,
            character_projection_names,
        ]:
            for requested_name in names.values():
                empty_results: List[TensorMap] = []
                results[requested_name] = empty_results

        no_names: Dict[str, str] = {}
        # the outputs, cosets, quadrature points, and gradients of the averaged and
        # direct (unsymmetrized) groups, indexed by int(direct)
        kind_names = [
            [average_names, variance_names, character_projection_names],
            [direct_names, no_names, no_names],
        ]
        kind_cosets = [n_cosets, 1]
        kind_grid_points = [n_cosets * n_rotations, 1]
        kind_gradient_parameters = [
            average_gradient_parameters,
            direct_gradient_parameters,
        ]
        # the blocks without samples in a whole model call, which give their keys
        # to the results
        empty_outputs: Dict[str, TensorMap] = {}
        check_o3_lambda = n_averaged_names != 0
        sums: Dict[int, _SystemSums] = {}
        group = 0
        n_operations = group_offsets[-1]
        for call_start in range(0, n_operations, self.batch_size):
            call_stop = min(call_start + self.batch_size, n_operations)

            # the operations of the call, split into chunks of consecutive rotations
            # of one group and coset
            chunk_groups: List[int] = []
            chunk_improper: List[bool] = []
            chunk_starts: List[int] = []
            chunk_stops: List[int] = []
            operation = call_start
            while operation < call_stop:
                while group_offsets[group + 1] <= operation:
                    group += 1
                group_operation = operation - group_offsets[group]
                start = group_operation % n_rotations
                stop = min(n_rotations, start + call_stop - operation)
                if group_direct[group]:
                    start = 0
                    stop = 1
                chunk_groups.append(group)
                chunk_improper.append(group_operation // n_rotations == 1)
                chunk_starts.append(start)
                chunk_stops.append(stop)
                operation += stop - start

            transformed_systems: List[System] = []
            selected_values: List[torch.Tensor] = []
            differentiable_systems: Dict[int, System] = {}
            for chunk_index, group_index in enumerate(chunk_groups):
                system_index = group_systems[group_index]
                direct = group_direct[group_index]
                system = averaged_systems[system_index]
                gradient_parameters = average_gradient_parameters
                if direct:
                    system = systems[system_index]
                    gradient_parameters = direct_gradient_parameters
                if group_index not in sums:
                    positions = system.positions
                    strain = torch.eye(3, dtype=work_dtype, device=work_device)
                    if len(gradient_parameters) != 0:
                        positions = positions.detach().requires_grad_(True)
                        strain.requires_grad_(True)
                    sums[group_index] = _SystemSums(positions, strain)

                batch_system = system
                if len(gradient_parameters) != 0:
                    # rebuilt for every model call, since computing the gradients
                    # frees the graph of the previous one
                    if group_index not in differentiable_systems:
                        differentiable_systems[group_index] = _differentiable_system(
                            system,
                            sums[group_index].positions,
                            sums[group_index].strain,
                        )
                    batch_system = differentiable_systems[group_index]

                n_copies = chunk_stops[chunk_index] - chunk_starts[chunk_index]
                if selected_atoms is not None:
                    local_selected_atoms = map_selected_atoms_to_rotated_copies(
                        selected_atoms, system_index, n_copies
                    )
                    assert local_selected_atoms is not None
                    values = local_selected_atoms.values.clone()
                    values[:, selected_atoms.names.index("system")] += len(
                        transformed_systems
                    )
                    selected_values.append(values)

                if direct:
                    transformed_systems.append(batch_system)
                else:
                    transformed_systems.extend(
                        self._transformations.transform_systems(
                            [batch_system for _ in range(n_copies)],
                            chunk_improper[chunk_index],
                            chunk_starts[chunk_index],
                            chunk_stops[chunk_index],
                        )
                    )

            call_selected_atoms: Optional[Labels] = None
            if selected_atoms is not None:
                call_selected_atoms = Labels(
                    selected_atoms.names, torch.cat(selected_values)
                )
            raw_outputs = self._model(
                transformed_systems,
                source_outputs,
                call_selected_atoms,
            )
            for source_name in source_outputs:
                if source_name not in raw_outputs:
                    raise ValueError(
                        "underlying model did not return requested output "
                        f"'{source_name}'"
                    )
                raw_tensor = raw_outputs[source_name]
                for block in raw_tensor.blocks():
                    gradient_names = block.gradients_list()
                    if len(gradient_names) != 0:
                        raise ValueError(
                            f"underlying output '{source_name}' contains "
                            f"unsupported explicit gradient '{gradient_names[0]}'"
                        )
                # the component metadata does not change across calls: check it
                # once per output
                if check_o3_lambda and (
                    source_name in average_names or source_name in variance_names
                ):
                    _check_o3_lambda_limit(
                        raw_tensor,
                        f"output '{source_name}'",
                        self.max_angular_momentum_target,
                        "max_angular_momentum_target",
                    )
                empty_keys = raw_tensor.keys.difference(
                    mts.drop_empty_blocks(raw_tensor).keys
                )
                if len(empty_keys) != 0 or len(raw_tensor.keys) == 0:
                    empty = mts.detach(mts.filter_blocks(raw_tensor, empty_keys))
                    if source_name in empty_outputs:
                        empty = mts.join(
                            [empty_outputs[source_name], empty],
                            "samples",
                            different_keys="union",
                        )
                    empty_outputs[source_name] = empty
            check_o3_lambda = False

            chunk_outputs: List[Dict[str, TensorMap]] = []
            chunk_weights: List[torch.Tensor] = []
            copy_offset = 0
            for chunk_index in range(len(chunk_groups)):
                start = chunk_starts[chunk_index]
                stop = chunk_stops[chunk_index]
                outputs: Dict[str, TensorMap] = {}
                for source_name in source_outputs:
                    tensor = raw_outputs[source_name]
                    if len(chunk_groups) != 1:
                        tensor = _select_copies(
                            tensor,
                            copy_offset,
                            copy_offset + stop - start,
                        )
                    # the keys can differ between Systems (e.g. one block per
                    # atomic type), so each System only keeps the blocks with its
                    # own samples
                    tensor = mts.drop_empty_blocks(tensor)
                    if len(tensor.keys) != 0:
                        outputs[source_name] = tensor
                chunk_outputs.append(outputs)
                copy_offset += stop - start

                so3_weights = self._rotation_weights[start:stop]
                if group_direct[chunk_groups[chunk_index]]:
                    so3_weights = torch.ones(
                        1, dtype=so3_weights.dtype, device=work_device
                    )
                chunk_weights.append(so3_weights)

            if len(average_gradient_parameters) + len(direct_gradient_parameters) != 0:
                backrotated_outputs: List[Dict[str, TensorMap]] = []
                o3_weights: List[torch.Tensor] = []
                for chunk_index, outputs in enumerate(chunk_outputs):
                    direct = group_direct[chunk_groups[chunk_index]]
                    backrotated: Dict[str, TensorMap] = {}
                    for source_name in kind_gradient_parameters[int(direct)]:
                        if source_name not in outputs:
                            continue
                        backrotated[source_name] = self._transform_back(
                            outputs[source_name],
                            chunk_improper[chunk_index],
                            chunk_starts[chunk_index],
                            chunk_stops[chunk_index],
                            direct,
                        )
                    backrotated_outputs.append(backrotated)
                    o3_weights.append(
                        chunk_weights[chunk_index] / kind_cosets[int(direct)]
                    )
                _accumulate_gradients(
                    backrotated_outputs, o3_weights, chunk_groups, sums
                )
                for outputs in chunk_outputs:
                    for source_name in outputs.keys():
                        outputs[source_name] = mts.detach(outputs[source_name])

            for chunk_index, group_index in enumerate(chunk_groups):
                direct = group_direct[group_index]
                names = kind_names[int(direct)]
                self._accumulate(
                    sums[group_index],
                    chunk_outputs[chunk_index],
                    group_systems[group_index],
                    chunk_improper[chunk_index],
                    chunk_starts[chunk_index],
                    chunk_stops[chunk_index],
                    chunk_weights[chunk_index],
                    kind_cosets[int(direct)],
                    names[0],
                    names[1],
                    names[2],
                    direct,
                )

            # groups whose last operation was in this call are complete
            for group_index in chunk_groups:
                completed = group_offsets[group_index + 1] <= call_stop
                if completed and group_index in sums:
                    kind = int(group_direct[group_index])
                    names = kind_names[kind]
                    group_results = self._finalize(
                        sums.pop(group_index),
                        group_systems[group_index],
                        kind_grid_points[kind],
                        names[0],
                        names[1],
                        names[2],
                        kind_gradient_parameters[kind],
                        work_dtype,
                        work_device,
                    )
                    for requested_name, result in group_results.items():
                        results[requested_name].append(result)

        # add to the results, as empty blocks, the keys no System has samples in
        no_gradients: Dict[str, List[str]] = {}
        weights = torch.ones(1, dtype=self._transformations.dtype, device=work_device)
        strain = torch.eye(3, dtype=work_dtype, device=work_device)
        for kind in range(2):
            names = kind_names[kind]
            empty_sums = _SystemSums(systems[0].positions, strain)
            for coset in range(kind_cosets[kind]):
                self._accumulate(
                    empty_sums,
                    empty_outputs,
                    0,
                    coset == 1,
                    0,
                    1,
                    weights,
                    kind_cosets[kind],
                    names[0],
                    names[1],
                    names[2],
                    kind == 1,
                )
            group_results = self._finalize(
                empty_sums,
                0,
                kind_grid_points[kind],
                names[0],
                names[1],
                names[2],
                no_gradients,
                work_dtype,
                work_device,
            )
            for requested_name, result in group_results.items():
                results[requested_name].append(result)

        return results

    def _accumulate(
        self,
        sums: _SystemSums,
        outputs: Dict[str, TensorMap],
        input_system_index: int,
        is_improper: bool,
        start: int,
        stop: int,
        so3_weights: torch.Tensor,
        n_cosets: int,
        average_names: Dict[str, str],
        variance_names: Dict[str, str],
        character_projection_names: Dict[str, str],
        direct: bool,
    ):
        """Add the outputs of the operations ``start:stop`` of one coset to the
        quadrature sums of their System."""
        integration_dtype = self._transformations.dtype
        work_device = so3_weights.device
        o3_weights = so3_weights / n_cosets

        inverse_character_wigner_matrices: List[torch.Tensor] = []
        if len(character_projection_names) != 0:
            character_max = self.max_angular_momentum_character
            assert character_max is not None
            for chi_lambda in range(character_max + 1):
                inverse_character_wigner_matrices.append(
                    self._transformations.inverse_wigner_D_matrices(chi_lambda)[
                        start:stop
                    ]
                )

        for source_name, raw_tensor in outputs.items():
            tensor = raw_tensor.to(dtype=integration_dtype, device=work_device)
            if source_name in average_names or source_name in variance_names:
                backrotated = self._transform_back(
                    tensor, is_improper, start, stop, direct
                )

                if source_name in average_names:
                    has_average_reference = source_name in sums.average_references
                    average_reference: Optional[TensorMap] = None
                    if has_average_reference:
                        average_reference = sums.average_references[source_name]
                    (
                        first_moment,
                        _,
                        _,
                        updated_average_reference,
                    ) = _reduce_weighted_centered_batch(
                        backrotated,
                        o3_weights,
                        input_system_index,
                        average_reference,
                        compute_second_moments=False,
                    )
                    if not has_average_reference:
                        updated_average_reference = copy_tensormap_info(
                            source=backrotated,
                            result=updated_average_reference,
                        )
                    sums.average_references[source_name] = updated_average_reference
                    _add_tensormap_contribution(
                        sums.average_first_moments,
                        source_name,
                        first_moment,
                    )

                if source_name in variance_names:
                    diagnostic_tensor = decompose_quantity(
                        source_name, backrotated, self._cg_coefficients
                    )
                    variance_reference: Optional[TensorMap] = None
                    if source_name in sums.variance_references:
                        variance_reference = sums.variance_references[source_name]
                    (
                        first_moment,
                        second_moment,
                        absolute_second_moment,
                        variance_reference,
                    ) = _reduce_weighted_centered_batch(
                        diagnostic_tensor,
                        o3_weights,
                        input_system_index,
                        variance_reference,
                        compute_second_moments=True,
                    )
                    # always computed with compute_second_moments=True
                    assert second_moment is not None
                    assert absolute_second_moment is not None
                    sums.variance_references[source_name] = variance_reference
                    _add_tensormap_contribution(
                        sums.variance_first_moments,
                        source_name,
                        first_moment,
                    )
                    _add_tensormap_contribution(
                        sums.variance_second_moments,
                        source_name,
                        second_moment,
                    )
                    _add_tensormap_contribution(
                        sums.variance_absolute_second_moments,
                        source_name,
                        absolute_second_moment,
                    )

            if source_name in character_projection_names:
                direct_tensor = decompose_quantity(
                    source_name, tensor, self._cg_coefficients
                )
                contribution = character_projection_coefficients_from_batch(
                    direct_tensor,
                    so3_weights,
                    inverse_character_wigner_matrices,
                    input_system_index,
                )
                if is_improper:
                    _add_tensormap_contribution(
                        sums.improper_character_coefficients,
                        source_name,
                        contribution,
                    )
                else:
                    _add_tensormap_contribution(
                        sums.proper_character_coefficients,
                        source_name,
                        contribution,
                    )

    def _finalize(
        self,
        sums: _SystemSums,
        input_system_index: int,
        n_grid_points: int,
        average_names: Dict[str, str],
        variance_names: Dict[str, str],
        character_projection_names: Dict[str, str],
        gradient_parameters: Dict[str, List[str]],
        work_dtype: torch.dtype,
        work_device: torch.device,
    ) -> Dict[str, TensorMap]:
        """Compute the results of one System from its quadrature sums."""
        results: Dict[str, TensorMap] = {}
        for source_name, requested_name in average_names.items():
            if source_name not in sums.average_references:
                continue
            mean = mts.add(
                sums.average_references[source_name],
                sums.average_first_moments[source_name],
            )
            mean = copy_tensormap_info(
                source=sums.average_references[source_name], result=mean
            )
            if source_name in sums.positions_gradients:
                mean = _add_explicit_gradients(
                    mean,
                    sums.positions_gradients[source_name],
                    sums.strain_gradients[source_name],
                    gradient_parameters[source_name],
                    input_system_index,
                )
            results[requested_name] = mean.to(
                dtype=work_dtype,
                device=work_device,
            )

        for source_name, requested_name in variance_names.items():
            if source_name not in sums.variance_references:
                continue
            variance = _variance_from_centered_moments(
                sums.variance_first_moments[source_name],
                sums.variance_second_moments[source_name],
                sums.variance_absolute_second_moments[source_name],
                n_grid_points=n_grid_points,
                max_angular_momentum_grid=self.max_angular_momentum_grid,
            )
            variance = _mean_variance_over_components(
                variance,
                sums.variance_references[source_name],
            )
            results[requested_name] = variance.to(
                dtype=work_dtype,
                device=work_device,
            )

        for source_name, requested_name in character_projection_names.items():
            if source_name not in sums.proper_character_coefficients:
                continue
            projection = character_projection_tensormap_from_cosets(
                sums.proper_character_coefficients[source_name],
                sums.improper_character_coefficients[source_name],
            )
            results[requested_name] = projection.to(
                dtype=work_dtype,
                device=work_device,
            )

        return results
