import warnings
from importlib.resources import files
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from metatensor_torch import Labels, TensorBlock, TensorMap

from .. import (
    ModelMetadata,
    PairListOptions,
    System,
    unit_conversion_factor,
)
from .._legacy import LegacyModelCapabilities, ModelOutput
from .._legacy._model import AtomisticModel


_REQUIRED_D3_TABLES = ("rcov", "r4r2", "c6", "cn_ref")
_REQUIRED_DAMPING = ("a1", "a2", "s8")

# Standard Grimme D3 cutoffs from ``tad_dftd3.defaults`` (atomic units / Bohr).
# Used as defaults when the caller does not specify cutoffs explicitly; we
# convert from Bohr to the wrapped model's length unit at construction.
_D3_DISP_CUTOFF_BOHR = 50.0
_D3_CN_CUTOFF_BOHR = 25.0
_D3_PARAMETERS_NPZ = "dftd3_parameters.npz"

# References to be added to the metadata
_D3_ARCHITECTURE_REFERENCES = [
    "DFT-D3: https://doi.org/10.1063/1.3382344",
    "Becke-Johnson damping: https://doi.org/10.1002/jcc.21759",
]
_D3_TABLES_REFERENCE = "simple-dftd3: https://doi.org/10.21105/joss.07169"
_D3_OUTPUT_DESCRIPTION = "Includes a DFT-D3(BJ) dispersion correction."


def _load_dftd3_parameters(
    dtype: Optional[torch.dtype] = None,
) -> Dict[str, torch.Tensor]:
    """Load the packaged Grimme D3 reference tables.

    The returned tensors are in the atomic-unit convention expected by
    :class:`DFTD3`: ``rcov`` and ``r4r2`` in Bohr, ``c6`` in
    Hartree * Bohr^6, and dimensionless ``cn_ref`` values. The table layout is
    the current pure-PyTorch wrapper layout: ``c6`` has shape ``(Z, Z, M, M)``
    and ``cn_ref`` has shape ``(Z, M)``.
    """

    path = files("metatomic_torch").joinpath("_wrappers", "data", _D3_PARAMETERS_NPZ)
    with path.open("rb") as fd:
        with np.load(fd) as data:
            params = {
                key: torch.from_numpy(data[key].copy()) for key in _REQUIRED_D3_TABLES
            }

    if dtype is not None:
        params = {key: value.to(dtype=dtype) for key, value in params.items()}
    return params


class DFTD3(torch.nn.Module):
    """
    :py:class:`DFTD3` wraps an :py:class:`AtomisticModel` and adds a DFT-D3(BJ)
    dispersion correction to its energy output(s). The three-body correction term is
    **not** included.

    The wrapper can correct multiple output variants at once, each with its own damping
    parameters. For every energy or energy ensemble output key (e.g. ``"energy"`` or
    ``"energy/pbe"`` or ``"energy_ensemble/pbe"``) listed in ``damping_params``, the
    wrapper adds the D3 energy as a differentiable tensor: ``E_corrected = E_base +
    E_D3``.

    The D3 energy is implemented in pure PyTorch and is naturally differentiable:
    ``torch.autograd`` flows from the corrected energy back to ``positions`` and
    ``cell`` through the neighbor list distances. Explicit ``"positions"`` and
    ``"strain"`` gradients of the corrected energies and ensembles, when the wrapped
    model provides them, are corrected with the analytical D3 derivatives. These
    explicit gradients are only supported for per-system energies.

    ``damping_params`` can also be specified for non-conservative outputs such as
    ``"non_conservative_force/<variant>"`` and ``"non_conservative_stress/<variant>"``.
    Non-conservative force/stress outputs are corrected only when their output keys are
    explicitly listed in ``damping_params``; energy damping parameters are not inferred
    for these outputs. The D3 contribution to non-conservative force/stress outputs is
    computed analytically with respect to the neighbor-vector values, including the
    coordination-number dependence of the interpolated C6 coefficients.

    ``selected_atoms`` is supported with the usual domain-decomposition convention: the
    D3 environment is computed with all atoms in each :class:`System`, while pair
    energies are split equally between the two pair endpoints and only the shares
    belonging to selected atoms are added. Per-atom energy outputs use the same
    half-pair split. The explicit gradients of the corrected energies are the ones of
    this partial energy, while the non-conservative outputs of the selected atoms get
    the full D3 forces.

    ``excluded_atom_types`` can be used to disable D3 pair energies involving specific
    atom types, while keeping all atoms in the D3 coordination-number environment. This
    is useful for systems where D3 should not be applied to pairs involving selected
    species, such as common cations.

    The D3 reference tables (``d3_params``) are shared across variants, matching the
    convention that the Grimme reference data is functional independent. The reference
    tables include four sets of parameters, ``rcov`` (dimension of length, Bohr),
    ``r4r2`` (dimension of length, Bohr), ``c6`` (dimension of energy * length^6,
    Hartree * Bohr^6), and ``cn_ref`` (dimensionless). Damping parameters (``a1``,
    ``a2``, ``s8``, ...) are provided per variant. Among these damping parameters, only
    ``a2`` has a dimension of length (Bohr), the others are dimensionless. All D3 tables
    and damping parameters **must** be passed in **atomic units**. The wrapper converts
    the final D3 energy into the wrapped model's energy unit of the corresponding
    output.
    """

    _energy_keys: List[str]
    _energy_units: Dict[str, str]
    _a1: Dict[str, float]
    _a2: Dict[str, float]
    _s8: Dict[str, float]
    _s6: Dict[str, float]
    _force_keys: List[str]
    _stress_keys: List[str]
    _damping_keys: Dict[str, str]
    _force_units: Dict[str, str]
    _stress_units: Dict[str, str]

    def __init__(
        self,
        model: AtomisticModel,
        *,
        damping_params: Dict[str, Dict[str, float]],
        d3_params: Optional[Dict[str, torch.Tensor]] = None,
        cutoff: Optional[float] = None,
        cn_cutoff: Optional[float] = None,
        excluded_atom_types: Optional[List[int]] = None,
    ):
        """
        :param model: the :py:class:`AtomisticModel` to wrap
        :param damping_params: a mapping from an output key to a mapping of damping
            parameters for that output. Keys can be ``"energy[/<variant>]"``,
            ``"energy_ensemble[/<variant>]"``,
            ``"non_conservative_force[/<variant>]"`` or
            ``"non_conservative_stress[/<variant>]"``. Each damping map must provide
            ``a1``, ``a2`` and ``s8``; ``s6`` is optional (defaults to 1.0).
        :param d3_params: shared DFT-D3 reference tables with keys ``"rcov"`` (shape
            ``(Z,)``), ``"r4r2"`` (shape ``(Z,)``), ``"c6"`` (shape ``(Z, Z, M, M)``)
            and ``"cn_ref"`` (shape ``(Z, M)`` — per-element CN reference grid, with
            ``-1`` marking absent slots), where ``Z-1`` is the maximum atomic number
            supported by the wrapped model (because of the 0-based indexing), and ``M``
            is the number of CN reference points. Tables must be in D3 atomic units. If
            ``None``, the packaged Grimme D3 reference tables are used.
        :param cutoff: dispersion-pair cutoff in the wrapped model's length unit. If
            ``None``, defaults to the standard Grimme value of ``50 Bohr`` converted
            into the model's length unit.
        :param cn_cutoff: coordination-number cutoff in the wrapped model's length unit.
            If ``None``, defaults to ``25 Bohr`` converted into the model's length unit.
        :param excluded_atom_types: optional atom types for which D3 pair energies
            should be disabled. Any pair where either endpoint has one of these types
            contributes zero D3 energy. Coordination numbers are still computed with all
            atoms. The wrapped model's atomic types must be real atomic numbers; these
            are used directly to index the D3 parameter tables.
        """
        super().__init__()

        assert isinstance(model, AtomisticModel)

        if d3_params is None:
            d3_params = _load_dftd3_parameters()
        for key in _REQUIRED_D3_TABLES:
            if key not in d3_params:
                raise KeyError(f"missing required D3 parameter table '{key}'")

        if len(damping_params) == 0:
            raise ValueError(
                "DFTD3 requires at least one corrected output in 'damping_params'"
            )

        capabilities = model.capabilities()
        if capabilities.length_unit == "":
            raise ValueError("DFTD3 requires the wrapped model to define a length unit")
        self._length_unit = capabilities.length_unit

        outputs = capabilities.outputs

        self._validate_d3_params(d3_params)
        rcov = d3_params["rcov"]
        r4r2 = d3_params["r4r2"]
        c6 = d3_params["c6"]
        cn_ref = d3_params["cn_ref"]

        bohr_to_model = float(unit_conversion_factor("bohr", self._length_unit))
        if cutoff is None:
            cutoff = _D3_DISP_CUTOFF_BOHR * bohr_to_model
        if cn_cutoff is None:
            cn_cutoff = _D3_CN_CUTOFF_BOHR * bohr_to_model

        if cutoff <= 0.0:
            raise ValueError(f"DFTD3 cutoff must be positive, got {cutoff}")
        if cn_cutoff <= 0.0:
            raise ValueError(f"DFTD3 cn_cutoff must be positive, got {cn_cutoff}")

        max_atomic_type = max(capabilities.atomic_types)
        if max_atomic_type >= rcov.shape[0]:
            warnings.warn(
                "D3 tables do not cover all wrapped-model atomic types: "
                f"maximum atomic type is {max_atomic_type} but tables only "
                f"support up to {rcov.shape[0] - 1}. This will likely cause "
                "out-of-bounds errors in D3 table lookups. Proceed at your own risk.",
                stacklevel=2,
            )

        # The D3 reference tables and damping math run in the model's compute
        # dtype to avoid lossy float32 round-trips for float64 wrapped models.
        if capabilities.dtype == "float64":
            buffer_dtype = torch.float64
        else:
            buffer_dtype = torch.float32

        self.register_buffer("_rcov", rcov.detach().to(dtype=buffer_dtype))
        self.register_buffer("_r4r2", r4r2.detach().to(dtype=buffer_dtype))
        self.register_buffer("_c6", c6.detach().to(dtype=buffer_dtype))
        self.register_buffer("_cn_ref", cn_ref.detach().to(dtype=buffer_dtype))
        if excluded_atom_types is None:
            excluded_atom_types = []
        self.register_buffer(
            "_excluded_atom_types",
            torch.tensor(excluded_atom_types, dtype=torch.int64),
        )

        self._energy_keys = []
        self._energy_units = {}
        self._a1 = {}
        self._a2 = {}
        self._s8 = {}
        self._s6 = {}
        self._force_keys = []
        self._stress_keys = []
        self._damping_keys = {}
        self._force_units = {}
        self._stress_units = {}

        # Register the D3 corrections for the outputs explicitly listed in
        # ``damping_params``.
        damping_method = "bj"
        for output_key, params in damping_params.items():
            is_energy = output_key.split("/")[0] in ["energy", "energy_ensemble"]
            is_force = output_key.split("/")[0] == "non_conservative_force"
            is_stress = output_key.split("/")[0] == "non_conservative_stress"
            if not (is_energy or is_force or is_stress):
                raise ValueError(
                    "DFTD3 damping_params key must be 'energy[/<variant>]', "
                    "'energy_ensemble[/<variant>]', "
                    "'non_conservative_force[/<variant>]' or "
                    f"'non_conservative_stress[/<variant>]', got '{output_key}'"
                )
            if output_key not in outputs:
                raise ValueError(
                    f"DFTD3 cannot correct '{output_key}': the wrapped model "
                    "does not expose this output"
                )
            if is_energy and outputs[output_key].sample_kind not in ["system", "atom"]:
                raise ValueError(
                    f"DFTD3 requires output '{output_key}' to have "
                    "sample_kind='system' or sample_kind='atom'"
                )
            if outputs[output_key].unit == "":
                raise ValueError(
                    f"DFTD3 requires a defined unit for output '{output_key}'"
                )
            for required in _REQUIRED_DAMPING:
                if required not in params:
                    raise KeyError(
                        f"missing required damping parameter '{required}' "
                        f"for output '{output_key}'"
                    )
            method = str(params.get("damping", damping_method))
            if method != "bj":
                raise NotImplementedError(
                    "DFTD3 only implements Becke-Johnson damping; "
                    f"got '{method}' for output '{output_key}'"
                )

            a1 = float(params["a1"])
            a2 = float(params["a2"])
            s8 = float(params["s8"])
            s6 = float(params.get("s6", 1.0))
            # outputs with the same damping parameters share a damping key, so that
            # the D3 corrections are computed once for all of them
            damping_key = output_key
            for other_key in self._a1:
                if (a1, a2, s8, s6) == (
                    self._a1[other_key],
                    self._a2[other_key],
                    self._s8[other_key],
                    self._s6[other_key],
                ):
                    damping_key = other_key
                    break
            if damping_key == output_key:
                self._a1[output_key] = a1
                self._a2[output_key] = a2
                self._s8[output_key] = s8
                self._s6[output_key] = s6
            self._damping_keys[output_key] = damping_key

            if is_energy:
                self._energy_keys.append(output_key)
                self._energy_units[output_key] = outputs[output_key].unit
            elif is_force:
                self._register_non_conservative_output(
                    output_key,
                    outputs[output_key],
                    "atom",
                    self._force_keys,
                    self._force_units,
                )
            else:
                self._register_non_conservative_output(
                    output_key,
                    outputs[output_key],
                    "system",
                    self._stress_keys,
                    self._stress_units,
                )

        self._model = model.module
        self._cutoff = cutoff
        self._cn_cutoff = cn_cutoff
        self._neighbor_cutoff = max(cutoff, cn_cutoff)

        self._requested_pair_lists = model.requested_neighbor_lists()
        self._pair_options = PairListOptions(
            cutoff=self._neighbor_cutoff,
            full_list=False,
            strict=True,
            requested_by=["DFTD3"],
        )

    def requested_neighbor_lists(self) -> List[PairListOptions]:
        return self._requested_pair_lists + [self._pair_options]

    @staticmethod
    def _register_non_conservative_output(
        output_key: str,
        output: ModelOutput,
        sample_kind: str,
        output_keys: List[str],
        units: Dict[str, str],
    ):
        if output.sample_kind != sample_kind:
            raise ValueError(
                f"DFTD3 requires output '{output_key}' to have "
                f"sample_kind='{sample_kind}'"
            )
        if output.unit == "":
            raise ValueError(f"DFTD3 requires a defined unit for output '{output_key}'")

        output_keys.append(output_key)
        units[output_key] = output.unit

    @staticmethod
    def _validate_d3_params(d3_params: Dict[str, torch.Tensor]):
        rcov = d3_params["rcov"]
        r4r2 = d3_params["r4r2"]
        c6 = d3_params["c6"]
        cn_ref = d3_params["cn_ref"]

        for name, tensor in [
            ("rcov", rcov),
            ("r4r2", r4r2),
            ("c6", c6),
            ("cn_ref", cn_ref),
        ]:
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"D3 table '{name}' must be a torch.Tensor")
        if rcov.ndim != 1:
            raise ValueError(f"'rcov' must be 1D, got shape {tuple(rcov.shape)}")
        if r4r2.ndim != 1:
            raise ValueError(f"'r4r2' must be 1D, got shape {tuple(r4r2.shape)}")
        if c6.ndim != 4:
            raise ValueError(f"'c6' must be 4D, got shape {tuple(c6.shape)}")
        if cn_ref.ndim != 2:
            raise ValueError(f"'cn_ref' must be 2D, got shape {tuple(cn_ref.shape)}")
        if c6.shape[0] != c6.shape[1]:
            raise ValueError(
                f"'c6' must be square in its first two axes, got shape "
                f"{tuple(c6.shape)}"
            )
        if c6.shape[2] != c6.shape[3]:
            raise ValueError(
                f"'c6' must be square in its last two axes, got shape {tuple(c6.shape)}"
            )
        if cn_ref.shape[0] != c6.shape[0]:
            raise ValueError(
                f"'cn_ref' first axis must match 'c6' first axis, got "
                f"{cn_ref.shape[0]} vs {c6.shape[0]} vs {c6.shape[0]}"
            )
        if cn_ref.shape[1] != c6.shape[2]:
            raise ValueError(
                f"'cn_ref' second axis must match 'c6' last axis, got "
                f"{cn_ref.shape[1]} vs {c6.shape[2]} vs {c6.shape[2]}"
            )
        if rcov.shape[0] < c6.shape[0] or r4r2.shape[0] < c6.shape[0]:
            raise ValueError(
                f"'rcov' and 'r4r2' must cover at least 'c6' first axis "
                f"length ({c6.shape[0]}), got {rcov.shape[0]} and {r4r2.shape[0]}"
            )

        valid_c6_support = cn_ref >= 0.0
        both_valid = (
            valid_c6_support[:, None, :, None] & valid_c6_support[None, :, None, :]
        )
        if not torch.all(c6[both_valid] > 0.0):
            raise ValueError(
                "D3 table 'c6' must be positive for all pairs of valid CN reference "
                "grid points, but some entries are non-positive"
            )

    @staticmethod
    def wrap(
        model: AtomisticModel,
        *,
        damping_params: Dict[str, Dict[str, float]],
        d3_params: Optional[Dict[str, torch.Tensor]] = None,
        cutoff: Optional[float] = None,
        cn_cutoff: Optional[float] = None,
        excluded_atom_types: Optional[List[int]] = None,
    ) -> AtomisticModel:
        """Wrap ``model`` with a differentiable DFT-D3(BJ) energy correction.

        The returned :py:class:`AtomisticModel` has the same outputs as the
        input, but each output listed in ``damping_params`` is corrected by
        the corresponding D3 contribution. The correction is differentiable so the
        standard autograd path produces D3-corrected conservative forces
        and stress.

        The metadata of ``model`` is kept, with the DFT-D3(BJ) references added
        to its ``references``, and the corrected outputs and the dispersion
        cutoff listed in its ``description``. The ``description`` of every
        corrected output also mentions the correction.

        :param model: see the documentation of :class:`DFTD3`
        :param damping_params: see the documentation of :class:`DFTD3`
        :param d3_params: see the documentation of :class:`DFTD3`
        :param cutoff: see the documentation of :class:`DFTD3`
        :param cn_cutoff: see the documentation of :class:`DFTD3`
        :param excluded_atom_types: see the documentation of :class:`DFTD3`
        """
        wrapper = DFTD3(
            model=model.eval(),
            damping_params=damping_params,
            d3_params=d3_params,
            cutoff=cutoff,
            cn_cutoff=cn_cutoff,
            excluded_atom_types=excluded_atom_types,
        )

        capabilities = model.capabilities()
        supported_devices = [device for device in capabilities.supported_devices]
        if len(supported_devices) == 0:
            raise ValueError(
                "DFTD3 only supports CPU and CUDA devices, but the wrapped "
                f"model declares {capabilities.supported_devices}"
            )

        # ``AtomisticModel.capabilities()`` includes compatibility aliases for
        # deprecated output names. Keep only the names declared by the input
        # model; ``AtomisticModel`` will add aliases again if needed.
        corrected_outputs = (
            wrapper._energy_keys + wrapper._force_keys + wrapper._stress_keys
        )
        declared_outputs = {}
        for name in model._model_capabilities_outputs_names:
            output = capabilities.outputs[name]
            if name in corrected_outputs:
                # a new ModelOutput, since ``output`` is shared with ``model``
                output = ModelOutput(
                    quantity=output.quantity,
                    unit=output.unit,
                    sample_kind=output.sample_kind,
                    explicit_gradients=output.explicit_gradients,
                    description=output.description + " " + _D3_OUTPUT_DESCRIPTION
                    if output.description
                    else _D3_OUTPUT_DESCRIPTION,
                )
            declared_outputs[name] = output

        new_capabilities = LegacyModelCapabilities(
            outputs=declared_outputs,
            atomic_types=capabilities.atomic_types,
            interaction_range=max(
                capabilities.interaction_range, wrapper._neighbor_cutoff
            ),
            length_unit=capabilities.length_unit,
            supported_devices=supported_devices,
            dtype=capabilities.dtype,
        )

        metadata = model.metadata()
        references = {key: list(value) for key, value in metadata.references.items()}
        new_references = {"architecture": _D3_ARCHITECTURE_REFERENCES}
        if d3_params is None:
            new_references["implementation"] = [_D3_TABLES_REFERENCE]
        for key, key_references in new_references.items():
            existing = references.setdefault(key, [])
            existing.extend(ref for ref in key_references if ref not in existing)

        # in the declaration order of the outputs. Outputs corrected under the alias
        # of a deprecated name are not declared, and hence not listed
        corrected_names = [
            name for name in declared_outputs if name in corrected_outputs
        ]
        description = metadata.description
        if len(corrected_names) > 0:
            if len(corrected_names) == 1:
                outputs_description = f"The {corrected_names[0]} output includes"
            else:
                outputs_description = (
                    f"The {', '.join(corrected_names[:-1])} and "
                    f"{corrected_names[-1]} outputs include"
                )
            d3_description = (
                f"{outputs_description} a DFT-D3(BJ) dispersion correction, with a "
                f"{wrapper._cutoff:g} {capabilities.length_unit} cutoff."
            )
            description = " ".join(
                part for part in (description, d3_description) if part
            )

        new_metadata = ModelMetadata(
            name=metadata.name,
            description=description,
            authors=metadata.authors,
            references=references,
            extra=metadata.extra,
        )
        return AtomisticModel(
            wrapper.eval(), new_metadata, capabilities=new_capabilities
        )

    @staticmethod
    def _cn_counting_term(
        dist: torch.Tensor,
        r_cov_pair: torch.Tensor,
        compute_derivative: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-pair D3 CN counting function ``1 / (1 + exp(-k_cn * (r_cov / r - 1)))``
        and, optionally, its derivative ``d term / d r``.

        ``k_cn`` is hardcoded to match tad_dftd3.
        Ref: k_1 in Section 2.E of https://doi.org/10.1063/1.3382344
        In the ref above, you can also find a parameter k_2 = 4/3, but in the latest
        tad-dftd3 codebase, this is set to 1, see https://github.com/tad-mctc/tad-mctc/blob/0d3bb31018520fb8a85bc79c000d4aae01f51235/src/tad_mctc/ncoord/count.py#L51-L72

        The ``clamp(exponent, max=100.0)`` matches tad_mctc's stable sigmoid, see
        https://github.com/tad-mctc/tad-mctc/blob/0d3bb31018520fb8a85bc79c000d4aae01f51235/src/tad_mctc/storch/elemental.py#L34-L78
        """
        k_cn: float = 16.0
        dist_safe = torch.clamp(dist, min=1e-10)
        raw_exponent = -k_cn * (r_cov_pair / dist_safe - 1.0)
        exponent = torch.clamp(raw_exponent, max=100.0)
        term = 1.0 / (1.0 + torch.exp(exponent))
        if not compute_derivative:
            return term, torch.empty(0, dtype=term.dtype, device=term.device)

        active = (raw_exponent <= 100.0) & (dist >= 1e-10)
        dterm_ddist = -term * (1.0 - term) * k_cn * r_cov_pair / (dist_safe * dist_safe)
        dterm_ddist = torch.where(active, dterm_ddist, torch.zeros_like(dterm_ddist))
        return term, dterm_ddist

    def _compute_cn(
        self,
        atomic_numbers: torch.Tensor,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
        dist: torch.Tensor,
        compute_derivative: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the D3 coordination number for every atom.

        The shared half neighbor list visits each pair once; the CN
        contribution is symmetric, so we add it to both atoms. If the shared
        list was built with a larger dispersion cutoff, filter back to the CN
        cutoff before evaluating the counting function.

        Returns ``(cn, dterm_ddist, cn_pair_mask)`` where ``cn_pair_mask`` is a
        bool tensor over the input pairs (``True`` for pairs within
        ``cn_cutoff``), and ``dterm_ddist`` is the per-pair derivative of the
        counting term on those kept pairs (empty if
        ``compute_derivative=False``).
        """
        if self._cn_cutoff < self._neighbor_cutoff:
            cn_pair_mask = dist <= self._cn_cutoff * unit_conversion_factor(
                self._length_unit, "bohr"
            )
            idx_i_cn = idx_i[cn_pair_mask]
            idx_j_cn = idx_j[cn_pair_mask]
            dist_cn = dist[cn_pair_mask]
        else:
            cn_pair_mask = torch.ones(
                dist.shape[0], dtype=torch.bool, device=dist.device
            )
            idx_i_cn, idx_j_cn, dist_cn = idx_i, idx_j, dist

        z_i = atomic_numbers[idx_i_cn]
        z_j = atomic_numbers[idx_j_cn]
        r_cov_pair = self._rcov[z_i] + self._rcov[z_j]

        term, dterm_ddist = self._cn_counting_term(
            dist_cn, r_cov_pair, compute_derivative=compute_derivative
        )

        n_atoms = atomic_numbers.shape[0]
        cn = torch.zeros(n_atoms, dtype=term.dtype, device=term.device)
        cn = cn.index_add(0, idx_i_cn, term)
        cn = cn.index_add(0, idx_j_cn, term)
        return cn, dterm_ddist, cn_pair_mask

    def _compute_weights(
        self,
        atomic_numbers: torch.Tensor,
        cn: torch.Tensor,
        compute_derivatives: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-atom Gaussian weights over the (Z, M) reference CN grid.

        For each atom A, ``w_A^k = exp(-k_w * (CN_A - CN_ref_A^k)^2)``,
        with absent reference slots (``CN_ref < 0``) zeroed out, then
        normalized so that ``sum_k w_A^k = 1``. If ``compute_derivatives`` is
        true, also return ``dw_A^k / dCN_A`` for the analytical direct-force
        path.
        """
        # Gaussian weighting steepness on (CN - CN_ref)^2, hardcoded to
        # match tad_dftd3.
        # Ref: k_3 in Section 2.E of https://doi.org/10.1063/1.3382344
        k_weight: float = 4.0

        ref_cn_i = self._cn_ref[atomic_numbers]  # (n_atoms, M)
        # CN references can be zero, e.g. Noble gases,
        # negative values (-1) mean invalid references
        mask = ref_cn_i >= 0.0

        # Match tad-dftd3's numerics, but use a log-sum-exp normalization
        # instead of dividing by tiny raw Gaussian sums. In float32,
        # transition-metal CN values far from all reference points can produce
        # norms around 1e-30; a direct division creates unstable backward
        # intermediates even if the forward value is finite.
        diff = (cn.unsqueeze(1) - ref_cn_i).to(dtype=torch.float64)
        log_w = -k_weight * diff.pow(2)
        neg_inf = torch.full_like(log_w, -torch.inf)
        log_w = torch.where(mask, log_w, neg_inf)

        max_log_w, _ = log_w.max(dim=1, keepdim=True)
        w = torch.exp(log_w - max_log_w)
        w = torch.where(mask, w, torch.zeros_like(w))

        norm = w.sum(dim=1, keepdim=True)
        w_normalized = w / norm
        weights = w_normalized.to(dtype=cn.dtype)

        if not compute_derivatives:
            return weights, torch.empty(0, dtype=cn.dtype, device=cn.device)

        dlog_w = -2.0 * k_weight * diff
        dlog_w = torch.where(mask, dlog_w, torch.zeros_like(dlog_w))
        mean_dlog_w = (w_normalized * dlog_w).sum(dim=1, keepdim=True)
        dw_dcn = w_normalized * (dlog_w - mean_dlog_w)

        return weights, dw_dcn.to(dtype=cn.dtype)

    def _compute_c6_pairs(
        self,
        atomic_numbers: torch.Tensor,
        weights: torch.Tensor,
        dweights_dcn: torch.Tensor,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
        compute_derivatives: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Effective ``C6_AB`` (and optionally its CN derivatives) for each
        neighbor-list pair.
        """
        n_atoms = atomic_numbers.shape[0]
        pair_keys = idx_i * n_atoms + idx_j
        # only compute the unique pairs, since the coefficients are only dependent on
        # the element and coordination environment, and atoms in the periodic images
        # have the same environment
        # can accelerate a lot for the case of small system with large cutoff
        unique_keys, inverse = torch.unique(pair_keys, return_inverse=True)
        unique_i = torch.div(unique_keys, n_atoms, rounding_mode="floor")
        unique_j = unique_keys - unique_i * n_atoms

        c6_pairs, dc6_dcn_i, dc6_dcn_j = self._compute_c6_unique_pairs(
            atomic_numbers,
            weights,
            dweights_dcn,
            unique_i,
            unique_j,
            compute_derivatives=compute_derivatives,
        )

        # map the unique pair results back to the original pair list
        c6_pairs = c6_pairs.index_select(0, inverse)
        if compute_derivatives:
            dc6_dcn_i = dc6_dcn_i.index_select(0, inverse)
            dc6_dcn_j = dc6_dcn_j.index_select(0, inverse)
        return c6_pairs, dc6_dcn_i, dc6_dcn_j

    def _compute_c6_unique_pairs(
        self,
        atomic_numbers: torch.Tensor,
        weights: torch.Tensor,
        dweights_dcn: torch.Tensor,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
        compute_derivatives: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Effective ``C6_AB`` for each atom pair via the (M, M)
        reference grid contracted against the per-atom CN weights.

        Zero C6 reference entries are missing D3 reference points, not physical
        zero-C6 environments, so exclude them from the pair-specific
        normalization denominator. I haven't found a clear statement of this in the D3
        literature, but I checked the values of C6, and the smallest nonzero entry is
        0.9311.

        If ``compute_derivatives`` is true, also return derivatives
        with respect to the two endpoint CN values.
        """
        z_i = atomic_numbers[idx_i]
        z_j = atomic_numbers[idx_j]

        w_i = weights[idx_i]  # (P, M)
        w_j = weights[idx_j]
        c6_ref_pairs = self._c6[z_i, z_j]  # (P, M, M)

        weighted_c6 = torch.bmm(w_i.unsqueeze(1), c6_ref_pairs).squeeze(1)
        c6_pairs = (weighted_c6 * w_j).sum(dim=1)

        if not compute_derivatives:
            empty = torch.empty(0, dtype=c6_pairs.dtype, device=c6_pairs.device)
            return c6_pairs, empty, empty

        # Calculate the derivative
        dw_i = dweights_dcn[idx_i]
        dw_j = dweights_dcn[idx_j]
        dc6_dcn_i = (torch.bmm(dw_i.unsqueeze(1), c6_ref_pairs).squeeze(1) * w_j).sum(
            dim=1
        )
        dc6_dcn_j = (weighted_c6 * dw_j).sum(dim=1)
        return c6_pairs, dc6_dcn_i, dc6_dcn_j

    def _excluded_pair_mask(
        self,
        atomic_numbers: torch.Tensor,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
    ) -> torch.Tensor:
        """Per-pair bool mask: ``True`` for pairs to keep (i.e. neither endpoint
        has a type in :attr:`_excluded_atom_types`)."""
        excluded_atom_types = self._excluded_atom_types.to(device=atomic_numbers.device)
        z_i = atomic_numbers[idx_i]
        z_j = atomic_numbers[idx_j]
        excluded_i = (z_i.unsqueeze(1) == excluded_atom_types.unsqueeze(0)).any(dim=1)
        excluded_j = (z_j.unsqueeze(1) == excluded_atom_types.unsqueeze(0)).any(dim=1)
        return ~(excluded_i | excluded_j)

    def _bj_damping_terms(
        self,
        atomic_numbers: torch.Tensor,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
        dist: torch.Tensor,
        a1: float,
        a2: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Shared Becke-Johnson damping geometry for a set of pairs.

        Returns ``(qq, denom6, denom8)`` with ``qq = 3 * r4r2_i * r4r2_j``
        (so ``R0 = sqrt(qq)``) and ``denom_n = dist^n + cutoff_r^n`` where
        ``cutoff_r = a1 * R0 + a2``.
        """
        # C8 = C6 * 3 * Q_A * Q_B, with Q stored as r4r2 (length unit).
        # This means R0 = sqrt(C8 / C6) simplifies to sqrt(3 * Q_A * Q_B).
        z_i = atomic_numbers[idx_i]
        z_j = atomic_numbers[idx_j]
        qq = 3.0 * self._r4r2[z_i] * self._r4r2[z_j]
        cutoff_r = a1 * torch.sqrt(qq) + a2

        dist2 = dist * dist
        dist4 = dist2 * dist2
        dist6 = dist4 * dist2
        dist8 = dist4 * dist4

        cutoff2 = cutoff_r * cutoff_r
        cutoff4 = cutoff2 * cutoff2
        cutoff6 = cutoff4 * cutoff2
        cutoff8 = cutoff4 * cutoff4

        denom6 = dist6 + cutoff6
        denom8 = dist8 + cutoff8
        return qq, denom6, denom8

    def _compute_pair_energies(
        self,
        atomic_numbers: torch.Tensor,
        c6_pairs: torch.Tensor,
        idx_i: torch.Tensor,
        idx_j: torch.Tensor,
        dist: torch.Tensor,
        a1: float,
        a2: float,
        s6: float,
        s8: float,
    ) -> torch.Tensor:
        """Becke-Johnson damped energy for every half-list pair."""
        qq, denom6, denom8 = self._bj_damping_terms(
            atomic_numbers, idx_i, idx_j, dist, a1, a2
        )
        c8_pairs = c6_pairs * qq

        e6 = -(c6_pairs / denom6)
        e8 = -(c8_pairs / denom8)

        energy_pairs = s6 * e6 + s8 * e8
        return energy_pairs

    @staticmethod
    def _selected_atoms_for_system(
        selected_atoms: Optional[Labels], system_index: int
    ) -> Optional[torch.Tensor]:
        if selected_atoms is None:
            return None

        selected_values = selected_atoms.values.to(torch.int64)
        mask = selected_values[:, 0] == system_index
        return selected_values[mask, 1]

    @staticmethod
    def _system_sample_indices(block: TensorBlock) -> torch.Tensor:
        return block.samples.values[:, 0].to(torch.int64)

    @staticmethod
    def _atom_sample_indices(block: TensorBlock, systems: List[System]) -> torch.Tensor:
        sample_values = block.samples.values.to(torch.int64)
        offsets = torch.jit.annotate(List[int], [])
        offset = 0
        for system in systems:
            offsets.append(offset)
            offset += system.positions.shape[0]

        offset_tensor = torch.tensor(
            offsets, dtype=torch.int64, device=sample_values.device
        )
        return offset_tensor[sample_values[:, 0]] + sample_values[:, 1]

    def _neighbor_pairs(
        self, system: System
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pairs = system.pairs(self._pair_options)
        sample_values = pairs.samples.values.to(torch.int64)
        idx_i = sample_values[:, 0]
        idx_j = sample_values[:, 1]
        return idx_i, idx_j, pairs.values

    def _d3_atomic_energies(
        self,
        system: System,
        damping_keys: List[str],
    ) -> List[torch.Tensor]:
        """D3 atomic energies in Hartree, for each of the ``damping_keys``. The
        damping-independent terms (CN, weights, C6) are computed once and reused, if
        different ``damping_keys`` are requested."""
        idx_i, idx_j, neighbor_values = self._neighbor_pairs(system)

        atomic_numbers = system.types.to(torch.int64)

        dist = torch.linalg.vector_norm(neighbor_values, dim=1).squeeze(
            -1
        ) * unit_conversion_factor(self._length_unit, "bohr")

        cn, _, _ = self._compute_cn(atomic_numbers, idx_i, idx_j, dist)
        weights, dummy_dweights_dcn = self._compute_weights(atomic_numbers, cn)

        # We select pairs that are within the cutoff and not excluded by type before
        # computing.
        if self._cutoff < self._neighbor_cutoff:
            mask = dist <= self._cutoff * unit_conversion_factor(
                self._length_unit, "bohr"
            )
            idx_i, idx_j, dist = idx_i[mask], idx_j[mask], dist[mask]
        if self._excluded_atom_types.numel() != 0:
            keep_pair = self._excluded_pair_mask(atomic_numbers, idx_i, idx_j)
            idx_i, idx_j, dist = idx_i[keep_pair], idx_j[keep_pair], dist[keep_pair]

        c6_pairs, _, _ = self._compute_c6_pairs(
            atomic_numbers, weights, dummy_dweights_dcn, idx_i, idx_j
        )

        all_atomic_energies: List[torch.Tensor] = []
        for damping_key in damping_keys:
            energy_pairs = self._compute_pair_energies(
                atomic_numbers,
                c6_pairs,
                idx_i,
                idx_j,
                dist,
                a1=self._a1[damping_key],
                a2=self._a2[damping_key],
                s6=self._s6[damping_key],
                s8=self._s8[damping_key],
            )
            atomic_energies = torch.zeros(
                atomic_numbers.shape[0],
                dtype=energy_pairs.dtype,
                device=energy_pairs.device,
            )
            half_pair_energies = 0.5 * energy_pairs
            atomic_energies = atomic_energies.index_add(0, idx_i, half_pair_energies)
            atomic_energies = atomic_energies.index_add(0, idx_j, half_pair_energies)
            all_atomic_energies.append(atomic_energies)
        return all_atomic_energies

    def _d3_direct_derivatives(
        self,
        system: System,
        damping_keys: List[str],
        selected_atom_indices: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """D3 forces and virials in ``Hartree / length`` and ``Hartree``, where
        ``length`` is the wrapped model's length unit, for each of the
        ``damping_keys``. The damping-independent terms (CN, weights, C6 and their
        derivatives) are computed once and reused, if different ``damping_keys`` are
        requested.

        With ``selected_atom_indices``, these are the derivatives of the D3 energy of
        the selected atoms only, where every pair contributes the shares of its
        selected endpoints."""
        idx_i, idx_j, neighbor_values = self._neighbor_pairs(system)
        n_atoms = system.positions.shape[0]
        all_forces: List[torch.Tensor] = []
        all_virials: List[torch.Tensor] = []

        if neighbor_values.numel() == 0:
            for _ in damping_keys:
                all_forces.append(
                    torch.zeros(
                        n_atoms,
                        3,
                        dtype=neighbor_values.dtype,
                        device=neighbor_values.device,
                    )
                )
                all_virials.append(
                    torch.zeros(
                        3,
                        3,
                        dtype=neighbor_values.dtype,
                        device=neighbor_values.device,
                    )
                )
            return all_forces, all_virials

        pair_vectors = neighbor_values.detach().squeeze(-1)
        dist_model = torch.linalg.vector_norm(pair_vectors, dim=1)
        length_to_bohr = unit_conversion_factor(self._length_unit, "bohr")
        dist = dist_model * length_to_bohr

        atomic_numbers = system.types.to(torch.int64)
        cn, dcn_ddist, cn_pair_mask = self._compute_cn(
            atomic_numbers, idx_i, idx_j, dist, compute_derivative=True
        )
        weights, dweights_dcn = self._compute_weights(
            atomic_numbers, cn, compute_derivatives=True
        )

        pair_indices = torch.arange(
            dist.shape[0], dtype=torch.int64, device=dist.device
        )
        energy_pair_mask = torch.ones(
            dist.shape[0], dtype=torch.bool, device=dist.device
        )
        if self._cutoff < self._neighbor_cutoff:
            energy_pair_mask = dist <= self._cutoff * length_to_bohr

        if self._excluded_atom_types.numel() != 0:
            energy_pair_mask = energy_pair_mask & self._excluded_pair_mask(
                atomic_numbers, idx_i, idx_j
            )

        energy_pair_indices = pair_indices[energy_pair_mask]
        idx_i_energy = idx_i[energy_pair_mask]
        idx_j_energy = idx_j[energy_pair_mask]
        dist_energy = dist[energy_pair_mask]
        c6_pairs = torch.zeros_like(dist_energy)
        dc6_dcn_i = torch.zeros_like(dist_energy)
        dc6_dcn_j = torch.zeros_like(dist_energy)
        if energy_pair_indices.numel() != 0:
            c6_pairs, dc6_dcn_i, dc6_dcn_j = self._compute_c6_pairs(
                atomic_numbers,
                weights,
                dweights_dcn,
                idx_i_energy,
                idx_j_energy,
                compute_derivatives=True,
            )

        pair_weights: Optional[torch.Tensor] = None
        if selected_atom_indices is not None:
            is_selected = torch.zeros(n_atoms, dtype=dist.dtype, device=dist.device)
            is_selected = is_selected.index_fill(0, selected_atom_indices, 1.0)
            pair_weights = 0.5 * (is_selected[idx_i_energy] + is_selected[idx_j_energy])

        cn_pair_indices = pair_indices[cn_pair_mask]
        idx_i_cn, idx_j_cn = idx_i[cn_pair_mask], idx_j[cn_pair_mask]

        dist_model_safe = torch.clamp(dist_model, min=1e-20)
        nonzero_dist = (dist_model > 1e-20).unsqueeze(1)

        for damping_key in damping_keys:
            dE_dcn = torch.zeros(
                n_atoms,
                dtype=neighbor_values.dtype,
                device=neighbor_values.device,
            )
            dE_ddist = torch.zeros_like(dist)

            if energy_pair_indices.numel() != 0:
                qq, denom6, denom8 = self._bj_damping_terms(
                    atomic_numbers,
                    idx_i_energy,
                    idx_j_energy,
                    dist_energy,
                    self._a1[damping_key],
                    self._a2[damping_key],
                )

                dist2 = dist_energy * dist_energy
                dist4 = dist2 * dist2
                dist5 = dist4 * dist_energy
                dist7 = dist4 * dist2 * dist_energy

                inv_denom6 = 1.0 / denom6
                inv_denom8 = 1.0 / denom8
                damp_sum = (
                    self._s6[damping_key] * inv_denom6
                    + self._s8[damping_key] * qq * inv_denom8
                )

                direct_dE_ddist = c6_pairs * (
                    6.0 * self._s6[damping_key] * dist5 * inv_denom6 * inv_denom6
                    + 8.0 * self._s8[damping_key] * qq * dist7 * inv_denom8 * inv_denom8
                )
                dE_dc6 = -damp_sum
                if pair_weights is not None:
                    direct_dE_ddist = pair_weights * direct_dE_ddist
                    dE_dc6 = pair_weights * dE_dc6
                dE_ddist = dE_ddist.index_copy(0, energy_pair_indices, direct_dE_ddist)

                dE_dcn = dE_dcn.index_add(0, idx_i_energy, dE_dc6 * dc6_dcn_i)
                dE_dcn = dE_dcn.index_add(0, idx_j_energy, dE_dc6 * dc6_dcn_j)

            if cn_pair_indices.numel() != 0:
                chain_dE_ddist = (dE_dcn[idx_i_cn] + dE_dcn[idx_j_cn]) * dcn_ddist
                dE_ddist = dE_ddist.index_add(0, cn_pair_indices, chain_dE_ddist)

            scale = dE_ddist * length_to_bohr / dist_model_safe
            dE_dr_vectors = pair_vectors * scale.unsqueeze(1)
            dE_dr_vectors = torch.where(
                nonzero_dist, dE_dr_vectors, torch.zeros_like(dE_dr_vectors)
            )

            forces = torch.zeros(
                n_atoms,
                3,
                dtype=neighbor_values.dtype,
                device=neighbor_values.device,
            )
            forces = forces.index_add(0, idx_i, dE_dr_vectors)
            forces = forces.index_add(0, idx_j, -dE_dr_vectors)
            all_forces.append(forces)
            all_virials.append(pair_vectors.T @ dE_dr_vectors)
        return all_forces, all_virials

    def forward(
        self,
        systems: List[System],
        outputs: Dict[str, ModelOutput],
        selected_atoms: Optional[Labels],
    ) -> Dict[str, TensorMap]:
        # Determine which of our variants the user requested.
        need_variants: List[str] = []
        for energy_key in self._energy_keys:
            if energy_key not in outputs:
                continue
            if outputs[energy_key].sample_kind not in ["system", "atom"]:
                raise NotImplementedError(
                    "DFTD3 only supports system- or atom-sample corrected energies"
                )
            need_variants.append(energy_key)

        need_force_keys: List[str] = []
        need_stress_keys: List[str] = []
        for force_key in self._force_keys:
            if force_key in outputs:
                if outputs[force_key].sample_kind != "atom":
                    raise NotImplementedError(
                        "DFTD3 only supports atom-sample non-conservative forces"
                    )
                need_force_keys.append(force_key)

        for stress_key in self._stress_keys:
            if stress_key in outputs:
                if outputs[stress_key].sample_kind != "system":
                    raise NotImplementedError(
                        "DFTD3 only supports system-sample non-conservative stress"
                    )
                need_stress_keys.append(stress_key)

        # Always forward every requested output to the base model. Non-D3
        # outputs pass through unchanged; D3-corrected energies get the
        # correction added below.
        if len(outputs) == 0:
            results = torch.jit.annotate(Dict[str, TensorMap], {})
        else:
            results = self._model(systems, outputs, selected_atoms)

        if len(need_variants) == 0 and len(need_force_keys + need_stress_keys) == 0:
            return results

        # The damping keys of the corrected energies, of their explicit gradients,
        # and of the non-conservative outputs. The last two need the D3 forces and
        # virials: those of the full D3 energy, and, with selected_atoms, those of the
        # D3 energy of the selected atoms for the explicit gradients.
        energy_damping_keys: List[str] = []
        selected_derivative_damping_keys: List[str] = []
        full_derivative_damping_keys: List[str] = []
        for energy_key in need_variants:
            damping_key = self._damping_keys[energy_key]
            if damping_key not in energy_damping_keys:
                energy_damping_keys.append(damping_key)
            if len(results[energy_key].block().gradients_list()) == 0:
                continue
            if selected_atoms is None:
                if damping_key not in full_derivative_damping_keys:
                    full_derivative_damping_keys.append(damping_key)
            elif damping_key not in selected_derivative_damping_keys:
                selected_derivative_damping_keys.append(damping_key)
        for output_key in need_force_keys + need_stress_keys:
            damping_key = self._damping_keys[output_key]
            if damping_key not in full_derivative_damping_keys:
                full_derivative_damping_keys.append(damping_key)

        d3_atomic_energies = torch.jit.annotate(Dict[str, List[torch.Tensor]], {})
        for damping_key in energy_damping_keys:
            d3_atomic_energies[damping_key] = []
        d3_forces = torch.jit.annotate(Dict[str, List[torch.Tensor]], {})
        d3_virials = torch.jit.annotate(Dict[str, List[torch.Tensor]], {})
        for damping_key in full_derivative_damping_keys:
            d3_forces[damping_key] = []
            d3_virials[damping_key] = []
        d3_selected_forces = torch.jit.annotate(Dict[str, List[torch.Tensor]], {})
        d3_selected_virials = torch.jit.annotate(Dict[str, List[torch.Tensor]], {})
        for damping_key in selected_derivative_damping_keys:
            d3_selected_forces[damping_key] = []
            d3_selected_virials[damping_key] = []

        for system_i, system in enumerate(systems):
            if len(energy_damping_keys) != 0:
                atomic_energies = self._d3_atomic_energies(system, energy_damping_keys)
                for i, damping_key in enumerate(energy_damping_keys):
                    d3_atomic_energies[damping_key].append(atomic_energies[i])
            if len(full_derivative_damping_keys) != 0:
                forces, virials = self._d3_direct_derivatives(
                    system, full_derivative_damping_keys
                )
                for i, damping_key in enumerate(full_derivative_damping_keys):
                    d3_forces[damping_key].append(forces[i])
                    d3_virials[damping_key].append(virials[i])
            if len(selected_derivative_damping_keys) != 0:
                selected = self._selected_atoms_for_system(selected_atoms, system_i)
                forces, virials = self._d3_direct_derivatives(
                    system, selected_derivative_damping_keys, selected
                )
                for i, damping_key in enumerate(selected_derivative_damping_keys):
                    d3_selected_forces[damping_key].append(forces[i])
                    d3_selected_virials[damping_key].append(virials[i])

        # the D3 forces and virials for the explicit gradients of the corrected
        # energies
        if selected_atoms is None:
            d3_gradient_forces = d3_forces
            d3_gradient_virials = d3_virials
        else:
            d3_gradient_forces = d3_selected_forces
            d3_gradient_virials = d3_selected_virials

        # First compute the D3 correction for energies and energy ensembles, which
        # will automatically correct the corresponding conservative forces and
        # stress via autograd.
        for energy_key in need_variants:
            damping_key = self._damping_keys[energy_key]
            energy_result = results[energy_key]
            block = energy_result.block()
            if block.samples.names == ["system"]:
                d3_energies: List[torch.Tensor] = []
                for system_i in range(len(systems)):
                    atomic_energies = d3_atomic_energies[damping_key][system_i]
                    selected = self._selected_atoms_for_system(selected_atoms, system_i)
                    if selected is not None:
                        atomic_energies = atomic_energies.index_select(0, selected)
                    d3_energies.append(atomic_energies.sum())

                if len(d3_energies) > 0:
                    correction_by_system = torch.stack(d3_energies, dim=0)
                    correction = correction_by_system.index_select(
                        0, self._system_sample_indices(block)
                    ).reshape(-1, 1)
                else:
                    correction = torch.zeros_like(block.values)

            elif block.samples.names == ["system", "atom"]:
                if len(systems) > 0:
                    correction_by_atom = torch.cat(
                        d3_atomic_energies[damping_key], dim=0
                    )
                    correction = correction_by_atom.index_select(
                        0, self._atom_sample_indices(block, systems)
                    ).reshape(-1, 1)
                else:
                    correction = torch.zeros_like(block.values)

            else:
                raise ValueError(
                    "DFTD3 can only correct energy blocks with 'system' or "
                    "'system', 'atom' samples"
                )

            # the correction has a single column, which is added to every member of
            # an ensemble
            hartree_to_energy = unit_conversion_factor(
                "hartree", self._energy_units[energy_key]
            )
            corrected_values = (
                block.values
                + correction.to(dtype=block.values.dtype, device=block.values.device)
                * hartree_to_energy
            )

            corrected_block = TensorBlock(
                values=corrected_values,
                samples=block.samples,
                components=block.components,
                properties=block.properties,
            )

            for parameter in block.gradients_list():
                if block.samples.names != ["system"]:
                    raise NotImplementedError(
                        "DFTD3 only supports explicit gradients of per-system "
                        "corrected energies"
                    )

                gradient = block.gradient(parameter)
                gradient_samples = gradient.samples.values.to(torch.int64)
                if parameter == "positions":
                    # the gradient is minus the force, and its samples are
                    # ("sample", "system", "atom")
                    offsets = torch.jit.annotate(List[int], [])
                    offset = 0
                    for system in systems:
                        offsets.append(offset)
                        offset += system.positions.shape[0]
                    offset_tensor = torch.tensor(
                        offsets, dtype=torch.int64, device=gradient_samples.device
                    )
                    atom_indices = (
                        offset_tensor[gradient_samples[:, 1]] + gradient_samples[:, 2]
                    )
                    d3_gradient = -torch.cat(d3_gradient_forces[damping_key], dim=0)
                    d3_gradient = d3_gradient.index_select(0, atom_indices).reshape(
                        -1, 3, 1
                    )
                elif parameter == "strain":
                    # the gradient is the virial, and its samples are ("sample",),
                    # the rows of the energy block
                    system_indices = self._system_sample_indices(block)
                    system_indices = system_indices[gradient_samples[:, 0]]
                    d3_gradient = torch.stack(d3_gradient_virials[damping_key], dim=0)
                    d3_gradient = d3_gradient.index_select(0, system_indices).reshape(
                        -1, 3, 3, 1
                    )
                else:
                    raise NotImplementedError(
                        "DFTD3 can not correct the '"
                        + parameter
                        + "' gradient of '"
                        + energy_key
                        + "'"
                    )

                corrected_block.add_gradient(
                    parameter,
                    TensorBlock(
                        values=gradient.values
                        + d3_gradient.to(
                            dtype=gradient.values.dtype, device=gradient.values.device
                        )
                        * hartree_to_energy,
                        samples=gradient.samples,
                        components=gradient.components,
                        properties=gradient.properties,
                    ),
                )

            results[energy_key] = TensorMap(energy_result.keys, [corrected_block])

        # Add the non-conservative corrections to the base model's forces and stress.
        for force_key in need_force_keys:
            damping_key = self._damping_keys[force_key]
            force_result = results[force_key]
            block = force_result.block()
            correction_by_atom = torch.cat(d3_forces[damping_key], dim=0)
            correction = correction_by_atom.index_select(
                0, self._atom_sample_indices(block, systems)
            ).reshape(-1, 3, 1)
            force_unit = f"hartree/{self._length_unit}"
            corrected_values = block.values + correction.to(
                dtype=block.values.dtype, device=block.values.device
            ) * unit_conversion_factor(force_unit, self._force_units[force_key])
            corrected_block = TensorBlock(
                values=corrected_values,
                samples=block.samples,
                components=block.components,
                properties=block.properties,
            )
            results[force_key] = TensorMap(force_result.keys, [corrected_block])

        for stress_key in need_stress_keys:
            damping_key = self._damping_keys[stress_key]
            stress_result = results[stress_key]
            block = stress_result.block()
            d3_stresses: List[torch.Tensor] = []
            for system_i, system in enumerate(systems):
                virial = d3_virials[damping_key][system_i]
                volume = torch.abs(torch.linalg.det(system.cell))
                if volume > 0.0:
                    d3_stresses.append(virial / volume)
                else:
                    d3_stresses.append(torch.zeros_like(virial))
            correction_by_system = torch.stack(d3_stresses, dim=0)
            correction = correction_by_system.index_select(
                0, self._system_sample_indices(block)
            ).unsqueeze(-1)
            stress_unit = f"hartree/{self._length_unit}^3"
            corrected_values = block.values + correction.to(
                dtype=block.values.dtype, device=block.values.device
            ) * unit_conversion_factor(stress_unit, self._stress_units[stress_key])
            corrected_block = TensorBlock(
                values=corrected_values,
                samples=block.samples,
                components=block.components,
                properties=block.properties,
            )
            results[stress_key] = TensorMap(stress_result.keys, [corrected_block])

        return results
