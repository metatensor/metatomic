import ctypes
import itertools
import json
from typing import Literal

from .. import utils
from .._c_api import MTA_ABI_VERSION, mta_model_t, mta_plugin_t, mta_status_t
from .._c_lib import _get_library
from .._status import save_exception
from ._base import BaseModel
from ._external import ExternalModel


class DFTD3(ExternalModel):
    """
    Add a DFT-D3(BJ) dispersion correction to the ``energy`` output of another model.

    The dispersion energy, and its gradients with respect to positions and strain when
    they are requested, are computed by the DFT-D3 plugin (see
    :py:attr:`metatomic.utils.dftd3_plugin_path`) and added to the outputs of the
    wrapped ``model``. The three-body correction term is **not** included. DFT-D3 runs
    on CPU (in double precision) and CUDA devices, and requests one full pair list
    from the engine, with a cutoff of ``max(cutoff, cn_cutoff)``.

    The atomic types of ``model`` must be atomic numbers. Only per-system energies
    without ``selected_atoms`` are supported for now.

    ``model`` is used directly, without making a copy: any later change to ``model``
    is visible through this wrapper, which keeps ``model`` alive.

    .. code-block:: python

        import metatomic

        model = ...  # any metatomic model

        # PBE damping parameters
        dftd3 = metatomic.DFTD3(
            model,
            damping_params={"energy": {"a1": 0.4289, "a2": 4.4407, "s8": 0.7875}},
        )

        outputs = metatomic.execute_model(dftd3, systems, requested_outputs)
    """

    def __init__(
        self,
        model: BaseModel,
        *,
        damping_params: dict[str, dict[str, float]],
        cutoff: float = 50.0,
        cn_cutoff: float = 25.0,
        tail: bool = False,
        precision: Literal["mixed", "fp64"] = "mixed",
    ):
        """
        :param model: the model to wrap. Its atomic types must be atomic numbers, and
            it must have a per-system ``energy`` output.
        :param damping_params: Becke-Johnson damping parameters for each output to
            correct. Only ``"energy"`` is supported for now. The parameters are ``a1``,
            ``a2`` (in Bohr), ``s8`` and optionally ``s6`` (defaults to 1.0).
        :param cutoff: cutoff of the two-body dispersion energy, in Bohr
        :param cn_cutoff: cutoff of the coordination numbers, in Bohr
        :param tail: add the analytic dispersion energy beyond ``cutoff``, assuming
            an homogeneous system. This requires fully periodic systems.
        :param precision: floating point precision used on CUDA devices:
            ``"mixed"`` computes in float and ``"fp64"`` in double. The energy of each
            system is always summed in double, and the CPU implementation always
            computes in double.
        """
        if not isinstance(model, BaseModel):
            raise TypeError(f"`model` must be a metatomic model, got {type(model)}")

        if not isinstance(damping_params, dict) or set(damping_params) != {"energy"}:
            raise ValueError(
                "`damping_params` must contain parameters for the 'energy' output "
                "only: other outputs are not supported yet"
            )

        energy_params = damping_params["energy"]
        unknown = set(energy_params) - {"a1", "a2", "s6", "s8"}
        if len(unknown) != 0:
            raise ValueError(
                "unknown damping parameters for 'energy': "
                f"{', '.join(sorted(unknown))}. Expected 'a1', 'a2', 's8', and "
                "optionally 's6'"
            )

        options = {
            "model": _register_model(model),
            "model_plugin": _MODELS_PLUGIN_NAME.decode("utf8"),
            "cutoff": repr(float(cutoff)),
            "cn_cutoff": repr(float(cn_cutoff)),
            "tail": "true" if tail else "false",
            "precision": precision,
        }
        for key, value in energy_params.items():
            options[key] = repr(float(value))

        lib = _get_library()
        lib.mta_load_plugin(utils.dftd3_plugin_path.encode("utf8"))

        mta_model = mta_model_t()
        try:
            lib.mta_load_model(
                b"metatomic-dftd3-model",
                json.dumps(options).encode("utf8"),
                b"metatomic-dftd3-plugin",
                ctypes.byref(mta_model),
            )
        finally:
            _PENDING_MODELS.pop(options["model"], None)

        super().__init__(mta_model)

        # the DFT-D3 model only has a view of `model`, keep it alive for as long
        # as this wrapper
        self._inner_model = model


# The DFT-D3 plugin loads the model it wraps with `mta_load_model`. To wrap a model
# that only exists as a Python object, the object is given to a plugin defined here,
# which gives back a view of the object (`BaseModel._as_mta_model_t`). The object is
# only registered while the DFT-D3 model is being loaded.

_MODELS_PLUGIN_NAME = b"metatomic-python-objects"
_PENDING_MODELS: dict[str, BaseModel] = {}
_MODEL_IDS = itertools.count()


def _register_model(model: BaseModel) -> str:
    _register_models_plugin()
    name = f"python-object-{next(_MODEL_IDS)}"
    _PENDING_MODELS[name] = model
    return name


def _load_python_object(load_from, options_json, model):
    try:
        name = load_from.decode("utf8")
        if name not in _PENDING_MODELS:
            return mta_status_t.MTA_UNSUPPORTED_MODEL_ERROR

        options = json.loads(options_json) if options_json else {}
        if len(options) != 0:
            raise ValueError("models given as Python objects do not take options")

        model[0] = _PENDING_MODELS[name]._as_mta_model_t()
        return mta_status_t.MTA_SUCCESS
    except BaseException as e:
        save_exception(e)
        return mta_status_t.MTA_INVALID_PARAMETER_ERROR


_LOAD_PYTHON_OBJECT = dict(mta_plugin_t._fields_)["load_model"](_load_python_object)
_MODELS_PLUGIN_REGISTERED = False


def _register_models_plugin():
    global _MODELS_PLUGIN_REGISTERED
    if _MODELS_PLUGIN_REGISTERED:
        return

    plugin = mta_plugin_t()
    plugin.abi_version = MTA_ABI_VERSION
    plugin.name = _MODELS_PLUGIN_NAME
    plugin.load_model = _LOAD_PYTHON_OBJECT
    _get_library().mta_register_plugin(plugin)
    _MODELS_PLUGIN_REGISTERED = True
