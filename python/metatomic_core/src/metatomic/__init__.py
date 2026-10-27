# ruff: noqa: F401

from . import (
    testing,
    utils,
)
from ._capabilities import ModelCapabilities
from ._metadata import ModelMetadata
from ._model import BaseModel, ExternalModel, NumpyModel, execute_model
from ._plugin import load_model, load_plugin
from ._quantity import Quantity
from ._status import MetatomicError
from ._system import PairListOptions, System
from ._utils import stream_synchronize, unit_conversion_factor
from ._version import __version__


# pretend the classes are defined in the top-level module for better error messages
BaseModel.__module__ = __name__
ExternalModel.__module__ = __name__
NumpyModel.__module__ = __name__
MetatomicError.__module__ = __name__
ModelCapabilities.__module__ = __name__
ModelMetadata.__module__ = __name__
PairListOptions.__module__ = __name__
System.__module__ = __name__
Quantity.__module__ = __name__


def __getattr__(name):
    # TorchModel is only available when torch is installed, so we only import it when
    # it is requested
    if name == "TorchModel":
        from ._model._torch import TorchModel

        TorchModel.__module__ = __name__
        return TorchModel

    # LegacyModel also requires metatomic-torch
    if name == "LegacyModel":
        from ._model._legacy import LegacyModel

        LegacyModel.__module__ = __name__
        return LegacyModel

    # same for JaxModel and its data classes, which are only available with jax
    if name in ("JaxModel", "JaxSystem", "JaxBlock", "JaxTensorMap"):
        from ._model import _jax

        cls = getattr(_jax, name)
        cls.__module__ = __name__
        return cls

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
