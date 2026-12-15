import importlib
import os
import re
import sys
from collections import namedtuple

import torch


Version = namedtuple("Version", ["major", "minor", "patch"])


def _parse_version(version):
    match = re.match(r"(\d+)\.(\d+)\.(\d+).*", version)
    if match:
        return Version(*map(int, match.groups()))
    else:
        raise ValueError("Invalid version string format")


_HERE = os.path.dirname(__file__)
_TORCH_VERSION = _parse_version(torch.__version__)
install_prefix = os.path.join(
    _HERE, f"torch-{_TORCH_VERSION.major}.{_TORCH_VERSION.minor}"
)


external_path = os.path.join(install_prefix, "_external.py")
if os.path.exists(external_path):
    spec = importlib.util.spec_from_file_location("_external", external_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _prefix = module.EXTERNAL_METATOMIC_TORCH_PREFIX
    cmake_prefix_path = _prefix
    """
    Path containing the CMake configuration files for the underlying C++ library
    """
else:
    _prefix = install_prefix
    cmake_prefix_path = os.path.join(install_prefix, "lib", "cmake")
    """
    Path containing the CMake configuration files for the underlying C++ library
    """

if sys.platform == "win32":
    legacy_plugin_path = os.path.join(_prefix, "bin", "metatomic-legacy-plugin.so")
else:
    legacy_plugin_path = os.path.join(
        _prefix, "libexec", "metatomic", "metatomic-legacy-plugin.so"
    )
"""
Path to the metatomic plugin loading models exported with
:py:class:`metatomic.torch.AtomisticModel`. Load it with
:py:func:`metatomic.load_plugin`, then load the exported model with
:py:func:`metatomic.load_model`.
"""

if sys.platform == "win32":
    torchscript_plugin_path = os.path.join(
        _prefix, "bin", "metatomic-torchscript-plugin.so"
    )
else:
    torchscript_plugin_path = os.path.join(
        _prefix, "libexec", "metatomic", "metatomic-torchscript-plugin.so"
    )
"""
Path to the metatomic plugin loading models exported with
:py:meth:`metatomic.torch.TorchScriptModel.save`. Load it with
:py:func:`metatomic.load_plugin`, then load the exported model with
:py:func:`metatomic.load_model`.
"""


def dll_directories():
    """
    Get the directories containing the shared libraries the plugins above depend on.
    This is used on Windows (where there is no RPATH) to automatically load the plugins
    outside of Python.
    """
    if sys.platform != "win32":
        return []

    import metatensor._c_lib
    import metatensor_torch._c_lib

    import metatomic._c_lib

    from . import _c_lib

    return [
        os.path.join(os.path.dirname(torch.__file__), "lib"),
        os.path.dirname(metatensor._c_lib._lib_path()),
        os.path.dirname(metatensor_torch._c_lib._lib_path()),
        os.path.dirname(metatomic._c_lib._lib_path()),
        os.path.dirname(_c_lib._lib_path()),
    ]
