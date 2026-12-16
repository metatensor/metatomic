#include <torch/script.h>

#include "metatomic/torch/system.hpp"
#include "metatomic/torch/metadata.hpp"
#include "metatomic/torch/misc.hpp"

#include "./legacy/register.hpp"

#include "./internal/utils.hpp"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#else
#include <dlfcn.h>
#endif

using namespace metatomic_torch;

/// Small wrapper around unit_conversion_factor, with flexible
/// positional/keyword arguments.
///
/// This keeps the signature of older versions of this function, which also
/// accepted a 3-arg form `(quantity, from_unit, to_unit)`, since this signature
/// is required to load models exported with these versions. Calls to the old
/// function can be baked inside the models, and they will fail to load/execute
/// if we don't provide a function with the same signature.
static double unit_conversion_factor_backward_compatible(
    const torch::optional<std::string>& _0,
    const torch::optional<std::string>& _1,
    const torch::optional<std::string>& _2,
    const torch::optional<std::string>& quantity,
    const torch::optional<std::string>& from_unit,
    const torch::optional<std::string>& to_unit
) {
    // Count positional arguments
    int positional_count = (_0.has_value() ? 1 : 0) + (_1.has_value() ? 1 : 0) + (_2.has_value() ? 1 : 0);
    // Detect the removed 3-arg form:
    // - quantity keyword provided WITH from_unit or to_unit, OR
    // - 3 positional args (e.g., ("length", "angstrom", "nm")), OR
    // - 2 positional + to_unit keyword (e.g., ("length", "angstrom", to_unit="nm")), OR
    // - 1 positional + both from_unit and to_unit keywords (e.g., ("length", from_unit="angstrom", to_unit="nm"))
    // Note: quantity alone is treated as 2-arg form (quantity becomes from_unit)
    bool is_3arg = (quantity.has_value() && (from_unit.has_value() || to_unit.has_value())) ||
                        (positional_count == 3) ||
                        (positional_count == 2 && to_unit.has_value()) ||
                        (positional_count == 1 && from_unit.has_value() && to_unit.has_value());
    if (is_3arg) {
        throw std::runtime_error(
            "the 3-argument unit_conversion_factor(quantity, from_unit, to_unit) "
            "has been removed, use unit_conversion_factor(from_unit, to_unit) instead"
        );
    }

    // 2-arg form: (from_unit, to_unit)
    // Can be called as:
    //   - unit_conversion_factor("angstrom", "nm") → _0, _1
    //   - unit_conversion_factor(from_unit="angstrom", to_unit="nm") → keywords
    //   - unit_conversion_factor("angstrom", to_unit="nm") → _0, to_unit
    auto actual_from_unit = _0.has_value() ? _0.value() : from_unit.value_or("");
    auto actual_to_unit = _1.has_value() ? _1.value() : to_unit.value_or("");

    // Validate that both arguments are provided in 2-arg form
    bool has_first = _0.has_value() || from_unit.has_value();
    bool has_second = _1.has_value() || to_unit.has_value();
    bool has_any = has_first || has_second;

    if (!has_any || (has_first && !has_second) || (!has_first && has_second)) {
        throw std::runtime_error(
            "unit_conversion_factor requires 2 arguments: from_unit and to_unit"
        );
    }

    return unit_conversion_factor(actual_from_unit, actual_to_unit);
}

/// libtorch keeps pointers into this library (custom classes, operator
/// schemas, ...) which are not removed when the library is unloaded. Unloading
/// it (with `dlclose`/`FreeLibrary`) would then lead to crashes the next time
/// these pointers are used. To prevent this, we pin the library in memory when
/// it is first loaded, so it is never unloaded before the process exits.
///
/// On Linux, we also pass `-z nodelete` to the linker for the same purpose.
struct PinLibraryInMemory {
    PinLibraryInMemory() {
#if defined(_WIN32)
        HMODULE module = nullptr;
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
            // the address of this static instance is inside the library, and can
            // be used to find the library itself
            reinterpret_cast<LPCWSTR>(this),
            &module
        );
#else
        Dl_info info;
        if (dladdr(this, &info) != 0 && info.dli_fname != nullptr) {
            // increases the reference count of the already loaded library,
            // adding NODELETE to the flags
            dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD | RTLD_NODELETE);
        }
#endif
    }
};

static PinLibraryInMemory PIN_LIBRARY_IN_MEMORY;


/// Copy all pair lists and custom data from `self` to `new_system`.
static void copy_data(System new_system, const System& self) {
    for (const auto& options: self->known_pairs()) {
        auto pairs = SystemHolder::pairs(self, options);
        new_system->add_pairs(options, pairs);
    }

    for (const auto& key: self->known_custom_data()) {
        auto data = SystemHolder::custom_data(self, key);
        new_system->add_custom_data(key, data);
    }
}

/// Implementation of a setter for the `type` property, that creates a new
/// System with the new types and copies all data over.
static void set_new_types(System self, torch::Tensor types) {
    WARN_DEPRECATION_ONCE(
        "setting `System.types` is deprecated and will be removed in a future "
        "version, create a new System instead"
    );

    auto new_system = torch::make_intrusive<SystemHolder>(
        self->length_unit(),
        std::move(types),
        self->positions(),
        self->cell(),
        self->pbc()
    );

    copy_data(new_system, self);
    self->swap(*new_system);
}

/// Implementation of a setter for the `positions` property, that creates a new
/// System with the new positions and copies all data over.
static void set_new_positions(System self, torch::Tensor positions) {
    WARN_DEPRECATION_ONCE(
        "setting `System.positions` is deprecated and will be removed in a future "
        "version, create a new System instead"
    );

    auto new_system = torch::make_intrusive<SystemHolder>(
        self->length_unit(),
        self->types(),
        std::move(positions),
        self->cell(),
        self->pbc()
    );

    copy_data(new_system, self);
    self->swap(*new_system);
}

/// Implementation of a setter for the `cell` property, that creates a new
/// System with the new cell and copies all data over.
static void set_new_cell(System self, torch::Tensor cell) {
    WARN_DEPRECATION_ONCE(
        "setting `System.cell` is deprecated and will be removed in a future "
        "version, create a new System instead"
    );

    auto new_system = torch::make_intrusive<SystemHolder>(
        self->length_unit(),
        self->types(),
        self->positions(),
        std::move(cell),
        self->pbc()
    );

    copy_data(new_system, self);
    self->swap(*new_system);
}



/// Implementation of a setter for the `pbc` property, that creates a new
/// System with the new pbc and copies all data over.
static void set_new_pbc(System self, torch::Tensor pbc) {
    WARN_DEPRECATION_ONCE(
        "setting `System.pbc` is deprecated and will be removed in a future "
        "version, create a new System instead"
    );

    auto new_system = torch::make_intrusive<SystemHolder>(
        self->length_unit(),
        self->types(),
        self->positions(),
        self->cell(),
        std::move(pbc)
    );

    copy_data(new_system, self);
    self->swap(*new_system);
}

TORCH_LIBRARY(metatomic, m) {
    // There is no way to access the docstrings from Python, so we don't bother
    // setting them to something useful here.
    //
    // Whenever this file is changed, please also reproduce the changes in
    // python/metatensor_torch/metatensor/torch/documentation.py, and include the
    // docstring over there
    const std::string DOCSTRING;

    m.class_<PairListOptionsHolder>("NeighborListOptions")
        .def(
            torch::init([](
                double cutoff,
                bool full_list,
                bool strict,
                std::string requestor,
                torch::optional<std::vector<std::string>> requested_by
            ) {
                auto options = torch::make_intrusive<PairListOptionsHolder>(
                    cutoff,
                    full_list,
                    strict,
                    requested_by.value_or(std::vector<std::string>{})
                );

                if (!requestor.empty()) {
                    WARN_DEPRECATION_ONCE(
                        "the `requestor` argument of `PairListOptions` is deprecated "
                        "and will be removed in a future version, use `requested_by` instead"
                    );
                    options->add_request(std::move(requestor));
                }

                return options;
            }), DOCSTRING, {
                torch::arg("cutoff"),
                torch::arg("full_list"),
                torch::arg("strict") = true,
                torch::arg("requestor") = "",
                torch::arg("requested_by") = torch::nullopt,
            }
        )
        .def_property("cutoff", &PairListOptionsHolder::cutoff)
        .def_property("length_unit", &PairListOptionsHolder::length_unit, &PairListOptionsHolder::set_length_unit)
        .def("engine_cutoff", &PairListOptionsHolder::engine_cutoff,
            DOCSTRING, {torch::arg("engine_length_unit")}
        )
        .def_property("full_list", &PairListOptionsHolder::full_list)
        .def_property("strict", &PairListOptionsHolder::strict)
        .def_property("requested_by", &PairListOptionsHolder::requested_by)
        .def("add_request", &PairListOptionsHolder::add_request, DOCSTRING,
            {torch::arg("request")}
        )
        .def("requestors", [](const PairListOptions& self) {
            WARN_DEPRECATION_ONCE(
                "`PairListOptions.requestors()` is deprecated and will be removed "
                "in a future version, use `PairListOptions.requested_by` instead"
            );
            return self->requested_by();
        })
        .def("add_requestor", [](const PairListOptions& self, std::string requestor) {
            WARN_DEPRECATION_ONCE(
                "`PairListOptions.add_requestor()` is deprecated and will be removed "
                "in a future version, use `PairListOptions.add_request()` instead"
            );
            self->add_request(std::move(requestor));
        }, DOCSTRING, {torch::arg("requestor")})
        .def("__repr__", &PairListOptionsHolder::repr)
        .def("__str__", &PairListOptionsHolder::str)
        .def("__eq__", static_cast<bool (*)(const PairListOptions&, const PairListOptions&)>(operator==))
        .def("__ne__", static_cast<bool (*)(const PairListOptions&, const PairListOptions&)>(operator!=))
        .def_pickle(
            [](const PairListOptions& self) -> std::string {
                return self->to_json();
            },
            [](const std::string& data) -> PairListOptions {
                return PairListOptionsHolder::from_json(data);
            }
        );


    m.class_<SystemHolder>("System")
        .def(
            torch::init(
                [](torch::Tensor types, torch::Tensor positions, torch::Tensor cell, torch::Tensor pbc, std::string length_unit) {
                    if (length_unit.empty()) {
                        WARN_DEPRECATION_ONCE(
                            "creating a `System` without `length_unit` is deprecated, "
                            "please specify the unit of positions and cell"
                        );
                    }
                    return torch::make_intrusive<SystemHolder>(
                        std::move(length_unit),
                        std::move(types),
                        std::move(positions),
                        std::move(cell),
                        std::move(pbc)
                    );
                }
            ),
            DOCSTRING, {
                torch::arg("types"),
                torch::arg("positions"),
                torch::arg("cell"),
                torch::arg("pbc"),
                // Last & with a default value for backward compatibility
                // with metatomic-torch v0.1
                torch::arg("length_unit") = "",
            }
        )
        .def_property("types", &SystemHolder::types, set_new_types)
        .def_property("positions", &SystemHolder::positions, set_new_positions)
        .def_property("cell", &SystemHolder::cell, set_new_cell)
        .def_property("pbc", &SystemHolder::pbc, set_new_pbc)
        .def_property("length_unit", &SystemHolder::length_unit)
        .def("__len__", &SystemHolder::size)
        .def("__str__", &SystemHolder::str)
        .def("__repr__", &SystemHolder::str)
        .def_property("device", &SystemHolder::device)
        .def_property("dtype", &SystemHolder::scalar_type)
        .def("to", &SystemHolder::to_positional, DOCSTRING, {
            torch::arg("_0") = torch::IValue(),
            torch::arg("_1") = torch::IValue(),
            torch::arg("dtype") = torch::nullopt,
            torch::arg("device") = torch::nullopt,
            torch::arg("non_blocking") = false,
        })
        .def("add_pairs", &SystemHolder::add_pairs, DOCSTRING,
            {torch::arg("options"), torch::arg("pairs")}
        )
        .def("pairs", &SystemHolder::pairs, DOCSTRING, {torch::arg("options")})
        .def("known_pairs", &SystemHolder::known_pairs)
        .def("add_custom_data", &SystemHolder::add_custom_data, DOCSTRING,
            {torch::arg("name"), torch::arg("data")}
        )
        .def("custom_data", &SystemHolder::custom_data, DOCSTRING, {torch::arg("name")})
        .def("known_custom_data", &SystemHolder::known_custom_data)
        // Deprecated functions, kept for backward compatibility with
        // previously exported TorchScript models.
        .def("add_neighbor_list", [](System self, PairListOptions options, metatensor_torch::TensorBlock neighbors) {
            WARN_DEPRECATION_ONCE(
                "`add_neighbor_list` is deprecated, use `add_pairs` instead"
            );
            self->add_pairs(std::move(options), std::move(neighbors));
        }, DOCSTRING,
            {torch::arg("options"), torch::arg("neighbors")}
        )
        .def("get_neighbor_list", [](System self, PairListOptions options) {
            WARN_DEPRECATION_ONCE(
                "`get_neighbor_list` is deprecated, use `pairs` instead"
            );
            return SystemHolder::pairs(std::move(self), std::move(options));
        }, DOCSTRING,
            {torch::arg("options")}
        )
        .def("known_neighbor_lists", [](System self) {
            WARN_DEPRECATION_ONCE(
                "`known_neighbor_lists` is deprecated, use `known_pairs` instead"
            );
            return self->known_pairs();
        })
        .def("add_data", [](System self, std::string name, metatensor_torch::TensorMap tensor, bool override, bool warn_on_deprecated) {
            if (warn_on_deprecated) {
                WARN_DEPRECATION_ONCE(
                    "`add_data` is deprecated, use `add_custom_data` instead"
                );
            }
            self->add_custom_data(std::move(name), std::move(tensor));
        }, DOCSTRING,
            {torch::arg("name"), torch::arg("tensor"), torch::arg("override") = true, torch::arg("_private_warn_on_deprecated") = true}
        )
        .def("get_data", [](System self, std::string name) {
            WARN_DEPRECATION_ONCE(
                "`get_data` is deprecated, use `custom_data` instead"
            );
            return SystemHolder::custom_data(std::move(self), std::move(name));
        }, DOCSTRING,
            {torch::arg("name")}
        )
        .def("known_data", [](System self) {
            WARN_DEPRECATION_ONCE(
                "`known_data` is deprecated, use `known_custom_data` instead"
            );
            return self->known_custom_data();
        })
        .def_pickle(
            // __getstate__: System -> torch.uint8 tensor (1D on CPU)
            [](const System& self) -> torch::Tensor { return save_buffer(self); },
            // __setstate__: torch.uint8 tensor (bytes) -> System
            [](const torch::Tensor& buffer) -> System { return load_buffer(buffer); }
        );

    m.class_<QuantityHolder>("Quantity")
        .def(
            torch::init<
                std::string,
                std::string,
                std::string,
                torch::optional<std::vector<std::string>>,
                torch::optional<std::string>
            >(),
            DOCSTRING, {
                torch::arg("name"),
                torch::arg("unit"),
                torch::arg("sample_kind"),
                torch::arg("gradients") = torch::nullopt,
                torch::arg("description") = torch::nullopt,
            }
        )
        .def("__repr__", &QuantityHolder::repr)
        .def("__str__", &QuantityHolder::repr)
        .def("__eq__", static_cast<bool (*)(const Quantity&, const Quantity&)>(operator==))
        .def("__ne__", static_cast<bool (*)(const Quantity&, const Quantity&)>(operator!=))
        .def_property("name", &QuantityHolder::name, &QuantityHolder::set_name)
        .def_property("unit", &QuantityHolder::unit, &QuantityHolder::set_unit)
        .def_property("sample_kind", &QuantityHolder::sample_kind, &QuantityHolder::set_sample_kind)
        .def_property("gradients", &QuantityHolder::gradients, &QuantityHolder::set_gradients)
        .def_property("description", &QuantityHolder::description, &QuantityHolder::set_description)
        .def_pickle(
            [](const Quantity& self) -> std::string {
                return self->to_json();
            },
            [](const std::string& data) -> Quantity {
                return QuantityHolder::from_json(data);
            }
        );

    // This is registered as `ModelCapabilitiesV2` since the legacy class is
    // already using the `ModelCapabilities` name, but it is exposed as
    // `ModelCapabilities` in Python and C++.
    m.class_<ModelCapabilitiesHolder>("ModelCapabilitiesV2")
        .def(
            torch::init<
                std::vector<int64_t>,
                double,
                std::string,
                std::vector<std::string>,
                std::string,
                torch::optional<std::vector<Quantity>>
            >(),
            DOCSTRING, {
                torch::arg("atomic_types"),
                torch::arg("interaction_range"),
                torch::arg("length_unit"),
                torch::arg("supported_devices"),
                torch::arg("dtype"),
                torch::arg("outputs") = torch::nullopt,
            }
        )
        .def("__repr__", &ModelCapabilitiesHolder::repr)
        .def("__str__", &ModelCapabilitiesHolder::repr)
        .def("__eq__", static_cast<bool (*)(const ModelCapabilities&, const ModelCapabilities&)>(operator==))
        .def("__ne__", static_cast<bool (*)(const ModelCapabilities&, const ModelCapabilities&)>(operator!=))
        .def_property("outputs", &ModelCapabilitiesHolder::outputs, &ModelCapabilitiesHolder::set_outputs)
        .def_property("atomic_types", &ModelCapabilitiesHolder::atomic_types, &ModelCapabilitiesHolder::set_atomic_types)
        .def_property("interaction_range", &ModelCapabilitiesHolder::interaction_range, &ModelCapabilitiesHolder::set_interaction_range)
        .def_property("length_unit", &ModelCapabilitiesHolder::length_unit, &ModelCapabilitiesHolder::set_length_unit)
        .def_property("supported_devices", &ModelCapabilitiesHolder::supported_devices, &ModelCapabilitiesHolder::set_supported_devices)
        .def_property("dtype", &ModelCapabilitiesHolder::dtype, &ModelCapabilitiesHolder::set_dtype)
        .def_pickle(
            [](const ModelCapabilities& self) -> std::string {
                return self->to_json();
            },
            [](const std::string& data) -> ModelCapabilities {
                return ModelCapabilitiesHolder::from_json(data);
            }
        );

    m.class_<ModelMetadataHolder>("ModelMetadata")
        .def(
            torch::init<
                std::string,
                std::string,
                std::vector<std::string>,
                torch::Dict<std::string, std::vector<std::string>>,
                torch::Dict<std::string, std::string>
            >(),
            DOCSTRING, {
                torch::arg("name") = "",
                torch::arg("description") = "",
                torch::arg("authors") = std::vector<std::string>(),
                torch::arg("references") = torch::Dict<std::string, std::vector<std::string>>(),
                torch::arg("extra") = torch::Dict<std::string, std::string>(),
            }
        )
        .def("__repr__", &ModelMetadataHolder::print)
        .def("__str__", &ModelMetadataHolder::print)
        .def_property("name", &ModelMetadataHolder::name, &ModelMetadataHolder::set_name)
        .def_property("description", &ModelMetadataHolder::description, &ModelMetadataHolder::set_description)
        .def_property("authors", &ModelMetadataHolder::authors, &ModelMetadataHolder::set_authors)
        .def_property("references", &ModelMetadataHolder::references, &ModelMetadataHolder::set_references)
        .def_property("extra", &ModelMetadataHolder::extra, &ModelMetadataHolder::set_extra)
        .def_pickle(
            [](const ModelMetadata& self) -> std::string {
                return self->to_json();
            },
            [](const std::string& data) -> ModelMetadata {
                return ModelMetadataHolder::from_json(data);
            }
        );



    // standalone functions
    m.def("version() -> str", version);
    m.def(
        "unit_conversion_factor("
            "str? _0 = None, "
            "str? _1 = None, "
            "str? _2 = None, "
            "str? quantity = None, "
            "str? from_unit = None, "
            "str? to_unit = None) -> float",
        unit_conversion_factor_backward_compatible
    );

    // "register_autograd_neighbors("
    //     "__torch__.torch.classes.metatomic.System system, "
    //     "__torch__.torch.classes.metatensor.TensorBlock neighbors, "
    //     "bool check_consistency = False"
    // ") -> ()",
    auto schema = c10::FunctionSchema(
        /*name=*/"register_autograd_neighbors",
        /*overload_name=*/"register_autograd_neighbors",
        /*arguments=*/{
            c10::Argument("system", c10::getTypePtr<System>()),
            c10::Argument("neighbors", c10::getTypePtr<metatensor_torch::TensorBlock>()),
            c10::Argument("check_consistency", c10::getTypePtr<bool>(), c10::nullopt, /*default_value=*/false),
        },
        /*returns=*/{}
    );
    schema.setAliasAnalysis(c10::AliasAnalysisKind::CONSERVATIVE);
    m.def(std::move(schema), register_autograd_neighbors);

    m.def("save_buffer(__torch__.torch.classes.metatomic.System system) -> Tensor",
        [&](const System& system) { return save_buffer(system); }
    );
    m.def("load_system_buffer(Tensor buffer) -> __torch__.torch.classes.metatomic.System",
        [&](const torch::Tensor& buffer) -> System { return load_buffer(buffer); }
    );

    m.def("save(str path, __torch__.torch.classes.metatomic.System system) -> ()",
        [&](const std::string& path, const System& system) {
            save(path, system);
        }
    );
    m.def("load_system(str path) -> __torch__.torch.classes.metatomic.System",
        [&](const std::string& path) -> System {
            return load(path);
        }
    );


    details::register_legacy(m);
}
