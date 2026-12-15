#include <string>
#include <vector>
#include <cstring>
#include <cstdlib>
#include <sstream>
#include <iostream>

#include <torch/torch.h>
#include <caffe2/serialize/inline_container.h>
#include <nlohmann/json.hpp>
#include <metatensor/torch.hpp>
#include <metatomic/utils.hpp>

#include "metatomic/torch/misc.hpp"
#include "metatomic/torch/system.hpp"
#include "metatomic/torch/version.h"

#include "./internal/utils.hpp"
#include "./internal/shared_libraries.hpp"


using namespace metatomic_torch;

std::string metatomic_torch::version() {
    return METATOMIC_TORCH_VERSION;
}


double metatomic_torch::unit_conversion_factor(
    const std::string& from_unit,
    const std::string& to_unit
) {
    try {
        return metatomic::unit_conversion_factor(from_unit, to_unit);
    } catch (const metatomic::Error& e) {
        C10_THROW_ERROR(ValueError, e.what());
    }
}


void metatomic_torch::save(const std::string& path, const System& system) {
    metatomic::io::save(path, system->as_metatomic());
}

System metatomic_torch::load(const std::string& path) {
    auto system = metatomic::io::load(path, metatensor_torch::details::create_torch_array);
    return SystemHolder::from_metatomic(std::move(system));
}

torch::Tensor metatomic_torch::save_buffer(const System& system) {
    auto buffer = metatomic::io::save_buffer(system->as_metatomic());
    // move the buffer to the heap so it can escape this function
    // `torch::from_blob` does not take ownership of the data,
    // so we need to register a custom deleter to clean up when
    // the tensor is no longer used
    auto* buffer_data = new std::vector<uint8_t>(std::move(buffer));

    auto options = torch::TensorOptions().dtype(torch::kU8).device(torch::kCPU);
    auto deleter = [=](void* data) {
        delete buffer_data;
    };

    // use a tensor of bytes to store the data
    return torch::from_blob(
        buffer_data->data(),
        {static_cast<int64_t>(buffer_data->size())},
        deleter,
        options
    );
}


System metatomic_torch::load_buffer(torch::Tensor buffer) {
    if (buffer.scalar_type() != torch::kUInt8) {
        C10_THROW_ERROR(ValueError,
            "`buffer` must be a tensor of uint8, not " +
            scalar_type_name(buffer.scalar_type())
        );
    }

    if (buffer.device().type() != torch::kCPU) {
        C10_THROW_ERROR(ValueError,
            "`buffer` must be a tensor on CPU, not on " + buffer.device().str()
        );
    }

    if (buffer.sizes().size() != 1) {
        C10_THROW_ERROR(ValueError,
            "`buffer` must be a 1-dimensional tensor"
        );
    }

    if (!buffer.is_contiguous()) {
        C10_THROW_ERROR(ValueError,
            "`buffer` must be a contiguous tensor"
        );
    }

    auto system = metatomic::io::load_buffer(
        buffer.data_ptr<uint8_t>(),
        static_cast<size_t>(buffer.size(0)),
        metatensor_torch::details::create_torch_array
    );

    return SystemHolder::from_metatomic(std::move(system));
}

/// Convert (ptr, len) tuple to a string
static std::string record_to_string(std::tuple<at::DataPtr, size_t> data) {
    return std::string(
        static_cast<char*>(std::get<0>(data).get()),
        std::get<1>(data)
    );
}

/// Load a shared library (either TorchScript extension or dependency of
/// extension) in the process
static void load_library_or_warn(
    const details::Library& library,
    c10::optional<std::string> extensions_directory,
    bool is_dependency
) {
    auto candidates = std::vector<std::string>();
    if (library.path[0] == '/') {
        candidates.push_back(library.path);
    }

    if (extensions_directory) {
        candidates.push_back(extensions_directory.value() + "/" + library.path);
    }

    auto loaded = details::load_library(library.name, candidates);

    if (!loaded) {
        std::ostringstream oss;
        oss << "failed to load ";
        if (is_dependency) {
            oss << "extension dependency ";
        } else {
            oss << "TorchScript extension ";
        }
        oss << library.name << ". We tried the following:\n";
        for (const auto& candidate: candidates) {
            oss << " - " << candidate << "\n";
        }
        oss << " - loading " << library.name << " directly by name\n";

        if (getenv("METATOMIC_DEBUG_EXTENSIONS_LOADING") == nullptr) {
            oss << "You can set `METATOMIC_DEBUG_EXTENSIONS_LOADING=1` ";
            oss << "in your environment for more information\n";
        }

        TORCH_WARN(oss.str());
    }
}

void metatomic_torch::load_model_extensions(
    std::string path,
    c10::optional<std::string> extensions_directory
) {
    auto reader = caffe2::serialize::PyTorchStreamReader(path);

    if (!reader.hasRecord("extra/metatomic-version")) {
        C10_THROW_ERROR(ValueError,
            "file at '" + path + "' does not contain a metatomic model"
        );
    }

    auto debug = getenv("METATOMIC_DEBUG_EXTENSIONS_LOADING") != nullptr;
    auto loaded_libraries = metatomic_torch::details::get_loaded_libraries();

    std::vector<details::Library> dependencies = nlohmann::json::parse(record_to_string(
        reader.getRecord("extra/extensions-deps")
    ));
    for (const auto& dep: dependencies) {
        if (!details::library_already_loaded(loaded_libraries, dep.name)) {
            load_library_or_warn(dep, extensions_directory, /*is_dependency=*/true);
        } else if (debug) {
            std::cerr << dep.name << " dependency was already loaded" << std::endl;
        }
    }

    std::vector<details::Library> extensions = nlohmann::json::parse(record_to_string(
        reader.getRecord("extra/extensions")
    ));
    for (const auto& ext: extensions) {
        if (ext.name == "metatensor_torch") {
            continue;
        }

        if (!details::library_already_loaded(loaded_libraries, ext.name)) {
            load_library_or_warn(ext, extensions_directory, /*is_dependency=*/false);
        } else if (debug) {
            std::cerr << ext.name << " extension was already loaded" << std::endl;
        }
    }
}
