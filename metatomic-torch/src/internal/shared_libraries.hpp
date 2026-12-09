#ifndef METATENSOR_TORCH_SHARED_LIBRARIES_HPP
#define METATENSOR_TORCH_SHARED_LIBRARIES_HPP

#include <vector>
#include <string>

#include <nlohmann/json.hpp>

namespace metatomic_torch::details {

/// Get the full list of shared libraries loaded by the current executable.
/// This function returns the path to the libraries.
std::vector<std::string> get_loaded_libraries();

/// Try to load a shared library, trying the candidates in order, and if they
/// all fail trying to load by name. This function returns if it managed to find
/// and load the library.
bool load_library(const std::string& name, const std::vector<std::string>& candidates);

/// A shared library (TorchScript extension or dependency of an extension)
/// recorded in an exported model
struct Library {
    std::string name;
    std::string path;
};

void from_json(const nlohmann::json& json, Library& library);

/// Check if a library is already loaded. To handle multiple platforms, this
/// does fuzzy matching on the file name; assuming that the name of the library
/// is the same across platforms.
bool library_already_loaded(
    const std::vector<std::string>& loaded_libraries,
    const std::string& name
);

}


#endif
