cmake_minimum_required(VERSION 3.22)

if (POLICY CMP0135)
    # Use download time as timestamp when extracting files from archives
    cmake_policy(SET CMP0135 NEW)
endif()

# PyTorch requires passing std::string & co. across DLL boundaries, which fails
# when using a different runtime library from the one used by torch.dll & co.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")


if(NOT "${LAST_CMAKE_VERSION}" VERSION_EQUAL ${CMAKE_VERSION})
    set(LAST_CMAKE_VERSION ${CMAKE_VERSION} CACHE INTERNAL "Last version of cmake used to configure")
    if (${CMAKE_CURRENT_SOURCE_DIR} STREQUAL ${CMAKE_SOURCE_DIR})
        message(STATUS "Running CMake version ${CMAKE_VERSION}")
    endif()
endif()


file(READ ${CMAKE_CURRENT_SOURCE_DIR}/VERSION METATOMIC_TORCH_VERSION)
string(STRIP ${METATOMIC_TORCH_VERSION} METATOMIC_TORCH_VERSION)

include(cmake/dev-versions.cmake)
create_development_version("${METATOMIC_TORCH_VERSION}" METATOMIC_TORCH_FULL_VERSION "metatomic-torch-v")
message(STATUS "Building metatomic-torch v${METATOMIC_TORCH_FULL_VERSION}")

# strip any -dev/-rc suffix on the version since project(VERSION) does not support it
string(REGEX REPLACE "([0-9]*)\\.([0-9]*)\\.([0-9]*).*" "\\1.\\2.\\3" METATOMIC_TORCH_VERSION ${METATOMIC_TORCH_FULL_VERSION})
project(METATOMIC_TORCH
    VERSION ${METATOMIC_TORCH_VERSION}
    LANGUAGES CXX C
)
set(PROJECT_VERSION ${METATOMIC_TORCH_FULL_VERSION})

option(METATOMIC_TORCH_TESTS "Build metatomic-torch C++ tests" OFF)
option(METATOMIC_TORCH_LEGACY_PLUGIN "Build the metatomic plugin loading legacy TorchScript models" ON)
option(METATOMIC_TORCH_TORCHSCRIPT_PLUGIN "Build the metatomic plugin loading models exported with TorchScriptModel" ON)
include(GNUInstallDirs)

# Set a default build type if none was specified
if (${CMAKE_CURRENT_SOURCE_DIR} STREQUAL ${CMAKE_SOURCE_DIR})
    if("${CMAKE_BUILD_TYPE}" STREQUAL "" AND "${CMAKE_CONFIGURATION_TYPES}" STREQUAL "")
        message(STATUS "Setting build type to 'release' as none was specified.")
        set(
            CMAKE_BUILD_TYPE "release"
            CACHE STRING
            "Choose the type of build, options are: none(CMAKE_CXX_FLAGS or CMAKE_C_FLAGS used) debug release relwithdebinfo minsizerel."
            FORCE
        )
        set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS release debug relwithdebinfo minsizerel none)
    endif()
endif()


function(check_compatible_versions _actual_ _requested_)
    if(${_actual_} MATCHES "^([0-9]+)\\.([0-9]+)")
        set(_actual_major_ "${CMAKE_MATCH_1}")
        set(_actual_minor_ "${CMAKE_MATCH_2}")
    else()
        message(FATAL_ERROR "Failed to parse actual version: ${_actual_}")
    endif()

    if(${_requested_} MATCHES "^([0-9]+)\\.([0-9]+)")
        set(_requested_major_ "${CMAKE_MATCH_1}")
        set(_requested_minor_ "${CMAKE_MATCH_2}")
    else()
        message(FATAL_ERROR "Failed to parse requested version: ${_requested_}")
    endif()

    if (${_requested_major_} EQUAL 0 AND ${_actual_minor_} EQUAL ${_requested_minor_})
        # major version is 0 and same minor version, everything is fine
    elseif (${_actual_major_} EQUAL ${_requested_major_})
        # same major version, everything is fine
    else()
        # not compatible
        message(FATAL_ERROR "Incompatible versions: we need ${_requested_}, but we got ${_actual_}")
    endif()
endfunction()


set(REQUIRED_METATENSOR_TORCH_VERSION "0.10.0")
# Either metatensor is built as part of the same CMake project, or we try to
# find the corresponding CMake package
if (TARGET metatensor_torch)
    get_target_property(METATENSOR_TORCH_BUILD_VERSION metatensor_torch BUILD_VERSION)
    check_compatible_versions(${METATENSOR_TORCH_BUILD_VERSION} ${REQUIRED_METATENSOR_TORCH_VERSION})
else()
    find_package(metatensor_torch ${REQUIRED_METATENSOR_TORCH_VERSION} CONFIG REQUIRED)
endif()

set(REQUIRED_METATOMIC_VERSION "0.1.0")
if (NOT "$ENV{METATOMIC_NO_LOCAL_DEPS}" STREQUAL "1")
    # If building a dev version, we also need to update the
    # REQUIRED_METATOMIC_VERSION in the same way we update the
    # metatomic-torch version
    create_development_version("${REQUIRED_METATOMIC_VERSION}" METATOMIC_CORE_FULL_VERSION "metatomic-core-v")
else()
    set(METATOMIC_CORE_FULL_VERSION ${REQUIRED_METATOMIC_VERSION})
endif()
string(REGEX REPLACE "([0-9]*)\\.([0-9]*)\\.([0-9]*).*" "\\1.\\2.\\3" REQUIRED_METATOMIC_VERSION ${METATOMIC_CORE_FULL_VERSION})

# Either metatomic-core is built as part of the same CMake project, or we try
# to find the corresponding CMake package
if (TARGET metatomic::shared)
    get_target_property(METATOMIC_BUILD_VERSION metatomic::shared BUILD_VERSION)
    check_compatible_versions(${METATOMIC_BUILD_VERSION} ${REQUIRED_METATOMIC_VERSION})
else()
    find_package(metatomic ${REQUIRED_METATOMIC_VERSION} CONFIG REQUIRED)
endif()

# FindCUDNN.cmake distributed with PyTorch is a bit broken, so we have a
# fixed version in `cmake/FindCUDNN.cmake`
set(CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake;${CMAKE_MODULE_PATH}")

find_package(Torch 2.3 REQUIRED)

set(METATOMIC_TORCH_HEADERS
    "include/metatomic/torch/legacy/capabilities.hpp"
    "include/metatomic/torch/legacy/quantities.hpp"
    "include/metatomic/torch/legacy/output.hpp"
    "include/metatomic/torch/legacy/model.hpp"

    "include/metatomic/torch/metadata.hpp"
    "include/metatomic/torch/system.hpp"
    "include/metatomic/torch/misc.hpp"

    "include/metatomic/torch.hpp"
)

set(METATOMIC_TORCH_SOURCE
    "src/internal/shared_libraries.cpp"

    "src/legacy/capabilities.cpp"
    "src/legacy/quantities.cpp"
    "src/legacy/register.cpp"
    "src/legacy/output.cpp"
    "src/legacy/model.cpp"
    "src/legacy/units.cpp"

    "src/metadata.cpp"
    "src/register.cpp"
    "src/system.cpp"
    "src/misc.cpp"
)

add_library(metatomic_torch SHARED
    ${METATOMIC_TORCH_HEADERS}
    ${METATOMIC_TORCH_SOURCE}
)

set_target_properties(metatomic_torch PROPERTIES
    BUILD_VERSION ${METATOMIC_TORCH_FULL_VERSION}
)

target_link_libraries(metatomic_torch PUBLIC torch metatensor_torch metatomic::shared ${CMAKE_DL_LIBS})

if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # libtorch keeps pointers into this library that are not cleaned up when it
    # is unloaded, so mark it as never unloadable. The same is done at runtime
    # on all platforms in `src/register.cpp`.
    target_link_options(metatomic_torch PRIVATE "LINKER:-z,nodelete")
endif()

if (${Torch_VERSION} VERSION_GREATER_EQUAL 2.13)
    # Torch 2.13+ requires C++20
    target_compile_features(metatomic_torch PUBLIC cxx_std_20)
else()
    target_compile_features(metatomic_torch PUBLIC cxx_std_17)
endif()

target_include_directories(metatomic_torch PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

# Create a header defining METATOMIC_TORCH_EXPORT for to export classes/functions
# in DLL on Windows.
set_target_properties(metatomic_torch PROPERTIES
    # hide non-exported symbols by default, this mimics Windows behavior on Unix
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)

include(GenerateExportHeader)
generate_export_header(metatomic_torch
    BASE_NAME METATOMIC_TORCH
    EXPORT_FILE_NAME ${CMAKE_CURRENT_BINARY_DIR}/include/metatomic/torch/exports.h
)
target_compile_definitions(metatomic_torch PRIVATE metatomic_torch_EXPORTS)


set(_path_ "${CMAKE_CURRENT_BINARY_DIR}/generated-version.h")
file(WRITE ${_path_} "/** Full version of metatomic-torch as a string */\n")
file(APPEND ${_path_} "#define METATOMIC_TORCH_VERSION \"${METATOMIC_TORCH_FULL_VERSION}\"\n\n")
file(APPEND ${_path_} "/** Major version number of metatomic-torch as an integer */\n")
file(APPEND ${_path_} "#define METATOMIC_TORCH_VERSION_MAJOR ${PROJECT_VERSION_MAJOR}\n\n")
file(APPEND ${_path_} "/** Minor version number of metatomic-torch as an integer */\n")
file(APPEND ${_path_} "#define METATOMIC_TORCH_VERSION_MINOR ${PROJECT_VERSION_MINOR}\n\n")
file(APPEND ${_path_} "/** Patch version number of metatomic-torch as an integer */\n")
file(APPEND ${_path_} "#define METATOMIC_TORCH_VERSION_PATCH ${PROJECT_VERSION_PATCH}\n")

set(_destination_ "${CMAKE_CURRENT_BINARY_DIR}/include/metatomic/torch/version.h")
file(COPY_FILE ${_path_} ${_destination_} ONLY_IF_DIFFERENT)

if (METATOMIC_TORCH_LEGACY_PLUGIN OR METATOMIC_TORCH_TORCHSCRIPT_PLUGIN)
    add_subdirectory(plugin)
endif()

#------------------------------------------------------------------------------#
# Tests
#------------------------------------------------------------------------------#

if (METATOMIC_TORCH_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

#------------------------------------------------------------------------------#
# Installation configuration
#------------------------------------------------------------------------------#
include(CMakePackageConfigHelpers)
write_basic_package_version_file(
    metatomic_torch-config-version.cmake
    VERSION ${METATOMIC_TORCH_FULL_VERSION}
    COMPATIBILITY SameMinorVersion
)

install(TARGETS metatomic_torch
    EXPORT metatomic_torch-targets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(EXPORT metatomic_torch-targets
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/metatomic_torch
)

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/metatomic_torch-config.in.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/metatomic_torch-config.cmake
    @ONLY
)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/metatomic_torch-config-version.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/metatomic_torch-config.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/metatomic_torch
)

install(DIRECTORY "include/metatomic" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/include/metatomic DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
