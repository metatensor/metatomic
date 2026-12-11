# DFT-D3(BJ) dispersion plugin: wraps another model and adds the dispersion
# energy, forces and virial to its `energy` output.

# The reference tables are embedded in the plugin: extract the arrays used by
# the plugin from the npz shipped with `metatomic_torch.DFTD3`, and convert them
# to C arrays initializers.
set(DFTD3_NPZ "${CMAKE_CURRENT_SOURCE_DIR}/dftd3_parameters.npz")
set(DFTD3_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(DFTD3_TABLES rcov r4r2 cn_ref c6)

set(DFTD3_NPY_FILES "")
foreach(table IN LISTS DFTD3_TABLES)
    list(APPEND DFTD3_NPY_FILES "${DFTD3_GENERATED_DIR}/${table}.npy")
endforeach()

add_custom_command(
    OUTPUT ${DFTD3_NPY_FILES}
    COMMAND ${CMAKE_COMMAND} -E make_directory "${DFTD3_GENERATED_DIR}"
    COMMAND ${CMAKE_COMMAND} -E chdir "${DFTD3_GENERATED_DIR}" ${CMAKE_COMMAND} -E tar xf "${DFTD3_NPZ}"
    # the extracted files keep the (old) dates from the npz, update them so the
    # build does not extract them again every time
    COMMAND ${CMAKE_COMMAND} -E touch ${DFTD3_NPY_FILES}
    DEPENDS "${DFTD3_NPZ}"
    COMMENT "Extracting DFT-D3 reference tables"
)

set(DFTD3_GENERATED_INC "")
foreach(table IN LISTS DFTD3_TABLES)
    set(npy_file "${DFTD3_GENERATED_DIR}/${table}.npy")
    set(inc_file "${DFTD3_GENERATED_DIR}/${table}.npy.inc")
    add_custom_command(
        OUTPUT "${inc_file}"
        COMMAND ${CMAKE_COMMAND}
            -DINPUT_FILE=${npy_file}
            -DOUTPUT_FILE=${inc_file}
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed-file.cmake"
        DEPENDS "${npy_file}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed-file.cmake"
        COMMENT "Generating ${table}.npy.inc"
    )
    list(APPEND DFTD3_GENERATED_INC "${inc_file}")
endforeach()

add_library(metatomic-dftd3-plugin SHARED
    dftd3.cpp
    cpu.cpp
    tables.cpp
    ${DFTD3_GENERATED_INC}
)
target_link_libraries(metatomic-dftd3-plugin PRIVATE metatomic)
target_compile_features(metatomic-dftd3-plugin PRIVATE cxx_std_17)
target_include_directories(metatomic-dftd3-plugin PRIVATE "${DFTD3_GENERATED_DIR}")

# Use the same name on every platform to simplify loading the plugin
set_target_properties(metatomic-dftd3-plugin PROPERTIES
    PREFIX ""
    SUFFIX ".so"
)

if(NOT METATOMIC_PLUGINS_SUBDIR)
    message(FATAL_ERROR "METATOMIC_PLUGINS_SUBDIR must be set before adding dftd3-plugin")
endif()

if(APPLE OR UNIX)
    # Resolve libmetatomic relative to the plugin install directory, whatever
    # CMAKE_INSTALL_{LIB,LIBEXEC}DIR the user configured.
    get_filename_component(_dftd3_plugin_abs
        "${CMAKE_INSTALL_PREFIX}/${METATOMIC_PLUGINS_SUBDIR}" ABSOLUTE
    )
    get_filename_component(_dftd3_lib_abs
        "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}" ABSOLUTE
    )
    file(RELATIVE_PATH _dftd3_rpath_to_lib "${_dftd3_plugin_abs}" "${_dftd3_lib_abs}")
    if(_dftd3_rpath_to_lib STREQUAL "")
        set(_dftd3_rpath_to_lib ".")
    endif()

    if(APPLE)
        set_target_properties(metatomic-dftd3-plugin PROPERTIES
            INSTALL_RPATH "@loader_path/${_dftd3_rpath_to_lib}"
        )
    else()
        set_target_properties(metatomic-dftd3-plugin PROPERTIES
            INSTALL_RPATH "$ORIGIN/${_dftd3_rpath_to_lib}"
        )
    endif()
endif()

if(MINGW)
    # tests/CMakeLists.txt statically links libstdc++ into executables, do the same here
    # so nobody has to search for libstdc++.dll (which is a pain to find on CI)
    target_link_options(metatomic-dftd3-plugin PRIVATE -static-libstdc++)
endif()

install(
    TARGETS metatomic-dftd3-plugin
    LIBRARY DESTINATION ${METATOMIC_PLUGINS_SUBDIR}
    RUNTIME DESTINATION ${METATOMIC_PLUGINS_SUBDIR}
)
