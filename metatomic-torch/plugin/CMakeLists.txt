set(METATOMIC_TORCH_PLUGINS)
if (METATOMIC_TORCH_LEGACY_PLUGIN)
    add_library(metatomic-legacy-plugin SHARED legacy_plugin.cpp common.cpp)
    list(APPEND METATOMIC_TORCH_PLUGINS metatomic-legacy-plugin)
endif()

if (METATOMIC_TORCH_TORCHSCRIPT_PLUGIN)
    add_library(metatomic-torchscript-plugin SHARED torchscript_plugin.cpp common.cpp)
    list(APPEND METATOMIC_TORCH_PLUGINS metatomic-torchscript-plugin)
endif()

# same directory as the plugins installed by metatomic-core
if (WIN32)
    set(METATOMIC_TORCH_PLUGIN_SUBDIR "${CMAKE_INSTALL_BINDIR}")
else()
    set(METATOMIC_TORCH_PLUGIN_SUBDIR "${CMAKE_INSTALL_LIBEXECDIR}/metatomic")
endif()

if (UNIX)
    # Resolve libmetatomic_torch relative to the plugin install directory
    get_filename_component(_plugin_abs
        "${CMAKE_INSTALL_PREFIX}/${METATOMIC_TORCH_PLUGIN_SUBDIR}" ABSOLUTE
    )
    get_filename_component(_lib_abs
        "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}" ABSOLUTE
    )
    file(RELATIVE_PATH _rpath_to_lib "${_plugin_abs}" "${_lib_abs}")
    if (_rpath_to_lib STREQUAL "")
        set(_rpath_to_lib ".")
    endif()

    if (APPLE)
        set(METATOMIC_TORCH_PLUGIN_RPATH "@loader_path/${_rpath_to_lib}")
    else()
        set(METATOMIC_TORCH_PLUGIN_RPATH "$ORIGIN/${_rpath_to_lib}")
    endif()
endif()

foreach(_plugin_ ${METATOMIC_TORCH_PLUGINS})
    target_link_libraries(${_plugin_} PUBLIC metatomic_torch)

    set_target_properties(${_plugin_} PROPERTIES
        # `mta_plugin_init` is the only symbol the plugin has to export, and it
        # is declared with `MTA_EXPORT`
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
        # Use the same name on every platform to simplify loading the plugin
        PREFIX ""
        SUFFIX ".so"
    )

    if (UNIX)
        set_target_properties(${_plugin_} PROPERTIES
            INSTALL_RPATH "${METATOMIC_TORCH_PLUGIN_RPATH}"
        )
    endif()

    install(
        TARGETS ${_plugin_}
        LIBRARY DESTINATION ${METATOMIC_TORCH_PLUGIN_SUBDIR}
        RUNTIME DESTINATION ${METATOMIC_TORCH_PLUGIN_SUBDIR}
    )
endforeach()
