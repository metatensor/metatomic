use std::cell::RefCell;
use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, LazyLock};

use parking_lot::ReentrantMutex;

use crate::c_api::{mta_model_t, mta_plugin_t, mta_register_plugin, mta_status_t};
use crate::{Error, Model};

mod autoload;

/// ABI version of the metatomic plugin interface.
///
/// This increases anytime the plugin or model C API changes in a non backward
/// compatible way. Plugins compiled with an incompatible ABI version will be
/// rejected at registration time.
pub const MTA_ABI_VERSION: i32 = 1;

/// The list of registered plugins in the current process.
///
/// The lock is re-entrant so that a plugin can load other models while loading
/// its own (for example in models that wrap other models).
static PLUGINS: LazyLock<ReentrantMutex<RefCell<Vec<Plugin>>>> = LazyLock::new(
    || ReentrantMutex::new(RefCell::new(Vec::new()))
);

/// Keep the loaded libraries alive for the entire process lifetime, to ensure
/// that the plugin code is not unloaded while it's still in use.
static LIBRARIES: LazyLock<Mutex<Vec<Library>>> = LazyLock::new(|| Mutex::new(Vec::new()));

/// Format a libloading error together with the system loader's message.
///
/// libloading only displays e.g. "dlopen failed", and keeps the actual reason
/// (from `dlerror()` or the Windows API) as the error `source()`.
fn loading_error(error: &libloading::Error) -> String {
    match std::error::Error::source(error) {
        Some(source) => format!("{}: {}", error, source),
        None => error.to_string(),
    }
}

/// A loaded plugin library.
pub struct Library {
    handle: libloading::Library,
    path: PathBuf,
}

impl Library {
    /// Load a plugin library from the given path.
    ///
    /// On Windows, the libraries this plugin depends on are also searched in
    /// `dll_directories`. This is ignored on other platforms, where plugins
    /// use RPATH to find their dependencies.
    pub fn new(path: PathBuf, dll_directories: &[PathBuf]) -> Result<Library, Error> {
        #[cfg(windows)]
        let result = if dll_directories.is_empty() {
            unsafe { libloading::Library::new(&path) }
        } else {
            load_with_dll_directories(&path, dll_directories)
        };

        #[cfg(not(windows))]
        let result = {
            let _ = dll_directories;
            unsafe { libloading::Library::new(&path) }
        };

        let handle = result.map_err(|error| std::io::Error::other(
            format!("failed to load plugin '{}': {}", path.display(), loading_error(&error)),
        ))?;

        return Ok(Library { handle, path });
    }

    /// Load a plugin library from the current executable.
    pub fn current_executable() -> Result<Library, Error> {
        let handle = {
            #[cfg(unix)]
            {
                libloading::os::unix::Library::this().into()
            }

            #[cfg(windows)]
            {
                let library = libloading::os::windows::Library::this();
                library.map_err(|error| {
                std::io::Error::other(
                        format!("failed to load <current binary> as a plugin: {}", loading_error(&error)),
                    )
                })?.into()
            }

            #[cfg(not(any(unix, windows)))]
            {
                panic!("loading the current process library is not supported on this platform");
            }
        };

        let path = std::env::current_exe().map_err(|error| std::io::Error::other(
            format!("failed to get the current executable path: {}", error),
        ))?;

        return Ok(Library { handle, path });
    }
}

/// Load the library at `path` on Windows, searching for its dependencies in
/// `dll_directories` and the default system directories. `PATH` is not
/// searched in this case.
#[cfg(windows)]
fn load_with_dll_directories(
    path: &Path,
    dll_directories: &[PathBuf],
) -> Result<libloading::Library, libloading::Error> {
    use std::os::windows::ffi::OsStrExt;
    use libloading::os::windows::LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn AddDllDirectory(new_directory: *const u16) -> *mut std::ffi::c_void;
    }

    for directory in dll_directories {
        // create a null-terminated UTF-16 string from the directory path
        let directory = directory.as_os_str().encode_wide().chain(std::iter::once(0)).collect::<Vec<_>>();
        // this can fail if the directory does not exist, in which case it
        // will not be searched, and loading the library will report the error
        unsafe { AddDllDirectory(directory.as_ptr()); }
    }

    let library = unsafe {
        libloading::os::windows::Library::load_with_flags(path, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)?
    };
    return Ok(library.into());
}

impl std::ops::Deref for Library {
    type Target = libloading::Library;

    fn deref(&self) -> &Self::Target {
        &self.handle
    }
}

pub struct Plugin(mta_plugin_t);

impl Plugin {
    /// Create a new plugin from the C struct
    pub fn new(plugin: mta_plugin_t) -> Result<Plugin, Error> {
        if plugin.name.is_null() {
            return Err(Error::InvalidParameter(
                "can not register plugin: plugin `name` is NULL".into(),
            ));
        }

        let c_str_name = unsafe { CStr::from_ptr(plugin.name) };
        if c_str_name.to_str().is_err() {
            return Err(Error::InvalidParameter(format!(
                "can not register plugin: plugin `name` is not valid UTF-8: {}",
                c_str_name.to_string_lossy()
            )));
        }

        if plugin.load_model.is_none() {
            return Err(Error::InvalidParameter(
                "can not register plugin: plugin `load_model` callback is NULL".into(),
            ));
        }

        if plugin.abi_version != MTA_ABI_VERSION {
            let name = unsafe {
                CStr::from_ptr(plugin.name).to_string_lossy()
            };

            return Err(Error::InvalidParameter(format!(
                "can not register plugin '{}': plugin ABI version is {}, but metatomic expects {}",
                name,
                plugin.abi_version,
                MTA_ABI_VERSION,
            )));
        }

        Ok(Plugin(plugin))
    }

    /// Get the plugin name.
    pub fn name(&self) -> &str {
        unsafe {
            return CStr::from_ptr(self.0.name)
                .to_str()
                .expect("invalid UTF-8 in plugin name");
        }
    }

    /// Try to load a model with this plugin.
    pub fn load_model(
        &self,
        load_from: &CStr,
        options_json: &CStr,
    ) -> Result<Model, Error> {
        let load_model = self.0.load_model.expect("`load_model` is NULL");

        let mut model = mta_model_t::null();
        let status = unsafe {
            load_model(load_from.as_ptr(), options_json.as_ptr(), &mut model)
        };

        if status != mta_status_t::MTA_SUCCESS {
            return Err(Error::CallbackError(status));
        }

        return Ok(Model::new(model));
    }
}

/// Register a new plugin in the current process.
pub fn register_plugin(plugin: Plugin) -> Result<(), Error> {
    let registry = PLUGINS.lock();
    let mut plugins = registry.try_borrow_mut().map_err(|_| Error::InvalidParameter(format!(
        "can not register plugin '{}' while a the plugin registry is being used in another thread",
        plugin.name()
    )))?;
    if plugins.iter().any(|existing| existing.name() == plugin.name()) {
        return Err(Error::InvalidParameter(format!(
            "a plugin named '{}' is already registered",
            plugin.name()
        )));
    }

    plugins.push(plugin);
    return Ok(());
}

/// Load a plugin from a shared library.
///
/// The shared library must export the symbols generated by the
/// `MTA_REGISTER_PLUGIN` C macro. See [`Library::new`] for the meaning of
/// `dll_directories`.
pub fn load_plugin(path: Option<&Path>, dll_directories: &[PathBuf]) -> Result<(), Error> {
    // this needs to be kept in sync with the definition in `MTA_REGISTER_PLUGIN` in build.rs
    type PluginInitFn = unsafe extern "C" fn(abi: i32, data: *mut std::ffi::c_void) -> mta_status_t;

    let library = if let Some(path) = path {
        if !path.exists() {
            return Err(Error::InvalidParameter(format!(
                "can not load plugin '{}': file does not exist",
                path.display()
            )));
        }

        let path = path.canonicalize().map_err(|error| std::io::Error::other(
            format!("failed to canonicalize plugin path '{}': {}", path.display(), error),
        ))?;

        Library::new(path, dll_directories)?
    } else {
        Library::current_executable()?
    };

    let mut libraries = LIBRARIES.lock().expect("loaded plugin registry mutex was poisoned");
    if libraries.iter().find(|loaded| loaded.path == library.path).is_some() {
        // the library already loaded successfully, so we don't need to load it again
        return Ok(());
    }

    let status = unsafe {
        let init_plugin = library.get::<PluginInitFn>(b"mta_plugin_init\0")
            .map_err(|error| Error::InvalidParameter(format!(
                "failed to load plugin registration symbol from '{}': {}",
                path.map_or("<current binary>".into(), |p| p.display().to_string()),
                loading_error(&error)
            )))?;
        init_plugin(MTA_ABI_VERSION, mta_register_plugin as *mut std::ffi::c_void)
    };

    if status != mta_status_t::MTA_SUCCESS {
        return Err(Error::CallbackError(status));
    }

    libraries.push(library);

    return Ok(());
}

/// Load a model from `load_from`, using the given options.
///
/// If `plugin_name` is `None`, we try to guess which of the plugins distributed
/// with metatomic can load `load_from` and load it automatically if it is not
/// registered yet (see the `autoload` module). We then try the registered
/// plugins one after the other, starting with the guessed one.
pub fn load_model(
    load_from: &CStr,
    options_json: &CStr,
    plugin_name: Option<&str>,
) -> Result<Model, Error> {
    if let Some(plugin_name) = plugin_name {
        let registry = PLUGINS.lock();
        let plugins = registry.borrow();
        for plugin in plugins.iter() {
            if plugin.name() == plugin_name {
                return plugin.load_model(load_from, options_json).map_err(|e| {
                    if let Error::CallbackError(mta_status_t::MTA_UNSUPPORTED_MODEL_ERROR) = e {
                        Error::InvalidParameter(format!(
                            "failed to load model from '{}': plugin '{}' could not load the model",
                            load_from.to_string_lossy(),
                            plugin_name
                        ))
                    } else {
                        e
                    }
                });
            }
        }

        return Err(Error::InvalidParameter(format!(
            "no plugin named '{}' is registered",
            plugin_name
        )));
    }

    // This must happen before borrowing the registry below, since registering a
    // new plugin needs to borrow it mutably.
    let guessed = load_from.to_str().ok().and_then(autoload::guess_plugin);
    let mut autoload_error = None;
    if let Some(guessed) = guessed {
        let registered = PLUGINS.lock().borrow().iter().any(|p| p.name() == guessed);
        if !registered {
            let guessed_paths = match guessed {
                "python" => autoload::python_plugin_path(),
                "legacy" => autoload::legacy_plugin_path(),
                "torchscript" => autoload::torchscript_plugin_path(),
                _ => unreachable!("unknown plugin guessed from load_from: {}", guessed),
            };
            let result = guessed_paths.and_then(|(path, dll_directories)| {
                load_plugin(Some(&path), &dll_directories)
            });

            if let Err(error) = result {
                let message = if let Error::CallbackError(_) = error {
                    // the plugin failed to register itself, and should have
                    // set the error message
                    crate::c_api::last_error_message()
                } else {
                    error.to_string()
                };
                autoload_error = Some(format!(
                    "could not automatically load the '{}' plugin: {}",
                    guessed, message
                ));
            }
        }
    }

    let registry = PLUGINS.lock();
    let plugins = registry.borrow();

    let guessed_first = plugins.iter().filter(|p| Some(p.name()) == guessed)
        .chain(plugins.iter().filter(|p| Some(p.name()) != guessed));

    for plugin in guessed_first {
        match plugin.load_model(load_from, options_json) {
            Ok(model) => return Ok(model),
            Err(e) => {
                if let Error::CallbackError(mta_status_t::MTA_UNSUPPORTED_MODEL_ERROR) = e {
                    // try the next plugin
                    continue;
                } else {
                    return Err(e);
                }
            }
        }
    }

    let mut message = if plugins.is_empty() {
        "no plugin is registered".into()
    } else {
        format!(
            "tried the following plugins, but none could load the model: {}",
            plugins.iter().map(|p| p.name()).collect::<Vec<_>>().join(", ")
        )
    };

    if let Some(autoload_error) = autoload_error {
        message.push('\n');
        message.push_str(&autoload_error);
    }

    return Err(Error::InvalidParameter(format!(
        "failed to load model from '{}': {}",
        load_from.to_string_lossy(),
        message
    )));
}

#[cfg(test)]
mod tests {
    #[test]
    fn library_loading_error() {
        // a file that exists but is not a shared library
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
        let message = super::load_plugin(Some(path.as_ref()), &[]).unwrap_err().to_string();

        // the system loader's message should be included, not only "dlopen failed"
        let failed = if cfg!(windows) { "LoadLibraryExW failed: " } else { "dlopen failed: " };
        let details = message.split_once(failed).map_or("", |(_, details)| details);
        assert!(!details.is_empty(), "missing loader details: {message}");

        // dlerror() messages name the file that could not be loaded
        #[cfg(unix)]
        assert!(details.contains("Cargo.toml"), "{message}");
    }
}
