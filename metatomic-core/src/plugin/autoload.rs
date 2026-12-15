//! Automatic loading of the plugins distributed with metatomic, based on the
//! `load_from` given to `load_model`.

use std::io::Read;
use std::path::PathBuf;
use std::process::Command;

use crate::Error;

/// Guess which of the plugins distributed with metatomic should be used to load
/// a model from `load_from`, returning the name of the plugin or `None` if
/// `load_from` does not look like something these plugins can load.
pub fn guess_plugin(load_from: &str) -> Option<&'static str> {
    // this needs to be kept in sync with `load_model` in python_plugin.cpp
    let bytes = load_from.as_bytes();
    if bytes.len() >= 3 && bytes[bytes.len() - 3..].eq_ignore_ascii_case(b".py") {
        return Some("python");
    }

    // Models exported by metatomic-torch are TorchScript archives (i.e. zip
    // files), containing the version of metatomic-torch used to export them in
    // `<archive_name>/extra/metatomic-version`. This needs to be kept in sync
    // with `is_legacy_model` in legacy_plugin.cpp and `is_torchscript_model`
    // in torchscript_plugin.cpp
    let file = std::fs::File::open(load_from).ok()?;
    if !file.metadata().ok()?.is_file() {
        return None;
    }

    let mut archive = zip::ZipArchive::new(file).ok()?;
    let record = archive.file_names()
        .filter_map(Result::ok)
        .find(|name| name.ends_with("/extra/metatomic-version"))?
        .into_owned();

    let mut version = String::new();
    archive.by_name(&record).ok()?.read_to_string(&mut version).ok()?;

    // parse the major and minor version numbers
    let (major, rest) = version.split_once('.')?;
    let minor_end = rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len());
    let major = major.parse::<i32>().ok()?;
    let minor = rest[..minor_end].parse::<i32>().ok()?;

    if (major, minor) == (0, 1) {
        return Some("legacy");
    } else {
        return Some("torchscript");
    }
}

/// Find the path to the `python` plugin, which loads models defined in Python
/// scripts.
///
/// On Windows, this also returns the list of directories containing the DLLs
/// needed by the plugin (e.g. torch), which should be added to the DLL search
/// path before loading the plugin.
pub fn python_plugin_path() -> Result<(PathBuf, Vec<PathBuf>), Error> {
    // the plugin is distributed with the `metatomic-core` Python package
    return plugin_path_from_python("metatomic.utils", "python_plugin_path");
}

/// Find the path to the `legacy` plugin, which loads models exported with
/// metatomic-torch v0.1.
///
/// On Windows, this also returns the list of directories containing the DLLs
/// needed by the plugin (e.g. torch), which should be added to the DLL search
/// path before loading the plugin.
pub fn legacy_plugin_path() -> Result<(PathBuf, Vec<PathBuf>), Error> {
    // the plugin is distributed with the `metatomic-torch` Python package
    return plugin_path_from_python("metatomic_torch.utils", "legacy_plugin_path");
}

/// Find the path to the `torchscript` plugin, which loads models exported with
/// `metatomic_torch.TorchScriptModel`.
///
/// On Windows, this also returns the list of directories containing the DLLs
/// needed by the plugin (e.g. torch), which should be added to the DLL search
/// path before loading the plugin.
pub fn torchscript_plugin_path() -> Result<(PathBuf, Vec<PathBuf>), Error> {
    // the plugin is distributed with the `metatomic-torch` Python package
    return plugin_path_from_python("metatomic_torch.utils", "torchscript_plugin_path");
}

/// Find the path to a plugin shared library distributed in a Python package,
/// by asking the user's Python interpreter for the value of `attribute` in
/// `module`.
///
/// On Windows, plugins can not use RPATH to find the libraries they depend on
/// (e.g. torch), so we also get the list of directories containing these
/// libraries from `module.dll_directories()`, if this function exists.
///
/// The Python interpreter is searched in the same order as in the Python
/// plugin (`find_user_python` in python_plugin.cpp): `METATOMIC_PYTHON`, then
/// the active virtual environment or conda environment, and finally `python3`
/// or `python` in `PATH`.
fn plugin_path_from_python(module: &str, attribute: &str) -> Result<(PathBuf, Vec<PathBuf>), Error> {
    let code = format!(
        "import os, {} as m; print(m.{}); \
        print(os.pathsep.join(getattr(m, 'dll_directories', list)()))",
        module, attribute
    );

    // candidates are (executable, extra arguments), in order of preference
    let mut candidates = Vec::new();
    let explicit_python = std::env::var_os("METATOMIC_PYTHON").filter(|p| !p.is_empty());
    if let Some(python) = &explicit_python {
        // only use the interpreter explicitly requested by the user
        candidates.push((PathBuf::from(python), None));
    } else {
        if let Some(virtual_env) = std::env::var_os("VIRTUAL_ENV").filter(|p| !p.is_empty()) {
            let virtual_env = PathBuf::from(virtual_env);
            if cfg!(windows) {
                candidates.push((virtual_env.join("Scripts").join("python.exe"), None));
            } else {
                candidates.push((virtual_env.join("bin").join("python"), None));
            }
        }

        if let Some(conda_prefix) = std::env::var_os("CONDA_PREFIX").filter(|p| !p.is_empty()) {
            let conda_prefix = PathBuf::from(conda_prefix);
            if cfg!(windows) {
                candidates.push((conda_prefix.join("python.exe"), None));
            } else {
                candidates.push((conda_prefix.join("bin").join("python"), None));
            }
        }

        if cfg!(windows) {
            candidates.push((PathBuf::from("python"), None));
            // the `py` launcher is installed by python.org, even when Python
            // itself is not added to the PATH
            candidates.push((PathBuf::from("py"), Some("-3")));
        } else {
            candidates.push((PathBuf::from("python3"), None));
            candidates.push((PathBuf::from("python"), None));
        }
    }

    for (python, extra_arg) in &candidates {
        let mut command = Command::new(python);
        if let Some(extra_arg) = extra_arg {
            command.arg(extra_arg);
        }
        command.arg("-c").arg(&code);

        let output = match command.output() {
            Ok(output) => output,
            Err(error) => {
                if explicit_python.is_some() {
                    return Err(Error::InvalidParameter(format!(
                        "failed to run the Python interpreter at '{}' (from METATOMIC_PYTHON): {}",
                        python.display(), error
                    )));
                }
                // this interpreter does not exist, try the next one
                continue;
            }
        };

        if !output.status.success() {
            return Err(Error::InvalidParameter(format!(
                "failed to get the plugin path from {}.{} with the Python \
                interpreter at '{}', is the corresponding package installed?\n\
                Python error:\n{}",
                module, attribute, python.display(),
                String::from_utf8_lossy(&output.stderr).trim(),
            )));
        }

        // use the last two lines, in case importing the module printed something
        let stdout = String::from_utf8_lossy(&output.stdout);
        let mut lines = stdout.lines().rev();
        let dll_directories = std::env::split_paths(lines.next().unwrap_or("").trim())
            .filter(|directory| !directory.as_os_str().is_empty())
            .collect();
        let path = PathBuf::from(lines.next().unwrap_or("").trim());
        if !path.is_file() {
            return Err(Error::InvalidParameter(format!(
                "the Python interpreter at '{}' gives '{}' for {}.{}, but \
                this file does not exist",
                python.display(), path.display(), module, attribute,
            )));
        }

        return Ok((path, dll_directories));
    }

    return Err(Error::InvalidParameter(
        "could not find a Python interpreter, please activate a virtual \
        environment, add python to the PATH or set the METATOMIC_PYTHON \
        environment variable".into()
    ));
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::guess_plugin;

    /// Write a zip file named `name` containing the given `records`, and return
    /// its path
    fn write_archive(name: &str, records: &[(&str, &str)]) -> String {
        let path = std::env::temp_dir().join(format!("{}-{}", std::process::id(), name));
        let file = std::fs::File::create(&path).unwrap();
        let mut archive = zip::ZipWriter::new(file);
        let options = zip::write::FileOptions::<'_, '_, ()>::default()
            .compression_method(zip::CompressionMethod::Stored);
        for (record, content) in records {
            archive.start_file(*record, options).unwrap();
            archive.write_all(content.as_bytes()).unwrap();
        }
        archive.finish().unwrap();
        return path.to_str().unwrap().to_string();
    }

    #[test]
    fn python_scripts() {
        assert_eq!(guess_plugin("some/model.py"), Some("python"));
        assert_eq!(guess_plugin("some/model.PY"), Some("python"));
        assert_eq!(guess_plugin("some/model.Py"), Some("python"));

        assert!(guess_plugin("some/model.pyc").is_none());
    }

    #[test]
    fn torch_archives() {
        let legacy = write_archive("legacy.pt", &[
            ("model/data.pkl", ""),
            ("model/extra/metatomic-version", "0.1.4"),
        ]);
        assert_eq!(guess_plugin(&legacy), Some("legacy"));

        let torchscript = write_archive("torchscript.pt", &[
            ("model/data.pkl", ""),
            ("model/extra/metatomic-version", "0.2.0-dev3"),
        ]);
        assert_eq!(guess_plugin(&torchscript), Some("torchscript"));

        let other = write_archive("other.pt", &[("model/data.pkl", "")]);
        assert!(guess_plugin(&other).is_none());
    }

    #[test]
    fn unknown_inputs() {
        // not a zip file
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
        assert!(guess_plugin(path).is_none());

        // a directory
        assert!(guess_plugin(env!("CARGO_MANIFEST_DIR")).is_none());

        // does not exist
        assert!(guess_plugin("this/does/not/exist.pt").is_none());

        // not a path
        assert!(guess_plugin("some-model-name").is_none());
    }
}
