//! Explicit, verified runtime installation shared by the GUI and CI entry point.
use crate::process::{self, ManagedChild};
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Duration;

pub const ENGINES: [&str; 4] = ["apollo", "mpascnet", "universr", "audiosr"];
pub const BACKENDS: [&str; 5] = ["auto", "cpu", "rocm", "cuda", "mps"];
const AUDIOSR_COMPAT_VERSION: &str = "0.0.7+sonora.4";

#[derive(Deserialize)]
struct BootstrapLock {
    schema_version: u32,
    uv_version: String,
    python: BTreeMap<String, String>,
    assets: Vec<BootstrapAsset>,
}

#[derive(Deserialize)]
struct BootstrapAsset {
    target: String,
    name: String,
    url: String,
    sha256: String,
    size: u64,
}

#[derive(Clone)]
pub struct InstallRequest {
    pub engine: String,
    pub backend: String,
    pub root: PathBuf,
    pub setup_script: PathBuf,
    pub model_dir: Option<PathBuf>,
    pub prepare: bool,
    pub bootstrap_only: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EnvironmentRecord {
    pub engine: String,
    pub requested_backend: String,
    pub backend: String,
    pub python: PathBuf,
    pub environment: PathBuf,
    pub model_dir: PathBuf,
    pub device: String,
    pub verified: bool,
    pub ready: bool,
    pub details: Value,
}

impl EnvironmentRecord {
    pub fn from_result(value: Value) -> Result<Self> {
        let text = |key: &str| -> Result<String> {
            value
                .get(key)
                .and_then(Value::as_str)
                .filter(|v| !v.is_empty())
                .map(str::to_owned)
                .with_context(|| format!("Environment result is missing {key}"))
        };
        let engine = text("engine")?;
        let backend = value
            .get("resolved_backend")
            .and_then(Value::as_str)
            .or_else(|| value.get("backend").and_then(Value::as_str))
            .context("Environment result is missing its resolved backend")?
            .to_owned();
        ensure!(
            ENGINES.contains(&engine.as_str()),
            "Unknown environment engine"
        );
        ensure!(
            BACKENDS[1..].contains(&backend.as_str()),
            "Unknown resolved backend"
        );
        let python = PathBuf::from(text("python")?);
        let environment = PathBuf::from(text("environment")?);
        let model_dir = PathBuf::from(text("model_dir")?);
        ensure!(
            python.is_absolute() && environment.is_absolute() && model_dir.is_absolute(),
            "Environment paths must be absolute"
        );
        ensure!(
            python.is_file() && python.starts_with(&environment),
            "The reported environment Python does not exist inside the environment"
        );
        let device = text("device")?;
        ensure!(
            ["cpu", "cuda", "mps", "rocm"].contains(&device.as_str()),
            "Unknown inference device"
        );
        let mut record = Self {
            engine,
            requested_backend: value
                .get("requested_backend")
                .and_then(Value::as_str)
                .unwrap_or(&backend)
                .to_owned(),
            backend,
            python,
            environment,
            model_dir,
            device,
            verified: value
                .get("verified")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            ready: value.get("ready").and_then(Value::as_bool).unwrap_or(false),
            details: value,
        };
        record.invalidate_stale_checks();
        Ok(record)
    }

    pub fn invalidate_stale_checks(&mut self) {
        // v0.2.0 checked device kernels but not AudioSR's Python import graph.
        // Keep its interpreter/cache paths for in-place repair, while refusing
        // to reuse that previous success after the compatibility fix.
        let outdated_audiosr = self.engine == "audiosr"
            && (self
                .details
                .get("audiosr_compat_version")
                .and_then(Value::as_str)
                != Some(AUDIOSR_COMPAT_VERSION)
                || self
                    .details
                    .get("engine_import_verified")
                    .and_then(Value::as_bool)
                    != Some(true));
        if outdated_audiosr {
            self.details["repair_required"] = json!(
                "AudioSR compatibility update required. Select Install / Repair; existing model weights and the managed Python environment are reused."
            );
        } else if let Some(details) = self.details.as_object_mut() {
            details.remove("repair_required");
        }
        // Repair preserves the last completed marker until it succeeds. Its
        // previous checks cannot describe an interrupted installation.
        if outdated_audiosr
            || self
                .environment
                .join(".sonora-environment.pending.json")
                .exists()
        {
            self.verified = false;
            self.ready = false;
            self.details["verified"] = json!(false);
            self.details["ready"] = json!(false);
        }
    }

    pub fn usable_path(&self) -> bool {
        self.python.is_absolute()
            && self.python.is_file()
            && self.python.starts_with(&self.environment)
    }

    pub fn inference_device(&self) -> &str {
        if self.backend == "rocm" {
            "rocm"
        } else {
            &self.device
        }
    }

    pub fn diagnostics(&self) -> &Value {
        self.details.get("diagnostics").unwrap_or(&self.details)
    }
}

pub fn data_root() -> Result<PathBuf> {
    #[cfg(windows)]
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("USERPROFILE").map(|home| PathBuf::from(home).join("AppData/Local"))
        });
    #[cfg(not(windows))]
    let base = std::env::var_os("XDG_DATA_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".local/share")));
    let root = base
        .context("Cannot locate your per-user application data directory")?
        .join("SonoraRestore");
    ensure!(
        root.is_absolute(),
        "The application data directory must be absolute"
    );
    Ok(root)
}

pub fn setup_for_worker(worker: &str) -> Result<PathBuf> {
    Path::new(worker)
        .parent()
        .and_then(Path::parent)
        .map(|root| root.join("scripts/setup_engine.py"))
        .context("Cannot locate scripts/setup_engine.py beside the packaged engine")
}

pub fn default_model_cache() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("SONORA_MODEL_DIR").map(PathBuf::from) {
        if path.is_absolute() {
            return Some(path);
        }
        return std::env::current_dir().ok().map(|root| root.join(path));
    }
    #[cfg(windows)]
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("USERPROFILE").map(|home| PathBuf::from(home).join("AppData/Local"))
        });
    #[cfg(not(windows))]
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")));
    base.map(|path| path.join("sonora-restore/models"))
        .filter(|path| path.is_absolute())
}

fn discover_legacy(directory: &Path) -> Vec<EnvironmentRecord> {
    let engines: &[&str] = match directory.file_name().and_then(|name| name.to_str()) {
        Some("restoration") => &["apollo", "mpascnet"],
        Some("apollo") => &["apollo"],
        Some("mpascnet") => &["mpascnet"],
        Some("universr") => &["universr"],
        Some("audiosr") => &["audiosr"],
        _ => return Vec::new(),
    };
    if !directory.join("pyvenv.cfg").is_file() {
        return Vec::new();
    }
    let Some(model_dir) = default_model_cache() else {
        return Vec::new();
    };
    let python = directory.join(if cfg!(windows) {
        "Scripts/python.exe"
    } else {
        "bin/python"
    });
    engines.iter().filter_map(|engine| EnvironmentRecord::from_result(json!({
        "engine":engine, "requested_backend":"cpu", "backend":"cpu", "device":"cpu",
        "python":python, "environment":directory, "model_dir":model_dir,
        "verified":false, "ready":false, "legacy":true,
        "note":"Existing v0.1 environment discovered. Check engine verifies it before inference; it is not modified by discovery."
    })).ok()).collect()
}

/// Discovery reads small installation markers only. No Python, torch, network,
/// model import or GPU initialization runs on the GUI thread.
pub fn discover(root: &Path) -> Vec<EnvironmentRecord> {
    let mut records = Vec::new();
    let Ok(directories) = fs::read_dir(root.join("environments")) else {
        return records;
    };
    for entry in directories.flatten().take(256) {
        let marker = entry.path().join(".sonora-environment.json");
        let Ok(metadata) = fs::metadata(&marker) else {
            records.extend(discover_legacy(&entry.path()));
            continue;
        };
        if metadata.len() > 1_048_576 {
            continue;
        }
        let Ok(bytes) = fs::read(&marker) else {
            continue;
        };
        let Ok(document) = serde_json::from_slice::<Value>(&bytes) else {
            continue;
        };
        let mut engines: Vec<String> = document
            .get("engines")
            .and_then(Value::as_array)
            .map(|values| {
                values
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_else(|| {
                document
                    .get("engine")
                    .and_then(Value::as_str)
                    .map(|engine| vec![engine.to_owned()])
                    .unwrap_or_default()
            });
        if let Some(engine) = document.get("engine").and_then(Value::as_str) {
            if !engines.iter().any(|item| item == engine) {
                engines.push(engine.to_owned());
            }
        }
        for engine in engines {
            let mut value = document.clone();
            value["engine"] = json!(engine);
            if let Ok(record) = EnvironmentRecord::from_result(value) {
                if let (Ok(environment), Ok(directory)) = (
                    fs::canonicalize(&record.environment),
                    fs::canonicalize(entry.path()),
                ) {
                    if environment != directory {
                        continue;
                    }
                    records.push(record);
                }
            }
        }
    }
    records
}

pub fn select_environment<'a>(
    records: &'a [EnvironmentRecord],
    engine: &str,
    backend: &str,
) -> Option<&'a EnvironmentRecord> {
    let matching: Vec<_> = records
        .iter()
        .rev()
        .filter(|record| record.engine == engine && record.usable_path())
        .collect();
    if backend == "auto" {
        matching
            .iter()
            .find(|record| record.requested_backend == "auto")
            .copied()
            .or_else(|| {
                matching
                    .iter()
                    .find(|record| record.backend != "cpu")
                    .copied()
            })
            .or_else(|| matching.first().copied())
    } else {
        matching
            .into_iter()
            .find(|record| record.backend == backend)
    }
}

pub fn remember(records: &mut Vec<EnvironmentRecord>, mut record: EnvironmentRecord) {
    record.invalidate_stale_checks();
    records.retain(|existing| {
        !(existing.engine == record.engine
            && existing.requested_backend == record.requested_backend
            && existing.backend == record.backend)
    });
    records.push(record);
}

fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
    Ok(())
}

fn emit_progress(
    emit: &mut impl FnMut(Value),
    phase: &str,
    value: f32,
    message: impl Into<String>,
) {
    emit(
        json!({"event":"progress", "operation":"install", "phase":phase,
        "value":value.clamp(0.0, 1.0), "message":message.into()}),
    );
}

fn current_target() -> Result<&'static str> {
    match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => Ok("x86_64-pc-windows-msvc"),
        ("windows", "aarch64") => Ok("aarch64-pc-windows-msvc"),
        ("linux", "x86_64") => Ok("x86_64-unknown-linux-gnu"),
        ("linux", "aarch64") => Ok("aarch64-unknown-linux-gnu"),
        ("macos", "x86_64") => Ok("x86_64-apple-darwin"),
        ("macos", "aarch64") => Ok("aarch64-apple-darwin"),
        _ => bail!(
            "Managed installation is not available for this operating system and architecture"
        ),
    }
}

fn sha256_file(path: &Path, cancel: &AtomicBool) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 65536];
    loop {
        check_cancel(cancel)?;
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn download_proxy() -> Result<Option<ureq::Proxy>> {
    // Prefer HTTPS-specific settings over a generic ALL_PROXY, as curl and
    // Python do. Preserve exclusions and credentials without logging either.
    let selected = [
        "https_proxy",
        "HTTPS_PROXY",
        "http_proxy",
        "HTTP_PROXY",
        "all_proxy",
        "ALL_PROXY",
    ]
    .iter()
    .find_map(|key| {
        std::env::var(key)
            .ok()
            .filter(|value| !value.trim().is_empty())
    });
    let Some(value) = selected else {
        return Ok(ureq::Proxy::try_from_env());
    };
    let parsed = ureq::Proxy::new(&value)
        .map_err(|_| anyhow::anyhow!("The HTTPS proxy configuration is invalid"))?;
    let mut builder = ureq::Proxy::builder(parsed.protocol())
        .host(parsed.host())
        .port(parsed.port())
        .resolve_target(parsed.resolve_target());
    if let Some(username) = parsed.username() {
        builder = builder.username(username);
    }
    if let Some(password) = parsed.password() {
        builder = builder.password(password);
    }
    if let Ok(exclusions) = std::env::var("no_proxy").or_else(|_| std::env::var("NO_PROXY")) {
        for entry in exclusions
            .split(',')
            .map(str::trim)
            .filter(|entry| !entry.is_empty())
        {
            builder = builder.no_proxy(entry);
        }
    }
    builder
        .build()
        .map(Some)
        .map_err(|_| anyhow::anyhow!("The HTTPS proxy configuration is invalid"))
}

fn bootstrap_uv(
    root: &Path,
    lock: &BootstrapLock,
    cancel: &AtomicBool,
    emit: &mut impl FnMut(Value),
) -> Result<PathBuf> {
    let asset = lock
        .assets
        .iter()
        .find(|asset| asset.target == current_target().unwrap_or(""))
        .context("No pinned uv download is available for this platform")?;
    ensure!(
        asset.url.starts_with(&format!(
            "https://github.com/astral-sh/uv/releases/download/{}/",
            lock.uv_version
        )),
        "The bootstrap download is not an official pinned uv release"
    );
    ensure!(
        asset.sha256.len() == 64 && asset.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
        "The bootstrap manifest contains an invalid SHA-256"
    );
    let directory = root.join("runtime").join(format!("uv-{}", lock.uv_version));
    fs::create_dir_all(&directory)?;
    let archive = directory.join(&asset.name);
    let cached = archive.is_file()
        && fs::metadata(&archive)?.len() == asset.size
        && sha256_file(&archive, cancel)? == asset.sha256;
    if !cached {
        check_cancel(cancel)?;
        emit_progress(
            emit,
            "bootstrap",
            0.01,
            format!(
                "Downloading verified runtime manager uv {}…",
                lock.uv_version
            ),
        );
        // ring supplies TLS 1.2/1.3 on every shipped platform without another
        // native build toolchain. Execution also requires the pinned SHA-256.
        #[allow(deprecated)]
        let _ = rustls::crypto::ring::default_provider().install_default();
        let agent = ureq::Agent::config_builder()
            .proxy(download_proxy()?)
            .https_only(true)
            .timeout_global(Some(Duration::from_secs(900)))
            .timeout_connect(Some(Duration::from_secs(20)))
            .timeout_resolve(Some(Duration::from_secs(15)))
            .timeout_per_read(Some(Duration::from_secs(15)))
            .tls_config(
                ureq::tls::TlsConfig::builder()
                    .root_certs(ureq::tls::RootCerts::PlatformVerifier)
                    .build(),
            )
            .user_agent(concat!("SonoraRestore/", env!("CARGO_PKG_VERSION")))
            .build()
            .new_agent();
        let mut response = agent.get(&asset.url).call()
            .context("Could not download uv from its official release. Check the network / HTTPS proxy and retry Install / Repair")?;
        let mut reader = response.body_mut().as_reader();
        let mut temporary = tempfile::NamedTempFile::new_in(&directory)?;
        let mut hasher = Sha256::new();
        let mut buffer = [0_u8; 65536];
        let mut total = 0_u64;
        let mut last_report = 0_u64;
        loop {
            check_cancel(cancel)?;
            let count = reader
                .read(&mut buffer)
                .context("Runtime download was interrupted; retry Install / Repair")?;
            if count == 0 {
                break;
            }
            total += count as u64;
            ensure!(
                total <= asset.size,
                "Runtime download exceeded the pinned release size"
            );
            hasher.update(&buffer[..count]);
            temporary.write_all(&buffer[..count])?;
            if total - last_report >= 524_288 {
                emit_progress(
                    emit,
                    "bootstrap",
                    0.01 + 0.09 * total as f32 / asset.size as f32,
                    format!(
                        "Downloading uv: {:.1} / {:.1} MiB",
                        total as f64 / 1_048_576.0,
                        asset.size as f64 / 1_048_576.0
                    ),
                );
                last_report = total;
            }
        }
        ensure!(
            total == asset.size && format!("{:x}", hasher.finalize()) == asset.sha256,
            "uv SHA-256 verification failed. Nothing from this download was executed"
        );
        temporary.as_file().sync_all()?;
        temporary.persist(&archive).map_err(|error| error.error)?;
    }
    check_cancel(cancel)?;
    emit_progress(
        emit,
        "bootstrap",
        0.11,
        "uv archive SHA-256 verified. Preparing its executable…",
    );
    // Always extract from the verified archive; a stale/modified cached executable
    // is never used. Only the uv executable is read, without archive path extraction.
    let executable = directory.join(if cfg!(windows) { "uv.exe" } else { "uv" });
    extract_uv(&archive, &executable, cancel)?;
    Ok(executable)
}

fn extract_uv(archive: &Path, destination: &Path, cancel: &AtomicBool) -> Result<()> {
    let directory = destination.parent().context("Missing runtime directory")?;
    let mut output = tempfile::NamedTempFile::new_in(directory)?;
    let expected = destination
        .file_name()
        .context("Missing runtime filename")?;
    let copy = |input: &mut dyn Read, output: &mut File| -> Result<()> {
        let mut buffer = [0_u8; 65536];
        let mut count = 0_usize;
        loop {
            check_cancel(cancel)?;
            let read = input.read(&mut buffer)?;
            if read == 0 {
                break;
            }
            count += read;
            ensure!(
                count <= 300 * 1024 * 1024,
                "Runtime executable is unexpectedly large"
            );
            output.write_all(&buffer[..read])?;
        }
        ensure!(count > 0, "Runtime executable is empty");
        Ok(())
    };
    let mut found = false;
    if archive.extension().is_some_and(|value| value == "zip") {
        let mut zip = zip::ZipArchive::new(File::open(archive)?)?;
        for index in 0..zip.len() {
            let mut entry = zip.by_index(index)?;
            if Path::new(entry.name()).file_name() == Some(expected) && entry.is_file() {
                ensure!(!found, "Duplicate uv executable in runtime archive");
                copy(&mut entry, output.as_file_mut())?;
                found = true;
            }
        }
    } else {
        let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(File::open(archive)?));
        for entry in tar.entries()? {
            let mut entry = entry?;
            if entry.path()?.file_name() == Some(expected) && entry.header().entry_type().is_file()
            {
                ensure!(!found, "Duplicate uv executable in runtime archive");
                copy(&mut entry, output.as_file_mut())?;
                found = true;
            }
        }
    }
    ensure!(
        found,
        "The verified archive does not contain the uv executable"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        output
            .as_file()
            .set_permissions(fs::Permissions::from_mode(0o755))?;
    }
    output.as_file().sync_all()?;
    output.persist(destination).map_err(|error| error.error)?;
    Ok(())
}

fn uv_command(uv: &Path, root: &Path) -> Command {
    let mut command = Command::new(uv);
    command
        .args([
            "--no-config",
            "--color",
            "never",
            "--no-progress",
            "--system-certs",
        ])
        .env("UV_PYTHON_INSTALL_DIR", root.join("runtime/python"))
        .env("UV_CACHE_DIR", root.join("runtime/cache"))
        .env("UV_MANAGED_PYTHON", "1");
    for variable in [
        "UV_PYTHON_DOWNLOADS_JSON_URL",
        "UV_PYTHON_INSTALL_MIRROR",
        "UV_PYTHON_PYPY_MIRROR",
        "UV_INSECURE_HOST",
        "UV_PYTHON",
        "UV_NO_MANAGED_PYTHON",
        "UV_PYTHON_DOWNLOADS",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "PYTHONHOME",
        "PYTHONPATH",
    ] {
        command.env_remove(variable);
    }
    command
}

fn managed_python(
    uv: &Path,
    root: &Path,
    version: &str,
    cancel: &AtomicBool,
    subprocess: &Mutex<Option<ManagedChild>>,
    emit: &mut impl FnMut(Value),
) -> Result<PathBuf> {
    emit_progress(
        emit,
        "python",
        0.14,
        format!("Installing managed Python {version}…"),
    );
    let mut install = uv_command(uv, root);
    install.args(["python", "install", version, "--no-bin", "--no-registry"]);
    let mut tail = VecDeque::new();
    let status = process::run_stream(&mut install, cancel, subprocess, |_, line| {
        if !line.trim().is_empty() {
            emit_progress(
                emit,
                "python",
                0.18,
                line.chars().take(1000).collect::<String>(),
            );
            tail.push_back(line.to_owned());
            while tail.len() > 16 {
                tail.pop_front();
            }
        }
    })?;
    ensure!(
        status.success(),
        "Managed Python installation failed ({status}). {}",
        tail.into_iter().collect::<Vec<_>>().join("\n")
    );
    let mut find = uv_command(uv, root);
    find.args([
        "python",
        "find",
        version,
        "--managed-python",
        "--no-project",
        "--no-python-downloads",
    ]);
    let mut output = String::new();
    let status = process::run_stream(&mut find, cancel, subprocess, |stderr, line| {
        if !stderr {
            output.push_str(line);
            output.push('\n');
        }
    })?;
    ensure!(
        status.success(),
        "uv could not find the managed Python it installed"
    );
    let path = PathBuf::from(output.trim());
    ensure!(
        path.is_absolute() && path.is_file(),
        "uv did not return an existing absolute Python path"
    );
    ensure!(
        fs::canonicalize(&path)?.starts_with(fs::canonicalize(root.join("runtime/python"))?),
        "The selected Python is outside the managed runtime directory"
    );
    Ok(path)
}

fn setup_command(request: &InstallRequest, python: &Path, plan: bool) -> Command {
    let mut command = Command::new(python);
    command
        .arg(&request.setup_script)
        .args([
            "--engine",
            &request.engine,
            "--backend",
            &request.backend,
            "--json",
        ])
        .arg("--environment-root")
        .arg(request.root.join("environments"))
        .env_remove("PYTHONHOME")
        .env_remove("PYTHONPATH");
    if let Some(directory) = &request.model_dir {
        command.arg("--model-dir").arg(directory);
    }
    if plan {
        command.arg("--plan");
    } else if request.prepare {
        command.arg("--prepare");
    }
    command
}

pub fn install(
    request: &InstallRequest,
    cancel: &AtomicBool,
    subprocess: &Mutex<Option<ManagedChild>>,
    emit: impl FnMut(Value),
) -> Result<Value> {
    let mut previous_progress = 0.0_f32;
    let mut sink = emit;
    let mut emit = |mut event: Value| {
        if let Some(value) = event.get("value").and_then(Value::as_f64) {
            previous_progress = previous_progress.max(value as f32).clamp(0.0, 1.0);
            event["value"] = json!(previous_progress);
        }
        sink(event);
    };
    ensure!(
        ENGINES.contains(&request.engine.as_str()),
        "Unknown engine: {}",
        request.engine
    );
    ensure!(
        BACKENDS.contains(&request.backend.as_str()),
        "Unknown backend: {}",
        request.backend
    );
    ensure!(
        request.root.is_absolute(),
        "Runtime directory must be an absolute path"
    );
    ensure!(request.setup_script.is_file(), "Missing packaged scripts/setup_engine.py. Keep the executable beside its engines and scripts folders");
    if let Some(path) = &request.model_dir {
        ensure!(
            path.is_absolute(),
            "Model directory must be an absolute path"
        );
    }
    check_cancel(cancel)?;
    fs::create_dir_all(request.root.join("runtime"))?;
    let guard = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(request.root.join("runtime/install.lock"))?;
    fs2::FileExt::try_lock_exclusive(&guard).context(
        "Cannot lock the runtime directory. Another Sonora installation may be running; wait for it to finish or cancel it",
    )?;
    let lock: BootstrapLock =
        serde_json::from_str(include_str!("../../../scripts/runtime-bootstrap.lock.json"))?;
    ensure!(
        lock.schema_version == 1,
        "Unsupported bootstrap lock version"
    );
    let uv = bootstrap_uv(&request.root, &lock, cancel, &mut emit)?;
    let initial_minor = if request.backend == "rocm" {
        "3.12"
    } else {
        "3.11"
    };
    let initial_version = lock
        .python
        .get(initial_minor)
        .context("Missing pinned Python version")?;
    let mut python = managed_python(
        &uv,
        &request.root,
        initial_version,
        cancel,
        subprocess,
        &mut emit,
    )?;
    emit_progress(
        &mut emit,
        "plan",
        0.25,
        "Detecting the backend and resolving an isolated engine environment…",
    );
    let plan = process::run_json(
        &mut setup_command(request, &python, true),
        cancel,
        subprocess,
        |_, message| emit_progress(&mut emit, "plan", 0.25, message),
    )?;
    ensure!(
        plan.get("operation").and_then(Value::as_str) == Some("plan"),
        "Setup did not return an installation plan"
    );
    let minor = plan
        .get("python_minor")
        .or_else(|| plan.get("python_version"))
        .and_then(Value::as_str)
        .context("Setup plan did not specify its Python minor version")?;
    let version = lock.python.get(minor)
        .with_context(|| format!("Setup requires Python {minor}, which is not in this application's verified runtime manifest"))?;
    if version != initial_version {
        python = managed_python(&uv, &request.root, version, cancel, subprocess, &mut emit)?;
    }
    if request.bootstrap_only {
        check_cancel(cancel)?;
        return Ok(
            json!({"event":"result", "operation":"bootstrap", "engine":request.engine,
            "requested_backend":request.backend, "runtime_dir":request.root, "managed_python":python,
            "uv_version":lock.uv_version, "bootstrap_verified":true, "verified":false,
            "ready":false, "plan":plan,
            "note":"Verified uv and managed Python; installation plan resolved. No engine environment or model inference was verified."}),
        );
    }
    check_cancel(cancel)?;
    emit_progress(
        &mut emit,
        "environment",
        0.30,
        "Installing engine dependencies and checking the selected device…",
    );
    let mut result = process::run_json(
        &mut setup_command(request, &python, false),
        cancel,
        subprocess,
        |progress, message| {
            emit_progress(&mut emit, "environment", 0.30 + 0.68 * progress, message)
        },
    )?;
    ensure!(
        result.get("operation").and_then(Value::as_str) == Some("install"),
        "Setup did not confirm installation completion"
    );
    result["event"] = json!("result");
    result["operation"] = json!("install");
    result["runtime_dir"] = json!(request.root);
    result["uv_version"] = json!(lock.uv_version);
    result["managed_python"] = json!(python);
    let record = EnvironmentRecord::from_result(result)?;
    ensure!(
        record.engine == request.engine,
        "Setup returned a different engine"
    );
    ensure!(request.backend == "auto" || record.backend == request.backend,
        "The requested backend was not installed. An explicit GPU selection cannot silently fall back to CPU");
    ensure!(
        record.verified,
        "The environment did not pass its device / kernel verification"
    );
    ensure!(
        !request.prepare || record.ready,
        "Model preparation did not finish. Retry Install / Repair"
    );
    ensure!(
        fs::canonicalize(&record.environment)?
            .starts_with(fs::canonicalize(request.root.join("environments"))?),
        "Setup returned an environment outside the selected runtime directory"
    );
    emit_progress(
        &mut emit,
        "complete",
        1.0,
        format!("{} environment ready: {}", record.engine, record.backend),
    );
    Ok(record.details)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(root: &Path, engine: &str, backend: &str) -> EnvironmentRecord {
        let environment = root.join(format!("{engine}-{backend}"));
        fs::create_dir_all(&environment).unwrap();
        let python = environment.join(if cfg!(windows) {
            "python.exe"
        } else {
            "python"
        });
        fs::write(&python, b"fixture; never executed").unwrap();
        EnvironmentRecord::from_result(json!({"engine":engine,"backend":backend,
            "requested_backend":backend,"python":python,"environment":environment,
            "model_dir":root.join("models"),"device":if backend=="cpu"{"cpu"}else{"cuda"},
            "ready":true,"verified":true}))
        .unwrap()
    }

    #[test]
    fn engine_and_backend_switching_never_reuses_another_environment() {
        let temporary = tempfile::tempdir().unwrap();
        let records = vec![
            fixture(temporary.path(), "apollo", "cpu"),
            fixture(temporary.path(), "audiosr", "cpu"),
            fixture(temporary.path(), "apollo", "rocm"),
        ];
        assert_eq!(
            select_environment(&records, "apollo", "rocm")
                .unwrap()
                .inference_device(),
            "rocm"
        );
        assert_eq!(
            select_environment(&records, "audiosr", "cpu")
                .unwrap()
                .engine,
            "audiosr"
        );
        assert!(select_environment(&records, "audiosr", "rocm").is_none());
        fs::remove_file(&records[2].python).unwrap();
        assert!(select_environment(&records, "apollo", "rocm").is_none());
    }

    #[test]
    fn audiosr_upgrade_requires_new_import_evidence_and_retains_repair_paths() {
        let temporary = tempfile::tempdir().unwrap();
        let previous = fixture(temporary.path(), "audiosr", "rocm");
        let mut document = previous.details.clone();
        document["audiosr_compat_version"] = json!("0.0.7+sonora.3");
        document["engine_import_verified"] = json!(true);
        document["ready"] = json!(true);
        document["verified"] = json!(true);
        let stale = EnvironmentRecord::from_result(document.clone()).unwrap();
        assert!(!stale.verified && !stale.ready);
        assert_eq!(stale.python, previous.python);
        assert_eq!(stale.model_dir, previous.model_dir);
        assert!(stale.details["repair_required"]
            .as_str()
            .unwrap()
            .contains("Install / Repair"));

        document["audiosr_compat_version"] = json!(AUDIOSR_COMPAT_VERSION);
        document["engine_import_verified"] = json!(false);
        let unchecked = EnvironmentRecord::from_result(document.clone()).unwrap();
        assert!(!unchecked.verified && !unchecked.ready);

        document["engine_import_verified"] = json!(true);
        let repaired = EnvironmentRecord::from_result(document.clone()).unwrap();
        assert!(repaired.verified && repaired.ready);
        assert!(repaired.details.get("repair_required").is_none());
        let mut records = vec![stale];
        remember(&mut records, repaired);
        assert_eq!(records.len(), 1);
        assert!(
            select_environment(&records, "audiosr", "rocm")
                .unwrap()
                .ready
        );

        fs::write(
            previous
                .environment
                .join(".sonora-environment.pending.json"),
            b"{}",
        )
        .unwrap();
        let interrupted = EnvironmentRecord::from_result(document).unwrap();
        assert!(!interrupted.verified && !interrupted.ready);
    }

    #[test]
    fn discovery_restores_shared_engine_markers_without_python_execution() {
        let temporary = tempfile::tempdir().unwrap();
        let record = fixture(&temporary.path().join("environments"), "apollo", "cpu");
        let mut value = record.details;
        value["engines"] = json!(["apollo", "mpascnet"]);
        fs::write(
            record.environment.join(".sonora-environment.json"),
            serde_json::to_vec(&value).unwrap(),
        )
        .unwrap();
        let records = discover(temporary.path());
        assert_eq!(records.len(), 2);
        assert!(select_environment(&records, "mpascnet", "cpu").is_some());
        assert!(select_environment(&records, "mpascnet", "rocm").is_none());
        assert!(records.iter().all(|record| record.ready && record.verified));

        let pending = record.environment.join(".sonora-environment.pending.json");
        fs::write(&pending, b"{\"schema_version\":1}").unwrap();
        let interrupted = discover(temporary.path());
        assert_eq!(interrupted.len(), 2);
        assert!(interrupted.iter().all(|record| {
            !record.ready
                && !record.verified
                && record.details["ready"] == false
                && record.details["verified"] == false
        }));
        fs::remove_file(pending).unwrap();
        assert!(discover(temporary.path())
            .iter()
            .all(|record| record.ready && record.verified));
    }

    #[test]
    fn legacy_environment_is_discovered_but_requires_a_real_check() {
        let temporary = tempfile::tempdir().unwrap();
        let environment = temporary.path().join("environments/restoration");
        let python = environment.join(if cfg!(windows) {
            "Scripts/python.exe"
        } else {
            "bin/python"
        });
        fs::create_dir_all(python.parent().unwrap()).unwrap();
        fs::write(&python, b"fixture; never executed").unwrap();
        fs::write(environment.join("pyvenv.cfg"), b"home = fixture\n").unwrap();
        let found = discover(temporary.path());
        let apollo = select_environment(&found, "apollo", "cpu").unwrap();
        assert!(!apollo.verified && !apollo.ready);
        assert_eq!(apollo.python, python);
        assert!(select_environment(&found, "apollo", "rocm").is_none());
    }

    #[test]
    fn bootstrap_manifest_pins_platforms_and_rejects_changed_content() {
        let lock: BootstrapLock =
            serde_json::from_str(include_str!("../../../scripts/runtime-bootstrap.lock.json"))
                .unwrap();
        assert!(lock
            .assets
            .iter()
            .any(|asset| asset.target == current_target().unwrap()));
        let temporary = tempfile::NamedTempFile::new().unwrap();
        fs::write(temporary.path(), b"changed download").unwrap();
        let hash = sha256_file(temporary.path(), &AtomicBool::new(false)).unwrap();
        assert!(lock.assets.iter().all(|asset| asset.sha256 != hash));
        assert!(sha256_file(temporary.path(), &AtomicBool::new(true)).is_err());
    }

    #[test]
    fn runtime_extraction_rejects_links_and_never_writes_archive_paths() {
        let temporary = tempfile::tempdir().unwrap();
        let name = if cfg!(windows) { "uv.exe" } else { "uv" };
        let destination = temporary.path().join(name);
        let archive = temporary.path().join("fixture.tar.gz");
        let file = File::create(&archive).unwrap();
        let encoder = flate2::write::GzEncoder::new(file, flate2::Compression::default());
        let mut builder = tar::Builder::new(encoder);
        let mut header = tar::Header::new_gnu();
        header.set_entry_type(tar::EntryType::Symlink);
        header.set_mode(0o755);
        header.set_size(0);
        header.set_link_name("outside-the-runtime").unwrap();
        header.set_cksum();
        builder
            .append_data(&mut header, name, std::io::empty())
            .unwrap();
        builder.into_inner().unwrap().finish().unwrap();
        assert!(extract_uv(&archive, &destination, &AtomicBool::new(false)).is_err());
        assert!(!destination.exists());
        assert!(!temporary.path().join("outside-the-runtime").exists());
    }
}
