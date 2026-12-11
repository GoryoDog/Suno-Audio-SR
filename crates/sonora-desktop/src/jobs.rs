use crate::process::{self, ManagedChild};
use crate::runtime::{self, EnvironmentRecord, InstallRequest};
use anyhow::{ensure, Context, Result};
use eframe::egui;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sonora_core::{Analysis, AudioBuffer, ProcessReport, ProcessResult, RestoreOptions};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
#[cfg(test)]
use std::time::Duration;

#[derive(Clone)]
pub struct LoadedAudio {
    pub path: Option<PathBuf>,
    pub label: String,
    pub audio: Arc<AudioBuffer>,
    pub analysis: Analysis,
    pub waveform: Vec<(f32, f32)>,
    pub provenance: Option<serde_json::Value>,
}

pub struct Rendered {
    pub audio: Arc<AudioBuffer>,
    pub difference: Arc<AudioBuffer>,
    pub difference_peak: f32,
    pub report: ProcessReport,
    pub waveform: Vec<(f32, f32)>,
    pub provenance: Option<serde_json::Value>,
}

#[derive(Clone, Copy)]
pub enum LoadTarget {
    Original,
    Candidate,
}

pub enum JobEvent {
    Progress(f32, String),
    Loaded(LoadTarget, LoadedAudio),
    Rendered(Box<Rendered>),
    Exported(PathBuf),
    CandidateExported(PathBuf),
    Inferred(LoadedAudio),
    EngineChecked(serde_json::Value),
    ModelPrepared(serde_json::Value),
    EnvironmentInstalled(Box<EnvironmentRecord>),
    Error(String),
    Cancelled,
}

pub struct Job {
    pub cancel: Arc<AtomicBool>,
    pub receiver: mpsc::Receiver<JobEvent>,
    pub progress: f32,
    pub message: String,
    subprocess: Arc<Mutex<Option<ManagedChild>>>,
}

impl Drop for Job {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        // Kill the exact child we launched synchronously on window close. The
        // background thread may not get another turn before the app exits.
        if let Ok(mut slot) = self.subprocess.lock() {
            if let Some(child) = slot.as_mut() {
                child.terminate();
            }
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WorkerSettings {
    pub python: String,
    pub worker: String,
    pub model_dir: String,
    pub engine: String,
    pub device: String,
    pub seed: u64,
    pub steps: u32,
}

impl Default for WorkerSettings {
    fn default() -> Self {
        let installed = std::env::current_exe()
            .ok()
            .and_then(|path| path.parent().map(|path| path.join("engines/worker.py")))
            .filter(|path| path.is_file());
        let source = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../engines/worker.py");
        Self {
            python: if cfg!(windows) {
                "python".into()
            } else {
                "python3".into()
            },
            worker: installed.unwrap_or(source).to_string_lossy().into_owned(),
            model_dir: String::new(),
            engine: "apollo".into(),
            device: "cpu".into(),
            seed: 42,
            steps: 4,
        }
    }
}

pub fn waveform(audio: &AudioBuffer) -> Vec<(f32, f32)> {
    let stride = audio.frames().div_ceil(900).max(1) * audio.channels;
    audio
        .samples
        .chunks(stride)
        .map(|samples| {
            samples
                .iter()
                .fold((0.0_f32, 0.0_f32), |(low, high), &sample| {
                    (low.min(sample), high.max(sample))
                })
        })
        .collect()
}

pub fn loaded_from_buffer(audio: AudioBuffer, label: String) -> Result<LoadedAudio> {
    let analysis = sonora_core::analyze(&audio)?;
    let waveform = waveform(&audio);
    Ok(LoadedAudio {
        path: None,
        label,
        audio: Arc::new(audio),
        analysis,
        waveform,
        provenance: None,
    })
}

pub fn load_audio(path: &Path) -> Result<LoadedAudio> {
    let audio = sonora_core::read_audio(path)
        .with_context(|| format!("Could not read {}", path.display()))?;
    let mut loaded = loaded_from_buffer(
        audio,
        path.file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned(),
    )?;
    loaded.path = Some(path.to_owned());
    Ok(loaded)
}

pub fn make_rendered(result: ProcessResult, original: &AudioBuffer) -> Result<Rendered> {
    let reference = if original.sample_rate == result.audio.sample_rate {
        original.clone()
    } else {
        sonora_core::resample(original, result.audio.sample_rate)?
    };
    ensure!(
        reference.channels == result.audio.channels,
        "Rendered output unexpectedly changed channel count"
    );
    let mut difference = result.audio.clone();
    for (index, sample) in difference.samples.iter_mut().enumerate() {
        *sample -= reference.samples.get(index).copied().unwrap_or(0.0);
    }
    let difference_peak = difference
        .samples
        .iter()
        .fold(0.0_f32, |peak, value| peak.max(value.abs()));
    Ok(Rendered {
        waveform: waveform(&result.audio),
        audio: Arc::new(result.audio),
        difference: Arc::new(difference),
        difference_peak,
        report: result.report,
        provenance: None,
    })
}

/// Reserve the report first so a pre-existing sidecar never causes silent replacement.
/// Both paths use exclusive creation. A failed WAV write removes only our new report.
pub fn export_pair(path: &Path, audio: &AudioBuffer, report: &ProcessReport) -> Result<()> {
    export_pair_with_provenance(path, audio, report, None)
}

fn export_pair_with_provenance(
    path: &Path,
    audio: &AudioBuffer,
    report: &ProcessReport,
    provenance: Option<&serde_json::Value>,
) -> Result<()> {
    let mut document = serde_json::to_value(report)?;
    if let Some(provenance) = provenance {
        document
            .as_object_mut()
            .context("Processing report must be a JSON object")?
            .insert("ai_candidate".into(), provenance.clone());
    }
    export_document_pair(path, audio, &document)
}

fn export_candidate_pair(path: &Path, candidate: &LoadedAudio) -> Result<()> {
    let audio = &candidate.audio;
    audio.validate()?;
    // Match the core's PCM digest: format header followed by unchanged float samples.
    let mut hash = Sha256::new();
    hash.update(audio.sample_rate.to_le_bytes());
    hash.update((audio.channels as u32).to_le_bytes());
    for sample in &audio.samples {
        hash.update(sample.to_le_bytes());
    }
    let document = serde_json::json!({
        "schema_version": 1,
        "kind": "candidate_export",
        "version": sonora_core::VERSION,
        "label": candidate.label,
        "sample_format": "float32",
        "audio": candidate.analysis,
        "candidate_pcm_sha256": format!("{:x}", hash.finalize()),
        "ai_candidate": candidate.provenance,
        "fusion_applied": false,
        "playback_gain_applied": false,
    });
    export_document_pair(path, audio, &document)
}

/// Both kinds of export use the same exclusive WAV/report transaction.
fn export_document_pair(
    path: &Path,
    audio: &AudioBuffer,
    document: &serde_json::Value,
) -> Result<()> {
    ensure!(
        path.extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("wav")),
        "Choose a .wav output filename"
    );
    let report_path = path.with_extension("json");
    let bytes = serde_json::to_vec_pretty(document)?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&report_path)
        .with_context(|| {
            format!(
                "Cannot create {}. Choose a new filename; existing files are never replaced.",
                report_path.display()
            )
        })?;
    let write_result = (|| -> Result<()> {
        file.write_all(&bytes)?;
        file.write_all(b"\n")?;
        file.sync_all()?;
        sonora_core::write_wav(path, audio)?;
        Ok(())
    })();
    drop(file);
    if write_result.is_err() {
        let _ = std::fs::remove_file(&report_path);
    }
    write_result.with_context(|| format!("Could not export {}", path.display()))
}

fn spawn_job(
    context: &egui::Context,
    message: &str,
    operation: impl FnOnce(
            Arc<AtomicBool>,
            &mpsc::Sender<JobEvent>,
            Arc<Mutex<Option<ManagedChild>>>,
        ) -> Result<JobEvent>
        + Send
        + 'static,
) -> Job {
    let (sender, receiver) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let worker_cancel = cancel.clone();
    let subprocess = Arc::new(Mutex::new(None));
    let worker_subprocess = subprocess.clone();
    let context = context.clone();
    thread::spawn(move || {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            operation(worker_cancel.clone(), &sender, worker_subprocess.clone())
        }));
        if let Ok(mut slot) = worker_subprocess.lock() {
            if let Some(mut child) = slot.take() {
                child.terminate();
                let _ = child.wait();
            }
        }
        let event = match result {
            Ok(Ok(event)) => event,
            Ok(Err(_)) if worker_cancel.load(Ordering::Relaxed) => JobEvent::Cancelled,
            Ok(Err(error)) => JobEvent::Error(format!("{error:#}")),
            Err(_) => JobEvent::Error(
                "The background task stopped unexpectedly. No source file was changed.".into(),
            ),
        };
        let _ = sender.send(event);
        context.request_repaint();
    });
    Job {
        cancel,
        receiver,
        progress: 0.0,
        message: message.into(),
        subprocess,
    }
}

pub fn import(context: &egui::Context, path: PathBuf, target: LoadTarget) -> Job {
    spawn_job(
        context,
        "Reading and analysing audio…",
        move |cancel, _, _| {
            let loaded = load_audio(&path)?;
            ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
            Ok(JobEvent::Loaded(target, loaded))
        },
    )
}

pub fn render(
    context: &egui::Context,
    original: Arc<AudioBuffer>,
    candidate: Option<Arc<AudioBuffer>>,
    options: RestoreOptions,
    provenance: Option<serde_json::Value>,
) -> Job {
    spawn_job(
        context,
        "Rendering controlled restoration…",
        move |cancel, sender, _| {
            let result = sonora_core::process(
                &original,
                candidate.as_deref(),
                &options,
                &cancel,
                |value| {
                    let _ = sender.send(JobEvent::Progress(
                        value,
                        "Rendering controlled restoration…".into(),
                    ));
                },
            )?;
            ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
            let mut rendered = make_rendered(result, &original)?;
            rendered.provenance = if matches!(
                options.mode,
                sonora_core::RestoreMode::HighBand | sonora_core::RestoreMode::FullBand
            ) {
                provenance
            } else {
                None
            };
            Ok(JobEvent::Rendered(Box::new(rendered)))
        },
    )
}

pub fn export(
    context: &egui::Context,
    path: PathBuf,
    audio: Arc<AudioBuffer>,
    report: ProcessReport,
    provenance: Option<serde_json::Value>,
) -> Job {
    spawn_job(
        context,
        "Writing WAV and processing report…",
        move |cancel, _, _| {
            ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
            export_pair_with_provenance(&path, &audio, &report, provenance.as_ref())?;
            Ok(JobEvent::Exported(path))
        },
    )
}

pub fn export_candidate(context: &egui::Context, path: PathBuf, candidate: LoadedAudio) -> Job {
    spawn_job(
        context,
        "Writing AI candidate WAV and generation report…",
        move |cancel, _, _| {
            ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
            export_candidate_pair(&path, &candidate)?;
            Ok(JobEvent::CandidateExported(path))
        },
    )
}

pub fn infer(
    context: &egui::Context,
    input: Arc<AudioBuffer>,
    settings: WorkerSettings,
    cutoff: f32,
) -> Job {
    spawn_job(
        context,
        "Starting local AI worker…",
        move |cancel, sender, subprocess| {
            ensure!(
                !settings.python.trim().is_empty(),
                "Select the Python executable for your model environment"
            );
            ensure!(Path::new(&settings.worker).is_file(), "Worker script was not found. Set the path to engines/worker.py in this installation.");
            let directory =
                tempfile::tempdir().context("Could not create a temporary inference directory")?;
            let source = directory.path().join("input.wav");
            let output = directory.path().join("candidate.wav");
            sonora_core::write_wav(&source, &input)?;
            ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
            let mut command = worker_command(&settings, "infer")?;
            command
                .arg("--input")
                .arg(&source)
                .arg("--output")
                .arg(&output)
                .arg("--device")
                .arg(&settings.device)
                .arg("--seed")
                .arg(settings.seed.to_string())
                .arg("--steps")
                .arg(settings.steps.to_string())
                .arg("--cutoff")
                .arg(cutoff.to_string());
            let worker_result = run_worker(&mut command, &cancel, sender, &subprocess)?;
            ensure!(
                output.is_file(),
                "Worker completed but the candidate file is missing"
            );
            let mut loaded = load_audio(&output)?;
            for (field, decoded) in [
                ("sample_rate", u64::from(loaded.audio.sample_rate)),
                ("channels", loaded.audio.channels as u64),
                ("frames", loaded.audio.frames() as u64),
            ] {
                if let Some(declared) = worker_result.get(field).and_then(|value| value.as_u64()) {
                    ensure!(
                        declared == decoded,
                        "Worker completion metadata disagrees with the decoded candidate: {field}"
                    );
                }
            }
            loaded.path = None; // Temporary file is owned by this job and is removed below.
            loaded.label = format!("{} · seed {}", settings.engine, settings.seed);
            loaded.provenance = Some(serde_json::json!({
                "kind": "python_worker",
                "engine": settings.engine,
                "device": settings.device,
                "seed": settings.seed,
                "steps": worker_result.get("steps").cloned().unwrap_or_else(|| serde_json::json!(settings.steps)),
                "cutoff_hz": cutoff,
                "chunk_seconds": worker_result.get("chunk_seconds"),
                "overlap_seconds": worker_result.get("overlap_seconds"),
                "context_seconds": worker_result.get("context_seconds"),
                "worker_provenance": worker_result.get("provenance"),
                "worker_version": worker_result.get("version"),
                "candidate_diagnostics": worker_result.get("candidate_diagnostics"),
                "worker_runtime": {
                    "requested_device": worker_result.get("requested_device"),
                    "actual_device": worker_result.get("actual_device"),
                    "backend": worker_result.get("backend"),
                    "torch_device": worker_result.get("torch_device"),
                    "torch_version": worker_result.get("torch_version"),
                    "torch_hip_version": worker_result.get("torch_hip_version"),
                    "torch_cuda_version": worker_result.get("torch_cuda_version"),
                    "gpu_name": worker_result.get("gpu_name"),
                    "gpu_arch": worker_result.get("gpu_arch"),
                    "cpu_fallback": worker_result.get("cpu_fallback"),
                    "fallback_reason": worker_result.get("fallback_reason"),
                    "fft_device": worker_result.get("fft_device"),
                    "fft_fallback_reason": worker_result.get("fft_fallback_reason"),
                    "kernel_probe": worker_result.get("kernel_probe"),
                    "elapsed_seconds": worker_result.get("elapsed_seconds"),
                },
            }));
            Ok(JobEvent::Inferred(loaded))
        },
    )
}

fn worker_command(settings: &WorkerSettings, operation: &str) -> Result<Command> {
    ensure!(
        !settings.python.trim().is_empty(),
        "Select the Python executable for your model environment"
    );
    ensure!(
        Path::new(&settings.worker).is_file(),
        "Worker script was not found. Set the path to engines/worker.py in this installation."
    );
    let mut command = Command::new(&settings.python);
    command
        .arg(&settings.worker)
        .arg(operation)
        .arg("--engine")
        .arg(&settings.engine)
        .env("PYTHONUNBUFFERED", "1")
        // Redirected Python on Japanese Windows may otherwise use CP932,
        // while the JSON-lines transport and Rust readers use UTF-8.
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        // Use the same interpreter isolation as the installation probe. An
        // inherited PYTHONPATH can shadow the verified environment's model
        // packages; PYTHONHOME can redirect or break that interpreter entirely.
        .env_remove("PYTHONHOME")
        .env_remove("PYTHONPATH")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if !settings.model_dir.trim().is_empty() {
        command.arg("--model-dir").arg(&settings.model_dir);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000);
    }
    Ok(command)
}

pub fn check_engine(context: &egui::Context, settings: WorkerSettings) -> Job {
    spawn_job(
        context,
        "Checking local model files and Python dependencies…",
        move |cancel, sender, subprocess| {
            let mut command = worker_command(&settings, "doctor")?;
            command.args(["--device", &settings.device, "--probe-device"]);
            Ok(JobEvent::EngineChecked(run_worker(
                &mut command,
                &cancel,
                sender,
                &subprocess,
            )?))
        },
    )
}

pub fn prepare_model(context: &egui::Context, settings: WorkerSettings) -> Job {
    spawn_job(
        context,
        "Downloading and verifying the selected model files…",
        move |cancel, sender, subprocess| {
            let mut command = worker_command(&settings, "prepare")?;
            let result = run_worker(&mut command, &cancel, sender, &subprocess)?;
            ensure!(
                result.get("prepared").and_then(|value| value.as_bool()) == Some(true),
                "Worker did not confirm model preparation"
            );
            Ok(JobEvent::ModelPrepared(result))
        },
    )
}

pub fn install_environment(context: &egui::Context, request: InstallRequest) -> Job {
    spawn_job(
        context,
        "Preparing managed Python and the selected engine…",
        move |cancel, sender, subprocess| {
            let result = runtime::install(&request, &cancel, &subprocess, |event| {
                let value = event.get("value").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let message = event
                    .get("message")
                    .and_then(|v| v.as_str())
                    .unwrap_or("Installing…");
                let _ = sender.send(JobEvent::Progress(value, message.to_owned()));
            })?;
            Ok(JobEvent::EnvironmentInstalled(Box::new(
                EnvironmentRecord::from_result(result)?,
            )))
        },
    )
}

fn run_worker(
    command: &mut Command,
    cancel: &AtomicBool,
    sender: &mpsc::Sender<JobEvent>,
    subprocess: &Mutex<Option<ManagedChild>>,
) -> Result<serde_json::Value> {
    process::run_json(command, cancel, subprocess, |progress, message| {
        let _ = sender.send(JobEvent::Progress(progress, message));
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_worker_ignores_inherited_python_home_and_module_path() {
        const FIXTURE_DIRECTORY: &str = "SONORA_WORKER_ENV_TEST_DIRECTORY";
        const FIXTURE_PYTHON: &str = "SONORA_WORKER_ENV_TEST_PYTHON";
        if let Some(directory) = std::env::var_os(FIXTURE_DIRECTORY) {
            // Run in a separate test process: modifying this test suite's own
            // environment would race other Python jobs running concurrently.
            let settings = WorkerSettings {
                python: std::env::var(FIXTURE_PYTHON).unwrap(),
                worker: PathBuf::from(directory)
                    .join("worker.py")
                    .to_string_lossy()
                    .into_owned(),
                ..Default::default()
            };
            let mut command = worker_command(&settings, "doctor").unwrap();
            let (sender, _) = mpsc::channel();
            let result = run_worker(
                &mut command,
                &AtomicBool::new(false),
                &sender,
                &Mutex::new(None),
            )
            .expect("The worker must use its selected Python without inherited search paths");
            assert_eq!(result["isolated"], true);
            return;
        }

        let temporary = tempfile::tempdir().unwrap();
        let poison = temporary.path().join("foreign-packages");
        std::fs::create_dir(&poison).unwrap();
        std::fs::write(
            poison.join("sonora_worker_env_probe.py"),
            "VALUE = 'foreign model code'\n",
        )
        .unwrap();
        let python = std::env::var("PYTHON").unwrap_or_else(|_| {
            if cfg!(windows) {
                "python".into()
            } else {
                "python3".into()
            }
        });
        // A control confirms that this foreign package really is importable
        // through PYTHONPATH before the production worker sanitizes it.
        let control = Command::new(&python)
            .env_remove("PYTHONHOME")
            .env("PYTHONPATH", &poison)
            .args([
                "-c",
                "import sonora_worker_env_probe; print(sonora_worker_env_probe.VALUE)",
            ])
            .output()
            .unwrap();
        assert!(control.status.success());
        assert_eq!(
            String::from_utf8(control.stdout).unwrap().trim(),
            "foreign model code"
        );
        std::fs::write(
            temporary.path().join("worker.py"),
            "import importlib.util, json, os\nassert 'PYTHONHOME' not in os.environ\nassert 'PYTHONPATH' not in os.environ\nassert importlib.util.find_spec('sonora_worker_env_probe') is None\nprint(json.dumps({'event':'result','isolated':True}), flush=True)\n",
        )
        .unwrap();
        let result = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "jobs::tests::python_worker_ignores_inherited_python_home_and_module_path",
                "--nocapture",
            ])
            .env(FIXTURE_DIRECTORY, temporary.path())
            .env(FIXTURE_PYTHON, python)
            .env("PYTHONPATH", poison)
            .env("PYTHONHOME", temporary.path().join("wrong-python-home"))
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "Isolated worker regression failed: {}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
    }

    #[test]
    fn python_worker_transports_japanese_json_and_paths_as_utf8() {
        let temporary = tempfile::tempdir().unwrap();
        let directory = temporary.path().join("日本語 モデル");
        std::fs::create_dir(&directory).unwrap();
        let script = directory.join("protocol.py");
        std::fs::write(&script, r#"import json, os, sys
assert os.environ.get('PYTHONIOENCODING') == 'utf-8'
assert os.environ.get('PYTHONUTF8') == '1'
assert sys.stdout.encoding.lower().replace('-', '') == 'utf8'
print(json.dumps({'event': 'progress', 'value': 0.5, 'message': '日本語の楽曲を確認中'}, ensure_ascii=False), flush=True)
print(json.dumps({'event': 'result', 'engine': 'mpascnet', 'message': '音楽の復元', 'output': 'C:/利用者/音楽.wav'}, ensure_ascii=False), flush=True)
"#).unwrap();
        let settings = WorkerSettings {
            python: std::env::var("PYTHON").unwrap_or_else(|_| {
                if cfg!(windows) {
                    "python".into()
                } else {
                    "python3".into()
                }
            }),
            worker: script.to_string_lossy().into_owned(),
            ..Default::default()
        };
        let mut command = worker_command(&settings, "doctor").unwrap();
        command.env("LC_ALL", "C").env("PYTHONCOERCECLOCALE", "0");
        let (sender, receiver) = mpsc::channel();
        let subprocess = Mutex::new(None);
        let result = run_worker(&mut command, &AtomicBool::new(false), &sender, &subprocess)
            .expect("Python 3 is required for the optional worker protocol regression test");
        assert_eq!(result["message"], "音楽の復元");
        assert_eq!(result["output"], "C:/利用者/音楽.wav");
        assert!(receiver.try_iter().any(|event| matches!(event, JobEvent::Progress(_, message) if message == "日本語の楽曲を確認中")));
    }

    #[test]
    fn export_does_not_leave_a_report_when_wav_already_exists() {
        let temporary = tempfile::tempdir().unwrap();
        let output = temporary.path().join("existing.wav");
        std::fs::write(&output, b"user audio").unwrap();
        let original = sonora_core::make_demo();
        let result = sonora_core::process(
            &original,
            None,
            &RestoreOptions::default(),
            &AtomicBool::new(false),
            |_| {},
        )
        .unwrap();
        assert!(export_pair(&output, &result.audio, &result.report).is_err());
        assert_eq!(std::fs::read(output).unwrap(), b"user audio");
        assert!(!temporary.path().join("existing.json").exists());
    }

    #[test]
    fn export_does_not_replace_an_existing_report() {
        let temporary = tempfile::tempdir().unwrap();
        let output = temporary.path().join("new.wav");
        let report = temporary.path().join("new.json");
        std::fs::write(&report, b"user report").unwrap();
        let original = sonora_core::make_demo();
        let result = sonora_core::process(
            &original,
            None,
            &RestoreOptions::default(),
            &AtomicBool::new(false),
            |_| {},
        )
        .unwrap();
        assert!(export_pair(&output, &result.audio, &result.report).is_err());
        assert_eq!(std::fs::read(report).unwrap(), b"user report");
        assert!(!output.exists());
    }

    #[test]
    fn candidate_export_preserves_float_pcm_and_provenance_without_rendering() {
        let temporary = tempfile::tempdir().unwrap();
        let context = egui::Context::default();
        for channels in [1, 2] {
            // Includes DC, values above full scale, negative zero and very quiet
            // samples: monitoring/ceiling/DC processing must not reach this export.
            let audio = AudioBuffer {
                sample_rate: 48_000,
                channels,
                samples: vec![1.25, -1.5, 0.125, -0.0, 1.0e-20, -0.25],
            };
            let expected = audio.clone();
            let mut candidate = loaded_from_buffer(audio, "AudioSR fixture".into()).unwrap();
            let provenance = serde_json::json!({
                "engine": "audiosr", "seed": 42, "steps": 50,
                "worker_runtime": {"backend": "rocm", "torch_hip_version": "fixture"},
                "worker_provenance": {"weights_sha256": ["synthetic-fixture"]},
                "candidate_diagnostics": {"flags": ["gross_input_band_spectral_shift"]},
            });
            candidate.provenance = Some(provenance.clone());
            let output = temporary.path().join(format!("candidate-{channels}.wav"));
            // Exercise the same job as the GUI, without a Rendered value.
            let job = export_candidate(&context, output.clone(), candidate);
            match job.receiver.recv_timeout(Duration::from_secs(5)).unwrap() {
                JobEvent::CandidateExported(path) => assert_eq!(path, output),
                JobEvent::Error(error) => panic!("Candidate export failed: {error}"),
                _ => panic!("Candidate export did not complete"),
            }
            let saved = sonora_core::read_audio(&output).unwrap();
            assert_eq!(saved.sample_rate, expected.sample_rate);
            assert_eq!(saved.channels, expected.channels);
            assert_eq!(
                saved
                    .samples
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                expected
                    .samples
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>()
            );
            let report: serde_json::Value =
                serde_json::from_slice(&std::fs::read(output.with_extension("json")).unwrap())
                    .unwrap();
            assert_eq!(report["kind"], "candidate_export");
            assert_eq!(report["ai_candidate"], provenance);
            assert_eq!(report["fusion_applied"], false);
            assert_eq!(report["playback_gain_applied"], false);
            // A later native render identifies these exact same decoded samples.
            let bypass = sonora_core::process(
                &expected,
                None,
                &RestoreOptions::default(),
                &AtomicBool::new(false),
                |_| {},
            )
            .unwrap();
            assert_eq!(
                report["candidate_pcm_sha256"],
                bypass.report.input_pcm_sha256
            );
        }
    }

    #[test]
    fn candidate_export_refuses_either_existing_file() {
        let temporary = tempfile::tempdir().unwrap();
        let candidate = loaded_from_buffer(
            AudioBuffer {
                sample_rate: 48_000,
                channels: 1,
                samples: vec![0.1, -0.2, 0.3],
            },
            "Imported candidate".into(),
        )
        .unwrap();
        for extension in ["wav", "json"] {
            let output = temporary.path().join(format!("existing-{extension}.wav"));
            let existing = output.with_extension(extension);
            std::fs::write(&existing, b"existing user file").unwrap();
            assert!(export_candidate_pair(&output, &candidate).is_err());
            assert_eq!(std::fs::read(&existing).unwrap(), b"existing user file");
            let absent = output.with_extension(if extension == "wav" { "json" } else { "wav" });
            assert!(!absent.exists());
        }
    }

    #[test]
    #[ignore = "Subprocess fixture, launched only by the shutdown cancellation test"]
    fn worker_child_wait_fixture() {
        std::thread::sleep(Duration::from_secs(30));
    }

    #[test]
    fn dropping_a_job_terminates_its_owned_subprocess() {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "jobs::tests::worker_child_wait_fixture",
                "--ignored",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let child = ManagedChild::spawn(&mut command).unwrap();
        let subprocess = Arc::new(Mutex::new(Some(child)));
        let (_sender, receiver) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let job = Job {
            cancel: cancel.clone(),
            receiver,
            progress: 0.0,
            message: String::new(),
            subprocess: subprocess.clone(),
        };
        drop(job);
        assert!(cancel.load(Ordering::Relaxed));
        let status = subprocess.lock().unwrap().as_mut().unwrap().wait().unwrap();
        assert!(
            !status.success(),
            "Closing the app should terminate the worker child"
        );
    }
}
