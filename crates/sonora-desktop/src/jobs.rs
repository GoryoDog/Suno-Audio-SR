use anyhow::{bail, ensure, Context, Result};
use eframe::egui;
use serde::{Deserialize, Serialize};
use sonora_core::{Analysis, AudioBuffer, ProcessReport, ProcessResult, RestoreOptions};
use std::collections::VecDeque;
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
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
    Inferred(LoadedAudio),
    EngineChecked(serde_json::Value),
    ModelPrepared(serde_json::Value),
    Error(String),
    Cancelled,
}

pub struct Job {
    pub cancel: Arc<AtomicBool>,
    pub receiver: mpsc::Receiver<JobEvent>,
    pub progress: f32,
    pub message: String,
    subprocess: Arc<Mutex<Option<Child>>>,
}

impl Drop for Job {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        // Kill the exact child we launched synchronously on window close. The
        // background thread may not get another turn before the app exits.
        if let Ok(mut slot) = self.subprocess.lock() {
            if let Some(child) = slot.as_mut() {
                let _ = child.kill();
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
            engine: "mpascnet".into(),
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
    ensure!(
        path.extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("wav")),
        "Choose a .wav output filename"
    );
    let report_path = path.with_extension("json");
    let mut document = serde_json::to_value(report)?;
    if let Some(provenance) = provenance {
        document
            .as_object_mut()
            .context("Processing report must be a JSON object")?
            .insert("ai_candidate".into(), provenance.clone());
    }
    let bytes = serde_json::to_vec_pretty(&document)?;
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
            Arc<Mutex<Option<Child>>>,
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
                let _ = child.kill();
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

fn run_worker(
    command: &mut Command,
    cancel: &AtomicBool,
    sender: &mpsc::Sender<JobEvent>,
    subprocess: &Mutex<Option<Child>>,
) -> Result<serde_json::Value> {
    let mut child = command
        .spawn()
        .context("Could not start the configured Python executable")?;
    let stdout = child
        .stdout
        .take()
        .context("Worker stdout is unavailable")?;
    let stderr = child
        .stderr
        .take()
        .context("Worker stderr is unavailable")?;
    {
        let mut slot = subprocess
            .lock()
            .map_err(|_| anyhow::anyhow!("Worker process lock failed"))?;
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            bail!("Cancelled");
        }
        *slot = Some(child);
    }
    let (stream_sender, stream_receiver) = mpsc::channel::<(bool, String)>();
    let error_sender = stream_sender.clone();
    let output_thread = thread::spawn(move || {
        for line in BufReader::new(stdout)
            .lines()
            .map_while(std::result::Result::ok)
        {
            if stream_sender.send((false, line)).is_err() {
                break;
            }
        }
    });
    let error_thread = thread::spawn(move || {
        for line in BufReader::new(stderr)
            .lines()
            .map_while(std::result::Result::ok)
        {
            if error_sender.send((true, line)).is_err() {
                break;
            }
        }
    });
    let mut tail = VecDeque::<String>::new();
    let mut announced_result: Option<serde_json::Value> = None;
    let mut protocol_error: Option<String> = None;
    let mut receive_line = |is_stderr: bool, line: String| {
        if !is_stderr {
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(&line) {
                match value.get("event").and_then(|value| value.as_str()) {
                    Some("progress") => {
                        let progress = value
                            .get("value")
                            .and_then(|value| value.as_f64())
                            .unwrap_or(0.0)
                            .clamp(0.0, 1.0) as f32;
                        let message = value
                            .get("message")
                            .and_then(|value| value.as_str())
                            .unwrap_or("Running inference…");
                        let _ = sender.send(JobEvent::Progress(
                            progress,
                            message.chars().take(250).collect(),
                        ));
                        return;
                    }
                    Some("result") => {
                        announced_result = Some(value);
                        return;
                    }
                    Some("error") => {
                        protocol_error = Some(
                            value
                                .get("message")
                                .and_then(|value| value.as_str())
                                .unwrap_or("Worker returned an error")
                                .to_owned(),
                        );
                    }
                    _ => {}
                }
            }
        }
        tail.push_back(line.chars().take(1500).collect());
        while tail.len() > 24 {
            tail.pop_front();
        }
    };
    let status = loop {
        if cancel.load(Ordering::Relaxed) {
            if let Ok(mut slot) = subprocess.lock() {
                if let Some(child) = slot.as_mut() {
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
            let _ = output_thread.join();
            let _ = error_thread.join();
            bail!("Cancelled");
        }
        if let Ok((is_stderr, line)) = stream_receiver.recv_timeout(Duration::from_millis(50)) {
            receive_line(is_stderr, line);
        }
        let status = subprocess
            .lock()
            .map_err(|_| anyhow::anyhow!("Worker process lock failed"))?
            .as_mut()
            .context("Worker process disappeared")?
            .try_wait()?;
        if let Some(status) = status {
            break status;
        }
    };
    let _ = output_thread.join();
    let _ = error_thread.join();
    for (is_stderr, line) in stream_receiver.try_iter() {
        receive_line(is_stderr, line);
    }
    if !status.success() || protocol_error.is_some() {
        bail!(
            "AI worker failed ({}). {}\n{}",
            status,
            protocol_error.unwrap_or_default(),
            tail.into_iter().collect::<Vec<_>>().join("\n")
        );
    }
    announced_result
        .context("Worker exited without a structured completion event. Check the worker version.")
}

#[cfg(test)]
mod tests {
    use super::*;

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
    #[ignore = "Subprocess fixture, launched only by the shutdown cancellation test"]
    fn worker_child_wait_fixture() {
        std::thread::sleep(Duration::from_secs(30));
    }

    #[test]
    fn dropping_a_job_terminates_its_owned_subprocess() {
        let child = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "jobs::tests::worker_child_wait_fixture",
                "--ignored",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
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
