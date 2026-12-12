//! Managed, headless launcher for the packaged directory restoration runner.
use crate::{process, runtime};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub const HELP: &str =
    "Usage: sonora-restore --batch-restore --input-dir DIR --output-dir DIR [OPTIONS]

Restore each WAV through Apollo, then AudioSR, retaining intermediate audio,
processing reports and logs. Python and engine environments are managed automatically.

  --input-dir DIR       Directory containing source WAV files
  --output-dir DIR      Separate destination for each track's retained stages
  --backend BACKEND     auto (default), cpu, rocm, cuda, mps
  --recursive          Include WAV files in subdirectories
  --resume             Resume verified completed stages; reject changed configurations
  --retry-failed-from DIR  Retain completed tracks from a prior batch; recompute
                          incomplete tracks in a separate output directory
  --fail-fast          Stop after the first failed source
  --runtime-dir DIR    Managed runtime root (default: per-user SonoraRestore)
  --model-dir DIR      Model cache directory
  --apollo-strength N  FullBand Apollo blend (default: 0.25)
  --audiosr-strength N HighBand AudioSR blend (default: 0.25)
  --cutoff HZ          AudioSR input/fusion boundary (default: 12000)
  --transition HZ      HighBand transition width (default: 2000)
  --residual-db DB     Residual energy limit (default: -12)
  --ceiling-dbfs DB    Output sample-peak ceiling (default: -1)
  --remove-dc          Apply linked DC correction during fusion
  --audiosr-steps N    Supported AudioSR DDIM count (default: 50)
  --seed N             Initial random seed (default: 42)
  --threads N          CPU thread budget (default: 4)
  --help, -h           Show this help without downloading Python or models

Progress and the final operation=batch result are emitted as UTF-8 JSON lines.
Keep the executable beside the packaged engines and scripts directories.
";

struct BatchArguments {
    bootstrap: runtime::InstallRequest,
    package_dir: PathBuf,
    script: PathBuf,
    forwarded: Vec<String>,
}

fn absolute_path(value: &str) -> Result<PathBuf> {
    ensure!(!value.trim().is_empty(), "A directory path cannot be empty");
    let path = PathBuf::from(value);
    let path = if path.is_absolute() {
        path
    } else {
        std::env::current_dir()?.join(path)
    };
    ensure!(
        path.is_absolute(),
        "A directory path could not be resolved: {value}"
    );
    Ok(path)
}

fn parse_arguments(arguments: &[String], package_dir: &Path) -> Result<BatchArguments> {
    let boolean = ["--recursive", "--resume", "--fail-fast", "--remove-dc"];
    let valued = [
        "--input-dir",
        "--output-dir",
        "--retry-failed-from",
        "--backend",
        "--runtime-dir",
        "--model-dir",
        "--apollo-strength",
        "--audiosr-strength",
        "--cutoff",
        "--transition",
        "--residual-db",
        "--ceiling-dbfs",
        "--audiosr-steps",
        "--seed",
        "--threads",
    ];
    let mut input = None;
    let mut output = None;
    let mut backend = "auto".to_owned();
    let mut root = None;
    let mut model_dir = None;
    let mut forwarded = Vec::new();
    let mut seen = HashSet::new();
    let mut arguments = arguments.iter();
    while let Some(argument) = arguments.next() {
        if argument == "--batch-restore" {
            ensure!(
                seen.insert(argument.clone()),
                "Duplicate argument: {argument}"
            );
            continue;
        }
        let (key, inline) = argument
            .split_once('=')
            .map_or((argument.as_str(), None), |(key, value)| (key, Some(value)));
        ensure!(seen.insert(key.to_owned()), "Duplicate argument: {key}");
        if boolean.contains(&key) {
            ensure!(inline.is_none(), "{key} does not take a value");
            forwarded.push(key.to_owned());
            continue;
        }
        ensure!(
            valued.contains(&key),
            "Unknown batch argument: {key}. Use --batch-restore --help"
        );
        let value = match inline {
            Some(value) if !value.is_empty() => value.to_owned(),
            Some(_) => bail!("{key} requires a value"),
            None => arguments
                .next()
                .filter(|value| !value.starts_with("--"))
                .cloned()
                .with_context(|| format!("{key} requires a value"))?,
        };
        let value = match key {
            "--input-dir"
            | "--output-dir"
            | "--runtime-dir"
            | "--model-dir"
            | "--retry-failed-from" => {
                let path = absolute_path(&value)?;
                match key {
                    "--input-dir" => input = Some(path.clone()),
                    "--output-dir" => output = Some(path.clone()),
                    "--runtime-dir" => root = Some(path.clone()),
                    "--model-dir" => model_dir = Some(path.clone()),
                    "--retry-failed-from" => {}
                    _ => unreachable!(),
                }
                path.to_string_lossy().into_owned()
            }
            "--backend" => {
                ensure!(
                    runtime::BACKENDS.contains(&value.as_str()),
                    "Unknown backend: {value}"
                );
                backend = value.clone();
                value
            }
            _ => value,
        };
        forwarded.extend([key.to_owned(), value]);
    }
    ensure!(
        seen.contains("--batch-restore"),
        "--batch-restore is required"
    );
    let input = input.context("--input-dir is required")?;
    ensure!(
        input.is_dir(),
        "Input directory does not exist: {}",
        input.display()
    );
    let _ = output.context("--output-dir is required")?;
    let script = package_dir.join("scripts/batch_restore.py");
    ensure!(
        script.is_file(),
        "The packaged scripts/batch_restore.py is missing. Extract the entire release archive"
    );
    let setup_script = package_dir.join("scripts/setup_engine.py");
    ensure!(
        setup_script.is_file(),
        "The packaged scripts/setup_engine.py is missing"
    );
    ensure!(
        package_dir.is_absolute(),
        "The package directory must be absolute"
    );
    Ok(BatchArguments {
        bootstrap: runtime::InstallRequest {
            engine: "apollo".into(),
            backend,
            root: root.map(Ok).unwrap_or_else(runtime::data_root)?,
            setup_script,
            model_dir,
            prepare: false,
            bootstrap_only: true,
        },
        package_dir: package_dir.to_owned(),
        script,
        forwarded,
    })
}

fn python_command(python: &Path, request: &BatchArguments) -> Command {
    let mut command = Command::new(python);
    command
        .arg(&request.script)
        .arg("--package-dir")
        .arg(&request.package_dir)
        .args(&request.forwarded)
        .env_remove("PYTHONHOME")
        .env_remove("PYTHONPATH")
        .env(
            process::BATCH_PROCESS_GROUP_ENV,
            if cfg!(windows) { "windows-job" } else { "self" },
        );
    command
}

fn stream_result(
    command: &mut Command,
    cancel: &AtomicBool,
    subprocess: &Mutex<Option<process::ManagedChild>>,
    mut emit: impl FnMut(bool, &str),
) -> Result<i32> {
    let mut completions = 0;
    let mut completed = false;
    let status = process::run_stream(command, cancel, subprocess, |stderr, line| {
        if !stderr {
            if let Ok(value) = serde_json::from_str::<Value>(line) {
                if value.get("event").and_then(Value::as_str) == Some("result")
                    && value.get("operation").and_then(Value::as_str) == Some("batch")
                {
                    completions += 1;
                    completed = value.get("status").and_then(Value::as_str) == Some("completed");
                }
            }
        }
        emit(stderr, line);
    })?;
    if status.success() {
        ensure!(
            completions == 1,
            "The batch runner did not return exactly one structured batch completion event"
        );
        ensure!(
            completed,
            "The batch runner exited successfully without a completed batch status"
        );
    }
    Ok(status.code().unwrap_or(1))
}

pub fn run(arguments: &[String]) -> Result<i32> {
    let executable = std::env::current_exe()?;
    let package = executable
        .parent()
        .context("Cannot locate the package directory")?;
    let request = parse_arguments(arguments, package)?;
    let cancel = Arc::new(AtomicBool::new(false));
    let signal_cancel = cancel.clone();
    ctrlc::set_handler(move || signal_cancel.store(true, Ordering::Relaxed))?;
    let subprocess = Mutex::new(None);
    let bootstrap = runtime::install(&request.bootstrap, &cancel, &subprocess, |mut event| {
        event["operation"] = json!("batch");
        event["phase"] = json!("bootstrap");
        println!("{event}");
    });
    if cancel.load(Ordering::Relaxed) {
        return Ok(130);
    }
    let bootstrap = bootstrap?;
    ensure!(
        bootstrap.get("operation").and_then(Value::as_str) == Some("bootstrap")
            && bootstrap.get("bootstrap_verified").and_then(Value::as_bool) == Some(true),
        "The runtime manager did not confirm managed Python bootstrap"
    );
    ensure!(
        bootstrap.get("verified").and_then(Value::as_bool) == Some(false)
            && bootstrap.get("ready").and_then(Value::as_bool) == Some(false),
        "Bootstrap must not be confused with a verified model environment"
    );
    let python = PathBuf::from(
        bootstrap
            .get("managed_python")
            .and_then(Value::as_str)
            .context("The runtime manager did not return its managed Python path")?,
    );
    ensure!(
        python.is_absolute() && python.is_file(),
        "The managed Python path is not an existing absolute executable"
    );
    let result = stream_result(
        &mut python_command(&python, &request),
        &cancel,
        &subprocess,
        |stderr, line| {
            if stderr {
                eprintln!("{line}");
            } else {
                println!("{line}");
            }
        },
    );
    if cancel.load(Ordering::Relaxed) {
        return Ok(130);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_package(root: &Path) -> PathBuf {
        let package = root.join("package folder 日本語");
        std::fs::create_dir_all(package.join("scripts")).unwrap();
        std::fs::write(package.join("scripts/batch_restore.py"), "").unwrap();
        std::fs::write(package.join("scripts/setup_engine.py"), "").unwrap();
        package
    }

    #[test]
    fn arguments_preserve_directories_negative_values_and_explicit_backend() {
        let temporary = tempfile::tempdir().unwrap();
        let package = fixture_package(temporary.path());
        let input = temporary.path().join("input 日本語 & spaces");
        let output = temporary.path().join("output 日本語");
        let runtime = temporary.path().join("runtime path");
        let previous = temporary.path().join("previous results 日本語");
        std::fs::create_dir(&input).unwrap();
        let args = vec![
            "--batch-restore".into(),
            "--input-dir".into(),
            input.to_string_lossy().into_owned(),
            "--output-dir".into(),
            output.to_string_lossy().into_owned(),
            "--retry-failed-from".into(),
            previous.to_string_lossy().into_owned(),
            "--backend".into(),
            "rocm".into(),
            "--runtime-dir".into(),
            runtime.to_string_lossy().into_owned(),
            "--residual-db".into(),
            "-12".into(),
            "--apollo-strength=0.25".into(),
            "--audiosr-strength".into(),
            "0.3".into(),
            "--recursive".into(),
            "--resume".into(),
        ];
        let parsed = parse_arguments(&args, &package).unwrap();
        assert!(parsed.bootstrap.bootstrap_only);
        assert!(!parsed.bootstrap.prepare);
        assert_eq!(parsed.bootstrap.backend, "rocm");
        assert_eq!(parsed.bootstrap.root, runtime);
        assert!(parsed
            .forwarded
            .windows(2)
            .any(|p| p == ["--retry-failed-from", previous.to_string_lossy().as_ref()]));
        assert!(parsed
            .forwarded
            .windows(2)
            .any(|p| p == ["--residual-db", "-12"]));
        assert!(parsed
            .forwarded
            .windows(2)
            .any(|p| p == ["--apollo-strength", "0.25"]));
        assert!(parsed
            .forwarded
            .contains(&input.to_string_lossy().into_owned()));
        assert!(!parsed.forwarded.contains(&"--batch-restore".into()));
        let mut duplicate = args.clone();
        duplicate.extend(["--backend".into(), "cpu".into()]);
        assert!(parse_arguments(&duplicate, &package).is_err());
        assert!(parse_arguments(
            &[
                "--batch-restore".into(),
                "--input-dir".into(),
                "--resume".into()
            ],
            &package
        )
        .is_err());
        let mut unknown = args.clone();
        unknown.extend(["--package-dir".into(), "other".into()]);
        assert!(parse_arguments(&unknown, &package).is_err());
    }

    #[test]
    fn actual_python_receives_literal_arguments_and_exit_status_is_preserved() {
        let temporary = tempfile::tempdir().unwrap();
        let package = fixture_package(temporary.path());
        let args = vec![
            "--batch-restore".into(),
            "--input-dir".into(),
            temporary.path().to_string_lossy().into_owned(),
            "--output-dir".into(),
            temporary.path().join("out").to_string_lossy().into_owned(),
        ];
        let mut request = parse_arguments(&args, &package).unwrap();
        let literal = "日本語 path with spaces; $(must_not_run) and \"quotes\"";
        request.forwarded = vec!["--retry-failed-from".into(), literal.into()];
        std::fs::write(&request.script, "import json,os,sys\nassert 'PYTHONHOME' not in os.environ and 'PYTHONPATH' not in os.environ\nif os.name=='posix': assert os.getpgrp()==os.getpid()\nprint(json.dumps({'event':'result','operation':'batch','status':'completed','argv':sys.argv[1:]}),flush=True)\nraise SystemExit(17 if '--fail' in sys.argv else 0)\n").unwrap();
        let python = PathBuf::from(std::env::var("PYTHON").unwrap_or_else(|_| {
            if cfg!(windows) {
                "python".into()
            } else {
                "python3".into()
            }
        }));
        let mut output = Vec::new();
        let code = stream_result(
            &mut python_command(&python, &request),
            &AtomicBool::new(false),
            &Mutex::new(None),
            |stderr, line| {
                assert!(!stderr, "{line}");
                output.push(line.to_owned());
            },
        )
        .unwrap();
        assert_eq!(code, 0);
        let value: Value = serde_json::from_str(output.last().unwrap()).unwrap();
        assert_eq!(
            value["argv"],
            json!(["--package-dir", package, "--retry-failed-from", literal])
        );
        request.forwarded.push("--fail".into());
        assert_eq!(
            stream_result(
                &mut python_command(&python, &request),
                &AtomicBool::new(false),
                &Mutex::new(None),
                |_, _| {}
            )
            .unwrap(),
            17
        );
        std::fs::write(
            &request.script,
            "print('no structured result',flush=True)\n",
        )
        .unwrap();
        assert!(stream_result(
            &mut python_command(&python, &request),
            &AtomicBool::new(false),
            &Mutex::new(None),
            |_, _| {}
        )
        .is_err());
        std::fs::write(
            &request.script,
            "print('{\"event\":\"result\",\"operation\":\"batch\",\"status\":\"failed\"}',flush=True)\n",
        )
        .unwrap();
        assert!(stream_result(
            &mut python_command(&python, &request),
            &AtomicBool::new(false),
            &Mutex::new(None),
            |_, _| {}
        )
        .is_err());
    }
}
