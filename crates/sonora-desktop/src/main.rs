#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

mod app;
mod batch;
mod jobs;
mod playback;
mod process;
mod runtime;

use std::sync::atomic::AtomicBool;

fn main() -> eframe::Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if arguments
        .iter()
        .any(|argument| argument == "--batch-restore")
    {
        if arguments
            .iter()
            .any(|argument| argument == "--help" || argument == "-h")
        {
            println!(
                "Sonora Restore {}\n\n{}",
                env!("CARGO_PKG_VERSION"),
                batch::HELP
            );
            return Ok(());
        }
        match batch::run(&arguments) {
            Ok(0) => return Ok(()),
            Ok(code) => std::process::exit(code),
            Err(error) => {
                println!(
                    "{}",
                    serde_json::json!({"event":"error", "operation":"batch", "message":format!("{error:#}")})
                );
                std::process::exit(1);
            }
        }
    }
    if arguments
        .iter()
        .any(|argument| argument == "--help" || argument == "-h")
    {
        println!("Sonora Restore {}\n\nUsage: sonora-restore [--demo] [--smoke-test] [--version]\n       sonora-restore --install-engine ENGINE --backend BACKEND [--json]\n                      [--no-prepare] [--runtime-dir ABS_PATH] [--model-dir ABS_PATH]\n\n  --demo            Open a generated test signal, not a music recording\n  --show-setup      Show the AI environment controls immediately\n  --smoke-test      Run the audio integration without a window or audio device\n  --install-engine  Use the GUI's managed runtime installer without opening a window\n                    ENGINE: apollo, mpascnet, universr, audiosr\n  --backend         auto (default), cpu, rocm, cuda, mps\n  --no-prepare      Install dependencies / verify the device without downloading models\n  --bootstrap-only  Verify uv / managed Python and resolve the plan, then stop\n  --json            Write progress/result/error as JSON lines\n  --runtime-dir     Isolated application root (default: per-user SonoraRestore directory)\n  --model-dir       Absolute model-cache directory passed to the setup / worker\n  --version         Print the application version\n\nThe installer does not require a pre-installed Python. Its final JSON event has\noperation=install, an absolute python path, backend, device and verified=true.\nFor command-line restoration use sonora-cli.", env!("CARGO_PKG_VERSION"));
        println!("\nDirectory restoration: sonora-restore --batch-restore --help");
        return Ok(());
    }
    if arguments.iter().any(|argument| argument == "--version") {
        println!("Sonora Restore {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if arguments
        .iter()
        .any(|argument| argument == "--install-engine")
    {
        if let Err(error) = headless_install(&arguments) {
            if arguments.iter().any(|argument| argument == "--json") {
                println!(
                    "{}",
                    serde_json::json!({"event":"error", "operation":"install", "message":format!("{error:#}")})
                );
            } else {
                eprintln!("Runtime installation failed: {error:#}");
            }
            std::process::exit(1);
        }
        return Ok(());
    }
    if arguments.iter().any(|argument| argument == "--smoke-test") {
        match smoke_test() {
            Ok(()) => {
                println!("Sonora desktop smoke test passed (no display or audio device required).");
                return Ok(());
            }
            Err(error) => {
                eprintln!("Sonora desktop smoke test failed: {error:#}");
                std::process::exit(1);
            }
        }
    }
    if let Some(argument) = arguments
        .iter()
        .find(|argument| !["--demo", "--show-setup"].contains(&argument.as_str()))
    {
        eprintln!("Unknown argument: {argument}. Use --help.");
        std::process::exit(2);
    }
    let demo = arguments.iter().any(|argument| argument == "--demo");
    let show_setup = arguments.iter().any(|argument| argument == "--show-setup");
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Sonora Restore")
            .with_inner_size([1220.0, 840.0])
            .with_min_inner_size([900.0, 660.0]),
        renderer: eframe::Renderer::Glow,
        ..Default::default()
    };
    eframe::run_native(
        "Sonora Restore",
        options,
        Box::new(move |cc| {
            let mut application = app::StudioApp::new(cc, demo);
            if show_setup {
                application.show_engine_setup();
            }
            Ok(Box::new(application))
        }),
    )
}

fn installation_arguments(arguments: &[String]) -> anyhow::Result<(runtime::InstallRequest, bool)> {
    use anyhow::{bail, Context};
    let mut engine = None;
    let mut backend = "auto".to_owned();
    let mut root = None;
    let mut model_dir = None;
    let mut prepare = true;
    let mut bootstrap_only = false;
    let mut json = false;
    let mut arguments = arguments.iter();
    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--json" => json = true,
            "--no-prepare" => prepare = false,
            "--bootstrap-only" => bootstrap_only = true,
            "--install-engine" | "--backend" | "--runtime-dir" | "--model-dir" => {
                let value = arguments
                    .next()
                    .filter(|value| !value.starts_with("--"))
                    .with_context(|| format!("{argument} requires a value"))?;
                match argument.as_str() {
                    "--install-engine" => engine = Some(value.clone()),
                    "--backend" => backend = value.clone(),
                    "--runtime-dir" => root = Some(std::path::PathBuf::from(value)),
                    "--model-dir" => model_dir = Some(std::path::PathBuf::from(value)),
                    _ => unreachable!(),
                }
            }
            _ => bail!("Unknown installer argument: {argument}. Use --help"),
        }
    }
    let settings = jobs::WorkerSettings::default();
    Ok((
        runtime::InstallRequest {
            engine: engine.context("--install-engine is required")?,
            backend,
            root: root.map(Ok).unwrap_or_else(runtime::data_root)?,
            setup_script: runtime::setup_for_worker(&settings.worker)?,
            model_dir,
            prepare,
            bootstrap_only,
        },
        json,
    ))
}

fn headless_install(arguments: &[String]) -> anyhow::Result<()> {
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex};
    let (request, json) = installation_arguments(arguments)?;
    process::inherit_batch_process_group()?;
    let cancel = Arc::new(AtomicBool::new(false));
    let signal_cancel = cancel.clone();
    ctrlc::set_handler(move || signal_cancel.store(true, Ordering::Relaxed))?;
    let subprocess = Mutex::new(None);
    let result = runtime::install(&request, &cancel, &subprocess, |event| {
        if json {
            println!("{event}");
        } else if let Some(message) = event.get("message").and_then(serde_json::Value::as_str) {
            eprintln!("{message}");
        }
    })?;
    println!("{result}");
    Ok(())
}

fn smoke_test() -> anyhow::Result<()> {
    use anyhow::{ensure, Context};
    let directory = tempfile::tempdir()?;
    let source_path = directory.path().join("source.wav");
    let output_path = directory.path().join("restored.wav");
    let original = sonora_core::make_demo();
    sonora_core::write_wav(&source_path, &original)?;
    let loaded = jobs::load_audio(&source_path)?;
    ensure!(
        loaded.audio.frames() == original.frames(),
        "Import changed frame count"
    );
    let result = sonora_core::process(
        &loaded.audio,
        None,
        &sonora_core::RestoreOptions::default(),
        &AtomicBool::new(false),
        |_| {},
    )
    .context("Bypass render failed")?;
    ensure!(
        result.audio.samples == original.samples,
        "Bypass changed float samples"
    );
    let rendered = jobs::make_rendered(result, &loaded.audio)?;
    ensure!(
        rendered
            .difference
            .samples
            .iter()
            .all(|sample| sample.abs() < 1e-7),
        "Bypass difference is non-zero"
    );
    jobs::export_pair(&output_path, &rendered.audio, &rendered.report)?;
    ensure!(
        output_path.with_extension("json").is_file(),
        "Missing report"
    );
    let restored = sonora_core::read_audio(&output_path)?;
    ensure!(
        restored.samples == original.samples,
        "Float export changed samples"
    );
    ensure!(
        jobs::export_pair(&output_path, &rendered.audio, &rendered.report).is_err(),
        "Export overwrote an existing file"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn headless_installer_preserves_paths_with_spaces_without_shell_parsing() {
        let temporary = tempfile::tempdir().unwrap();
        let root = temporary.path().join("runtime folder 日本語");
        let models = temporary.path().join("model folder");
        let arguments = vec![
            "--install-engine".into(),
            "apollo".into(),
            "--backend".into(),
            "cpu".into(),
            "--json".into(),
            "--no-prepare".into(),
            "--runtime-dir".into(),
            root.to_string_lossy().into_owned(),
            "--model-dir".into(),
            models.to_string_lossy().into_owned(),
        ];
        let (request, json) = super::installation_arguments(&arguments).unwrap();
        assert_eq!(request.root, root);
        assert_eq!(request.model_dir, Some(models));
        assert!(!request.prepare);
        assert!(json);
        assert!(
            super::installation_arguments(&["--install-engine".into(), "--json".into()]).is_err()
        );
    }

    #[test]
    fn desktop_pipeline_round_trip_is_non_destructive() {
        super::smoke_test().expect("Desktop pipeline smoke test");
    }
}
