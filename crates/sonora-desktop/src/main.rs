#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

mod app;
mod jobs;
mod playback;

use std::sync::atomic::AtomicBool;

fn main() -> eframe::Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if arguments
        .iter()
        .any(|argument| argument == "--help" || argument == "-h")
    {
        println!("Sonora Restore {}\n\nUsage: sonora-restore [--demo] [--smoke-test] [--version]\n\n  --demo        Open a generated test signal, not a music recording\n  --smoke-test  Run the import/process/export integration without a window or audio device\n  --version     Print the application version\n\nFor command-line restoration use sonora-cli.", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if arguments.iter().any(|argument| argument == "--version") {
        println!("Sonora Restore {}", env!("CARGO_PKG_VERSION"));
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
        .find(|argument| argument.as_str() != "--demo")
    {
        eprintln!("Unknown argument: {argument}. Use --help.");
        std::process::exit(2);
    }
    let demo = arguments.iter().any(|argument| argument == "--demo");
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
        Box::new(move |cc| Ok(Box::new(app::StudioApp::new(cc, demo)))),
    )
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
    fn desktop_pipeline_round_trip_is_non_destructive() {
        super::smoke_test().expect("Desktop pipeline smoke test");
    }
}
