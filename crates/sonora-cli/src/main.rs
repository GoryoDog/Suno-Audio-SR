use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use sonora_core::{
    analyze, make_demo, process, read_audio, write_wav, RestoreMode, RestoreOptions,
};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

#[derive(Parser)]
#[command(
    version,
    about = "Local music restoration, candidate fusion and diagnostics"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Analyze decoded audio. Roll-off and peak measurements are not quality scores.
    Analyze { input: PathBuf },
    /// Write an original synthesized demonstration (no music/model download).
    Demo {
        #[arg(long)]
        output: PathBuf,
    },
    /// Run deterministic headless pipeline checks; no model is downloaded.
    SelfTest,
    /// Fuse a matching candidate or apply explicit DC/headroom cleanup.
    Restore {
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long)]
        candidate: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = Mode::Bypass)]
        mode: Mode,
        #[arg(long, default_value_t = 0.25)]
        strength: f32,
        #[arg(long, default_value_t = 12000.0)]
        cutoff: f32,
        #[arg(long, default_value_t = 2000.0)]
        transition: f32,
        #[arg(long, default_value_t = -12.0, allow_hyphen_values = true)]
        residual_db: f32,
        #[arg(long)]
        remove_dc: bool,
        #[arg(long, default_value_t = -1.0, allow_hyphen_values = true)]
        ceiling_dbfs: f32,
        /// Defaults to OUTPUT.report.json. Existing reports are never replaced.
        #[arg(long)]
        report: Option<PathBuf>,
    },
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Mode {
    Bypass,
    Cleanup,
    HighBand,
    FullBand,
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    match Cli::parse().command {
        Command::Analyze { input } => println!(
            "{}",
            serde_json::to_string_pretty(&analyze(&read_audio(&input)?)?)?
        ),
        Command::Demo { output } => {
            write_wav(&output, &make_demo())?;
            println!(
                "{}",
                serde_json::json!({"output":output,"material":"deterministic synthesized demo, not a model result"})
            );
        }
        Command::SelfTest => self_test()?,
        Command::Restore {
            input,
            output,
            candidate,
            mode,
            strength,
            cutoff,
            transition,
            residual_db,
            remove_dc,
            ceiling_dbfs,
            report,
        } => {
            let report_path = report.unwrap_or_else(|| output.with_extension("report.json"));
            if output == report_path {
                bail!("Audio and report paths must differ");
            }
            ensure_new(&output)?;
            ensure_new(&report_path)?;
            let source = read_audio(&input)?;
            let proposal = candidate.as_deref().map(read_audio).transpose()?;
            let mode = match mode {
                Mode::Bypass => RestoreMode::Bypass,
                Mode::Cleanup => RestoreMode::Cleanup,
                Mode::HighBand => RestoreMode::HighBand,
                Mode::FullBand => RestoreMode::FullBand,
            };
            let options = RestoreOptions {
                mode,
                strength,
                cutoff_hz: cutoff,
                transition_hz: transition,
                max_residual_db: residual_db,
                remove_dc,
                ceiling_dbfs,
            };
            let rendered = process(
                &source,
                proposal.as_ref(),
                &options,
                &AtomicBool::new(false),
                |_| {},
            )?;
            let json = serde_json::to_vec_pretty(&rendered.report)?;
            // Reserve the report first. Never truncate an existing file in a race.
            let mut report_file = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&report_path)
                .with_context(|| format!("Cannot create report {}", report_path.display()))?;
            if let Err(err) = write_wav(&output, &rendered.audio) {
                drop(report_file);
                let _ = std::fs::remove_file(&report_path);
                return Err(err);
            }
            if let Err(err) = report_file
                .write_all(&json)
                .and_then(|_| report_file.sync_all())
            {
                drop(report_file);
                let _ = std::fs::remove_file(&report_path);
                let _ = std::fs::remove_file(&output);
                return Err(err.into());
            }
            println!(
                "{}",
                serde_json::json!({"output":output,"report":report_path,"sample_rate":rendered.audio.sample_rate,"frames":rendered.audio.frames()})
            );
        }
    }
    Ok(())
}

fn ensure_new(path: &Path) -> Result<()> {
    // symlink_metadata also detects dangling symlinks.
    if std::fs::symlink_metadata(path).is_ok() {
        bail!("{} already exists; choose a new filename", path.display());
    }
    Ok(())
}

fn self_test() -> Result<()> {
    let demo = make_demo();
    let bypass = process(
        &demo,
        None,
        &RestoreOptions::default(),
        &AtomicBool::new(false),
        |_| {},
    )?;
    if bypass.audio.samples != demo.samples {
        bail!("Bypass identity failed");
    }
    let options = RestoreOptions {
        mode: RestoreMode::Cleanup,
        remove_dc: true,
        ..Default::default()
    };
    let result = process(&demo, None, &options, &AtomicBool::new(false), |_| {})?;
    if result
        .report
        .output
        .dc_offset
        .iter()
        .any(|v| v.abs() > 1e-6)
    {
        bail!("DC correction failed");
    }
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("音楽 roundtrip.wav");
    write_wav(&path, &result.audio)?;
    let loaded = read_audio(&path)?;
    if loaded.samples != result.audio.samples {
        bail!("Float WAV roundtrip failed");
    }
    if write_wav(&path, &loaded).is_ok() {
        bail!("Overwrite protection failed");
    }
    println!(
        "{}",
        serde_json::json!({"status":"passed","version":sonora_core::VERSION,"checks":["bypass_identity","dc_correction","finite_audio","unicode_path","float_wav_roundtrip","overwrite_protection"],"neural_model_tested":false})
    );
    Ok(())
}
