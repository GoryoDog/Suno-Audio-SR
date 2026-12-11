use crate::jobs::{self, Job, JobEvent, LoadTarget, LoadedAudio, Rendered, WorkerSettings};
use crate::playback::{ListenSource, Player};
use crate::runtime::{self, EnvironmentRecord, InstallRequest};
use eframe::egui::{self, Color32, RichText, Stroke};
use serde::{Deserialize, Serialize};
use sonora_core::{AudioBuffer, RestoreMode, RestoreOptions};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

const BACKGROUND: Color32 = Color32::from_rgb(14, 18, 25);
const PANEL: Color32 = Color32::from_rgb(20, 26, 35);
const CARD: Color32 = Color32::from_rgb(25, 33, 44);
const BORDER: Color32 = Color32::from_rgb(43, 55, 70);
const TEXT: Color32 = Color32::from_rgb(230, 237, 244);
const MUTED: Color32 = Color32::from_rgb(144, 161, 180);
const ACCENT: Color32 = Color32::from_rgb(93, 216, 194);
const ORIGINAL: Color32 = Color32::from_rgb(111, 152, 214);
const AMBER: Color32 = Color32::from_rgb(242, 192, 112);
// AudioSR's pinned DDIM scheduler needs exact divisors of its 1000 training
// timesteps. Other counts can round up or address a timestep outside the model.
const AUDIOSR_DDIM_STEPS: [u32; 13] = [1, 2, 4, 5, 8, 10, 20, 25, 40, 50, 100, 125, 200];
const UNIVERSR_CUTOFFS_HZ: [f32; 4] = [4_000.0, 6_000.0, 8_000.0, 12_000.0];

fn inference_step_error(settings: &WorkerSettings) -> Option<String> {
    (settings.engine == "audiosr" && !AUDIOSR_DDIM_STEPS.contains(&settings.steps)).then(|| {
        format!(
            "AudioSR does not support {} DDIM steps. Choose a supported count in Engine environment · advanced, or use 50 steps.",
            settings.steps
        )
    })
}

fn inference_cutoff_error(engine: &str, cutoff_hz: f32) -> Option<String> {
    let requirement = match engine {
        "audiosr" if !cutoff_hz.is_finite() || !(2_000.0..=16_000.0).contains(&cutoff_hz) => {
            "AudioSR requires an input bandwidth boundary between 2,000 and 16,000 Hz"
        }
        "universr" if !UNIVERSR_CUTOFFS_HZ.contains(&cutoff_hz) => {
            "UniverSR requires an input bandwidth boundary of 4,000, 6,000, 8,000 or 12,000 Hz"
        }
        _ => return None,
    };
    Some(format!(
        "{requirement}. The current value is {cutoff_hz:.0} Hz. Choose a supported boundary below, or use 12,000 Hz."
    ))
}

fn sr_cutoff_control(ui: &mut egui::Ui, engine: &str, cutoff_hz: &mut f32) -> bool {
    match engine {
        "audiosr" => ui
            .add(
                egui::DragValue::new(cutoff_hz)
                    .range(2_000.0..=16_000.0)
                    // This value is shared with fusion, whose wider range is
                    // intentional. Merely showing the engine controls must
                    // never change an existing fusion setting.
                    .clamp_existing_to_range(false)
                    .speed(100.0),
            )
            .changed(),
        "universr" => {
            let mut changed = false;
            egui::ComboBox::from_id_salt("universr-input-cutoff")
                .selected_text(format!("{cutoff_hz:.0} Hz"))
                .show_ui(ui, |ui| {
                    for cutoff in UNIVERSR_CUTOFFS_HZ {
                        changed |= ui
                            .selectable_value(cutoff_hz, cutoff, format!("{cutoff:.0} Hz"))
                            .changed();
                    }
                });
            changed
        }
        _ => false,
    }
}

#[derive(Serialize, Deserialize)]
#[serde(default)]
struct Preferences {
    worker: WorkerSettings,
    volume: f32,
    level_match: bool,
    runtime_backend: String,
    custom_environment: bool,
    custom_worker: bool,
    environments: Vec<EnvironmentRecord>,
    #[serde(default)]
    runtime_schema: u32,
}

impl Default for Preferences {
    fn default() -> Self {
        Self {
            worker: WorkerSettings::default(),
            volume: 0.65,
            level_match: true,
            runtime_backend: "auto".into(),
            custom_environment: false,
            custom_worker: false,
            environments: Vec::new(),
            runtime_schema: 1,
        }
    }
}

pub struct StudioApp {
    original: Option<LoadedAudio>,
    candidate: Option<LoadedAudio>,
    rendered: Option<Rendered>,
    options: RestoreOptions,
    preferences: Preferences,
    job: Option<Job>,
    error: Option<String>,
    status: String,
    dirty: bool,
    player: Player,
    listen: ListenSource,
    seek_seconds: f64,
    demo: bool,
    engine_status: Option<(String, String)>,
    task_log: VecDeque<String>,
    focus_engine: bool,
}

impl StudioApp {
    pub fn new(context: &eframe::CreationContext<'_>, demo: bool) -> Self {
        Self::from_context(&context.egui_ctx, context.storage, demo)
    }

    fn from_context(
        context: &egui::Context,
        storage: Option<&dyn eframe::Storage>,
        demo: bool,
    ) -> Self {
        apply_theme(context);
        let mut preferences: Preferences = storage
            .and_then(|storage| eframe::get_value(storage, "sonora.preferences.v1"))
            .unwrap_or_default();
        if !preferences.volume.is_finite() {
            preferences.volume = 0.65;
        }
        preferences.volume = preferences.volume.clamp(0.0, 1.0);
        preferences.worker.seed = preferences.worker.seed.min(i32::MAX as u64);
        if !runtime::ENGINES.contains(&preferences.worker.engine.as_str()) {
            preferences.worker.engine = "apollo".into();
        }
        if !runtime::BACKENDS.contains(&preferences.runtime_backend.as_str()) {
            preferences.runtime_backend = "auto".into();
        }
        // Preserve an explicitly configured v0.1 Python environment during migration.
        if preferences.runtime_schema == 0 {
            preferences.custom_environment = Path::new(&preferences.worker.python).is_absolute()
                && Path::new(&preferences.worker.python).is_file();
            preferences.runtime_schema = 1;
        }
        if !preferences.custom_worker {
            // A prior release's saved bundle path must not keep loading an old
            // worker that cannot understand this release's backend protocol.
            preferences.worker.worker = WorkerSettings::default().worker;
        }
        if let Ok(root) = runtime::data_root() {
            let saved = std::mem::replace(&mut preferences.environments, runtime::discover(&root));
            // A saved selection (including a failed later check) takes priority
            // over an older installation marker. Missing interpreters are discarded.
            for record in saved.into_iter().filter(EnvironmentRecord::usable_path) {
                runtime::remember(&mut preferences.environments, record);
            }
        }
        let mut app = Self {
            original: None,
            candidate: None,
            rendered: None,
            options: RestoreOptions::default(),
            preferences,
            job: None,
            error: None,
            status: "Open your best available source export to begin.".into(),
            dirty: false,
            player: Player::default(),
            listen: ListenSource::Original,
            seek_seconds: 0.0,
            demo,
            engine_status: None,
            task_log: VecDeque::new(),
            focus_engine: false,
        };
        app.sync_environment();
        if demo {
            match jobs::loaded_from_buffer(
                sonora_core::make_demo(),
                "Synthetic stereo test signal".into(),
            ) {
                Ok(loaded) => {
                    app.status =
                        "Synthetic demo loaded. All processing controls operate on this signal."
                            .into();
                    app.original = Some(loaded);
                }
                Err(error) => app.error = Some(format!("Could not create the demo: {error:#}")),
            }
        }
        app
    }

    pub fn show_engine_setup(&mut self) {
        self.focus_engine = true;
    }

    fn poll_jobs(&mut self) {
        loop {
            let event = match self.job.as_ref().map(|job| job.receiver.try_recv()) {
                Some(Ok(event)) => event,
                Some(Err(std::sync::mpsc::TryRecvError::Disconnected)) => {
                    self.job = None;
                    self.error =
                        Some("Background task disconnected before reporting completion.".into());
                    break;
                }
                _ => break,
            };
            match event {
                JobEvent::Progress(value, message) => {
                    if self.task_log.back() != Some(&message) {
                        self.task_log.push_back(message.clone());
                        while self.task_log.len() > 120 {
                            self.task_log.pop_front();
                        }
                    }
                    if let Some(job) = self.job.as_mut() {
                        job.progress = if value.is_finite() {
                            value.clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        job.message = message;
                    }
                    continue;
                }
                JobEvent::Loaded(target, loaded) => {
                    self.invalidate_render();
                    match target {
                        LoadTarget::Original => {
                            self.status = format!(
                                "Loaded {}. Diagnose the source before choosing a repair.",
                                loaded.label
                            );
                            self.original = Some(loaded);
                            self.candidate = None;
                            self.demo = false;
                        }
                        LoadTarget::Candidate => {
                            self.status = format!(
                                "Candidate loaded: {}. Select a fusion mode and render to compare.",
                                loaded.label
                            );
                            self.candidate = Some(loaded);
                            if matches!(
                                self.options.mode,
                                RestoreMode::Bypass | RestoreMode::Cleanup
                            ) {
                                self.options.mode = RestoreMode::HighBand;
                            }
                        }
                    }
                }
                JobEvent::Rendered(rendered) => {
                    self.player.stop();
                    self.seek_seconds = 0.0;
                    self.rendered = Some(*rendered);
                    self.dirty = false;
                    self.status =
                        "Render complete. Compare A / B at matched RMS, then export a new WAV."
                            .into();
                }
                JobEvent::Exported(path) => {
                    self.status =
                        format!("Saved {} and its JSON processing report.", path.display());
                }
                JobEvent::CandidateExported(path) => {
                    self.status = format!(
                        "Saved the AI candidate to {} with its JSON generation report.",
                        path.display()
                    );
                }
                JobEvent::Inferred(loaded) => {
                    self.invalidate_render();
                    self.options.mode = if matches!(
                        self.preferences.worker.engine.as_str(),
                        "audiosr" | "universr"
                    ) {
                        RestoreMode::HighBand
                    } else {
                        RestoreMode::FullBand
                    };
                    self.status = format!("{} candidate ready. Audition it, export it for review, or render a comparison.", self.preferences.worker.engine);
                    self.candidate = Some(loaded);
                }
                JobEvent::EngineChecked(result) => {
                    let engine = result
                        .get("engine")
                        .and_then(|value| value.as_str())
                        .unwrap_or(&self.preferences.worker.engine)
                        .to_owned();
                    let files = result
                        .get("files_present")
                        .and_then(|value| value.as_bool())
                        .unwrap_or(false);
                    let dependencies = result
                        .get("dependencies_present")
                        .and_then(|value| value.as_bool())
                        .unwrap_or(false);
                    let verified = result
                        .pointer("/diagnostics/kernel_probe/passed")
                        .or_else(|| result.get("verified"))
                        .and_then(|value| value.as_bool())
                        .unwrap_or(false);
                    let summary = format!(
                        "Model files: {}. Dependencies: {}. Device / kernels: {}.",
                        if files { "present" } else { "missing" },
                        if dependencies { "present" } else { "missing" },
                        if verified { "verified" } else { "not verified" }
                    );
                    if !self.preferences.custom_environment {
                        if let Some(mut record) = self.selected_environment().cloned() {
                            record.verified = verified;
                            record.ready = result
                                .get("ready")
                                .and_then(|value| value.as_bool())
                                .unwrap_or(verified && files && dependencies);
                            if let Some(diagnostics) = result.get("diagnostics") {
                                record.details["diagnostics"] = diagnostics.clone();
                            }
                            for key in [
                                "audiosr_compat_version",
                                "engine_import_verified",
                                "import_checks",
                            ] {
                                if let Some(value) = result.get(key) {
                                    record.details[key] = value.clone();
                                }
                            }
                            record.details["verified"] = serde_json::json!(record.verified);
                            record.details["ready"] = serde_json::json!(record.ready);
                            runtime::remember(&mut self.preferences.environments, record);
                        }
                    }
                    self.status = format!("{engine}: {summary}");
                    self.engine_status = Some((engine, summary));
                }
                JobEvent::ModelPrepared(result) => {
                    let engine = result
                        .get("engine")
                        .and_then(|value| value.as_str())
                        .unwrap_or(&self.preferences.worker.engine)
                        .to_owned();
                    self.status = format!("{engine} model files downloaded. Run Check engine to inspect the Python environment.");
                    self.engine_status = Some((engine, "Model files prepared. Python dependencies are installed separately; run Check engine.".into()));
                }
                JobEvent::EnvironmentInstalled(record) => {
                    let engine = record.engine.clone();
                    let backend = record.backend.clone();
                    runtime::remember(&mut self.preferences.environments, *record);
                    self.preferences.custom_environment = false;
                    self.sync_environment();
                    self.status = format!("{engine} installed and verified on {backend}. The Python path and device were selected automatically.");
                    self.engine_status = Some((engine, "Environment and model ready. Generate a candidate, then render and listen.".into()));
                }
                JobEvent::Error(error) => {
                    self.task_log.push_back(format!("ERROR: {error}"));
                    self.error = Some(error);
                }
                JobEvent::Cancelled => {
                    self.status = "Task cancelled. The original file is unchanged.".into()
                }
            }
            self.job = None;
            break;
        }
    }

    fn selected_environment(&self) -> Option<&EnvironmentRecord> {
        runtime::select_environment(
            &self.preferences.environments,
            &self.preferences.worker.engine,
            &self.preferences.runtime_backend,
        )
    }

    fn sync_environment(&mut self) {
        self.engine_status = None;
        for record in &mut self.preferences.environments {
            record.invalidate_stale_checks();
        }
        if self.preferences.custom_environment {
            return;
        }
        if let Some(record) = self.selected_environment().cloned() {
            self.preferences.worker.python = record.python.to_string_lossy().into_owned();
            self.preferences.worker.device = record.inference_device().to_owned();
            self.preferences.worker.model_dir = record.model_dir.to_string_lossy().into_owned();
        } else {
            // Never keep the previous engine's interpreter when switching engines.
            self.preferences.worker.python.clear();
            self.preferences.worker.device = self.preferences.runtime_backend.clone();
        }
    }

    fn invalidate_environment_check(&mut self) {
        self.engine_status = None;
        if self.preferences.custom_environment {
            return;
        }
        if let Some(mut record) = self.selected_environment().cloned() {
            record.verified = false;
            record.ready = false;
            let path = if self.preferences.worker.model_dir.trim().is_empty() {
                runtime::default_model_cache()
            } else {
                Some(PathBuf::from(&self.preferences.worker.model_dir))
            };
            if let Some(path) = path.filter(|path| path.is_absolute()) {
                record.model_dir = path;
                record.details["model_dir"] = serde_json::json!(record.model_dir);
            }
            record.details["verified"] = serde_json::json!(false);
            record.details["ready"] = serde_json::json!(false);
            runtime::remember(&mut self.preferences.environments, record);
        }
    }

    fn install_environment(&mut self, context: &egui::Context) {
        let request = (|| -> anyhow::Result<InstallRequest> {
            Ok(InstallRequest {
                engine: self.preferences.worker.engine.clone(),
                backend: self.preferences.runtime_backend.clone(),
                root: runtime::data_root()?,
                setup_script: runtime::setup_for_worker(&self.preferences.worker.worker)?,
                model_dir: if self.preferences.worker.model_dir.trim().is_empty() {
                    None
                } else {
                    Some(PathBuf::from(&self.preferences.worker.model_dir))
                },
                prepare: true,
                bootstrap_only: false,
            })
        })();
        match request {
            Ok(request) => {
                self.preferences.custom_environment = false;
                self.invalidate_environment_check();
                self.sync_environment();
                self.error = None;
                self.task_log.clear();
                self.job = Some(jobs::install_environment(context, request));
            }
            Err(error) => self.error = Some(format!("{error:#}")),
        }
    }

    fn invalidate_render(&mut self) {
        self.player.stop();
        self.rendered = None;
        self.listen = ListenSource::Original;
        self.seek_seconds = 0.0;
        self.dirty = false;
    }

    fn choose_audio(&mut self, context: &egui::Context, target: LoadTarget) {
        let title = match target {
            LoadTarget::Original => "Open source audio",
            LoadTarget::Candidate => "Open restored candidate of the same recording",
        };
        if let Some(path) = rfd::FileDialog::new()
            .set_title(title)
            .add_filter("Audio", &["wav", "flac", "mp3", "ogg", "m4a", "aac"])
            .pick_file()
        {
            self.error = None;
            self.job = Some(jobs::import(context, path, target));
        }
    }

    fn render(&mut self, context: &egui::Context) {
        if let Some(original) = &self.original {
            self.error = None;
            self.job = Some(jobs::render(
                context,
                original.audio.clone(),
                self.candidate
                    .as_ref()
                    .map(|candidate| candidate.audio.clone()),
                self.options.clone(),
                self.candidate
                    .as_ref()
                    .and_then(|candidate| candidate.provenance.clone()),
            ));
        }
    }

    fn export(&mut self, context: &egui::Context) {
        let Some(rendered) = &self.rendered else {
            return;
        };
        let filename = self
            .original
            .as_ref()
            .and_then(|original| original.path.as_ref())
            .and_then(|path| path.file_stem())
            .map(|stem| format!("{}-restored.wav", stem.to_string_lossy()))
            .unwrap_or_else(|| "sonora-restored.wav".into());
        if let Some(mut path) = rfd::FileDialog::new()
            .set_title("Export a new WAV and JSON report")
            .add_filter("32-bit float WAV", &["wav"])
            .set_file_name(&filename)
            .save_file()
        {
            if path.extension().is_none() {
                path.set_extension("wav");
            }
            self.error = None;
            self.job = Some(jobs::export(
                context,
                path,
                rendered.audio.clone(),
                rendered.report.clone(),
                rendered.provenance.clone(),
            ));
        }
    }

    fn start_inference(&mut self, context: &egui::Context) {
        if let Some(error) = inference_step_error(&self.preferences.worker) {
            self.error = Some(error);
            return;
        }
        if let Some(error) =
            inference_cutoff_error(&self.preferences.worker.engine, self.options.cutoff_hz)
        {
            self.error = Some(error);
            return;
        }
        if let Some(original) = &self.original {
            self.error = None;
            self.job = Some(jobs::infer(
                context,
                original.audio.clone(),
                self.preferences.worker.clone(),
                self.options.cutoff_hz,
            ));
        }
    }

    fn export_candidate(&mut self, context: &egui::Context) {
        let Some(candidate) = &self.candidate else {
            return;
        };
        let filename = self
            .original
            .as_ref()
            .and_then(|original| original.path.as_ref())
            .and_then(|path| path.file_stem())
            .map(|stem| format!("{}-candidate.wav", stem.to_string_lossy()))
            .unwrap_or_else(|| "sonora-candidate.wav".into());
        if let Some(mut path) = rfd::FileDialog::new()
            .set_title("Export the AI candidate and its generation report")
            .add_filter("32-bit float WAV", &["wav"])
            .set_file_name(&filename)
            .save_file()
        {
            if path.extension().is_none() {
                path.set_extension("wav");
            }
            self.error = None;
            self.job = Some(jobs::export_candidate(context, path, candidate.clone()));
        }
    }

    fn audio_for(&self, source: ListenSource) -> Option<Arc<AudioBuffer>> {
        match source {
            ListenSource::Original => self.original.as_ref().map(|loaded| loaded.audio.clone()),
            ListenSource::Candidate => self.candidate.as_ref().map(|loaded| loaded.audio.clone()),
            ListenSource::Restored => self
                .rendered
                .as_ref()
                .map(|rendered| rendered.audio.clone()),
            ListenSource::Difference => self
                .rendered
                .as_ref()
                .map(|rendered| rendered.difference.clone()),
        }
    }

    fn gain_for(&self, source: ListenSource) -> f32 {
        let Some(original) = &self.original else {
            return 0.0;
        };
        if source == ListenSource::Difference {
            let peak = self
                .rendered
                .as_ref()
                .map_or(1.0, |rendered| rendered.difference_peak)
                .max(1.0);
            return self.preferences.volume * 0.95 / peak;
        }
        let ref_peak = db_to_amplitude(original.analysis.peak_dbfs);
        let mut maximum_peak = ref_peak;
        let mut selected_match = 1.0_f32;
        for other in [ListenSource::Candidate, ListenSource::Restored] {
            let Some(audio) = self.audio_for(other) else {
                continue;
            };
            let matched_gain = if self.preferences.level_match {
                sonora_core::level_match_gain(&original.audio, &audio)
            } else {
                1.0
            };
            let peak = match other {
                ListenSource::Candidate => self
                    .candidate
                    .as_ref()
                    .map_or(0.0, |loaded| db_to_amplitude(loaded.analysis.peak_dbfs)),
                ListenSource::Restored => self.rendered.as_ref().map_or(0.0, |rendered| {
                    db_to_amplitude(rendered.report.output.peak_dbfs)
                }),
                _ => 0.0,
            };
            maximum_peak = maximum_peak.max(peak * matched_gain);
            if source == other {
                selected_match = matched_gain;
            }
        }
        // One common attenuation for all A/B choices prevents level matching from
        // causing playback clipping or changing the target level between choices.
        self.preferences.volume * selected_match * (0.95 / maximum_peak.max(0.95))
    }

    fn play_at(&mut self, position: f64) {
        if let Some(audio) = self.audio_for(self.listen) {
            let gain = self.gain_for(self.listen);
            if let Err(error) = self.player.play(audio, gain, position) {
                self.error = Some(format!("{error:#}"));
            }
        }
    }

    fn switch_source(&mut self, source: ListenSource) {
        if source == self.listen {
            return;
        }
        let playing = self.player.is_playing();
        self.seek_seconds = if playing || self.player.is_paused() {
            self.player.position()
        } else {
            self.seek_seconds
        };
        self.player.stop();
        self.listen = source;
        if playing {
            self.play_at(self.seek_seconds);
        }
    }

    fn header(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("S").size(31.0).strong().color(ACCENT));
            ui.add_space(8.0);
            ui.vertical(|ui| {
                ui.label(
                    RichText::new("SONORA  RESTORE")
                        .size(20.0)
                        .strong()
                        .color(TEXT),
                );
                ui.label(
                    RichText::new("Music restoration workbench")
                        .size(12.0)
                        .color(MUTED),
                );
            });
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                pill(ui, &format!("v{}", env!("CARGO_PKG_VERSION")), MUTED);
                if self.demo {
                    pill(ui, "SYNTHETIC DEMO", AMBER);
                }
                pill(ui, "LOCAL AUDIO", ACCENT);
                if ui.button("AI engine setup").clicked() {
                    self.show_engine_setup();
                }
            });
        });
        ui.add_space(6.0);
    }

    fn sidebar(&mut self, ui: &mut egui::Ui, context: &egui::Context) {
        let busy = self.job.is_some();
        section_label(ui, "01  SOURCE & CANDIDATE");
        card().show(ui, |ui| {
            ui.label(RichText::new("Original recording").strong());
            if let Some(original) = &self.original {
                ui.add(egui::Label::new(RichText::new(&original.label).color(ORIGINAL)).truncate());
                ui.label(
                    RichText::new(format!(
                        "{} · {} Hz · {} ch",
                        format_time(original.analysis.duration_seconds),
                        original.analysis.sample_rate,
                        original.analysis.channels
                    ))
                    .size(11.0)
                    .color(MUTED),
                );
            } else {
                ui.label(RichText::new("WAV / FLAC preferred").color(MUTED));
                ui.label(
                    RichText::new("MP3 and other supported audio can also be imported.")
                        .size(11.0)
                        .color(MUTED),
                );
            }
            ui.add_space(5.0);
            if ui
                .add_enabled(
                    !busy,
                    wide_button("Open source audio", ui.available_width()),
                )
                .clicked()
            {
                self.choose_audio(context, LoadTarget::Original);
            }
            ui.add_space(9.0);
            ui.separator();
            ui.add_space(7.0);
            ui.label(RichText::new("Restoration candidate").strong());
            ui.add(
                egui::Label::new(
                    RichText::new(
                        self.candidate
                            .as_ref()
                            .map_or("No candidate loaded", |candidate| candidate.label.as_str()),
                    )
                    .color(if self.candidate.is_some() {
                        ACCENT
                    } else {
                        MUTED
                    }),
                )
                .truncate(),
            );
            if self
                .candidate
                .as_ref()
                .and_then(|candidate| candidate.provenance.as_ref())
                .and_then(|provenance| provenance.pointer("/candidate_diagnostics/flags"))
                .and_then(serde_json::Value::as_array)
                .is_some_and(|flags| !flags.is_empty())
            {
                ui.label(
                    RichText::new(
                        "Signal check found a large change. Review the candidate and Task log.",
                    )
                    .size(11.0)
                    .color(AMBER),
                );
            }
            ui.label(
                RichText::new("Generate below or import a processed copy of the same recording.")
                    .size(11.0)
                    .color(MUTED),
            );
            ui.add_space(5.0);
            if ui
                .add_enabled(
                    !busy && self.original.is_some(),
                    wide_button("Import candidate", ui.available_width()),
                )
                .clicked()
            {
                self.choose_audio(context, LoadTarget::Candidate);
            }
            if ui
                .add_enabled(
                    !busy && self.candidate.is_some(),
                    wide_button("Export AI candidate", ui.available_width()),
                )
                .on_hover_text("Save the candidate exactly as generated, before fusion and playback gain, with its generation report.")
                .clicked()
            {
                self.export_candidate(context);
            }
            ui.label(
                RichText::new("Export the candidate to keep it after closing the app.")
                    .size(11.0)
                    .color(MUTED),
            );
        });
        ui.add_space(16.0);
        section_label(ui, "02  CONTROL THE REPAIR");
        card().show(ui, |ui| {
            ui.add_enabled_ui(!busy, |ui| {
                for (mode, label, description) in [
                    (RestoreMode::Bypass, "Bypass", "Original samples, unchanged."),
                    (RestoreMode::Cleanup, "Signal cleanup", "DC removal and linked headroom only."),
                    (RestoreMode::HighBand, "High-band fusion", "Replace only the selected upper band."),
                    (RestoreMode::FullBand, "Full-band fusion · experimental", "Blend a repair across the whole spectrum."),
                ] {
                    self.dirty |= ui.radio_value(&mut self.options.mode, mode, label).changed();
                    if self.options.mode == mode {
                        ui.indent(format!("mode-{label}"), |ui| { ui.label(RichText::new(description).size(11.0).color(MUTED)); });
                    }
                }
                ui.add_space(10.0);
                if matches!(self.options.mode, RestoreMode::HighBand | RestoreMode::FullBand) {
                    ui.label(RichText::new("Repair amount").color(MUTED));
                    self.dirty |= ui.add(egui::Slider::new(&mut self.options.strength, 0.0..=1.0).fixed_decimals(2).text("mix")).changed();
                    ui.label(RichText::new("Residual energy limit").color(MUTED));
                    self.dirty |= ui.add(egui::Slider::new(&mut self.options.max_residual_db, -36.0..=0.0).suffix(" dB").text("relative")).changed();
                    if self.candidate.is_none() {
                        ui.label(RichText::new("A candidate is required for this mode.").size(11.0).color(AMBER));
                    }
                }
                if self.options.mode == RestoreMode::HighBand {
                    ui.add_space(5.0);
                    ui.label(RichText::new("Protected-band boundary").color(MUTED));
                    self.dirty |= ui.add(egui::Slider::new(&mut self.options.cutoff_hz, 2_000.0..=20_000.0).step_by(250.0).suffix(" Hz")).changed();
                    ui.label(RichText::new("Transition width").color(MUTED));
                    self.dirty |= ui.add(egui::Slider::new(&mut self.options.transition_hz, 250.0..=6_000.0).step_by(250.0).suffix(" Hz")).changed();
                    ui.label(RichText::new("Set the boundary from a confirmed bandwidth deficit. A spectral estimate alone is insufficient.").size(11.0).color(AMBER));
                }
                if self.options.mode != RestoreMode::Bypass {
                    ui.add_space(6.0);
                    self.dirty |= ui.checkbox(&mut self.options.remove_dc, "Remove DC offset").changed();
                    ui.label(RichText::new("Output headroom ceiling").color(MUTED));
                    self.dirty |= ui.add(egui::Slider::new(&mut self.options.ceiling_dbfs, -6.0..=0.0).step_by(0.1).suffix(" dBFS")).changed();
                }
                if self.options.mode == RestoreMode::FullBand {
                    ui.add_space(6.0);
                    ui.label(RichText::new("Full-band processing can change timbre. No automatic quality improvement is assumed.").size(11.0).color(AMBER));
                }
            });
        });
        ui.add_space(12.0);
        let candidate_ready = !matches!(
            self.options.mode,
            RestoreMode::HighBand | RestoreMode::FullBand
        ) || self.candidate.is_some();
        if ui
            .add_enabled(
                !busy && self.original.is_some() && candidate_ready,
                primary_button("Render comparison", ui.available_width()),
            )
            .clicked()
        {
            self.render(context);
        }
        if ui
            .add_enabled(
                !busy && self.rendered.is_some() && !self.dirty,
                wide_button("Export WAV + report", ui.available_width()),
            )
            .clicked()
        {
            self.export(context);
        }
        if self.dirty && self.rendered.is_some() {
            ui.label(
                RichText::new("Settings changed. Render again to export.")
                    .size(11.0)
                    .color(AMBER),
            );
        }
        ui.add_space(18.0);
        section_label(ui, "03  OPTIONAL AI ENGINE");
        self.model_controls(ui, context, busy);
        ui.add_space(16.0);
        ui.hyperlink_to(
            "Research, setup & model notes",
            "https://github.com/GoryoDog/Suno-Audio-SR/tree/main/docs",
        );
        ui.add_space(10.0);
    }

    fn model_controls(&mut self, ui: &mut egui::Ui, context: &egui::Context, busy: bool) {
        if self.focus_engine {
            ui.scroll_to_cursor_animation(
                Some(egui::Align::Min),
                egui::style::ScrollAnimation::none(),
            );
            self.focus_engine = false;
        }
        card().show(ui, |ui| {
            ui.add_enabled_ui(!busy, |ui| {
                let before_engine = self.preferences.worker.engine.clone();
                let before_backend = self.preferences.runtime_backend.clone();
                egui::ComboBox::from_id_salt("engine").width(ui.available_width() - 12.0)
                    .selected_text(engine_label(&self.preferences.worker.engine)).show_ui(ui, |ui| {
                        for engine in runtime::ENGINES {
                            ui.selectable_value(&mut self.preferences.worker.engine, engine.to_owned(), engine_label(engine));
                        }
                    });
                if before_engine != self.preferences.worker.engine {
                    self.preferences.worker.steps = if self.preferences.worker.engine == "audiosr" { 50 } else { 4 };
                }
                if let Some(error) = inference_step_error(&self.preferences.worker) {
                    ui.label(RichText::new(error).size(11.0).color(AMBER));
                    if ui.button("Use 50 steps").clicked() {
                        self.preferences.worker.steps = 50;
                    }
                }
                if let Some(error) = inference_cutoff_error(&self.preferences.worker.engine, self.options.cutoff_hz) {
                    ui.label(RichText::new(error).size(11.0).color(AMBER));
                    if ui.button("Use 12,000 Hz").clicked() {
                        self.options.cutoff_hz = 12_000.0;
                        self.dirty = true;
                    }
                }
                let bwe = matches!(self.preferences.worker.engine.as_str(), "audiosr" | "universr");
                if self.preferences.worker.engine == "mpascnet" {
                    ui.label(RichText::new("Experimental: timing can vary between chunks; global alignment may not correct it. Start with Apollo.").size(11.0).color(AMBER));
                }
                ui.label(RichText::new(if bwe { "Bandwidth-extension candidate. Use only when high frequencies are missing." } else { "Compression-restoration candidate. Transfer to generated music requires listening." }).size(11.0).color(MUTED));
                ui.add_space(5.0);
                ui.label(RichText::new("Compute backend").size(11.0).color(MUTED));
                egui::ComboBox::from_id_salt("runtime-backend").width(ui.available_width() - 12.0)
                    .selected_text(backend_label(&self.preferences.runtime_backend)).show_ui(ui, |ui| {
                        for backend in runtime::BACKENDS {
                            ui.selectable_value(&mut self.preferences.runtime_backend, backend.to_owned(), backend_label(backend));
                        }
                    });
                if before_engine != self.preferences.worker.engine || before_backend != self.preferences.runtime_backend {
                    self.preferences.custom_environment = false;
                    self.sync_environment();
                }
                if ui.add(wide_button("Install / Repair", ui.available_width()))
                    .on_hover_text("Downloads a verified runtime manager, managed Python, isolated engine dependencies and the selected model. No Python installation or terminal commands are required. Downloads can use several gigabytes.")
                    .clicked() { self.install_environment(context); }
                ui.label(RichText::new("Python and model setup run here. A GPU backend is accepted only after its device checks pass.").size(11.0).color(MUTED));
                if self.preferences.custom_environment {
                    ui.label(RichText::new("Custom environment selected. Run Check engine to verify its device.").size(11.0).color(AMBER));
                } else if let Some(record) = self.selected_environment().cloned() {
                    ui.label(RichText::new(format!("Installed backend: {}", backend_label(&record.backend))).size(12.0).strong()
                        .color(if record.verified { ACCENT } else { AMBER }));
                    ui.label(RichText::new(if record.verified && record.ready {
                        "Last check: device / kernels passed; model ready."
                    } else { "The environment needs verification or model preparation." }).size(11.0).color(MUTED));
                    if let Some(reason) = record.details.get("repair_required").and_then(|value| value.as_str()) {
                        ui.label(RichText::new(reason).size(11.0).color(AMBER));
                    }
                    let diagnostics = record.diagnostics();
                    for (key, label) in [("gpu_name", "GPU"), ("gpu_arch", "Architecture"),
                        ("torch_hip_version", "ROCm / HIP"), ("fft_device", "FFT device")] {
                        if let Some(value) = diagnostics.get(key).or_else(|| record.details.get(key)).and_then(|v| v.as_str()) {
                            if !value.is_empty() { ui.label(RichText::new(format!("{label}: {value}")).size(11.0).color(MUTED)); }
                        }
                    }
                    if let Some(reason) = record.details.get("fallback_reason").or_else(|| record.details.get("selection_reason")).or_else(|| diagnostics.get("fallback_reason")).and_then(|v| v.as_str()) {
                        if !reason.is_empty() { ui.label(RichText::new(format!("Auto selection: {reason}")).size(11.0).color(AMBER)); }
                    }
                    egui::CollapsingHeader::new("Device diagnostics").show(ui, |ui| {
                        let detail = serde_json::to_string_pretty(diagnostics).unwrap_or_default();
                        egui::ScrollArea::vertical().id_salt("device-details").max_height(150.0).show(ui, |ui| {
                            ui.label(RichText::new(detail).monospace().size(10.0));
                        });
                    });
                } else {
                    ui.label(RichText::new("No matching environment found. Select Install / Repair to begin.").size(11.0).color(AMBER));
                }
                egui::CollapsingHeader::new("Engine environment · advanced").show(ui, |ui| {
                    if ui.checkbox(&mut self.preferences.custom_environment, "Use a custom Python environment")
                        .on_hover_text("Changing engine or backend restores that engine's managed environment selection.").changed() {
                        self.sync_environment();
                    }
                    ui.label(RichText::new("Python executable").size(11.0).color(MUTED));
                    ui.add_enabled(self.preferences.custom_environment,
                        egui::TextEdit::singleline(&mut self.preferences.worker.python).desired_width(f32::INFINITY));
                    if self.preferences.custom_environment {
                        if ui.small_button("Locate Python").clicked() {
                            if let Some(path) = rfd::FileDialog::new().pick_file() { self.preferences.worker.python = path.to_string_lossy().into_owned(); }
                        }
                        ui.horizontal(|ui| {
                            ui.label("Device");
                            egui::ComboBox::from_id_salt("custom-device").width(130.0).selected_text(&self.preferences.worker.device).show_ui(ui, |ui| {
                                for device in ["auto", "cpu", "rocm", "cuda", "mps"] { ui.selectable_value(&mut self.preferences.worker.device, device.to_owned(), device); }
                            });
                        });
                    }
                    if ui.checkbox(&mut self.preferences.custom_worker, "Use a custom worker script").changed() && !self.preferences.custom_worker {
                        self.preferences.worker.worker = WorkerSettings::default().worker;
                    }
                    ui.label(RichText::new("Worker script").size(11.0).color(MUTED));
                    ui.add_enabled(self.preferences.custom_worker, egui::TextEdit::singleline(&mut self.preferences.worker.worker).desired_width(f32::INFINITY));
                    if ui.add_enabled(self.preferences.custom_worker, egui::Button::new("Locate worker.py")).clicked() {
                        if let Some(path) = rfd::FileDialog::new().add_filter("Python", &["py"]).pick_file() { self.preferences.worker.worker = path.to_string_lossy().into_owned(); }
                    }
                    ui.label(RichText::new("Model directory (optional)").size(11.0).color(MUTED));
                    if ui.add(egui::TextEdit::singleline(&mut self.preferences.worker.model_dir).desired_width(f32::INFINITY)).changed() {
                        self.invalidate_environment_check();
                    }
                    if ui.small_button("Choose model directory").clicked() {
                        if let Some(path) = rfd::FileDialog::new().pick_folder() {
                            self.preferences.worker.model_dir = path.to_string_lossy().into_owned();
                            self.invalidate_environment_check();
                        }
                    }
                    if ui.small_button("Find installed environments").clicked() {
                        match runtime::data_root() {
                            Ok(root) => {
                                for record in runtime::discover(&root) { runtime::remember(&mut self.preferences.environments, record); }
                                self.preferences.custom_environment = false;
                                self.sync_environment();
                            }
                            Err(error) => self.error = Some(format!("{error:#}")),
                        }
                    }
                    ui.horizontal(|ui| {
                        ui.label("Seed");
                        ui.add(egui::DragValue::new(&mut self.preferences.worker.seed).range(0..=i32::MAX as u64));
                    });
                    if bwe {
                        ui.horizontal(|ui| {
                            ui.label("Inference steps");
                            if self.preferences.worker.engine == "audiosr" {
                                egui::ComboBox::from_id_salt("audiosr-ddim-steps")
                                    .selected_text(self.preferences.worker.steps.to_string())
                                    .show_ui(ui, |ui| {
                                        for steps in AUDIOSR_DDIM_STEPS {
                                            ui.selectable_value(&mut self.preferences.worker.steps, steps, steps.to_string());
                                        }
                                    });
                            } else {
                                ui.add(egui::DragValue::new(&mut self.preferences.worker.steps).range(1..=200));
                            }
                        });
                        ui.label(RichText::new("Input bandwidth boundary (Hz)").size(11.0).color(MUTED));
                        self.dirty |= sr_cutoff_control(ui, &self.preferences.worker.engine, &mut self.options.cutoff_hz);
                    }
                });
                ui.add_space(6.0);
                let has_python = !self.preferences.worker.python.trim().is_empty();
                ui.horizontal(|ui| {
                    if ui.add_enabled(has_python, egui::Button::new("Check engine")).clicked() {
                        self.invalidate_environment_check();
                        self.error = None;
                        self.task_log.clear();
                        self.job = Some(jobs::check_engine(context, self.preferences.worker.clone()));
                    }
                    if ui.add_enabled(has_python, egui::Button::new("Download model"))
                        .on_hover_text("Downloads pinned model files using the selected environment. Install / Repair also installs missing Python dependencies.").clicked() {
                        self.error = None;
                        self.task_log.clear();
                        self.job = Some(jobs::prepare_model(context, self.preferences.worker.clone()));
                    }
                });
                if let Some((engine, summary)) = &self.engine_status {
                    if engine == &self.preferences.worker.engine { ui.label(RichText::new(summary).size(11.0).color(MUTED)); }
                }
                let ready = self.preferences.custom_environment || self.selected_environment().is_some_and(|record| record.verified && record.ready);
                ui.add_space(5.0);
                if ui.add_enabled(self.original.is_some() && has_python && ready && inference_step_error(&self.preferences.worker).is_none() && inference_cutoff_error(&self.preferences.worker.engine, self.options.cutoff_hz).is_none(),
                    wide_button("Generate AI candidate", ui.available_width())).clicked() { self.start_inference(context); }
                ui.label(RichText::new("Inference stays on your computer. An imported candidate needs no Python environment.").size(11.0).color(MUTED));
            });
        });
    }

    fn main_panel(&mut self, ui: &mut egui::Ui) {
        ui.add_space(3.0);
        ui.horizontal(|ui| {
            ui.vertical(|ui| {
                ui.heading("Listen to what changes.");
                ui.label(
                    RichText::new(
                        "Diagnose the source, audition a candidate, keep only the useful repair.",
                    )
                    .color(MUTED),
                );
            });
        });
        ui.add_space(16.0);
        if self.original.is_none() {
            self.empty_state(ui);
            return;
        }
        self.metrics(ui);
        ui.add_space(16.0);
        card().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Waveform comparison").strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new("RESTORED").size(10.0).color(ACCENT));
                    ui.label(RichText::new("ORIGINAL").size(10.0).color(ORIGINAL));
                });
            });
            ui.label(
                RichText::new("Click to seek. A / B switches keep the playback position.")
                    .size(11.0)
                    .color(MUTED),
            );
            ui.add_space(10.0);
            self.draw_waveform(ui);
        });
        ui.add_space(16.0);
        self.diagnostics(ui);
        ui.add_space(16.0);
        if let Some(rendered) = &self.rendered {
            card().show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Restoration record").strong());
                    if self.dirty {
                        pill(ui, "PREVIOUS SETTINGS", AMBER);
                    }
                });
                ui.add_space(8.0);
                egui::Grid::new("report_stats")
                    .num_columns(2)
                    .spacing([24.0, 8.0])
                    .show(ui, |ui| {
                        report_row(
                            ui,
                            "Candidate alignment",
                            &format!("{} samples", rendered.report.alignment_samples),
                        );
                        report_row(
                            ui,
                            "Candidate calibration",
                            &format!("{:+.2} dB", rendered.report.candidate_gain_db),
                        );
                        report_row(
                            ui,
                            "Output linked gain",
                            &format!("{:+.2} dB", rendered.report.output_gain_db),
                        );
                        report_row(
                            ui,
                            "Repair residual RMS",
                            &format!("{:.1} dBFS", rendered.report.residual_rms_dbfs),
                        );
                    });
                if !rendered.report.warnings.is_empty() {
                    ui.add_space(8.0);
                    for warning in &rendered.report.warnings {
                        ui.label(RichText::new(warning).size(12.0).color(AMBER));
                    }
                }
            });
        } else {
            card().show(ui, |ui| {
                ui.label(RichText::new("A careful starting point").strong());
                ui.add_space(6.0);
                ui.label(RichText::new("Bypass gives you a transparent reference. Use high-band fusion for a demonstrated bandwidth gap, or full-band fusion for a separately generated repair candidate.").color(MUTED));
                ui.add_space(6.0);
                ui.label(RichText::new("A higher sample rate or more high-frequency energy does not by itself prove better sound.").size(12.0).color(AMBER));
            });
        }
        ui.add_space(12.0);
    }

    fn empty_state(&self, ui: &mut egui::Ui) {
        ui.add_space(20.0);
        card().show(ui, |ui| {
            ui.set_min_height(280.0);
            ui.vertical_centered(|ui| {
                ui.add_space(35.0);
                ui.label(RichText::new("AUDIO IN.  INFORMED CHANGES OUT.").size(19.0).strong().color(ACCENT));
                ui.add_space(16.0);
                ui.label("Drop an audio file here or choose Open source audio.");
                ui.add_space(10.0);
                ui.label(RichText::new("Your original stays untouched. Every export includes its processing settings.").color(MUTED));
                ui.add_space(18.0);
                ui.label(RichText::new("1  Inspect      2  Generate or import      3  Compare      4  Export").size(12.0).color(MUTED));
            });
        });
        ui.add_space(18.0);
        ui.label(RichText::new("Start from the service's highest-quality available export. An MP3 converted to WAV still contains the MP3's losses.").color(MUTED));
    }

    fn metrics(&self, ui: &mut egui::Ui) {
        let Some(original) = &self.original else {
            return;
        };
        let analysis = &original.analysis;
        ui.columns(4, |columns| {
            metric(
                &mut columns[0],
                "FORMAT",
                &format!("{:.1} kHz", f64::from(analysis.sample_rate) / 1_000.0),
                if analysis.channels == 2 {
                    "stereo input"
                } else {
                    "mono input"
                },
            );
            metric(
                &mut columns[1],
                "DURATION",
                &format_time(analysis.duration_seconds),
                &format!("{} frames", analysis.frames),
            );
            metric(
                &mut columns[2],
                "SAMPLE PEAK",
                &format!("{:.1} dBFS", analysis.peak_dbfs),
                "not a true-peak measurement",
            );
            metric(
                &mut columns[3],
                "RMS LEVEL",
                &format!("{:.1} dBFS", analysis.rms_dbfs),
                "not integrated LUFS",
            );
        });
    }

    fn diagnostics(&self, ui: &mut egui::Ui) {
        let Some(original) = &self.original else {
            return;
        };
        let input = &original.analysis;
        card().show(ui, |ui| {
            ui.label(RichText::new("Signal diagnostics").strong());
            ui.add_space(8.0);
            egui::Grid::new("diagnostics").num_columns(3).spacing([18.0, 8.0]).striped(true).show(ui, |ui| {
                ui.label(RichText::new("MEASUREMENT").size(10.0).color(MUTED));
                ui.label(RichText::new("ORIGINAL").size(10.0).color(ORIGINAL));
                ui.label(RichText::new("RESTORED").size(10.0).color(ACCENT));
                ui.end_row();
                let output = self.rendered.as_ref().map(|rendered| &rendered.report.output);
                diagnostic_row(ui, "Energy-bandwidth estimate", format!("{:.1} kHz", input.bandwidth_hz / 1000.0), output.map(|value| format!("{:.1} kHz", value.bandwidth_hz / 1000.0)));
                diagnostic_row(ui, "Near-full-scale samples", format!("{:.3}%", input.near_clip_percent), output.map(|value| format!("{:.3}%", value.near_clip_percent)));
                diagnostic_row(ui, "Stereo correlation", optional_number(input.stereo_correlation, 3), output.map(|value| optional_number(value.stereo_correlation, 3)));
                diagnostic_row(ui, "Side / mid energy", input.side_to_mid_db.map_or_else(|| "—".into(), |value| format!("{value:.1} dB")), output.map(|value| value.side_to_mid_db.map_or_else(|| "—".into(), |value| format!("{value:.1} dB"))));
                let dc = input.dc_offset.iter().copied().map(f64::abs).fold(0.0, f64::max);
                diagnostic_row(ui, "Largest channel DC offset", format!("{dc:.5}"), output.map(|value| format!("{:.5}", value.dc_offset.iter().copied().map(f64::abs).fold(0.0, f64::max))));
            });
            ui.add_space(9.0);
            ui.label(RichText::new("These describe the signal and the change. They are not a perceptual quality score.").size(11.0).color(MUTED));
        });
    }

    fn draw_waveform(&mut self, ui: &mut egui::Ui) {
        let (rectangle, response) = ui.allocate_exact_size(
            egui::vec2(ui.available_width(), 155.0),
            egui::Sense::click(),
        );
        let painter = ui.painter_at(rectangle);
        painter.rect_filled(rectangle, 6.0, BACKGROUND);
        let middle = rectangle.center().y;
        for fraction in [0.25_f32, 0.5, 0.75] {
            let y = rectangle.top() + fraction * rectangle.height();
            painter.line_segment(
                [
                    egui::pos2(rectangle.left(), y),
                    egui::pos2(rectangle.right(), y),
                ],
                Stroke::new(0.5_f32, BORDER),
            );
        }
        for number in 1..8 {
            let x = rectangle.left() + number as f32 / 8.0 * rectangle.width();
            painter.line_segment(
                [
                    egui::pos2(x, rectangle.top()),
                    egui::pos2(x, rectangle.bottom()),
                ],
                Stroke::new(0.5_f32, BORDER),
            );
        }
        let draw = |peaks: &[(f32, f32)], color: Color32, width: f32| {
            let denominator = peaks.len().saturating_sub(1).max(1) as f32;
            for (index, (low, high)) in peaks.iter().enumerate() {
                let x = rectangle.left() + index as f32 / denominator * rectangle.width();
                let top = middle - high.clamp(-1.2, 1.2) * rectangle.height() * 0.40;
                let bottom = middle - low.clamp(-1.2, 1.2) * rectangle.height() * 0.40;
                painter.line_segment(
                    [egui::pos2(x, top), egui::pos2(x, bottom)],
                    Stroke::new(width, color),
                );
            }
        };
        if let Some(original) = &self.original {
            draw(&original.waveform, ORIGINAL.gamma_multiply(0.65), 1.2);
        }
        if let Some(rendered) = &self.rendered {
            draw(&rendered.waveform, ACCENT.gamma_multiply(0.65), 0.8);
        }
        let duration = self
            .original
            .as_ref()
            .map_or(0.0, |loaded| loaded.audio.duration_seconds());
        let position = if self.player.is_playing() || self.player.is_paused() {
            self.player.position()
        } else {
            self.seek_seconds
        };
        let x = rectangle.left()
            + (position / duration.max(0.001)).clamp(0.0, 1.0) as f32 * rectangle.width();
        painter.line_segment(
            [
                egui::pos2(x, rectangle.top()),
                egui::pos2(x, rectangle.bottom()),
            ],
            Stroke::new(1.5_f32, TEXT),
        );
        if response.clicked() {
            if let Some(point) = response.interact_pointer_pos() {
                self.seek_seconds =
                    f64::from(((point.x - rectangle.left()) / rectangle.width()).clamp(0.0, 1.0))
                        * duration;
                if self.player.is_playing() {
                    self.play_at(self.seek_seconds);
                } else {
                    self.player.stop();
                }
            }
        }
        ui.horizontal(|ui| {
            ui.label(RichText::new("0:00").size(10.0).color(MUTED));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(format_time(duration)).size(10.0).color(MUTED));
            });
        });
    }

    fn transport(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        let playing = self.player.is_playing();
        if self.player.has_ended() {
            self.player.stop();
            self.seek_seconds = 0.0;
        }
        ui.horizontal_wrapped(|ui| {
            let available = self.audio_for(self.listen).is_some();
            if ui.add_enabled(available, egui::Button::new(RichText::new(if playing { "Pause" } else { "Play" }).color(if playing { TEXT } else { BACKGROUND })).min_size(egui::vec2(65.0, 32.0)).fill(if playing { CARD } else { ACCENT })).clicked() {
                if playing { self.player.pause(); }
                else if self.player.is_paused() { self.player.resume(); }
                else { self.play_at(self.seek_seconds); }
            }
            if ui.add_enabled(available, egui::Button::new("Stop").min_size(egui::vec2(55.0, 32.0))).clicked() { self.player.stop(); self.seek_seconds = 0.0; }
            ui.add_space(10.0);
            for source in [ListenSource::Original, ListenSource::Restored, ListenSource::Difference, ListenSource::Candidate] {
                if ui.add_enabled(self.audio_for(source).is_some(), egui::Button::new(source.label()).selected(source == self.listen)).clicked() { self.switch_source(source); }
            }
            ui.add_space(12.0);
            let changed_match = ui.checkbox(&mut self.preferences.level_match, "RMS match A / B").on_hover_text("Whole-track RMS matching with a common playback headroom gain. This is not LUFS loudness matching. Difference audition is not normalized.").changed();
            ui.label(RichText::new("Monitor").size(11.0).color(MUTED));
            let changed_volume = ui.add(egui::Slider::new(&mut self.preferences.volume, 0.0..=1.0).show_value(false).custom_formatter(|value, _| format!("{:.0}%", value * 100.0))).changed();
            if changed_match || changed_volume { self.player.set_gain(self.gain_for(self.listen)); }
        });
        ui.add_space(3.0);
        ui.horizontal(|ui| {
            let position = if self.player.is_playing() || self.player.is_paused() { self.player.position() } else { self.seek_seconds };
            let duration = self.original.as_ref().map_or(0.0, |original| original.audio.duration_seconds());
            ui.label(RichText::new(format!("{} / {}", format_time(position), format_time(duration))).monospace().color(MUTED));
            ui.add_space(12.0);
            ui.label(RichText::new(if self.listen == ListenSource::Difference { "Difference = exported result − original, including linked gain changes." } else { "Playback gain changes monitoring only. Export uses the recorded processing settings." }).size(11.0).color(MUTED));
        });
        ui.add_space(3.0);
    }
}

impl StudioApp {
    fn update_ui(&mut self, context: &egui::Context) {
        self.poll_jobs();
        if self.job.is_some() || self.player.is_playing() {
            context.request_repaint_after(Duration::from_millis(70));
        }
        if !context.wants_keyboard_input()
            && context.input(|input| input.key_pressed(egui::Key::Space))
        {
            if self.player.is_playing() {
                self.player.pause();
            } else if self.player.is_paused() {
                self.player.resume();
            } else {
                self.play_at(self.seek_seconds);
            }
        }
        if self.job.is_none() {
            if let Some(path) = context.input(|input| {
                input
                    .raw
                    .dropped_files
                    .first()
                    .and_then(|file| file.path.clone())
            }) {
                self.error = None;
                self.job = Some(jobs::import(context, path, LoadTarget::Original));
            }
        }
        egui::TopBottomPanel::top("header")
            .frame(
                egui::Frame::default()
                    .fill(PANEL)
                    .inner_margin(egui::Margin::symmetric(22, 8)),
            )
            .show(context, |ui| {
                self.header(ui);
            });
        egui::TopBottomPanel::bottom("transport")
            .frame(
                egui::Frame::default()
                    .fill(PANEL)
                    .inner_margin(egui::Margin::symmetric(18, 8)),
            )
            .show(context, |ui| {
                self.transport(ui);
            });
        egui::TopBottomPanel::bottom("status")
            .frame(
                egui::Frame::default()
                    .fill(BACKGROUND)
                    .inner_margin(egui::Margin::symmetric(18, 7)),
            )
            .show(context, |ui| {
                if let Some(job) = &self.job {
                    ui.horizontal(|ui| {
                        let cancelling = job.cancel.load(Ordering::Relaxed);
                        ui.spinner();
                        ui.add(
                            egui::ProgressBar::new(job.progress)
                                .desired_width(170.0)
                                .show_percentage(),
                        );
                        ui.add(
                            egui::Label::new(
                                RichText::new(if cancelling {
                                    "Cancelling… waiting for the active operation to stop."
                                } else {
                                    &job.message
                                })
                                .size(12.0)
                                .color(MUTED),
                            )
                            .truncate(),
                        );
                        if ui
                            .add_enabled(!cancelling, egui::Button::new("Cancel").small())
                            .clicked()
                        {
                            job.cancel.store(true, Ordering::Relaxed);
                        }
                    });
                } else {
                    ui.add(
                        egui::Label::new(RichText::new(&self.status).size(12.0).color(MUTED))
                            .truncate(),
                    );
                }
                if !self.task_log.is_empty() {
                    egui::CollapsingHeader::new("Task log").show(ui, |ui| {
                        if ui.small_button("Copy log").clicked() {
                            ui.ctx().copy_text(
                                self.task_log.iter().cloned().collect::<Vec<_>>().join("\n"),
                            );
                        }
                        egui::ScrollArea::vertical()
                            .id_salt("task-log")
                            .max_height(120.0)
                            .stick_to_bottom(true)
                            .show(ui, |ui| {
                                for line in &self.task_log {
                                    ui.label(
                                        RichText::new(line).monospace().size(10.0).color(MUTED),
                                    );
                                }
                            });
                    });
                }
            });
        if self.error.is_some() {
            let mut dismiss = false;
            egui::TopBottomPanel::top("error")
                .frame(
                    egui::Frame::default()
                        .fill(Color32::from_rgb(58, 34, 33))
                        .inner_margin(12),
                )
                .show(context, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("Task could not complete")
                                .strong()
                                .color(AMBER),
                        );
                        dismiss = ui.small_button("Dismiss").clicked();
                    });
                    egui::ScrollArea::vertical()
                        .id_salt("error-scroll")
                        .max_height(100.0)
                        .show(ui, |ui| {
                            ui.label(self.error.as_deref().unwrap_or_default());
                        });
                });
            if dismiss {
                self.error = None;
            }
        }
        egui::SidePanel::left("controls")
            .exact_width(300.0)
            .resizable(false)
            .frame(egui::Frame::default().fill(PANEL).inner_margin(16))
            .show(context, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("controls-scroll")
                    .animated(false)
                    .show(ui, |ui| {
                        self.sidebar(ui, context);
                    });
            });
        egui::CentralPanel::default()
            .frame(egui::Frame::default().fill(BACKGROUND).inner_margin(22))
            .show(context, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("main-scroll")
                    .show(ui, |ui| {
                        self.main_panel(ui);
                    });
            });
    }
}

impl eframe::App for StudioApp {
    fn update(&mut self, context: &egui::Context, _frame: &mut eframe::Frame) {
        self.update_ui(context);
    }

    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        eframe::set_value(storage, "sonora.preferences.v1", &self.preferences);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.job.take(); // Job::drop cancels work and kills our exact Python child.
        self.player.stop();
    }
}

fn apply_theme(context: &egui::Context) {
    let mut style = (*context.style()).clone();
    style.visuals = egui::Visuals::dark();
    style.visuals.panel_fill = PANEL;
    style.visuals.window_fill = PANEL;
    style.visuals.extreme_bg_color = BACKGROUND;
    style.visuals.faint_bg_color = CARD;
    style.visuals.override_text_color = Some(TEXT);
    style.visuals.selection.bg_fill = Color32::from_rgb(39, 94, 88);
    style.visuals.selection.stroke = Stroke::new(1.0_f32, ACCENT);
    style.visuals.widgets.inactive.bg_fill = CARD;
    style.visuals.widgets.inactive.weak_bg_fill = CARD;
    style.visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    style.visuals.widgets.hovered.bg_fill = Color32::from_rgb(39, 59, 71);
    style.visuals.widgets.active.bg_fill = Color32::from_rgb(38, 94, 85);
    style.visuals.hyperlink_color = ACCENT;
    style.spacing.item_spacing = egui::vec2(8.0, 7.0);
    style.spacing.button_padding = egui::vec2(10.0, 7.0);
    style.spacing.slider_width = 140.0;
    style
        .text_styles
        .insert(egui::TextStyle::Heading, egui::FontId::proportional(24.0));
    style
        .text_styles
        .insert(egui::TextStyle::Body, egui::FontId::proportional(13.0));
    style
        .text_styles
        .insert(egui::TextStyle::Button, egui::FontId::proportional(12.0));
    context.set_style(style);
}

fn card() -> egui::Frame {
    egui::Frame::default()
        .fill(CARD)
        .stroke(Stroke::new(1.0_f32, BORDER))
        .corner_radius(10)
        .inner_margin(13)
}

fn wide_button(label: &str, width: f32) -> egui::Button<'_> {
    egui::Button::new(label)
        .min_size(egui::vec2(width, 32.0))
        .corner_radius(6)
}

fn primary_button(label: &str, width: f32) -> egui::Button<'_> {
    egui::Button::new(RichText::new(label).strong().color(BACKGROUND))
        .min_size(egui::vec2(width, 34.0))
        .corner_radius(6)
        .fill(ACCENT)
}

fn section_label(ui: &mut egui::Ui, label: &str) {
    ui.label(RichText::new(label).size(10.0).strong().color(MUTED));
    ui.add_space(5.0);
}

fn pill(ui: &mut egui::Ui, label: &str, color: Color32) {
    egui::Frame::default()
        .fill(color.gamma_multiply(0.10))
        .stroke(Stroke::new(1.0_f32, color.gamma_multiply(0.45)))
        .corner_radius(5)
        .inner_margin(egui::Margin::symmetric(8, 4))
        .show(ui, |ui| {
            ui.label(RichText::new(label).size(10.0).strong().color(color));
        });
}

fn metric(ui: &mut egui::Ui, label: &str, value: &str, detail: &str) {
    card().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(RichText::new(label).size(10.0).color(MUTED));
        ui.add_space(4.0);
        ui.add(egui::Label::new(RichText::new(value).size(20.0).strong()).truncate());
        ui.add(egui::Label::new(RichText::new(detail).size(10.0).color(MUTED)).truncate());
    });
}

fn report_row(ui: &mut egui::Ui, label: &str, value: &str) {
    ui.label(RichText::new(label).color(MUTED));
    ui.label(RichText::new(value).monospace());
    ui.end_row();
}

fn diagnostic_row(ui: &mut egui::Ui, label: &str, input: String, output: Option<String>) {
    ui.label(RichText::new(label).size(12.0).color(MUTED));
    ui.label(RichText::new(input).size(12.0).monospace());
    ui.label(
        RichText::new(output.unwrap_or_else(|| "—".into()))
            .size(12.0)
            .monospace()
            .color(ACCENT),
    );
    ui.end_row();
}

fn optional_number(number: Option<f64>, decimals: usize) -> String {
    number.map_or_else(|| "—".into(), |value| format!("{value:.decimals$}"))
}

fn db_to_amplitude(db: f64) -> f32 {
    if db.is_finite() {
        10.0_f64.powf(db / 20.0) as f32
    } else {
        0.0
    }
}

fn format_time(seconds: f64) -> String {
    let seconds = if seconds.is_finite() {
        seconds.max(0.0) as u64
    } else {
        0
    };
    format!("{}:{:02}", seconds / 60, seconds % 60)
}

fn engine_label(engine: &str) -> &str {
    match engine {
        "mpascnet" => "MPASCNet · experimental repair",
        "apollo" => "Apollo · compression repair",
        "universr" => "UniverSR · bandwidth extension",
        "audiosr" => "AudioSR · bandwidth extension",
        other => other,
    }
}

fn backend_label(backend: &str) -> &str {
    match backend {
        "auto" => "Auto · detect available device",
        "cpu" => "CPU",
        "rocm" => "AMD Radeon · ROCm",
        "cuda" => "NVIDIA · CUDA",
        "mps" => "Apple · MPS",
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct MemoryStorage(std::collections::HashMap<String, String>);

    impl eframe::Storage for MemoryStorage {
        fn get_string(&self, key: &str) -> Option<String> {
            self.0.get(key).cloned()
        }
        fn set_string(&mut self, key: &str, value: String) {
            self.0.insert(key.to_owned(), value);
        }
        fn flush(&mut self) {}
    }

    #[test]
    fn saved_unsupported_audiosr_steps_are_explicitly_rejected_before_launch() {
        let preferences = Preferences {
            worker: WorkerSettings {
                engine: "audiosr".into(),
                steps: 49,
                ..Default::default()
            },
            custom_environment: true,
            ..Default::default()
        };
        let mut storage = MemoryStorage::default();
        eframe::set_value(&mut storage, "sonora.preferences.v1", &preferences);
        let context = egui::Context::default();
        let mut app = StudioApp::from_context(&context, Some(&storage), true);
        assert_eq!(app.preferences.worker.steps, 49);
        for unsupported in [0, 3, 9, 49, 99, 101, 201] {
            app.preferences.worker.steps = unsupported;
            app.start_inference(&context);
            assert!(
                app.job.is_none(),
                "Unsupported DDIM counts must never launch a worker"
            );
            assert!(app.error.as_ref().unwrap().contains("DDIM steps"));
            assert_eq!(app.preferences.worker.steps, unsupported);
        }
        for steps in AUDIOSR_DDIM_STEPS {
            app.preferences.worker.steps = steps;
            assert!(inference_step_error(&app.preferences.worker).is_none());
        }
        app.preferences.worker.engine = "universr".into();
        app.preferences.worker.steps = 49;
        assert!(inference_step_error(&app.preferences.worker).is_none());
    }

    #[test]
    fn existing_fusion_cutoff_is_preserved_but_invalid_sr_inference_is_blocked() {
        let context = egui::Context::default();
        let mut app = StudioApp::from_context(&context, None, true);
        for (engine, cutoff) in [
            ("audiosr", 1_000.0),
            ("audiosr", 20_000.0),
            ("universr", 2_000.0),
            ("universr", 10_000.0),
            ("universr", 20_000.0),
        ] {
            app.preferences.worker.engine = engine.into();
            app.preferences.worker.steps = 50;
            app.options.cutoff_hz = cutoff;
            app.start_inference(&context);
            assert!(
                app.job.is_none(),
                "Unsupported cutoffs must not launch a worker"
            );
            assert!(app.error.as_ref().unwrap().contains("bandwidth boundary"));
            assert_eq!(app.options.cutoff_hz, cutoff);
            // Exercise the actual editor: DragValue normally clamps an
            // existing value even when the user has not interacted with it.
            let _ = context.run(egui::RawInput::default(), |context| {
                egui::CentralPanel::default().show(context, |ui| {
                    assert!(!sr_cutoff_control(ui, engine, &mut app.options.cutoff_hz));
                });
            });
            assert_eq!(app.options.cutoff_hz, cutoff);
        }
        for cutoff in [2_000.0, 7_500.0, 16_000.0] {
            assert!(inference_cutoff_error("audiosr", cutoff).is_none());
        }
        for cutoff in UNIVERSR_CUTOFFS_HZ {
            assert!(inference_cutoff_error("universr", cutoff).is_none());
        }
        for engine in ["audiosr", "universr"] {
            for cutoff in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                assert!(inference_cutoff_error(engine, cutoff).is_some());
            }
        }
        assert!(inference_cutoff_error("apollo", 20_000.0).is_none());
        assert!(inference_cutoff_error("mpascnet", 20_000.0).is_none());
    }

    #[test]
    fn saved_environment_restores_paths_and_cannot_leak_to_another_engine() {
        let temporary = tempfile::tempdir().unwrap();
        let python = temporary.path().join("python");
        std::fs::write(&python, b"fixture; never executed").unwrap();
        let record = EnvironmentRecord::from_result(serde_json::json!({
            "engine":"apollo", "requested_backend":"rocm", "backend":"rocm", "device":"cuda",
            "python":python, "environment":temporary.path(), "model_dir":temporary.path().join("models"),
            "verified":true, "ready":true,
            "diagnostics":{"gpu_name":"AMD Radeon fixture", "optional":null, "kernel_probe":{"passed":true}}
        })).unwrap();
        let mut preferences = Preferences {
            runtime_backend: "rocm".into(),
            ..Default::default()
        };
        runtime::remember(&mut preferences.environments, record);
        let mut storage = MemoryStorage::default();
        eframe::set_value(&mut storage, "sonora.preferences.v1", &preferences);
        let _: Preferences = eframe::get_value(&storage, "sonora.preferences.v1")
            .expect("Environment diagnostics must survive native preference serialization");
        let context = egui::Context::default();
        let mut app = StudioApp::from_context(&context, Some(&storage), false);
        assert_eq!(app.preferences.worker.python, python.to_string_lossy());
        assert_eq!(app.preferences.worker.device, "rocm");
        assert!(app.selected_environment().unwrap().verified);
        assert!(app.selected_environment().unwrap().ready);
        app.invalidate_environment_check();
        assert!(!app.selected_environment().unwrap().verified);
        assert!(!app.selected_environment().unwrap().ready);

        for cancel in [false, true] {
            app = StudioApp::from_context(&context, Some(&storage), false);
            app.preferences.custom_environment = true;
            app.preferences.worker.worker = temporary
                .path()
                .join("missing-package/engines/worker.py")
                .to_string_lossy()
                .into_owned();
            // The real manager rejects this missing setup script before any
            // runtime download or write. Both outcomes must retain invalidation.
            app.install_environment(&context);
            assert!(!app.preferences.custom_environment);
            assert!(!app.selected_environment().unwrap().verified);
            assert!(!app.selected_environment().unwrap().ready);
            if cancel {
                app.job
                    .as_ref()
                    .unwrap()
                    .cancel
                    .store(true, Ordering::Relaxed);
            }
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while app.job.is_some() && std::time::Instant::now() < deadline {
                app.poll_jobs();
                std::thread::sleep(Duration::from_millis(5));
            }
            assert!(app.job.is_none());
            assert!(app.error.is_some() || app.status.contains("cancelled"));
            assert!(!app.selected_environment().unwrap().verified);
            assert!(!app.selected_environment().unwrap().ready);
        }

        std::fs::write(
            temporary.path().join(".sonora-environment.pending.json"),
            b"{\"schema_version\":1}",
        )
        .unwrap();
        // The stored preferences still contain the previous success. Loading
        // them must not override a pending repair's unverified state.
        app = StudioApp::from_context(&context, Some(&storage), false);
        assert_eq!(app.preferences.worker.python, python.to_string_lossy());
        assert!(!app.selected_environment().unwrap().verified);
        assert!(!app.selected_environment().unwrap().ready);
        app.preferences.worker.engine = "audiosr".into();
        app.sync_environment();
        assert!(
            app.preferences.worker.python.is_empty(),
            "Switching engine must not retain another model's Python"
        );
    }

    #[test]
    fn native_layout_builds_at_supported_window_sizes() {
        let context = egui::Context::default();
        let mut app = StudioApp::from_context(&context, None, true);
        assert!(app.original.is_some());
        app.show_engine_setup();
        for [width, height] in [[1220.0_f32, 840.0_f32], [900.0_f32, 660.0_f32]] {
            let output = context.run(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(width, height),
                    )),
                    ..Default::default()
                },
                |context| app.update_ui(context),
            );
            assert!(
                !output.shapes.is_empty(),
                "Native UI emitted no drawing primitives"
            );
            assert!(
                app.error.is_none(),
                "Opening the synthetic source should not require a GPU model or audio device"
            );
        }
    }

    #[test]
    fn engine_setup_is_visible_by_the_second_frame() {
        fn visible_text(shape: &egui::Shape, clip: egui::Rect, expected: &str) -> bool {
            match shape {
                egui::Shape::Text(text) => {
                    text.galley.job.text == expected
                        && clip.contains_rect(text.visual_bounding_rect())
                }
                egui::Shape::Vec(shapes) => shapes
                    .iter()
                    .any(|shape| visible_text(shape, clip, expected)),
                _ => false,
            }
        }

        for [width, height] in [[1220.0_f32, 840.0_f32], [900.0_f32, 660.0_f32]] {
            let context = egui::Context::default();
            // eframe captures at cumulative_pass_nr == 2. Keep layout retries
            // from silently advancing this assertion to a later render pass.
            context.options_mut(|options| options.max_passes = 1.try_into().unwrap());
            let mut app = StudioApp::from_context(&context, None, true);
            app.show_engine_setup();
            let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width, height));
            for frame in 0..2 {
                let output = context.run(
                    egui::RawInput {
                        screen_rect: Some(screen),
                        time: Some(f64::from(frame) / 60.0),
                        ..Default::default()
                    },
                    |context| app.update_ui(context),
                );
                if frame == 1 {
                    for label in ["Compute backend", "Install / Repair"] {
                        assert!(
                            output.shapes.iter().any(|clipped| visible_text(
                                &clipped.shape,
                                clipped.clip_rect.intersect(screen),
                                label,
                            )),
                            "{label} must be visibly rendered by the screenshot frame at {width}x{height}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn silent_or_invalid_display_values_do_not_produce_infinities() {
        assert_eq!(db_to_amplitude(f64::NEG_INFINITY), 0.0);
        assert_eq!(db_to_amplitude(f64::NAN), 0.0);
        assert_eq!(format_time(f64::NAN), "0:00");
        assert_eq!(format_time(125.3), "2:05");
    }
}
