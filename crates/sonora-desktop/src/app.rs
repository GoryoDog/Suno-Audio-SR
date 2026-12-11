use crate::jobs::{self, Job, JobEvent, LoadTarget, LoadedAudio, Rendered, WorkerSettings};
use crate::playback::{ListenSource, Player};
use eframe::egui::{self, Color32, RichText, Stroke};
use serde::{Deserialize, Serialize};
use sonora_core::{AudioBuffer, RestoreMode, RestoreOptions};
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

#[derive(Serialize, Deserialize)]
#[serde(default)]
struct Preferences {
    worker: WorkerSettings,
    volume: f32,
    level_match: bool,
}

impl Default for Preferences {
    fn default() -> Self {
        Self {
            worker: WorkerSettings::default(),
            volume: 0.65,
            level_match: true,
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
        };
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
                    self.status = format!("{} candidate ready. AI output is provisional; render and audition before exporting.", self.preferences.worker.engine);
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
                    let summary = format!("Model files: {}. Python dependencies: {}. This checks availability, not inference quality.", if files { "present" } else { "missing" }, if dependencies { "present" } else { "missing" });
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
                JobEvent::Error(error) => self.error = Some(error),
                JobEvent::Cancelled => {
                    self.status = "Task cancelled. The original file is unchanged.".into()
                }
            }
            self.job = None;
            break;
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

    fn header(&self, ui: &mut egui::Ui) {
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
        card().show(ui, |ui| {
            ui.add_enabled_ui(!busy, |ui| {
                let before_engine = self.preferences.worker.engine.clone();
                egui::ComboBox::from_id_salt("engine").width(ui.available_width() - 12.0)
                    .selected_text(engine_label(&self.preferences.worker.engine)).show_ui(ui, |ui| {
                        for engine in ["apollo", "mpascnet", "universr", "audiosr"] {
                            ui.selectable_value(&mut self.preferences.worker.engine, engine.to_owned(), engine_label(engine));
                        }
                    });
                if before_engine != self.preferences.worker.engine {
                    self.preferences.worker.steps = if self.preferences.worker.engine == "audiosr" { 50 } else { 4 };
                }
                let bwe = matches!(self.preferences.worker.engine.as_str(), "audiosr" | "universr");
                if self.preferences.worker.engine == "mpascnet" {
                    ui.label(RichText::new("Experimental: timing can vary between chunks; global alignment may not correct it. Start with Apollo.").size(11.0).color(AMBER));
                }
                ui.label(RichText::new(if bwe { "Bandwidth-extension candidate. Use only when high frequencies are missing." } else { "Compression-restoration candidate. Transfer to generated music requires listening." }).size(11.0).color(MUTED));
                ui.add_space(5.0);
                ui.horizontal(|ui| {
                    ui.label("Device");
                    egui::ComboBox::from_id_salt("device").width(135.0).selected_text(&self.preferences.worker.device).show_ui(ui, |ui| {
                        for device in ["cpu", "cuda", "mps"] { ui.selectable_value(&mut self.preferences.worker.device, device.to_owned(), device); }
                    });
                });
                if cfg!(windows) {
                    ui.label(RichText::new("CPU works without CUDA. AMD acceleration is not assumed.").size(11.0).color(MUTED));
                }
                egui::CollapsingHeader::new("Engine environment").show(ui, |ui| {
                    ui.label(RichText::new("Python executable").size(11.0).color(MUTED));
                    ui.add(egui::TextEdit::singleline(&mut self.preferences.worker.python).desired_width(f32::INFINITY));
                    ui.label(RichText::new("Worker script").size(11.0).color(MUTED));
                    ui.add(egui::TextEdit::singleline(&mut self.preferences.worker.worker).desired_width(f32::INFINITY));
                    if ui.small_button("Locate worker.py").clicked() {
                        if let Some(path) = rfd::FileDialog::new().add_filter("Python", &["py"]).pick_file() { self.preferences.worker.worker = path.to_string_lossy().into_owned(); }
                    }
                    ui.label(RichText::new("Model directory (optional)").size(11.0).color(MUTED));
                    ui.add(egui::TextEdit::singleline(&mut self.preferences.worker.model_dir).desired_width(f32::INFINITY));
                    if ui.small_button("Choose model directory").clicked() {
                        if let Some(path) = rfd::FileDialog::new().pick_folder() { self.preferences.worker.model_dir = path.to_string_lossy().into_owned(); }
                    }
                    ui.horizontal(|ui| {
                        ui.label("Seed");
                        ui.add(egui::DragValue::new(&mut self.preferences.worker.seed).range(0..=i32::MAX as u64));
                    });
                    if bwe {
                        ui.horizontal(|ui| {
                            ui.label("Inference steps");
                            ui.add(egui::DragValue::new(&mut self.preferences.worker.steps).range(1..=200));
                        });
                        ui.label(RichText::new("Input bandwidth boundary (Hz)").size(11.0).color(MUTED));
                        self.dirty |= ui.add(egui::DragValue::new(&mut self.options.cutoff_hz).range(2_000.0..=20_000.0).speed(100.0)).changed();
                    }
                });
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui.button("Check engine").clicked() {
                        self.error = None;
                        self.job = Some(jobs::check_engine(context, self.preferences.worker.clone()));
                    }
                    if ui.button("Download model").on_hover_text("Downloads the selected model's pinned source and weights. This can use several gigabytes and does not install Python packages.").clicked() {
                        self.error = None;
                        self.job = Some(jobs::prepare_model(context, self.preferences.worker.clone()));
                    }
                });
                if let Some((engine, summary)) = &self.engine_status {
                    if engine == &self.preferences.worker.engine { ui.label(RichText::new(summary).size(11.0).color(MUTED)); }
                }
                ui.add_space(5.0);
                if ui.add_enabled(self.original.is_some(), wide_button("Generate AI candidate", ui.available_width())).clicked() { self.start_inference(context); }
                ui.label(RichText::new("Needs a prepared local Python environment and model. Inference does not upload your track.").size(11.0).color(MUTED));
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
                        ui.spinner();
                        ui.add(
                            egui::ProgressBar::new(job.progress)
                                .desired_width(170.0)
                                .show_percentage(),
                        );
                        ui.add(
                            egui::Label::new(RichText::new(&job.message).size(12.0).color(MUTED))
                                .truncate(),
                        );
                        if ui.small_button("Cancel").clicked() {
                            job.cancel.store(true, Ordering::Relaxed);
                        }
                    });
                } else {
                    ui.add(
                        egui::Label::new(RichText::new(&self.status).size(12.0).color(MUTED))
                            .truncate(),
                    );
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_layout_builds_at_supported_window_sizes() {
        let context = egui::Context::default();
        let mut app = StudioApp::from_context(&context, None, true);
        assert!(app.original.is_some());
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
    fn silent_or_invalid_display_values_do_not_produce_infinities() {
        assert_eq!(db_to_amplitude(f64::NEG_INFINITY), 0.0);
        assert_eq!(db_to_amplitude(f64::NAN), 0.0);
        assert_eq!(format_time(f64::NAN), "0:00");
        assert_eq!(format_time(125.3), "2:05");
    }
}
