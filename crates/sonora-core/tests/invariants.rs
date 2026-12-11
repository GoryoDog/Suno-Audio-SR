use sonora_core::*;
use std::sync::atomic::AtomicBool;

fn signal(seconds: f32, stereo: bool) -> AudioBuffer {
    let frames = (48000.0 * seconds) as usize;
    let mut samples = Vec::new();
    for i in 0..frames {
        let t = i as f32 / 48000.0;
        let mid = 0.16 * (std::f32::consts::TAU * 997.0 * t).sin()
            + 0.05 * (std::f32::consts::TAU * 227.0 * t).sin();
        let side = 0.035 * (std::f32::consts::TAU * 1837.0 * t).sin();
        if stereo {
            samples.extend([mid + side, mid - side]);
        } else {
            samples.push(mid);
        }
    }
    AudioBuffer {
        sample_rate: 48000,
        channels: if stereo { 2 } else { 1 },
        samples,
    }
}

fn process_with(
    a: &AudioBuffer,
    b: Option<&AudioBuffer>,
    options: RestoreOptions,
) -> ProcessResult {
    process(a, b, &options, &AtomicBool::new(false), |_| {}).unwrap()
}

#[test]
fn bypass_is_exact_even_above_ceiling() {
    let mut a = signal(0.2, true);
    a.samples[0] = 1.2;
    let result = process_with(&a, None, RestoreOptions::default());
    assert_eq!(result.audio.samples, a.samples);
    assert_eq!(result.audio.sample_rate, a.sample_rate);
    assert_eq!(result.report.output_gain_db, 0.0);
}

#[test]
fn invalid_and_cancelled_jobs_never_produce_audio() {
    let a = signal(0.1, false);
    assert!(process(
        &a,
        None,
        &RestoreOptions::default(),
        &AtomicBool::new(true),
        |_| {}
    )
    .is_err());
    for strength in [f32::NAN, f32::INFINITY, -0.1, 1.01] {
        let options = RestoreOptions {
            strength,
            ..Default::default()
        };
        assert!(process(&a, None, &options, &AtomicBool::new(false), |_| {}).is_err());
    }
    let mut bad = a;
    bad.samples[0] = f32::NAN;
    assert!(analyze(&bad).is_err());
}

#[test]
fn high_band_keeps_side_and_protects_low_band() {
    let a = signal(0.5, true);
    let mut b = AudioBuffer {
        sample_rate: 48000,
        channels: 1,
        samples: a
            .samples
            .as_chunks::<2>()
            .0
            .iter()
            .map(|x| (x[0] + x[1]) * 0.5)
            .collect(),
    };
    for (i, x) in b.samples.iter_mut().enumerate() {
        *x += 0.03 * (std::f32::consts::TAU * 17000.0 * i as f32 / 48000.0).sin();
    }
    let options = RestoreOptions {
        mode: RestoreMode::HighBand,
        strength: 1.0,
        max_residual_db: -6.0,
        ..Default::default()
    };
    let result = process_with(&a, Some(&b), options);
    assert_eq!(result.audio.frames(), a.frames());
    let mut low_leak = 0.0_f64;
    let mut delta_energy = 0.0_f64;
    for (i, (o, x)) in result
        .audio
        .samples
        .as_chunks::<2>()
        .0
        .iter()
        .zip(a.samples.as_chunks::<2>().0.iter())
        .enumerate()
    {
        assert!(((o[0] - o[1]) - (x[0] - x[1])).abs() < 6e-8);
        let delta = (o[0] - x[0]) as f64;
        delta_energy += delta * delta;
        low_leak += delta * (std::f64::consts::TAU * 997.0 * i as f64 / 48000.0).sin();
    }
    assert!(delta_energy > 0.01, "No high-band extension was added");
    assert!(
        2.0 * low_leak.abs() / (a.frames() as f64) < 1e-5,
        "Protected band changed"
    );
}

#[test]
fn silence_cannot_be_filled_with_generated_noise() {
    let a = AudioBuffer {
        sample_rate: 48000,
        channels: 2,
        samples: vec![0.0; 24000],
    };
    let b = AudioBuffer {
        sample_rate: 48000,
        channels: 1,
        samples: vec![0.2; 12000],
    };
    for mode in [RestoreMode::HighBand, RestoreMode::FullBand] {
        let result = process_with(
            &a,
            Some(&b),
            RestoreOptions {
                mode,
                ..Default::default()
            },
        );
        assert!(result.audio.samples.iter().all(|&x| x == 0.0));
    }
}

#[test]
fn fullband_mono_candidate_preserves_existing_side() {
    let a = signal(0.25, true);
    let mut b = AudioBuffer {
        sample_rate: 48000,
        channels: 1,
        samples: a
            .samples
            .as_chunks::<2>()
            .0
            .iter()
            .map(|x| (x[0] + x[1]) * 0.5)
            .collect(),
    };
    for (i, x) in b.samples.iter_mut().enumerate() {
        *x += 0.02 * (std::f32::consts::TAU * 6000.0 * i as f32 / 48000.0).sin();
    }
    let out = process_with(
        &a,
        Some(&b),
        RestoreOptions {
            mode: RestoreMode::FullBand,
            ..Default::default()
        },
    );
    for (x, y) in a
        .samples
        .as_chunks::<2>()
        .0
        .iter()
        .zip(out.audio.samples.as_chunks::<2>().0.iter())
    {
        assert!(((x[0] - x[1]) - (y[0] - y[1])).abs() < 6e-8);
    }
}

#[test]
fn linked_ceiling_and_dc_cleanup_do_not_clip() {
    let mut a = signal(0.2, true);
    for frame in a.samples.as_chunks_mut::<2>().0.iter_mut() {
        frame[0] = frame[0] * 8.0 + 0.1;
        frame[1] = frame[1] * 8.0 - 0.1;
    }
    let out = process_with(
        &a,
        None,
        RestoreOptions {
            mode: RestoreMode::Cleanup,
            remove_dc: true,
            ceiling_dbfs: -3.0,
            ..Default::default()
        },
    );
    assert!(out.report.output.dc_offset.iter().all(|v| v.abs() < 1e-6));
    assert!(out.report.output.peak_dbfs <= -3.0 + 1e-5);
    assert!(out.report.output_gain_db < 0.0);
}

#[test]
fn wav_roundtrip_and_no_clobber() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("日本語.wav");
    let a = signal(0.02, true);
    write_wav(&path, &a).unwrap();
    let b = read_audio(&path).unwrap();
    assert_eq!(a.samples, b.samples);
    assert_eq!(a.sample_rate, b.sample_rate);
    assert!(write_wav(&path, &a).is_err());
}

#[test]
fn mismatched_candidate_is_rejected() {
    let a = signal(0.25, true);
    let b = signal(0.6, true);
    let options = RestoreOptions {
        mode: RestoreMode::HighBand,
        ..Default::default()
    };
    assert!(process(&a, Some(&b), &options, &AtomicBool::new(false), |_| {}).is_err());
}

#[test]
fn resampling_preserves_duration_and_constant_stereo() {
    let a = AudioBuffer {
        sample_rate: 44100,
        channels: 2,
        samples: [0.1, -0.1].repeat(4410),
    };
    let b = resample(&a, 48000).unwrap();
    assert_eq!(b.frames(), 4800);
    for frame in b.samples.as_chunks::<2>().0.iter() {
        assert!((frame[0] - 0.1).abs() < 1e-6);
        assert_eq!(frame[0], -frame[1]);
    }
}

#[test]
fn resampling_rejects_aliasing_on_downsample() {
    let a = AudioBuffer {
        sample_rate: 48000,
        channels: 1,
        samples: (0..4800)
            .map(|i| 0.3 * (std::f32::consts::TAU * 18000.0 * i as f32 / 48000.0).sin())
            .collect(),
    };
    let b = resample(&a, 16000).unwrap();
    let energy = b.samples[64..b.samples.len() - 64]
        .iter()
        .map(|x| (*x as f64).powi(2))
        .sum::<f64>()
        / (b.frames() - 128) as f64;
    assert!(
        energy.sqrt() < 0.001,
        "Aliased high-frequency energy is too large"
    );
}

#[test]
fn analysis_uses_channel_power_not_cancelling_mono_sum() {
    let mut a = signal(0.2, true);
    for frame in a.samples.as_chunks_mut::<2>().0.iter_mut() {
        frame[1] = -frame[0];
    }
    let report = analyze(&a).unwrap();
    assert!(report.bandwidth_hz > 800.0);
    assert!(report.stereo_correlation.unwrap() < -0.999);
    assert!(serde_json::to_string(&report).is_ok());
}

#[test]
fn zero_strength_is_identity_below_ceiling() {
    let a = signal(0.25, true);
    let out = process_with(
        &a,
        Some(&a),
        RestoreOptions {
            mode: RestoreMode::FullBand,
            strength: 0.0,
            ..Default::default()
        },
    );
    assert_eq!(out.audio.samples, a.samples);
}

#[test]
fn shared_dc_does_not_make_unrelated_candidates_match() {
    let mut a = signal(0.4, false);
    let mut b = a.clone();
    for (i, (x, y)) in a.samples.iter_mut().zip(&mut b.samples).enumerate() {
        let t = i as f32 / 48000.0;
        *x = 0.4 + 0.02 * (std::f32::consts::TAU * 997.0 * t).sin();
        *y = 0.4 + 0.02 * (std::f32::consts::TAU * 1234.0 * t).sin();
    }
    let options = RestoreOptions {
        mode: RestoreMode::FullBand,
        ..Default::default()
    };
    let error = process(&a, Some(&b), &options, &AtomicBool::new(false), |_| {})
        .err()
        .unwrap();
    assert!(error.to_string().contains("does not reliably match"));
}

#[test]
fn one_shared_delay_and_gain_are_recovered() {
    let mut a = signal(0.3, true);
    let mut random = 0x12345678_u32;
    for frame in a.samples.as_chunks_mut::<2>().0 {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        let noise = (random as f32 / u32::MAX as f32 - 0.5) * 0.2;
        frame[0] += noise;
        frame[1] += noise;
    }
    let mut b = a.clone();
    b.samples.fill(0.0);
    let delay = 137;
    for frame in delay..a.frames() {
        for ch in 0..2 {
            b.samples[frame * 2 + ch] = a.samples[(frame - delay) * 2 + ch] * 0.5;
        }
    }
    let out = process_with(
        &a,
        Some(&b),
        RestoreOptions {
            mode: RestoreMode::FullBand,
            ..Default::default()
        },
    );
    assert_eq!(out.report.alignment_samples, delay as i32);
    assert!((out.report.candidate_gain_db - 6.0206).abs() < 0.03);
}

#[test]
fn exact_mono_mid_candidate_matches_side_dominated_stereo() {
    for mid_amplitude in [0.001, 0.0] {
        let mut original = signal(0.25, true);
        for (i, frame) in original
            .samples
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .enumerate()
        {
            let t = i as f32 / original.sample_rate as f32;
            let mid = mid_amplitude * (std::f32::consts::TAU * 997.0 * t).sin();
            let side = 0.1 * (std::f32::consts::TAU * 1733.0 * t).sin();
            *frame = [mid + side, mid - side];
        }
        let candidate = AudioBuffer {
            sample_rate: original.sample_rate,
            channels: 1,
            samples: original
                .samples
                .as_chunks::<2>()
                .0
                .iter()
                .map(|f| (f[0] + f[1]) * 0.5)
                .collect(),
        };
        for mode in [RestoreMode::FullBand, RestoreMode::HighBand] {
            let result = process_with(
                &original,
                Some(&candidate),
                RestoreOptions {
                    mode,
                    ..Default::default()
                },
            );
            assert_eq!(result.audio.samples, original.samples);
            assert_eq!(result.report.alignment_samples, 0);
            assert_eq!(result.report.candidate_gain_db, 0.0);
        }
    }
}

#[test]
fn side_only_stereo_rejects_invented_mono_mid() {
    let mut original = signal(0.25, true);
    for frame in original.samples.as_chunks_mut::<2>().0 {
        frame[1] = -frame[0];
    }
    let candidate = signal(0.25, false);
    let error = process(
        &original,
        Some(&candidate),
        &RestoreOptions {
            mode: RestoreMode::FullBand,
            ..Default::default()
        },
        &AtomicBool::new(false),
        |_| {},
    )
    .err()
    .unwrap();
    assert!(error.to_string().contains("does not reliably match"));
}

#[test]
fn identical_dc_only_candidate_is_a_valid_identity() {
    let original = AudioBuffer {
        sample_rate: 48000,
        channels: 1,
        samples: vec![0.1; 4000],
    };
    let result = process_with(
        &original,
        Some(&original),
        RestoreOptions {
            mode: RestoreMode::FullBand,
            ..Default::default()
        },
    );
    assert_eq!(result.audio.samples, original.samples);
}

#[test]
fn truncated_wav_is_rejected_instead_of_becoming_shorter_audio() {
    let temp = tempfile::tempdir().unwrap();
    let original = temp.path().join("complete.wav");
    let truncated = temp.path().join("truncated.wav");
    let audio = signal(0.5, true);
    write_wav(&original, &audio).unwrap();
    let mut bytes = std::fs::read(&original).unwrap();
    bytes.truncate(bytes.len() - 4000);
    std::fs::write(&truncated, bytes).unwrap();
    let error = read_audio(&truncated).unwrap_err();
    assert!(error.to_string().contains("truncated"));
    assert_eq!(read_audio(&original).unwrap().frames(), audio.frames());
}

#[test]
fn large_downsampling_ratios_preserve_passband_and_reject_aliases() {
    for source_rate in [96_000, 192_000, 384_000] {
        for frequency in [1_000.0_f64, 6_000.0] {
            let original = AudioBuffer {
                sample_rate: source_rate,
                channels: 1,
                samples: (0..source_rate / 4)
                    .map(|i| {
                        (0.3 * (std::f64::consts::TAU * frequency * i as f64 / source_rate as f64)
                            .sin()) as f32
                    })
                    .collect(),
            };
            let result = resample(&original, 8_000).unwrap();
            assert_eq!(result.frames(), 2_000);
            // Exclude boundary extension; measure the settled filter response.
            let kept = &result.samples[256..result.frames() - 256];
            let measured =
                (kept.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / kept.len() as f64).sqrt();
            if frequency < 4_000.0 {
                assert!(
                    (measured - 0.3 / 2.0_f64.sqrt()).abs() < 1e-4,
                    "Passband gain changed at {source_rate} Hz: {measured}"
                );
            } else {
                assert!(
                    measured < 1e-4,
                    "Out-of-band tone aliased at {source_rate} Hz: {measured}"
                );
            }
        }
    }
}

#[test]
fn resampling_short_inputs_retains_duration_dc_and_channel_linking() {
    for (frames, source_rate, target_rate, expected_frames) in [
        (1, 384_000, 8_000, 1),
        (3, 44_100, 16_000, 1),
        (17, 192_000, 44_100, 4),
        (31, 44_100, 48_000, 34),
        (7, 8_000, 384_000, 336),
        (11, 48_000, 48_000, 11),
    ] {
        let original = AudioBuffer {
            sample_rate: source_rate,
            channels: 2,
            samples: [0.15, -0.15].repeat(frames),
        };
        let result = resample(&original, target_rate).unwrap();
        assert_eq!(result.frames(), expected_frames);
        assert_eq!(result.sample_rate, target_rate);
        for frame in result.samples.as_chunks::<2>().0 {
            assert!((frame[0] - 0.15).abs() < 1e-6);
            assert_eq!(frame[0], -frame[1]);
        }
    }
    let empty = AudioBuffer {
        sample_rate: 48_000,
        channels: 1,
        samples: vec![],
    };
    assert!(resample(&empty, 8_000).is_err());
    let large = AudioBuffer {
        sample_rate: 8_000,
        channels: 1,
        samples: vec![0.0; 1_100_000],
    };
    let error = resample(&large, 384_000).unwrap_err();
    assert!(error.to_string().contains("memory budget"));
}

#[test]
fn analysis_does_not_count_dc_window_leakage_as_audio_bandwidth() {
    let dc_only = AudioBuffer {
        sample_rate: 48_000,
        channels: 2,
        samples: [0.4, -0.2].repeat(10_000),
    };
    let dc_report = analyze(&dc_only).unwrap();
    assert_eq!(dc_report.bandwidth_hz, 0.0);
    assert_eq!(dc_report.spectral_centroid_hz, 0.0);
    // Removing DC for the spectrum must leave the reported DC and PCM intact.
    assert!((dc_report.dc_offset[0] - 0.4).abs() < 1e-7);
    let tone = AudioBuffer {
        sample_rate: 48_000,
        channels: 1,
        samples: (0..10_000)
            .map(|i| (0.01 * (std::f64::consts::TAU * 997.0 * i as f64 / 48_000.0).sin()) as f32)
            .collect(),
    };
    let mut biased = tone.clone();
    for sample in &mut biased.samples {
        *sample += 0.4;
    }
    let clean = analyze(&tone).unwrap();
    let offset = analyze(&biased).unwrap();
    assert!(offset.bandwidth_hz > 900.0);
    assert!((clean.bandwidth_hz - offset.bandwidth_hz).abs() < 12.0);
    assert!((clean.spectral_centroid_hz - offset.spectral_centroid_hz).abs() < 1.0);
}
