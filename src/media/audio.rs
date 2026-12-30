use std::f64::consts::PI;
use std::path::Path;

use crate::error::{Error, Result};

/// Preprocessed audio mel spectrogram ready for `Gemma4AudioModel`.
#[derive(Debug, Clone)]
pub struct ProcessedAudio {
    /// Flattened `[num_frames, num_mel_bins]` (128 mel bins).
    pub input_features: Vec<f32>,
    /// `[num_frames]` where `true` = valid frame, `false` = padding.
    pub input_features_mask: Vec<bool>,
    pub num_frames: usize,
    pub num_mel_bins: usize,
    /// Number of valid soft tokens emitted by the audio tower after 4x subsampling.
    pub num_soft_tokens: usize,
}

// ============================================================================
// WAV Audio Loader & Gemma 4 Audio Feature Extractor
// ============================================================================

/// Decode a WAV file (PCM 16-bit, 8-bit, or IEEE float 32-bit) to mono f32 samples at 16 kHz.
pub fn load_wav_16khz(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)?;
    decode_wav_16khz(&bytes)
}

pub fn decode_wav_16khz(bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(Error::Media("invalid WAV header".into()));
    }
    let mut pos = 12usize;
    let mut audio_format = 1u16;
    let mut has_fmt = false;
    let mut num_channels = 1u16;
    let mut sample_rate = 16_000u32;
    let mut bits_per_sample = 16u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos.checked_add(8).is_some_and(|end| end <= bytes.len()) {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let start = pos + 8;
        let end = start.saturating_add(size).min(bytes.len());
        if id == b"fmt " && end - start >= 16 {
            audio_format = u16::from_le_bytes(bytes[start..start + 2].try_into().unwrap());
            num_channels = u16::from_le_bytes(bytes[start + 2..start + 4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(bytes[start + 4..start + 8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(bytes[start + 14..start + 16].try_into().unwrap());
            has_fmt = true;
            if data_slice.is_some() {
                break;
            }
        } else if id == b"data" {
            data_slice = Some(&bytes[start..end]);
            if has_fmt {
                break;
            }
        }
        let Some(next_pos) = start
            .checked_add(size)
            .and_then(|v| v.checked_add(size & 1))
        else {
            break;
        };
        if next_pos <= pos {
            break;
        }
        pos = next_pos;
    }

    if !has_fmt {
        return Err(Error::Media("missing WAV fmt chunk".into()));
    }
    if num_channels == 0 || sample_rate == 0 {
        return Err(Error::Media(format!(
            "invalid WAV parameters: channels={num_channels}, sample_rate={sample_rate}"
        )));
    }
    let raw = data_slice.ok_or_else(|| Error::Media("missing WAV data chunk".into()))?;
    let ch = num_channels as usize;
    let mut mono = Vec::new();

    match (audio_format, bits_per_sample) {
        (1, 16) => {
            let frame_bytes = 2 * ch;
            for frame in raw.chunks_exact(frame_bytes) {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let s = i16::from_le_bytes([frame[c * 2], frame[c * 2 + 1]]);
                    sum += s as f32 / 32768.0;
                }
                mono.push(sum / ch as f32);
            }
        }
        (1, 8) => {
            for frame in raw.chunks_exact(ch) {
                let mut sum = 0.0f32;
                for &b in frame {
                    sum += (b as f32 - 128.0) / 128.0;
                }
                mono.push(sum / ch as f32);
            }
        }
        (3, 32) => {
            let frame_bytes = 4 * ch;
            for frame in raw.chunks_exact(frame_bytes) {
                let mut sum = 0.0f32;
                for c in 0..ch {
                    let s = f32::from_le_bytes(frame[c * 4..c * 4 + 4].try_into().unwrap());
                    sum += s;
                }
                mono.push(sum / ch as f32);
            }
        }
        _ => {
            return Err(Error::Media(format!(
                "unsupported WAV format={audio_format}, bits={bits_per_sample}"
            )));
        }
    }

    if sample_rate == 16_000 || mono.is_empty() {
        return Ok(mono);
    }
    // Linear resample to 16 kHz
    let ratio = sample_rate as f64 / 16_000.0;
    let out_len = ((mono.len() as f64) / ratio).round() as usize;
    let mut resampled = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src = i as f64 * ratio;
        let idx = src.floor() as usize;
        let frac = (src - idx as f64) as f32;
        let s0 = mono[idx.min(mono.len() - 1)];
        let s1 = mono[(idx + 1).min(mono.len() - 1)];
        resampled.push(s0 * (1.0 - frac) + s1 * frac);
    }
    Ok(resampled)
}

/// Chunk a raw 16 kHz mono waveform into fixed-length frames for Gemma 4 Unified
/// (encoder-free, e.g. `gemma-4-12B-it`).
///
/// Matches `Gemma4UnifiedAudioFeatureExtractor`: zero-pads the waveform to a multiple of
/// `samples_per_token` (640 samples = 40 ms @ 16 kHz) so each frame becomes one audio soft token.
pub fn extract_unified_audio_features(
    waveform: &[f32],
    samples_per_token: usize,
) -> ProcessedAudio {
    let frame_size = samples_per_token.max(1);
    if waveform.is_empty() {
        return ProcessedAudio {
            input_features: Vec::new(),
            input_features_mask: Vec::new(),
            num_frames: 0,
            num_mel_bins: frame_size,
            num_soft_tokens: 0,
        };
    }
    let num_tokens = waveform.len().div_ceil(frame_size);
    let mut input_features = vec![0.0f32; num_tokens * frame_size];
    input_features[..waveform.len()].copy_from_slice(waveform);
    let input_features_mask = vec![true; num_tokens];
    ProcessedAudio {
        input_features,
        input_features_mask,
        num_frames: num_tokens,
        num_mel_bins: frame_size,
        num_soft_tokens: num_tokens,
    }
}

/// Extract log-mel spectrogram matching `Gemma4AudioFeatureExtractor`.
pub fn extract_audio_features(waveform: &[f32], num_mel_bins: usize) -> ProcessedAudio {
    let sampling_rate = 16_000usize;
    let frame_length = 320usize; // 20 ms
    let hop_length = 160usize; // 10 ms
    let fft_length = 512usize;
    let mel_floor = 1e-3f64;
    let max_length = 480_000usize;
    let pad_multiple = 128usize;

    let valid_len = waveform.len().min(max_length);
    let padded_len = valid_len.div_ceil(pad_multiple) * pad_multiple;

    let pad_left = frame_length / 2;
    let mut padded = vec![0.0f64; pad_left + padded_len];
    let mut sample_mask = vec![false; pad_left + padded_len];
    for i in 0..valid_len {
        padded[pad_left + i] = waveform[i] as f64;
        sample_mask[pad_left + i] = true;
    }

    let frame_size_for_unfold = frame_length + 1;
    let num_frames = if padded.len() >= frame_size_for_unfold {
        (padded.len() - frame_size_for_unfold) / hop_length + 1
    } else {
        0
    };

    // Periodic Hann window
    let window: Vec<f64> = (0..frame_length)
        .map(|n| 0.5 - 0.5 * (2.0 * PI * n as f64 / frame_length as f64).cos())
        .collect();

    // Sparse HTK Mel filter bank: one `(k_start, non_zero_weights)` per mel bin
    let num_freq_bins = fft_length / 2 + 1;
    let mel_filters = build_htk_mel_filter_bank(
        num_freq_bins,
        num_mel_bins,
        0.0,
        8000.0,
        sampling_rate as f64,
    );
    let fft_plan = FftPlan::new(fft_length);

    let mut input_features = vec![0.0f32; num_frames * num_mel_bins];
    let mut input_features_mask = vec![false; num_frames];

    let mut re = vec![0.0f64; fft_length];
    let mut im = vec![0.0f64; fft_length];
    let mut mag = vec![0.0f64; num_freq_bins];

    for f in 0..num_frames {
        let end_idx = f * hop_length + frame_size_for_unfold - 1;
        let is_valid = sample_mask[end_idx];
        input_features_mask[f] = is_valid;
        if !is_valid {
            continue;
        }
        let start = f * hop_length;
        for i in 0..frame_length {
            re[i] = padded[start + i] * window[i];
            im[i] = 0.0;
        }
        for i in frame_length..fft_length {
            re[i] = 0.0;
            im[i] = 0.0;
        }
        fft_plan.execute(&mut re, &mut im);
        for k in 0..num_freq_bins {
            mag[k] = (re[k] * re[k] + im[k] * im[k]).sqrt();
        }
        let row = &mut input_features[f * num_mel_bins..(f + 1) * num_mel_bins];
        for (m, (k_start, weights)) in mel_filters.iter().enumerate() {
            let mut sum = 0.0;
            for (offset, &w) in weights.iter().enumerate() {
                sum += mag[k_start + offset] * w;
            }
            row[m] = (sum + mel_floor).ln() as f32;
        }
    }

    // Compute output valid soft token count after two stride-2 Conv2d layers
    let mut m_vec = input_features_mask.clone();
    for _ in 0..2 {
        let t = m_vec.len();
        let t_out = if t >= 1 { (t + 2 - 3) / 2 + 1 } else { 0 };
        m_vec = m_vec.into_iter().step_by(2).take(t_out).collect();
    }
    let num_soft_tokens = m_vec.iter().filter(|&&b| b).count();

    ProcessedAudio {
        input_features,
        input_features_mask,
        num_frames,
        num_mel_bins,
        num_soft_tokens,
    }
}

fn hertz_to_mel_htk(freq: f64) -> f64 {
    2595.0 * (1.0 + freq / 700.0).log10()
}

fn mel_to_hertz_htk(mel: f64) -> f64 {
    700.0 * (10.0f64.powf(mel / 2595.0) - 1.0)
}

fn build_htk_mel_filter_bank(
    num_freq_bins: usize,
    num_mel_filters: usize,
    min_freq: f64,
    max_freq: f64,
    sampling_rate: f64,
) -> Vec<(usize, Vec<f64>)> {
    let mel_min = hertz_to_mel_htk(min_freq);
    let mel_max = hertz_to_mel_htk(max_freq);
    let n_pts = num_mel_filters + 2;
    let filter_freqs: Vec<f64> = (0..n_pts)
        .map(|i| {
            let mel = mel_min + (mel_max - mel_min) * (i as f64) / ((n_pts - 1) as f64);
            mel_to_hertz_htk(mel)
        })
        .collect();

    let fft_freqs: Vec<f64> = (0..num_freq_bins)
        .map(|k| (sampling_rate / 2.0) * (k as f64) / ((num_freq_bins - 1) as f64))
        .collect();

    let mut bank = Vec::with_capacity(num_mel_filters);
    for m in 0..num_mel_filters {
        let f_left = filter_freqs[m];
        let f_center = filter_freqs[m + 1];
        let f_right = filter_freqs[m + 2];
        let down_denom = f_center - f_left;
        let up_denom = f_right - f_center;
        let mut k_start = None;
        let mut weights = Vec::new();
        for (k, &f) in fft_freqs.iter().enumerate() {
            let down = if down_denom > 0.0 {
                (f - f_left) / down_denom
            } else {
                0.0
            };
            let up = if up_denom > 0.0 {
                (f_right - f) / up_denom
            } else {
                0.0
            };
            let w = down.min(up).max(0.0);
            if w > 0.0 {
                if k_start.is_none() {
                    k_start = Some(k);
                }
                weights.push(w);
            } else if k_start.is_some() {
                break;
            }
        }
        bank.push((k_start.unwrap_or(0), weights));
    }
    bank
}

/// Precomputed bit-reversal and twiddle factors for radix-2 FFT (reused across all audio frames).
struct FftPlan {
    bit_rev: Vec<(usize, usize)>,
    stages: Vec<Vec<(f64, f64)>>,
}

impl FftPlan {
    fn new(n: usize) -> Self {
        debug_assert!(n.is_power_of_two());
        let mut bit_rev = Vec::new();
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while (j & bit) != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                bit_rev.push((i, j));
            }
        }
        let mut stages = Vec::new();
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let ang_step = -2.0 * PI / (len as f64);
            let twiddles: Vec<(f64, f64)> = (0..half)
                .map(|k| {
                    let ang = ang_step * (k as f64);
                    (ang.cos(), ang.sin())
                })
                .collect();
            stages.push(twiddles);
            len <<= 1;
        }
        Self { bit_rev, stages }
    }

    fn execute(&self, re: &mut [f64], im: &mut [f64]) {
        let n = re.len();
        for &(i, j) in &self.bit_rev {
            re.swap(i, j);
            im.swap(i, j);
        }
        for twiddles in &self.stages {
            let half = twiddles.len();
            let len = half * 2;
            for i in (0..n).step_by(len) {
                for (k, &(w_re, w_im)) in twiddles.iter().enumerate() {
                    let u_re = re[i + k];
                    let u_im = im[i + k];
                    let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                    let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                    re[i + k] = u_re + v_re;
                    im[i + k] = u_im + v_im;
                    re[i + k + half] = u_re - v_re;
                    im[i + k + half] = u_im - v_im;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_zero_sample_rate_wav() {
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&36u32.to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&0u32.to_le_bytes()); // sample_rate = 0 (malformed)
        wav.extend_from_slice(&0u32.to_le_bytes()); // byte_rate
        wav.extend_from_slice(&2u16.to_le_bytes()); // block_align
        wav.extend_from_slice(&16u16.to_le_bytes()); // bits_per_sample
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&4u32.to_le_bytes());
        wav.extend_from_slice(&[0u8; 4]);
        assert!(decode_wav_16khz(&wav).is_err());
    }

    #[test]
    fn decodes_wav_with_data_before_fmt_and_resamples() {
        // Place `data` chunk before `fmt ` chunk at 32 kHz (2x downsample -> 16 kHz)
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&44u32.to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&8u32.to_le_bytes());
        for s in [16384i16, 16384, -16384, -16384] {
            wav.extend_from_slice(&s.to_le_bytes());
        }
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&32_000u32.to_le_bytes()); // 32 kHz
        wav.extend_from_slice(&64_000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());

        let samples = decode_wav_16khz(&wav).unwrap();
        assert_eq!(samples.len(), 2);
        assert!((samples[0] - 0.5).abs() < 1e-3);
        assert!((samples[1] - (-0.5)).abs() < 1e-3);
    }

    #[test]
    fn extract_unified_audio_chunks_and_zero_pads() {
        let wav = vec![0.25f32; 700];
        let aud = extract_unified_audio_features(&wav, 640);
        assert_eq!(aud.num_frames, 2);
        assert_eq!(aud.num_mel_bins, 640);
        assert_eq!(aud.num_soft_tokens, 2);
        assert_eq!(aud.input_features.len(), 1280);
        assert_eq!(aud.input_features_mask, vec![true, true]);
        assert!((aud.input_features[699] - 0.25).abs() < 1e-6);
        assert_eq!(aud.input_features[700], 0.0);

        let empty = extract_unified_audio_features(&[], 640);
        assert_eq!(empty.num_frames, 0);
        assert_eq!(empty.num_soft_tokens, 0);
    }
}
