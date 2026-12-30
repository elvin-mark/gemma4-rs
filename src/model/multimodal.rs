//! Multimodal token expansion, content-addressed media hashing, and prefix-cache alignment.

use crate::error::Result;
use crate::media::{
    extract_audio_features, extract_unified_audio_features, preprocess_image,
    preprocess_image_unified, ProcessedAudio, ProcessedImage, RgbImage,
};
use crate::model::config::{Gemma4AudioConfig, Gemma4Config, Gemma4VisionConfig};

/// Preprocess an RGB image using either the standard vision tower or unified encoder-free pipeline.
pub fn preprocess_image_for_config(
    img: &RgbImage,
    vc: &Gemma4VisionConfig,
    max_soft_tokens: usize,
) -> Result<ProcessedImage> {
    if vc.is_unified {
        preprocess_image_unified(img, vc.patch_size, vc.pooling_kernel_size, max_soft_tokens)
    } else {
        preprocess_image(img, vc.patch_size, vc.pooling_kernel_size, max_soft_tokens)
    }
}

/// Extract audio features using either the standard Mel+Conformer or unified raw-waveform pipeline.
pub fn extract_audio_for_config(waveform: &[f32], ac: &Gemma4AudioConfig) -> ProcessedAudio {
    if ac.is_unified {
        extract_unified_audio_features(waveform, ac.audio_samples_per_token)
    } else {
        extract_audio_features(waveform, ac.subsampling_conv_channels[0])
    }
}

/// Insert multimodal placeholder token sequences (`boi + image_token*N + eoi`, `boa + audio_token*M + eoa`)
/// into a token sequence. If no placeholder tokens are already in `ids`, prepends them right after BOS.
pub fn expand_multimodal_tokens(
    ids: &[u32],
    config: &Gemma4Config,
    images: &[ProcessedImage],
    audios: &[ProcessedAudio],
) -> Vec<u32> {
    let has_img_ph = ids.contains(&config.image_token_id);
    let has_aud_ph = ids.contains(&config.audio_token_id);

    let mut out = Vec::with_capacity(ids.len() + 64);
    let mut img_idx = 0usize;
    let mut aud_idx = 0usize;

    let mut inserted_prefix_media = false;

    for (pos, &id) in ids.iter().enumerate() {
        if id == config.image_token_id && img_idx < images.len() {
            out.push(config.boi_token_id);
            for _ in 0..images[img_idx].num_soft_tokens {
                out.push(config.image_token_id);
            }
            out.push(config.eoi_token_id);
            img_idx += 1;
        } else if id == config.audio_token_id && aud_idx < audios.len() {
            out.push(config.boa_token_id);
            for _ in 0..audios[aud_idx].num_soft_tokens {
                out.push(config.audio_token_id);
            }
            out.push(config.eoa_token_id);
            aud_idx += 1;
        } else {
            out.push(id);
            if pos == 0 && id == config.text_config.bos_token_id && !inserted_prefix_media {
                inserted_prefix_media = true;
                if !has_img_ph {
                    for img in images {
                        out.push(config.boi_token_id);
                        for _ in 0..img.num_soft_tokens {
                            out.push(config.image_token_id);
                        }
                        out.push(config.eoi_token_id);
                    }
                    img_idx = images.len();
                }
                if !has_aud_ph {
                    for aud in audios {
                        out.push(config.boa_token_id);
                        for _ in 0..aud.num_soft_tokens {
                            out.push(config.audio_token_id);
                        }
                        out.push(config.eoa_token_id);
                    }
                    aud_idx = audios.len();
                }
            }
        }
    }

    // If there was no BOS token and media wasn't inserted yet, prepend at start
    if !inserted_prefix_media
        && (!has_img_ph && !images.is_empty() || !has_aud_ph && !audios.is_empty())
    {
        let mut prefix = Vec::new();
        if !has_img_ph {
            for img in images {
                prefix.push(config.boi_token_id);
                for _ in 0..img.num_soft_tokens {
                    prefix.push(config.image_token_id);
                }
                prefix.push(config.eoi_token_id);
            }
        }
        if !has_aud_ph {
            for aud in audios {
                prefix.push(config.boa_token_id);
                for _ in 0..aud.num_soft_tokens {
                    prefix.push(config.audio_token_id);
                }
                prefix.push(config.eoa_token_id);
            }
        }
        prefix.extend(out);
        return prefix;
    }

    out
}

/// Compute a deterministic 64-bit FNV-1a content hash for a `ProcessedImage`.
pub fn hash_processed_image(img: &ProcessedImage) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(&(img.max_patches as u64).to_le_bytes());
    mix(&(img.patch_dim as u64).to_le_bytes());
    mix(&(img.num_soft_tokens as u64).to_le_bytes());
    for &p in &img.image_position_ids {
        mix(&p.to_le_bytes());
    }
    for &v in &img.pixel_values {
        mix(&v.to_bits().to_le_bytes());
    }
    h
}

/// Compute a deterministic 64-bit FNV-1a content hash for a `ProcessedAudio`.
pub fn hash_processed_audio(aud: &ProcessedAudio) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(&(aud.num_frames as u64).to_le_bytes());
    mix(&(aud.num_mel_bins as u64).to_le_bytes());
    mix(&(aud.num_soft_tokens as u64).to_le_bytes());
    for &m in &aud.input_features_mask {
        mix(&[u8::from(m)]);
    }
    for &v in &aud.input_features {
        mix(&v.to_bits().to_le_bytes());
    }
    h
}

#[inline]
fn media_token_key(tag_bits: u32, content_hash: u64, offset: usize) -> u32 {
    let payload = match offset {
        0 => (content_hash as u32) & 0x3FFF_FFFF,
        1 => ((content_hash >> 30) as u32) & 0x3FFF_FFFF,
        _ => {
            let mut x = content_hash ^ ((offset as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            x ^= x >> 33;
            x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
            x ^= x >> 33;
            (x as u32) & 0x3FFF_FFFF
        }
    };
    tag_bits | payload
}

/// Build content-addressed KV prefix cache keys for `input_ids` with optional images and audio.
///
/// Text tokens keep their exact `u32` vocab ID (`< 0x8000_0000`). Image and audio soft-token
/// placeholders are replaced with high-bit-tagged hashes (`0x8000_0000` / `0xC000_0000`) derived
/// from the actual image/audio content so two different images/audios of the same length never
/// collide in the KV cache, while identical media across turns achieves 100% prefix reuse.
pub fn multimodal_cache_keys(
    input_ids: &[u32],
    config: &Gemma4Config,
    images: &[ProcessedImage],
    audios: &[ProcessedAudio],
) -> Vec<u32> {
    if images.is_empty() && audios.is_empty() {
        return input_ids.to_vec();
    }
    let img_hashes: Vec<u64> = images.iter().map(hash_processed_image).collect();
    let aud_hashes: Vec<u64> = audios.iter().map(hash_processed_audio).collect();
    let img_id = config.image_token_id;
    let vid_id = config.video_token_id;
    let aud_id = config.audio_token_id;

    let mut keys = Vec::with_capacity(input_ids.len());
    let mut img_idx = 0usize;
    let mut img_tok_off = 0usize;
    let mut aud_idx = 0usize;
    let mut aud_tok_off = 0usize;

    for &id in input_ids {
        if (id == img_id || id == vid_id) && img_idx < images.len() {
            keys.push(media_token_key(
                0x8000_0000,
                img_hashes[img_idx],
                img_tok_off,
            ));
            img_tok_off += 1;
            if img_tok_off >= images[img_idx].num_soft_tokens {
                img_idx += 1;
                img_tok_off = 0;
            }
        } else if id == aud_id && aud_idx < audios.len() {
            keys.push(media_token_key(
                0xC000_0000,
                aud_hashes[aud_idx],
                aud_tok_off,
            ));
            aud_tok_off += 1;
            if aud_tok_off >= audios[aud_idx].num_soft_tokens {
                aud_idx += 1;
                aud_tok_off = 0;
            }
        } else {
            keys.push(id);
        }
    }
    keys
}

/// Align a common prefix length `common` so it never splits inside a single image or audio block.
pub fn align_prefix_to_media_boundary(
    prompt_ids: &[u32],
    mut common: usize,
    config: &Gemma4Config,
) -> usize {
    let is_mm = |id: u32| {
        id == config.image_token_id || id == config.video_token_id || id == config.audio_token_id
    };
    if common > 0 && common < prompt_ids.len() && is_mm(prompt_ids[common]) {
        while common > 0 && is_mm(prompt_ids[common - 1]) {
            common -= 1;
        }
        if common > 0
            && (prompt_ids[common - 1] == config.boi_token_id
                || prompt_ids[common - 1] == config.boa_token_id)
        {
            common -= 1;
        }
    }
    common
}

/// Compute the reusable common prefix length and how many complete images/audios lie within it.
pub fn multimodal_common_prefix(
    prompt_ids: &[u32],
    cache_keys: &[u32],
    cached_tokens: &[u32],
    config: &Gemma4Config,
    images: &[ProcessedImage],
    audios: &[ProcessedAudio],
) -> (usize, usize, usize) {
    let raw_common = cache_keys
        .iter()
        .zip(cached_tokens.iter())
        .take_while(|(a, b)| a == b)
        .count()
        .min(prompt_ids.len().saturating_sub(1));
    let common = align_prefix_to_media_boundary(prompt_ids, raw_common, config);

    let mut skip_imgs = 0usize;
    let mut img_tok_off = 0usize;
    let mut skip_auds = 0usize;
    let mut aud_tok_off = 0usize;
    for &id in &prompt_ids[..common] {
        if (id == config.image_token_id || id == config.video_token_id) && skip_imgs < images.len()
        {
            img_tok_off += 1;
            if img_tok_off >= images[skip_imgs].num_soft_tokens {
                skip_imgs += 1;
                img_tok_off = 0;
            }
        } else if id == config.audio_token_id && skip_auds < audios.len() {
            aud_tok_off += 1;
            if aud_tok_off >= audios[skip_auds].num_soft_tokens {
                skip_auds += 1;
                aud_tok_off = 0;
            }
        }
    }
    (common, skip_imgs, skip_auds)
}
