use crate::error::{Error, Result};

/// Raw RGB image in row-major `[H, W, 3]` u8 layout.
#[derive(Debug, Clone)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// Preprocessed image ready for `Gemma4VisionModel`.
#[derive(Debug, Clone)]
pub struct ProcessedImage {
    /// Flattened `[max_patches, patch_size * patch_size * 3]` in `[0.0, 1.0]`.
    pub pixel_values: Vec<f32>,
    /// Flattened `[max_patches, 2]` as `(x, y)` coordinates, `(-1, -1)` for padding.
    pub image_position_ids: Vec<i32>,
    pub max_patches: usize,
    pub patch_dim: usize,
    pub num_soft_tokens: usize,
}

mod decode;

// ============================================================================
// Gemma 4 Image Preprocessor (matches Gemma4ImageProcessorPil)
// ============================================================================

pub fn get_aspect_ratio_preserving_size(
    height: usize,
    width: usize,
    patch_size: usize,
    max_patches: usize,
    pooling_kernel_size: usize,
) -> Result<(usize, usize)> {
    let total_px = (height * width) as f64;
    let target_px = (max_patches * patch_size * patch_size) as f64;
    let factor = (target_px / total_px).sqrt();
    let ideal_height = factor * height as f64;
    let ideal_width = factor * width as f64;
    let side_mult = pooling_kernel_size * patch_size;

    let mut target_height = (ideal_height / side_mult as f64).floor() as usize * side_mult;
    let mut target_width = (ideal_width / side_mult as f64).floor() as usize * side_mult;

    if target_height == 0 && target_width == 0 {
        return Err(Error::Media(
            "resized image dimensions rounded to 0x0".into(),
        ));
    }
    let max_side_length = (max_patches / (pooling_kernel_size * pooling_kernel_size)) * side_mult;
    if target_height == 0 {
        target_height = side_mult;
        target_width =
            ((width as f64 / height as f64).floor() as usize * side_mult).min(max_side_length);
    } else if target_width == 0 {
        target_width = side_mult;
        target_height =
            ((height as f64 / width as f64).floor() as usize * side_mult).min(max_side_length);
    }
    Ok((target_height, target_width))
}

fn cubic_weight(x: f64) -> f64 {
    let a = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

fn resize_bicubic(img: &RgbImage, target_h: usize, target_w: usize) -> RgbImage {
    if img.height == target_h && img.width == target_w {
        return img.clone();
    }
    // Separable bicubic resize (horizontal then vertical).
    // Precompute horizontal weights so the horizontal pass runs row-major for sequential cache access.
    let mut tmp = vec![0.0f64; img.height * target_w * 3];
    let scale_x = img.width as f64 / target_w as f64;
    let inv_scale_x = 1.0 / scale_x.max(1.0);
    let support_x = (2.0 * scale_x.max(1.0)).ceil() as isize;
    let mut horiz_filters: Vec<(usize, Vec<f64>)> = Vec::with_capacity(target_w);
    for ox in 0..target_w {
        let center = (ox as f64 + 0.5) * scale_x - 0.5;
        let left = (center.floor() as isize - support_x).max(0);
        let right = (center.ceil() as isize + support_x).min(img.width as isize - 1);
        let mut weights = Vec::with_capacity((right - left + 1) as usize);
        let mut wsum = 0.0;
        for ix in left..=right {
            let w = cubic_weight((ix as f64 - center) * inv_scale_x);
            weights.push(w);
            wsum += w;
        }
        if wsum != 0.0 {
            let inv = 1.0 / wsum;
            for w in &mut weights {
                *w *= inv;
            }
        }
        horiz_filters.push((left as usize, weights));
    }
    for y in 0..img.height {
        let src_row = &img.data[y * img.width * 3..(y + 1) * img.width * 3];
        let dst_row = &mut tmp[y * target_w * 3..(y + 1) * target_w * 3];
        for (ox, (left, weights)) in horiz_filters.iter().enumerate() {
            let mut acc0 = 0.0f64;
            let mut acc1 = 0.0f64;
            let mut acc2 = 0.0f64;
            for (k, &w) in weights.iter().enumerate() {
                let idx = (left + k) * 3;
                acc0 += src_row[idx] as f64 * w;
                acc1 += src_row[idx + 1] as f64 * w;
                acc2 += src_row[idx + 2] as f64 * w;
            }
            let dst = ox * 3;
            dst_row[dst] = acc0;
            dst_row[dst + 1] = acc1;
            dst_row[dst + 2] = acc2;
        }
    }

    let mut out = vec![0u8; target_h * target_w * 3];
    let scale_y = img.height as f64 / target_h as f64;
    let support_y = (2.0 * scale_y.max(1.0)).ceil() as isize;
    for oy in 0..target_h {
        let center = (oy as f64 + 0.5) * scale_y - 0.5;
        let inv_scale = 1.0 / scale_y.max(1.0);
        let top = (center.floor() as isize - support_y).max(0);
        let bottom = (center.ceil() as isize + support_y).min(img.height as isize - 1);
        let mut weights = Vec::with_capacity((bottom - top + 1) as usize);
        let mut wsum = 0.0;
        for iy in top..=bottom {
            let w = cubic_weight((iy as f64 - center) * inv_scale);
            weights.push((iy as usize, w));
            wsum += w;
        }
        for x in 0..target_w {
            let mut acc = [0.0f64; 3];
            for &(iy, w) in &weights {
                let idx = (iy * target_w + x) * 3;
                acc[0] += tmp[idx] * w;
                acc[1] += tmp[idx + 1] * w;
                acc[2] += tmp[idx + 2] * w;
            }
            let dst = (oy * target_w + x) * 3;
            for c in 0..3 {
                let v = if wsum != 0.0 { acc[c] / wsum } else { 0.0 };
                out[dst + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    RgbImage {
        width: target_w,
        height: target_h,
        data: out,
    }
}

/// Preprocess an RGB image into Gemma 4 patchified `pixel_values` and `image_position_ids`.
pub fn preprocess_image(
    img: &RgbImage,
    patch_size: usize,
    pooling_kernel_size: usize,
    max_soft_tokens: usize,
) -> Result<ProcessedImage> {
    let max_patches = max_soft_tokens * pooling_kernel_size * pooling_kernel_size;
    let (target_h, target_w) = get_aspect_ratio_preserving_size(
        img.height,
        img.width,
        patch_size,
        max_patches,
        pooling_kernel_size,
    )?;
    let resized = resize_bicubic(img, target_h, target_w);

    let ph = target_h / patch_size;
    let pw = target_w / patch_size;
    let num_real_patches = ph * pw;
    let patch_dim = patch_size * patch_size * 3;
    let num_soft_tokens = num_real_patches / (pooling_kernel_size * pooling_kernel_size);

    let mut pixel_values = vec![0.0f32; max_patches * patch_dim];
    let mut image_position_ids = vec![-1i32; max_patches * 2];

    for py in 0..ph {
        for px in 0..pw {
            let p_idx = py * pw + px;
            image_position_ids[p_idx * 2] = px as i32;
            image_position_ids[p_idx * 2 + 1] = py as i32;
            let dst = &mut pixel_values[p_idx * patch_dim..(p_idx + 1) * patch_dim];
            // Matches convert_image_to_patches: [ph, pw, patch_h, patch_w, C]
            for dy in 0..patch_size {
                for dx in 0..patch_size {
                    let y = py * patch_size + dy;
                    let x = px * patch_size + dx;
                    let src = (y * target_w + x) * 3;
                    let off = (dy * patch_size + dx) * 3;
                    dst[off] = resized.data[src] as f32 / 255.0;
                    dst[off + 1] = resized.data[src + 1] as f32 / 255.0;
                    dst[off + 2] = resized.data[src + 2] as f32 / 255.0;
                }
            }
        }
    }

    Ok(ProcessedImage {
        pixel_values,
        image_position_ids,
        max_patches,
        patch_dim,
        num_soft_tokens,
    })
}

/// Preprocess an RGB image for Gemma 4 Unified (encoder-free, e.g. `gemma-4-12B-it`).
///
/// Resizes with the same aspect-ratio-preserving budget (`patch_size`, `pooling_kernel_size`,
/// `max_soft_tokens`), then directly extracts merged patches of size
/// `model_patch_size = patch_size * pooling_kernel_size` (e.g. `48x48x3 = 6912`) in HWC `[0, 1]`
/// order with merged `(x, y)` coordinates, padded to `max_soft_tokens` with `(-1, -1)`.
pub fn preprocess_image_unified(
    img: &RgbImage,
    patch_size: usize,
    pooling_kernel_size: usize,
    max_soft_tokens: usize,
) -> Result<ProcessedImage> {
    let max_teacher_patches = max_soft_tokens * pooling_kernel_size * pooling_kernel_size;
    let (target_h, target_w) = get_aspect_ratio_preserving_size(
        img.height,
        img.width,
        patch_size,
        max_teacher_patches,
        pooling_kernel_size,
    )?;
    let resized = resize_bicubic(img, target_h, target_w);

    let model_patch = patch_size * pooling_kernel_size;
    let ph = target_h / model_patch;
    let pw = target_w / model_patch;
    let num_soft_tokens = ph * pw;
    let patch_dim = model_patch * model_patch * 3;

    let mut pixel_values = vec![0.0f32; max_soft_tokens * patch_dim];
    let mut image_position_ids = vec![-1i32; max_soft_tokens * 2];

    for py in 0..ph {
        for px in 0..pw {
            let p_idx = py * pw + px;
            image_position_ids[p_idx * 2] = px as i32;
            image_position_ids[p_idx * 2 + 1] = py as i32;
            let dst = &mut pixel_values[p_idx * patch_dim..(p_idx + 1) * patch_dim];
            // Matches Gemma4UnifiedImageProcessor patches_merge: [ph, pw, model_patch, model_patch, C]
            for dy in 0..model_patch {
                for dx in 0..model_patch {
                    let y = py * model_patch + dy;
                    let x = px * model_patch + dx;
                    let src = (y * target_w + x) * 3;
                    let off = (dy * model_patch + dx) * 3;
                    dst[off] = resized.data[src] as f32 / 255.0;
                    dst[off + 1] = resized.data[src + 1] as f32 / 255.0;
                    dst[off + 2] = resized.data[src + 2] as f32 / 255.0;
                }
            }
        }
    }

    Ok(ProcessedImage {
        pixel_values,
        image_position_ids,
        max_patches: max_soft_tokens,
        patch_dim,
        num_soft_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_zero_dim_ppm_and_bmp_overflow() {
        assert!(RgbImage::decode_bytes(b"P6\n0 1\n255\n").is_err());

        // Malformed BMP with huge width & height that would overflow w * h * bpp
        let mut bmp = vec![0u8; 54];
        bmp[0..2].copy_from_slice(b"BM");
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&i32::MAX.to_le_bytes());
        bmp[22..26].copy_from_slice(&i32::MAX.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        assert!(RgbImage::decode_bytes(&bmp).is_err());
    }

    #[test]
    fn decodes_valid_ppm_and_bmp() {
        // P6 2x1 RGB
        let p6 = b"P6\n2 1\n255\n\x10\x20\x30\x40\x50\x60";
        let img = RgbImage::decode_bytes(p6).unwrap();
        assert_eq!((img.width, img.height), (2, 1));
        assert_eq!(img.data, vec![0x10, 0x20, 0x30, 0x40, 0x50, 0x60]);

        // P3 1x1 RGB
        let p3 = b"P3\n# comment\n1 1 255 12 34 56\n";
        let img3 = RgbImage::decode_bytes(p3).unwrap();
        assert_eq!(img3.data, vec![12, 34, 56]);

        // 24-bit 1x1 BMP (BGR order padded to 4-byte stride)
        let mut bmp = vec![0u8; 58];
        bmp[0..2].copy_from_slice(b"BM");
        bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        bmp[18..22].copy_from_slice(&1i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&1i32.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        bmp[54..57].copy_from_slice(&[99, 55, 11]); // B=99, G=55, R=11
        let ibmp = RgbImage::decode_bytes(&bmp).unwrap();
        assert_eq!(ibmp.data, vec![11, 55, 99]);
    }

    #[test]
    fn rejects_malformed_png_and_mutated_images_never_panic() {
        let png_sig = b"\x89PNG\r\n\x1a\n";

        // 1. Truncated PNG signature only
        assert!(RgbImage::decode_bytes(png_sig).is_err());

        // 2. PNG with overflowing chunk length
        let mut bad_chunk = png_sig.to_vec();
        bad_chunk.extend_from_slice(&u32::MAX.to_be_bytes());
        bad_chunk.extend_from_slice(b"IHDR");
        bad_chunk.extend_from_slice(&[0u8; 17]);
        assert!(RgbImage::decode_bytes(&bad_chunk).is_err());

        // 3. PNG with IHDR 0x0 and corrupted zlib IDAT
        let mut zero_png = png_sig.to_vec();
        zero_png.extend_from_slice(&13u32.to_be_bytes());
        zero_png.extend_from_slice(b"IHDR");
        zero_png.extend_from_slice(&0u32.to_be_bytes()); // w = 0
        zero_png.extend_from_slice(&0u32.to_be_bytes()); // h = 0
        zero_png.extend_from_slice(&[8, 2, 0, 0, 0]);
        zero_png.extend_from_slice(&[0u8; 4]); // CRC
        zero_png.extend_from_slice(&4u32.to_be_bytes());
        zero_png.extend_from_slice(b"IDAT");
        zero_png.extend_from_slice(&[0x78, 0x9C, 0xFF, 0xFF]); // bad deflate
        zero_png.extend_from_slice(&[0u8; 4]);
        assert!(RgbImage::decode_bytes(&zero_png).is_err());

        // 4. Deterministic mutations over BMP and PPM headers must never panic
        let valid_ppm = b"P6\n2 1\n255\n\x10\x20\x30\x40\x50\x60";
        for cut in 0..valid_ppm.len() {
            let _ = RgbImage::decode_bytes(&valid_ppm[..cut]);
        }
        let mut rng = 0x1234_5678_9abc_def0u64;
        for _ in 0..150 {
            let mut buf = zero_png.clone();
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let idx = (rng as usize) % buf.len();
            buf[idx] ^= ((rng >> 24) as u8).max(1);
            let _ = RgbImage::decode_bytes(&buf);
        }
    }

    #[test]
    fn preprocess_image_unified_merges_patches_and_pads() {
        // 96x48 image with patch_size=16, pooling_kernel_size=3 -> model_patch_size=48
        // Produces 2x1 = 2 valid soft tokens, padded to max_soft_tokens=4.
        let mut data = vec![0u8; 48 * 96 * 3];
        for y in 0..48 {
            for x in 0..96 {
                let off = (y * 96 + x) * 3;
                data[off] = if x < 48 { 255 } else { 0 };
                data[off + 1] = if x >= 48 { 255 } else { 0 };
                data[off + 2] = 0;
            }
        }
        let img = RgbImage {
            width: 96,
            height: 48,
            data,
        };
        let proc = preprocess_image_unified(&img, 16, 3, 4).unwrap();
        assert_eq!(proc.num_soft_tokens, 2);
        assert_eq!(proc.max_patches, 4);
        assert_eq!(proc.patch_dim, 48 * 48 * 3);
        assert_eq!(proc.pixel_values.len(), 4 * 48 * 48 * 3);
        assert_eq!(proc.image_position_ids, vec![0, 0, 1, 0, -1, -1, -1, -1]);
        // Patch 0 is red ([1, 0, 0]), Patch 1 is green ([0, 1, 0]), Patch 2 is zero-padded
        assert!((proc.pixel_values[0] - 1.0).abs() < 1e-6);
        assert_eq!(proc.pixel_values[1], 0.0);
        let p1 = proc.patch_dim;
        assert_eq!(proc.pixel_values[p1], 0.0);
        assert!((proc.pixel_values[p1 + 1] - 1.0).abs() < 1e-6);
        assert_eq!(proc.pixel_values[2 * proc.patch_dim], 0.0);
    }
}
