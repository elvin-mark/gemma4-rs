//! Pure-Rust image decoders: JPEG (delegated to `media::jpeg`), PNG (with RFC 1951 DEFLATE/zlib), BMP, and PPM.

use std::path::Path;

use crate::error::{Error, Result};

use super::RgbImage;

// ============================================================================
// Image loading (PPM, BMP, PNG with pure-Rust zlib/DEFLATE)
// ============================================================================

impl RgbImage {
    pub fn load_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::decode_bytes(&bytes)
    }

    pub fn decode_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() >= 8 && &bytes[0..8] == b"\x89PNG\r\n\x1a\n" {
            decode_png(bytes)
        } else if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
            crate::media::jpeg::decode_jpeg(bytes)
        } else if bytes.len() >= 2 && &bytes[0..2] == b"BM" {
            decode_bmp(bytes)
        } else if bytes.len() >= 2 && (&bytes[0..2] == b"P6" || &bytes[0..2] == b"P3") {
            decode_ppm(bytes)
        } else {
            Err(Error::Media(
                "unsupported image format (supported: JPEG, PNG, BMP, PPM)".into(),
            ))
        }
    }
}

fn decode_ppm(bytes: &[u8]) -> Result<RgbImage> {
    let mut pos = 0usize;
    let next_token = |pos: &mut usize| -> Result<String> {
        while *pos < bytes.len() {
            if bytes[*pos] == b'#' {
                while *pos < bytes.len() && bytes[*pos] != b'\n' {
                    *pos += 1;
                }
            } else if bytes[*pos].is_ascii_whitespace() {
                *pos += 1;
            } else {
                break;
            }
        }
        let start = *pos;
        while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        if start == *pos {
            return Err(Error::Media("unexpected EOF in PPM header".into()));
        }
        Ok(String::from_utf8_lossy(&bytes[start..*pos]).into_owned())
    };

    let magic = next_token(&mut pos)?;
    let width: usize = next_token(&mut pos)?
        .parse()
        .map_err(|_| Error::Media("invalid PPM width".into()))?;
    let height: usize = next_token(&mut pos)?
        .parse()
        .map_err(|_| Error::Media("invalid PPM height".into()))?;
    let maxval: usize = next_token(&mut pos)?
        .parse()
        .map_err(|_| Error::Media("invalid PPM maxval".into()))?;
    if width == 0 || height == 0 {
        return Err(Error::Media("PPM dimensions must be non-zero".into()));
    }
    if maxval == 0 || maxval > 255 {
        return Err(Error::Media("only 8-bit PPM supported".into()));
    }
    let need = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| Error::Media("PPM dimensions overflow".into()))?;

    if magic == "P6" {
        if pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if need > bytes.len().saturating_sub(pos) {
            return Err(Error::Media("truncated P6 PPM data".into()));
        }
        Ok(RgbImage {
            width,
            height,
            data: bytes[pos..pos + need].to_vec(),
        })
    } else if magic == "P3" {
        let mut data = Vec::with_capacity(need.min(1024 * 1024));
        for _ in 0..need {
            let v: u8 = next_token(&mut pos)?
                .parse()
                .map_err(|_| Error::Media("invalid P3 pixel value".into()))?;
            data.push(v);
        }
        Ok(RgbImage {
            width,
            height,
            data,
        })
    } else {
        Err(Error::Media(format!("unsupported PPM magic: {magic}")))
    }
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16> {
    let slice = bytes
        .get(off..off + 2)
        .ok_or_else(|| Error::Media("unexpected EOF reading u16".into()))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| Error::Media("unexpected EOF reading u32".into()))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_i32_le(bytes: &[u8], off: usize) -> Result<i32> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| Error::Media("unexpected EOF reading i32".into()))?;
    Ok(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u32_be(bytes: &[u8], off: usize) -> Result<u32> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| Error::Media("unexpected EOF reading u32".into()))?;
    Ok(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn decode_bmp(bytes: &[u8]) -> Result<RgbImage> {
    if bytes.len() < 54 {
        return Err(Error::Media("BMP file too small".into()));
    }
    let data_offset = read_u32_le(bytes, 10)? as usize;
    let width = read_i32_le(bytes, 18)?;
    let height_signed = read_i32_le(bytes, 22)?;
    let bpp = read_u16_le(bytes, 28)?;
    let compression = read_u32_le(bytes, 30)?;

    if width <= 0 || height_signed == 0 || compression != 0 || (bpp != 24 && bpp != 32) {
        return Err(Error::Media(
            "only uncompressed 24-bit or 32-bit BMP supported".into(),
        ));
    }
    let w = width as usize;
    let h = height_signed.unsigned_abs() as usize;
    let top_down = height_signed < 0;
    let bytes_per_pixel = (bpp / 8) as usize;
    let row_bytes_unpadded = w
        .checked_mul(bytes_per_pixel)
        .ok_or_else(|| Error::Media("BMP width overflow".into()))?;
    let row_stride = row_bytes_unpadded
        .checked_add(3)
        .map(|v| (v / 4) * 4)
        .ok_or_else(|| Error::Media("BMP stride overflow".into()))?;
    let total_src = row_stride
        .checked_mul(h)
        .and_then(|n| data_offset.checked_add(n))
        .ok_or_else(|| Error::Media("BMP dimensions overflow".into()))?;
    if total_src > bytes.len() {
        return Err(Error::Media("truncated BMP pixel data".into()));
    }
    let out_len = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| Error::Media("BMP output size overflow".into()))?;

    let mut data = vec![0u8; out_len];
    for y in 0..h {
        let src_y = if top_down { y } else { h - 1 - y };
        let row = &bytes[data_offset + src_y * row_stride..];
        for x in 0..w {
            let b = row[x * bytes_per_pixel];
            let g = row[x * bytes_per_pixel + 1];
            let r = row[x * bytes_per_pixel + 2];
            let dst = (y * w + x) * 3;
            data[dst] = r;
            data[dst + 1] = g;
            data[dst + 2] = b;
        }
    }
    Ok(RgbImage {
        width: w,
        height: h,
        data,
    })
}

fn decode_png(bytes: &[u8]) -> Result<RgbImage> {
    let mut pos = 8usize;
    let mut width = 0usize;
    let mut height = 0usize;
    let mut color_type = 0u8;
    let mut idat = Vec::new();

    while pos.checked_add(12).is_some_and(|end| end <= bytes.len()) {
        let len = read_u32_be(bytes, pos)? as usize;
        let ctype = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| Error::Media("PNG chunk length overflow".into()))?;
        let next_pos = data_end
            .checked_add(4)
            .ok_or_else(|| Error::Media("PNG chunk offset overflow".into()))?;
        if next_pos > bytes.len() {
            return Err(Error::Media("truncated PNG chunk".into()));
        }
        let chunk = &bytes[data_start..data_end];
        match ctype {
            b"IHDR" => {
                if chunk.len() < 13 {
                    return Err(Error::Media("invalid PNG IHDR".into()));
                }
                width = read_u32_be(chunk, 0)? as usize;
                height = read_u32_be(chunk, 4)? as usize;
                let bit_depth = chunk[8];
                color_type = chunk[9];
                if bit_depth != 8 || chunk[12] != 0 {
                    return Err(Error::Media(
                        "only 8-bit non-interlaced PNG supported".into(),
                    ));
                }
            }
            b"IDAT" => idat.extend_from_slice(chunk),
            b"IEND" => break,
            _ => {}
        }
        pos = next_pos;
    }

    if width == 0 || height == 0 || idat.is_empty() {
        return Err(Error::Media("invalid PNG image".into()));
    }

    let bpp = match color_type {
        0 => 1usize, // grayscale
        2 => 3usize, // RGB
        6 => 4usize, // RGBA
        _ => {
            return Err(Error::Media(format!(
                "unsupported PNG color_type {color_type}"
            )))
        }
    };

    let row_bytes = width
        .checked_mul(bpp)
        .ok_or_else(|| Error::Media("PNG row_bytes overflow".into()))?;
    let expected_raw = row_bytes
        .checked_add(1)
        .and_then(|stride| height.checked_mul(stride))
        .ok_or_else(|| Error::Media("PNG dimensions overflow".into()))?;
    let recon_len = height
        .checked_mul(row_bytes)
        .ok_or_else(|| Error::Media("PNG image buffer overflow".into()))?;
    let raw = zlib_decompress(&idat, expected_raw)?;
    if raw.len() < expected_raw {
        return Err(Error::Media("decompressed PNG data too short".into()));
    }

    let mut recon = vec![0u8; recon_len];
    for y in 0..height {
        let filter = raw[y * (1 + row_bytes)];
        let src = &raw[y * (1 + row_bytes) + 1..y * (1 + row_bytes) + 1 + row_bytes];
        for x in 0..row_bytes {
            let a = if x >= bpp {
                recon[y * row_bytes + x - bpp]
            } else {
                0
            };
            let b = if y > 0 {
                recon[(y - 1) * row_bytes + x]
            } else {
                0
            };
            let c = if x >= bpp && y > 0 {
                recon[(y - 1) * row_bytes + x - bpp]
            } else {
                0
            };
            let val = match filter {
                0 => src[x],
                1 => src[x].wrapping_add(a),
                2 => src[x].wrapping_add(b),
                3 => src[x].wrapping_add(((a as u16 + b as u16) / 2) as u8),
                4 => src[x].wrapping_add(paeth(a, b, c)),
                _ => return Err(Error::Media(format!("invalid PNG filter {filter}"))),
            };
            recon[y * row_bytes + x] = val;
        }
    }

    let mut rgb = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let idx = y * row_bytes + x * bpp;
            match color_type {
                0 => {
                    let v = recon[idx];
                    rgb.extend_from_slice(&[v, v, v]);
                }
                2 | 6 => {
                    rgb.extend_from_slice(&[recon[idx], recon[idx + 1], recon[idx + 2]]);
                }
                _ => unreachable!(),
            }
        }
    }

    Ok(RgbImage {
        width,
        height,
        data: rgb,
    })
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

// Pure-Rust RFC 1950 (zlib) + RFC 1951 (DEFLATE) decompressor.
fn zlib_decompress(data: &[u8], max_out_len: usize) -> Result<Vec<u8>> {
    if data.len() < 6 {
        return Err(Error::Media("zlib stream too short".into()));
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 || !((cmf as u16) << 8 | flg as u16).is_multiple_of(31) {
        return Err(Error::Media("invalid zlib header".into()));
    }
    if (flg & 0x20) != 0 {
        return Err(Error::Media(
            "zlib preset dictionaries (FDICT) are not supported".into(),
        ));
    }
    inflate_raw(&data[2..], max_out_len)
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u32,
    bit_count: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_count: 0,
        }
    }

    fn ensure(&mut self, n: u32) {
        while self.bit_count < n && self.byte_pos < self.data.len() {
            self.bit_buf |= (self.data[self.byte_pos] as u32) << self.bit_count;
            self.byte_pos += 1;
            self.bit_count += 8;
        }
    }

    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        self.ensure(n);
        if self.bit_count < n {
            return Err(Error::Media("unexpected EOF in DEFLATE stream".into()));
        }
        let val = self.bit_buf & ((1u32 << n) - 1);
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bit_count & 7;
        self.bit_buf >>= drop;
        self.bit_count -= drop;
    }

    fn read_u16_aligned(&mut self) -> Result<u16> {
        self.align_byte();
        let lo = self.read_bits(8)? as u16;
        let hi = self.read_bits(8)? as u16;
        Ok(lo | (hi << 8))
    }
}

struct HuffmanTree {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffmanTree {
    fn from_lengths(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len as usize >= 16 {
                return Err(Error::Media("Huffman code length >= 16".into()));
            }
            if len > 0 {
                counts[len as usize] += 1;
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..16 {
            offsets[bits] = total;
            total += counts[bits];
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offsets[len as usize] as usize;
                symbols[idx] = sym as u16;
                offsets[len as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..16 {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(Error::Media("invalid Huffman code".into()))
    }
}

fn inflate_raw(data: &[u8], max_out_len: usize) -> Result<Vec<u8>> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut br = BitReader::new(data);
    let mut out = Vec::new();

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        if btype == 0 {
            let len = br.read_u16_aligned()? as usize;
            let nlen = br.read_u16_aligned()?;
            if (len as u16) != !nlen {
                return Err(Error::Media("DEFLATE stored block length mismatch".into()));
            }
            if out.len().saturating_add(len) > max_out_len {
                return Err(Error::Media(
                    "DEFLATE output exceeds expected image size".into(),
                ));
            }
            for _ in 0..len {
                out.push(br.read_bits(8)? as u8);
            }
        } else if btype == 1 || btype == 2 {
            let (lit_tree, dist_tree) = if btype == 1 {
                let mut lit_lens = vec![0u8; 288];
                for l in &mut lit_lens[0..144] {
                    *l = 8;
                }
                for l in &mut lit_lens[144..256] {
                    *l = 9;
                }
                for l in &mut lit_lens[256..280] {
                    *l = 7;
                }
                for l in &mut lit_lens[280..288] {
                    *l = 8;
                }
                let dist_lens = vec![5u8; 32];
                (
                    HuffmanTree::from_lengths(&lit_lens)?,
                    HuffmanTree::from_lengths(&dist_lens)?,
                )
            } else {
                let hlit = br.read_bits(5)? as usize + 257;
                let hdist = br.read_bits(5)? as usize + 1;
                let hclen = br.read_bits(4)? as usize + 4;
                let mut cl_lens = [0u8; 19];
                for i in 0..hclen {
                    cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                }
                let cl_tree = HuffmanTree::from_lengths(&cl_lens)?;
                let mut lengths = Vec::with_capacity(hlit + hdist);
                while lengths.len() < hlit + hdist {
                    let sym = cl_tree.decode(&mut br)?;
                    match sym {
                        0..=15 => lengths.push(sym as u8),
                        16 => {
                            let rep = br.read_bits(2)? as usize + 3;
                            let prev = *lengths.last().ok_or_else(|| {
                                Error::Media("DEFLATE repeat with empty lengths".into())
                            })?;
                            for _ in 0..rep {
                                lengths.push(prev);
                            }
                        }
                        17 => {
                            let rep = br.read_bits(3)? as usize + 3;
                            lengths.extend(std::iter::repeat_n(0, rep));
                        }
                        18 => {
                            let rep = br.read_bits(7)? as usize + 11;
                            lengths.extend(std::iter::repeat_n(0, rep));
                        }
                        _ => return Err(Error::Media("invalid code-length symbol".into())),
                    }
                }
                (
                    HuffmanTree::from_lengths(&lengths[..hlit])?,
                    HuffmanTree::from_lengths(&lengths[hlit..hlit + hdist])?,
                )
            };

            loop {
                let sym = lit_tree.decode(&mut br)? as usize;
                if sym < 256 {
                    if out.len() >= max_out_len {
                        return Err(Error::Media(
                            "DEFLATE output exceeds expected image size".into(),
                        ));
                    }
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else {
                    let len_idx = sym - 257;
                    if len_idx >= 29 {
                        return Err(Error::Media("invalid DEFLATE length symbol".into()));
                    }
                    let length = LEN_BASE[len_idx] + br.read_bits(LEN_EXTRA[len_idx])? as usize;
                    let dist_sym = dist_tree.decode(&mut br)? as usize;
                    if dist_sym >= 30 {
                        return Err(Error::Media("invalid DEFLATE distance symbol".into()));
                    }
                    let dist = DIST_BASE[dist_sym] + br.read_bits(DIST_EXTRA[dist_sym])? as usize;
                    if dist > out.len() {
                        return Err(Error::Media("DEFLATE distance out of range".into()));
                    }
                    if out.len().saturating_add(length) > max_out_len {
                        return Err(Error::Media(
                            "DEFLATE output exceeds expected image size".into(),
                        ));
                    }
                    for _ in 0..length {
                        let b = out[out.len() - dist];
                        out.push(b);
                    }
                }
            }
        } else {
            return Err(Error::Media("invalid DEFLATE block type".into()));
        }

        if bfinal != 0 {
            break;
        }
    }

    Ok(out)
}
