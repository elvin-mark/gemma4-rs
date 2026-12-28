//! Pure-Rust, zero-dependency JPEG decoder supporting baseline (SOF0),
//! extended sequential (SOF1), and progressive (SOF2) 8-bit JPEGs
//! (grayscale, YCbCr with any chroma subsampling, RGB, and restart intervals).

use crate::error::{Error, Result};
use crate::media::image::RgbImage;

const MAX_JPEG_DIM: usize = 16_384;
const MAX_JPEG_PIXELS: usize = 64_000_000;

/// Natural (row-major) index for each zig-zag position `0..64`.
const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Precomputed 1D IDCT cosine basis: `COS[u][x] = alpha(u) * cos((2x + 1) * u * pi / 16)`.
fn idct_basis() -> [[f32; 8]; 8] {
    let mut table = [[0.0f32; 8]; 8];
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    for (u, row) in table.iter_mut().enumerate() {
        let alpha = if u == 0 { inv_sqrt2 } else { 1.0 };
        for (x, cell) in row.iter_mut().enumerate() {
            let angle = ((2 * x + 1) * u) as f32 * std::f32::consts::PI / 16.0;
            *cell = 0.5 * alpha * angle.cos();
        }
    }
    table
}

/// Canonical JPEG Huffman table with an 8-bit fast lookup table + 16-bit fallback.
#[derive(Clone)]
struct HuffmanTable {
    /// Fast LUT indexed by top 8 bits: `(symbol, bit_len)` if `bit_len > 0 && bit_len <= 8`.
    fast: [(u8, u8); 256],
    /// Minimum code value of length `len` (`1..=16`).
    min_code: [i32; 17],
    /// Maximum code value of length `len` (`-1` if none).
    max_code: [i32; 17],
    /// Offset into `values` for codes of length `len`.
    val_offset: [usize; 17],
    /// Symbol values in canonical order.
    values: Vec<u8>,
}

impl HuffmanTable {
    fn build(counts: &[u8; 16], values: Vec<u8>) -> Result<Self> {
        let mut fast = [(0u8, 0u8); 256];
        let mut min_code = [0i32; 17];
        let mut max_code = [-1i32; 17];
        let mut val_offset = [0usize; 17];

        let mut code: i32 = 0;
        let mut idx = 0usize;
        for bits in 1..=16usize {
            let count = counts[bits - 1] as usize;
            if idx + count > values.len() {
                return Err(Error::Media("truncated JPEG Huffman symbol table".into()));
            }
            if count > 0 {
                min_code[bits] = code;
                val_offset[bits] = idx;
                for i in 0..count {
                    let sym = values[idx + i];
                    if bits <= 8 {
                        let shift = 8 - bits;
                        let base = (code as usize) << shift;
                        let fill = 1usize << shift;
                        if base + fill > 256 {
                            return Err(Error::Media("invalid JPEG Huffman code overflow".into()));
                        }
                        for slot in &mut fast[base..base + fill] {
                            *slot = (sym, bits as u8);
                        }
                    }
                    code += 1;
                }
                max_code[bits] = code - 1;
                idx += count;
            }
            code <<= 1;
        }
        if code > (1 << 17) {
            return Err(Error::Media("invalid JPEG Huffman tree".into()));
        }

        Ok(Self {
            fast,
            min_code,
            max_code,
            val_offset,
            values,
        })
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
    marker: Option<u8>,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            buf: 0,
            bits: 0,
            marker: None,
        }
    }

    #[inline]
    fn fill(&mut self) {
        while self.bits <= 56 {
            if self.marker.is_some() || self.pos >= self.data.len() {
                // Pad with 0 bits after marker/EOF so peek stays safe.
                self.buf <<= 8;
                self.bits += 8;
                continue;
            }
            let b = self.data[self.pos];
            self.pos += 1;
            if b == 0xFF {
                // Skip any fill 0xFF bytes
                while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
                    self.pos += 1;
                }
                if self.pos >= self.data.len() {
                    self.marker = Some(0xD9);
                    self.buf <<= 8;
                    self.bits += 8;
                    continue;
                }
                let next = self.data[self.pos];
                self.pos += 1;
                if next == 0x00 {
                    // Byte-stuffed literal 0xFF
                    self.buf = (self.buf << 8) | 0xFF;
                    self.bits += 8;
                } else {
                    self.marker = Some(next);
                    self.buf <<= 8;
                    self.bits += 8;
                }
            } else {
                self.buf = (self.buf << 8) | (b as u64);
                self.bits += 8;
            }
        }
    }

    #[inline]
    fn peek_bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        if self.bits < n {
            self.fill();
        }
        ((self.buf >> (self.bits - n)) & ((1u64 << n) - 1)) as u32
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek_bits(n);
        self.bits -= n;
        v
    }

    #[inline]
    fn decode_huffman(&mut self, table: &HuffmanTable) -> Result<u8> {
        if self.bits < 16 {
            self.fill();
        }
        let top8 = ((self.buf >> (self.bits - 8)) & 0xFF) as usize;
        let (sym, len) = table.fast[top8];
        if len != 0 {
            self.bits -= len as u32;
            return Ok(sym);
        }
        let mut code = top8 as i32;
        self.bits -= 8;
        for bits in 9..=16usize {
            let bit = self.read_bits(1) as i32;
            code = (code << 1) | bit;
            if table.max_code[bits] >= 0 && code <= table.max_code[bits] {
                let offset = table.val_offset[bits] + (code - table.min_code[bits]) as usize;
                return table
                    .values
                    .get(offset)
                    .copied()
                    .ok_or_else(|| Error::Media("JPEG Huffman symbol out of bounds".into()));
            }
        }
        Err(Error::Media("invalid JPEG Huffman code".into()))
    }

    /// Consume a restart marker (`RST0..RST7`) between restart intervals.
    fn consume_restart(&mut self) -> Result<()> {
        // Discard remaining padded bits in the current byte.
        self.buf = 0;
        self.bits = 0;
        if let Some(m) = self.marker.take() {
            if (0xD0..=0xD7).contains(&m) {
                return Ok(());
            }
            // Put non-restart marker back for the outer parser.
            self.marker = Some(m);
            return Ok(());
        }
        // Scan forward for 0xFF 0xD0..=0xD7 if not yet read into `self.marker`.
        while self.pos < self.data.len() {
            if self.data[self.pos] == 0xFF {
                while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
                    self.pos += 1;
                }
                if self.pos >= self.data.len() {
                    break;
                }
                let m = self.data[self.pos];
                self.pos += 1;
                if (0xD0..=0xD7).contains(&m) {
                    return Ok(());
                } else if m != 0x00 {
                    self.marker = Some(m);
                    return Ok(());
                }
            } else {
                self.pos += 1;
            }
        }
        Ok(())
    }

    /// Return the stream offset positioned right at the next marker (or EOF).
    fn finish_position(&self) -> usize {
        if self.marker.is_some() {
            self.pos.saturating_sub(2)
        } else {
            self.pos
        }
    }
}

#[inline]
fn receive_extend(val: u32, n: u32) -> i16 {
    if n == 0 {
        return 0;
    }
    let threshold = 1u32 << (n - 1);
    if val < threshold {
        (val as i32 - ((1i32 << n) - 1)) as i16
    } else {
        val as i16
    }
}

struct Component {
    id: u8,
    h_samp: usize,
    v_samp: usize,
    q_table: usize,
    blocks_x: usize,
    blocks_y: usize,
    /// Zig-zag ordered DCT coefficients per 8x8 block (`blocks_x * blocks_y` blocks).
    blocks: Vec<[i16; 64]>,
}

struct ScanComp {
    comp_idx: usize,
    dc_table: usize,
    ac_table: usize,
}

fn read_u16_be(bytes: &[u8], pos: usize) -> Result<u16> {
    if pos + 2 > bytes.len() {
        return Err(Error::Media("unexpected EOF in JPEG header".into()));
    }
    Ok(u16::from_be_bytes([bytes[pos], bytes[pos + 1]]))
}

/// Decode a JPEG image (baseline SOF0, extended sequential SOF1, or progressive SOF2) into RGB.
pub fn decode_jpeg(bytes: &[u8]) -> Result<RgbImage> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return Err(Error::Media("invalid JPEG SOI header".into()));
    }

    let mut pos = 2usize;
    let mut q_tables: [Option<[u16; 64]>; 4] = [None; 4];
    let mut dc_tables: [Option<HuffmanTable>; 4] = [None, None, None, None];
    let mut ac_tables: [Option<HuffmanTable>; 4] = [None, None, None, None];
    let mut restart_interval: usize = 0;
    let mut adobe_transform: Option<u8> = None;

    let mut width = 0usize;
    let mut height = 0usize;
    let mut is_progressive = false;
    let mut max_h = 1usize;
    let mut max_v = 1usize;
    let mut mcus_x = 0usize;
    let mut mcus_y = 0usize;
    let mut components: Vec<Component> = Vec::new();
    let mut saw_sof = false;
    let mut saw_sos = false;

    while pos < bytes.len() {
        // Find next marker 0xFF
        if bytes[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;

        if marker == 0x00 || (0xD0..=0xD7).contains(&marker) || marker == 0x01 {
            continue;
        }
        if marker == 0xD9 {
            // EOI
            break;
        }

        let seg_len = read_u16_be(bytes, pos)? as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            return Err(Error::Media(format!(
                "invalid JPEG segment length {seg_len} for marker 0xFF{marker:02X}"
            )));
        }
        let seg = &bytes[pos + 2..pos + seg_len];
        pos += seg_len;

        match marker {
            // DQT: Define Quantization Table(s)
            0xDB => {
                let mut sp = 0usize;
                while sp < seg.len() {
                    let info = seg[sp];
                    sp += 1;
                    let pq = (info >> 4) as usize;
                    let tq = (info & 0x0F) as usize;
                    if tq >= 4 {
                        return Err(Error::Media(format!("invalid JPEG DQT table id {tq}")));
                    }
                    let mut qt = [0u16; 64];
                    if pq == 0 {
                        if sp + 64 > seg.len() {
                            return Err(Error::Media("truncated 8-bit JPEG DQT".into()));
                        }
                        for i in 0..64 {
                            qt[i] = seg[sp + i] as u16;
                        }
                        sp += 64;
                    } else if pq == 1 {
                        if sp + 128 > seg.len() {
                            return Err(Error::Media("truncated 16-bit JPEG DQT".into()));
                        }
                        for i in 0..64 {
                            qt[i] = u16::from_be_bytes([seg[sp + 2 * i], seg[sp + 2 * i + 1]]);
                        }
                        sp += 128;
                    } else {
                        return Err(Error::Media(format!("unsupported JPEG DQT precision {pq}")));
                    }
                    q_tables[tq] = Some(qt);
                }
            }
            // DHT: Define Huffman Table(s)
            0xC4 => {
                let mut sp = 0usize;
                while sp < seg.len() {
                    if sp + 17 > seg.len() {
                        return Err(Error::Media("truncated JPEG DHT header".into()));
                    }
                    let info = seg[sp];
                    sp += 1;
                    let tc = (info >> 4) as usize;
                    let th = (info & 0x0F) as usize;
                    if tc > 1 || th >= 4 {
                        return Err(Error::Media(format!("invalid JPEG DHT class={tc} id={th}")));
                    }
                    let mut counts = [0u8; 16];
                    counts.copy_from_slice(&seg[sp..sp + 16]);
                    sp += 16;
                    let total: usize = counts.iter().map(|&c| c as usize).sum();
                    if sp + total > seg.len() {
                        return Err(Error::Media("truncated JPEG DHT values".into()));
                    }
                    let vals = seg[sp..sp + total].to_vec();
                    sp += total;
                    let table = HuffmanTable::build(&counts, vals)?;
                    if tc == 0 {
                        dc_tables[th] = Some(table);
                    } else {
                        ac_tables[th] = Some(table);
                    }
                }
            }
            // DRI: Define Restart Interval
            0xDD => {
                if seg.len() < 2 {
                    return Err(Error::Media("truncated JPEG DRI".into()));
                }
                restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
            }
            // APP14: Adobe color transform marker
            0xEE => {
                if seg.len() >= 12 && &seg[0..5] == b"Adobe" {
                    adobe_transform = Some(seg[11]);
                }
            }
            // SOF0 (baseline), SOF1 (extended sequential), SOF2 (progressive)
            0xC0..=0xC2 => {
                if seg.len() < 6 {
                    return Err(Error::Media("truncated JPEG SOF".into()));
                }
                let precision = seg[0];
                if precision != 8 {
                    return Err(Error::Media(format!(
                        "unsupported JPEG bit precision {precision} (only 8-bit supported)"
                    )));
                }
                height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
                width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
                let nf = seg[5] as usize;
                if width == 0
                    || height == 0
                    || width > MAX_JPEG_DIM
                    || height > MAX_JPEG_DIM
                    || width.saturating_mul(height) > MAX_JPEG_PIXELS
                {
                    return Err(Error::Media(format!(
                        "invalid or oversized JPEG dimensions {width}x{height}"
                    )));
                }
                if nf != 1 && nf != 3 && nf != 4 {
                    return Err(Error::Media(format!(
                        "unsupported JPEG component count {nf}"
                    )));
                }
                if seg.len() < 6 + nf * 3 {
                    return Err(Error::Media("truncated JPEG SOF components".into()));
                }
                is_progressive = marker == 0xC2;
                max_h = 1;
                max_v = 1;
                let mut raw_comps = Vec::with_capacity(nf);
                for c in 0..nf {
                    let id = seg[6 + c * 3];
                    let hv = seg[6 + c * 3 + 1];
                    let h = (hv >> 4) as usize;
                    let v = (hv & 0x0F) as usize;
                    let qt = seg[6 + c * 3 + 2] as usize;
                    if h == 0 || h > 4 || v == 0 || v > 4 || qt >= 4 {
                        return Err(Error::Media(format!(
                            "invalid JPEG component sampling h={h} v={v} qt={qt}"
                        )));
                    }
                    max_h = max_h.max(h);
                    max_v = max_v.max(v);
                    raw_comps.push((id, h, v, qt));
                }
                let mcu_w = max_h * 8;
                let mcu_h = max_v * 8;
                mcus_x = width.div_ceil(mcu_w);
                mcus_y = height.div_ceil(mcu_h);

                components.clear();
                for (id, h_samp, v_samp, q_table) in raw_comps {
                    let blocks_x = mcus_x * h_samp;
                    let blocks_y = mcus_y * v_samp;
                    let num_blocks = blocks_x
                        .checked_mul(blocks_y)
                        .ok_or_else(|| Error::Media("JPEG block count overflow".into()))?;
                    components.push(Component {
                        id,
                        h_samp,
                        v_samp,
                        q_table,
                        blocks_x,
                        blocks_y,
                        blocks: vec![[0i16; 64]; num_blocks],
                    });
                }
                saw_sof = true;
            }
            // Unsupported SOF types (lossless, arithmetic, hierarchical)
            0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                return Err(Error::Media(format!(
                    "unsupported JPEG frame type 0xFF{marker:02X}"
                )));
            }
            // SOS: Start of Scan
            0xDA => {
                if !saw_sof {
                    return Err(Error::Media("JPEG SOS before SOF".into()));
                }
                if seg.is_empty() {
                    return Err(Error::Media("truncated JPEG SOS".into()));
                }
                let ns = seg[0] as usize;
                if ns == 0 || seg.len() < 1 + ns * 2 + 3 {
                    return Err(Error::Media("truncated JPEG SOS component table".into()));
                }
                let mut scan_comps = Vec::with_capacity(ns);
                for c in 0..ns {
                    let cid = seg[1 + c * 2];
                    let td_ta = seg[1 + c * 2 + 1];
                    let dc_table = (td_ta >> 4) as usize;
                    let ac_table = (td_ta & 0x0F) as usize;
                    let comp_idx = components
                        .iter()
                        .position(|comp| comp.id == cid)
                        .ok_or_else(|| Error::Media(format!("unknown JPEG component id {cid}")))?;
                    if dc_table >= 4 || ac_table >= 4 {
                        return Err(Error::Media("invalid JPEG SOS Huffman table index".into()));
                    }
                    scan_comps.push(ScanComp {
                        comp_idx,
                        dc_table,
                        ac_table,
                    });
                }
                let ss = seg[1 + ns * 2] as usize;
                let se = seg[1 + ns * 2 + 1] as usize;
                let ah_al = seg[1 + ns * 2 + 2];
                let ah = (ah_al >> 4) as u32;
                let al = (ah_al & 0x0F) as u32;
                if ss > se || se >= 64 {
                    return Err(Error::Media(format!(
                        "invalid JPEG spectral selection Ss={ss} Se={se}"
                    )));
                }

                let mut reader = BitReader::new(bytes, pos);
                if !is_progressive {
                    decode_sequential_scan(
                        &mut reader,
                        &mut components,
                        &scan_comps,
                        &dc_tables,
                        &ac_tables,
                        mcus_x,
                        mcus_y,
                        width,
                        height,
                        max_h,
                        max_v,
                        restart_interval,
                    )?;
                } else {
                    decode_progressive_scan(
                        &mut reader,
                        &mut components,
                        &scan_comps,
                        &dc_tables,
                        &ac_tables,
                        mcus_x,
                        mcus_y,
                        width,
                        height,
                        max_h,
                        max_v,
                        restart_interval,
                        ss,
                        se,
                        ah,
                        al,
                    )?;
                }
                pos = reader.finish_position();
                saw_sos = true;
            }
            // APPn, COM, etc.: skip
            _ => {}
        }
    }

    if !saw_sof || !saw_sos {
        return Err(Error::Media("incomplete JPEG (missing SOF or SOS)".into()));
    }

    // Reconstruct pixel planes via dequantization + 2D IDCT
    let basis = idct_basis();
    let mut planes: Vec<(usize, usize, Vec<u8>)> = Vec::with_capacity(components.len());
    for comp in &components {
        let qt = q_tables[comp.q_table]
            .ok_or_else(|| Error::Media(format!("missing JPEG Q-table {}", comp.q_table)))?;
        let plane_w = comp.blocks_x * 8;
        let plane_h = comp.blocks_y * 8;
        let mut plane = vec![0u8; plane_w * plane_h];

        for by in 0..comp.blocks_y {
            for bx in 0..comp.blocks_x {
                let block = &comp.blocks[by * comp.blocks_x + bx];
                let mut deq = [0.0f32; 64];
                for z in 0..64 {
                    deq[ZIGZAG[z]] = (block[z] as i32 * qt[z] as i32) as f32;
                }
                let pixels = idct_8x8(&deq, &basis);
                for py in 0..8 {
                    let dst_row = (by * 8 + py) * plane_w + bx * 8;
                    plane[dst_row..dst_row + 8].copy_from_slice(&pixels[py * 8..py * 8 + 8]);
                }
            }
        }
        planes.push((plane_w, plane_h, plane));
    }

    // Determine whether 3-component image is RGB or YCbCr
    let is_rgb = components.len() == 3
        && (adobe_transform == Some(0)
            || (components[0].id == b'R' && components[1].id == b'G' && components[2].id == b'B'));

    let mut rgb = vec![0u8; width * height * 3];
    for y in 0..height {
        for x in 0..width {
            let out_idx = (y * width + x) * 3;
            match components.len() {
                1 => {
                    let (pw, _, ref p0) = planes[0];
                    let v = p0[y * pw + x];
                    rgb[out_idx] = v;
                    rgb[out_idx + 1] = v;
                    rgb[out_idx + 2] = v;
                }
                3 => {
                    let c0 = sample_plane(&planes[0], &components[0], x, y, max_h, max_v);
                    let c1 = sample_plane(&planes[1], &components[1], x, y, max_h, max_v);
                    let c2 = sample_plane(&planes[2], &components[2], x, y, max_h, max_v);
                    if is_rgb {
                        rgb[out_idx] = c0;
                        rgb[out_idx + 1] = c1;
                        rgb[out_idx + 2] = c2;
                    } else {
                        let (r, g, b) = ycbcr_to_rgb(c0, c1, c2);
                        rgb[out_idx] = r;
                        rgb[out_idx + 1] = g;
                        rgb[out_idx + 2] = b;
                    }
                }
                4 => {
                    // CMYK or Adobe YCCK -> RGB
                    let c0 = sample_plane(&planes[0], &components[0], x, y, max_h, max_v);
                    let c1 = sample_plane(&planes[1], &components[1], x, y, max_h, max_v);
                    let c2 = sample_plane(&planes[2], &components[2], x, y, max_h, max_v);
                    let k =
                        sample_plane(&planes[3], &components[3], x, y, max_h, max_v) as f32 / 255.0;
                    let (c, m, yy) = if adobe_transform == Some(2) {
                        ycbcr_to_rgb(c0, c1, c2)
                    } else {
                        (c0, c1, c2)
                    };
                    rgb[out_idx] = (c as f32 * k).round().clamp(0.0, 255.0) as u8;
                    rgb[out_idx + 1] = (m as f32 * k).round().clamp(0.0, 255.0) as u8;
                    rgb[out_idx + 2] = (yy as f32 * k).round().clamp(0.0, 255.0) as u8;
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

#[inline]
fn sample_plane(
    plane: &(usize, usize, Vec<u8>),
    comp: &Component,
    x: usize,
    y: usize,
    max_h: usize,
    max_v: usize,
) -> u8 {
    let sx = (x * comp.h_samp) / max_h;
    let sy = (y * comp.v_samp) / max_v;
    plane.2[sy * plane.0 + sx]
}

#[inline]
fn ycbcr_to_rgb(y: u8, cb: u8, cr: u8) -> (u8, u8, u8) {
    let yf = y as f32;
    let cbf = cb as f32 - 128.0;
    let crf = cr as f32 - 128.0;
    let r = (yf + 1.402 * crf).round().clamp(0.0, 255.0) as u8;
    let g = (yf - 0.344_136 * cbf - 0.714_136 * crf)
        .round()
        .clamp(0.0, 255.0) as u8;
    let b = (yf + 1.772 * cbf).round().clamp(0.0, 255.0) as u8;
    (r, g, b)
}

/// Separable 2D 8×8 inverse DCT with `+128` level shift and clamping to `0..=255`.
fn idct_8x8(coeffs: &[f32; 64], basis: &[[f32; 8]; 8]) -> [u8; 64] {
    let mut tmp = [0.0f32; 64];
    // 1D IDCT along rows
    for y in 0..8 {
        let row = &coeffs[y * 8..y * 8 + 8];
        for x in 0..8 {
            let mut sum = 0.0f32;
            for u in 0..8 {
                sum += row[u] * basis[u][x];
            }
            tmp[y * 8 + x] = sum;
        }
    }
    // 1D IDCT along columns
    let mut out = [0u8; 64];
    for x in 0..8 {
        for y in 0..8 {
            let mut sum = 0.0f32;
            for v in 0..8 {
                sum += tmp[v * 8 + x] * basis[v][y];
            }
            out[y * 8 + x] = (sum + 128.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn decode_sequential_block(
    reader: &mut BitReader<'_>,
    dc_table: &HuffmanTable,
    ac_table: &HuffmanTable,
    dc_pred: &mut i16,
    block: &mut [i16; 64],
) -> Result<()> {
    // DC coefficient
    let s = reader.decode_huffman(dc_table)? as u32;
    if s > 15 {
        return Err(Error::Media(format!("invalid JPEG DC category {s}")));
    }
    let diff = if s == 0 {
        0
    } else {
        receive_extend(reader.read_bits(s), s)
    };
    *dc_pred = dc_pred.wrapping_add(diff);
    block[0] = *dc_pred;

    // AC coefficients
    let mut k = 1usize;
    while k < 64 {
        let rs = reader.decode_huffman(ac_table)?;
        let run = (rs >> 4) as usize;
        let size = (rs & 0x0F) as u32;
        if size == 0 {
            if run == 15 {
                k += 16;
            } else {
                break; // EOB
            }
        } else {
            k += run;
            if k >= 64 {
                return Err(Error::Media(
                    "JPEG AC coefficient index out of bounds".into(),
                ));
            }
            block[k] = receive_extend(reader.read_bits(size), size);
            k += 1;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_sequential_scan(
    reader: &mut BitReader<'_>,
    components: &mut [Component],
    scan_comps: &[ScanComp],
    dc_tables: &[Option<HuffmanTable>; 4],
    ac_tables: &[Option<HuffmanTable>; 4],
    mcus_x: usize,
    mcus_y: usize,
    width: usize,
    height: usize,
    max_h: usize,
    max_v: usize,
    restart_interval: usize,
) -> Result<()> {
    let mut dc_pred = vec![0i16; scan_comps.len()];
    let mut mcu_count = 0usize;

    if scan_comps.len() == 1 {
        // Non-interleaved scan: iterate actual component blocks
        let sc = &scan_comps[0];
        let dc_t = dc_tables[sc.dc_table]
            .as_ref()
            .ok_or_else(|| Error::Media("missing JPEG DC Huffman table".into()))?;
        let ac_t = ac_tables[sc.ac_table]
            .as_ref()
            .ok_or_else(|| Error::Media("missing JPEG AC Huffman table".into()))?;
        let comp = &mut components[sc.comp_idx];
        let actual_bx = (width * comp.h_samp).div_ceil(max_h * 8).min(comp.blocks_x);
        let actual_by = (height * comp.v_samp)
            .div_ceil(max_v * 8)
            .min(comp.blocks_y);

        for by in 0..actual_by {
            for bx in 0..actual_bx {
                if restart_interval > 0
                    && mcu_count > 0
                    && mcu_count.is_multiple_of(restart_interval)
                {
                    reader.consume_restart()?;
                    dc_pred[0] = 0;
                }
                let idx = by * comp.blocks_x + bx;
                decode_sequential_block(
                    reader,
                    dc_t,
                    ac_t,
                    &mut dc_pred[0],
                    &mut comp.blocks[idx],
                )?;
                mcu_count += 1;
            }
        }
    } else {
        // Interleaved scan
        for my in 0..mcus_y {
            for mx in 0..mcus_x {
                if restart_interval > 0
                    && mcu_count > 0
                    && mcu_count.is_multiple_of(restart_interval)
                {
                    reader.consume_restart()?;
                    dc_pred.fill(0);
                }
                for (si, sc) in scan_comps.iter().enumerate() {
                    let dc_t = dc_tables[sc.dc_table]
                        .as_ref()
                        .ok_or_else(|| Error::Media("missing JPEG DC Huffman table".into()))?;
                    let ac_t = ac_tables[sc.ac_table]
                        .as_ref()
                        .ok_or_else(|| Error::Media("missing JPEG AC Huffman table".into()))?;
                    let comp = &mut components[sc.comp_idx];
                    for v in 0..comp.v_samp {
                        for h in 0..comp.h_samp {
                            let bx = mx * comp.h_samp + h;
                            let by = my * comp.v_samp + v;
                            let idx = by * comp.blocks_x + bx;
                            decode_sequential_block(
                                reader,
                                dc_t,
                                ac_t,
                                &mut dc_pred[si],
                                &mut comp.blocks[idx],
                            )?;
                        }
                    }
                }
                mcu_count += 1;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn decode_progressive_scan(
    reader: &mut BitReader<'_>,
    components: &mut [Component],
    scan_comps: &[ScanComp],
    dc_tables: &[Option<HuffmanTable>; 4],
    ac_tables: &[Option<HuffmanTable>; 4],
    mcus_x: usize,
    mcus_y: usize,
    width: usize,
    height: usize,
    max_h: usize,
    max_v: usize,
    restart_interval: usize,
    ss: usize,
    se: usize,
    ah: u32,
    al: u32,
) -> Result<()> {
    let mut dc_pred = vec![0i16; scan_comps.len()];
    let mut eobrun: usize = 0;
    let mut mcu_count = 0usize;

    if ss == 0 {
        // DC scan (first or refinement)
        if scan_comps.len() == 1 {
            let sc = &scan_comps[0];
            let comp = &mut components[sc.comp_idx];
            let actual_bx = (width * comp.h_samp).div_ceil(max_h * 8).min(comp.blocks_x);
            let actual_by = (height * comp.v_samp)
                .div_ceil(max_v * 8)
                .min(comp.blocks_y);
            for by in 0..actual_by {
                for bx in 0..actual_bx {
                    if restart_interval > 0
                        && mcu_count > 0
                        && mcu_count.is_multiple_of(restart_interval)
                    {
                        reader.consume_restart()?;
                        dc_pred[0] = 0;
                    }
                    let idx = by * comp.blocks_x + bx;
                    if ah == 0 {
                        let dc_t = dc_tables[sc.dc_table]
                            .as_ref()
                            .ok_or_else(|| Error::Media("missing JPEG DC Huffman table".into()))?;
                        let s = reader.decode_huffman(dc_t)? as u32;
                        let diff = if s == 0 {
                            0
                        } else {
                            receive_extend(reader.read_bits(s), s)
                        };
                        dc_pred[0] = dc_pred[0].wrapping_add(diff);
                        comp.blocks[idx][0] = dc_pred[0].wrapping_shl(al);
                    } else {
                        let bit = reader.read_bits(1) as i16;
                        comp.blocks[idx][0] |= bit.wrapping_shl(al);
                    }
                    mcu_count += 1;
                }
            }
        } else {
            for my in 0..mcus_y {
                for mx in 0..mcus_x {
                    if restart_interval > 0
                        && mcu_count > 0
                        && mcu_count.is_multiple_of(restart_interval)
                    {
                        reader.consume_restart()?;
                        dc_pred.fill(0);
                    }
                    for (si, sc) in scan_comps.iter().enumerate() {
                        let comp = &mut components[sc.comp_idx];
                        for v in 0..comp.v_samp {
                            for h in 0..comp.h_samp {
                                let idx =
                                    (my * comp.v_samp + v) * comp.blocks_x + (mx * comp.h_samp + h);
                                if ah == 0 {
                                    let dc_t =
                                        dc_tables[sc.dc_table].as_ref().ok_or_else(|| {
                                            Error::Media("missing JPEG DC Huffman table".into())
                                        })?;
                                    let s = reader.decode_huffman(dc_t)? as u32;
                                    let diff = if s == 0 {
                                        0
                                    } else {
                                        receive_extend(reader.read_bits(s), s)
                                    };
                                    dc_pred[si] = dc_pred[si].wrapping_add(diff);
                                    comp.blocks[idx][0] = dc_pred[si].wrapping_shl(al);
                                } else {
                                    let bit = reader.read_bits(1) as i16;
                                    comp.blocks[idx][0] |= bit.wrapping_shl(al);
                                }
                            }
                        }
                    }
                    mcu_count += 1;
                }
            }
        }
    } else {
        // AC scan (always single component per JPEG spec)
        if scan_comps.len() != 1 {
            return Err(Error::Media(
                "progressive JPEG AC scan must have exactly 1 component".into(),
            ));
        }
        let sc = &scan_comps[0];
        let ac_t = ac_tables[sc.ac_table]
            .as_ref()
            .ok_or_else(|| Error::Media("missing JPEG AC Huffman table".into()))?;
        let comp = &mut components[sc.comp_idx];
        let actual_bx = (width * comp.h_samp).div_ceil(max_h * 8).min(comp.blocks_x);
        let actual_by = (height * comp.v_samp)
            .div_ceil(max_v * 8)
            .min(comp.blocks_y);

        for by in 0..actual_by {
            for bx in 0..actual_bx {
                if restart_interval > 0
                    && mcu_count > 0
                    && mcu_count.is_multiple_of(restart_interval)
                {
                    reader.consume_restart()?;
                    eobrun = 0;
                }
                let block = &mut comp.blocks[by * comp.blocks_x + bx];
                if ah == 0 {
                    decode_progressive_ac_first(reader, ac_t, block, ss, se, al, &mut eobrun)?;
                } else {
                    decode_progressive_ac_refine(reader, ac_t, block, ss, se, al, &mut eobrun)?;
                }
                mcu_count += 1;
            }
        }
    }
    Ok(())
}

fn decode_progressive_ac_first(
    reader: &mut BitReader<'_>,
    ac_table: &HuffmanTable,
    block: &mut [i16; 64],
    ss: usize,
    se: usize,
    al: u32,
    eobrun: &mut usize,
) -> Result<()> {
    if *eobrun > 0 {
        *eobrun -= 1;
        return Ok(());
    }
    let mut k = ss;
    while k <= se {
        let rs = reader.decode_huffman(ac_table)?;
        let run = (rs >> 4) as usize;
        let size = (rs & 0x0F) as u32;
        if size == 0 {
            if run == 15 {
                k += 16;
            } else {
                *eobrun = (1usize << run) + reader.read_bits(run as u32) as usize - 1;
                break;
            }
        } else {
            k += run;
            if k > se {
                return Err(Error::Media("progressive JPEG AC first overflow".into()));
            }
            block[k] = receive_extend(reader.read_bits(size), size).wrapping_shl(al);
            k += 1;
        }
    }
    Ok(())
}

fn decode_progressive_ac_refine(
    reader: &mut BitReader<'_>,
    ac_table: &HuffmanTable,
    block: &mut [i16; 64],
    ss: usize,
    se: usize,
    al: u32,
    eobrun: &mut usize,
) -> Result<()> {
    let p1 = 1i16.wrapping_shl(al);
    let m1 = (-1i16).wrapping_shl(al);
    let mut k = ss;

    if *eobrun == 0 {
        while k <= se {
            let rs = reader.decode_huffman(ac_table)?;
            let mut run = (rs >> 4) as usize;
            let size = (rs & 0x0F) as u32;
            let new_val = if size == 0 {
                if run != 15 {
                    *eobrun = (1usize << run) + reader.read_bits(run as u32) as usize;
                    break;
                }
                0i16
            } else if size == 1 {
                if reader.read_bits(1) != 0 {
                    p1
                } else {
                    m1
                }
            } else {
                return Err(Error::Media(
                    "invalid progressive JPEG AC refine size".into(),
                ));
            };

            while k <= se {
                if block[k] != 0 {
                    if reader.read_bits(1) != 0 && (block[k] & p1) == 0 {
                        block[k] = if block[k] > 0 {
                            block[k].wrapping_add(p1)
                        } else {
                            block[k].wrapping_add(m1)
                        };
                    }
                } else {
                    if run == 0 {
                        block[k] = new_val;
                        k += 1;
                        break;
                    }
                    run -= 1;
                }
                k += 1;
            }
        }
    }

    if *eobrun > 0 {
        while k <= se {
            if block[k] != 0 && reader.read_bits(1) != 0 && (block[k] & p1) == 0 {
                block[k] = if block[k] > 0 {
                    block[k].wrapping_add(p1)
                } else {
                    block[k].wrapping_add(m1)
                };
            }
            k += 1;
        }
        *eobrun -= 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid 8×8 grayscale baseline JPEG with a constant luma `val`.
    fn make_solid_gray_jpeg(val: u8) -> Vec<u8> {
        let mut out = Vec::new();
        // SOI
        out.extend_from_slice(&[0xFF, 0xD8]);
        // DQT (table 0, all 1s)
        out.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
        out.extend_from_slice(&[1u8; 64]);
        // SOF0: 8-bit, 8x8, 1 component (id=1, 1x1, qt=0)
        out.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00,
        ]);
        // DHT DC table 0: symbols 0..=11 using 4-bit codes (12 symbols of length 4)
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x1F, 0x00]);
        let mut counts = [0u8; 16];
        counts[3] = 12; // 12 codes of length 4
        out.extend_from_slice(&counts);
        for s in 0u8..12 {
            out.push(s);
        }
        // DHT AC table 0: single symbol 0x00 (EOB) of length 1 (code = 0)
        out.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x10]);
        let mut ac_counts = [0u8; 16];
        ac_counts[0] = 1;
        out.extend_from_slice(&ac_counts);
        out.push(0x00);

        // SOS: 1 component (id=1, dc=0, ac=0), Ss=0, Se=63, Ah/Al=0
        out.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);

        // DC coefficient for constant block of `val`: (val - 128) * 8
        let dc = (val as i32 - 128) * 8;
        let abs_dc = dc.unsigned_abs();
        let cat = if abs_dc == 0 {
            0u32
        } else {
            32 - abs_dc.leading_zeros()
        };
        let extra = if cat == 0 {
            0u32
        } else if dc > 0 {
            dc as u32
        } else {
            ((1i32 << cat) - 1 + dc) as u32
        };

        // Pack: 4-bit Huffman code for `cat` (= cat), `cat` extra bits, 1-bit EOB (0)
        let mut bitbuf = 0u32;
        let mut bitlen = 0u32;
        let mut push_bits = |v: u32, n: u32| {
            bitbuf = (bitbuf << n) | (v & ((1u32 << n) - 1));
            bitlen += n;
            while bitlen >= 8 {
                let byte = ((bitbuf >> (bitlen - 8)) & 0xFF) as u8;
                out.push(byte);
                if byte == 0xFF {
                    out.push(0x00);
                }
                bitlen -= 8;
            }
        };
        push_bits(cat, 4);
        if cat > 0 {
            push_bits(extra, cat);
        }
        push_bits(0, 1); // EOB
        drop(push_bits);
        if bitlen > 0 {
            let rem = 8 - bitlen;
            let byte = (((bitbuf << rem) | ((1u32 << rem) - 1)) & 0xFF) as u8;
            out.push(byte);
            if byte == 0xFF {
                out.push(0x00);
            }
        }

        // EOI
        out.extend_from_slice(&[0xFF, 0xD9]);
        out
    }

    #[test]
    fn decodes_solid_grayscale_baseline_jpeg() {
        for expected in [0u8, 64, 128, 200, 255] {
            let jpeg = make_solid_gray_jpeg(expected);
            let img = RgbImage::decode_bytes(&jpeg).expect("should decode JPEG");
            assert_eq!(img.width, 8);
            assert_eq!(img.height, 8);
            assert_eq!(img.data.len(), 8 * 8 * 3);
            for &px in &img.data {
                assert!(
                    (px as i16 - expected as i16).abs() <= 1,
                    "expected ~{expected}, got {px}"
                );
            }
        }
    }

    #[test]
    fn decodes_repo_banner_jpeg_if_present() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/banner.jpg");
        if path.exists() {
            let img = RgbImage::load_file(&path).expect("should decode docs/banner.jpg");
            assert!(img.width > 100 && img.height > 50);
            assert_eq!(img.data.len(), img.width * img.height * 3);
            let min_v = *img.data.iter().min().unwrap();
            let max_v = *img.data.iter().max().unwrap();
            assert!(
                max_v - min_v > 50,
                "decoded banner should have real pixel range"
            );
        }
    }

    #[test]
    fn rejects_truncated_or_invalid_jpeg_gracefully() {
        assert!(decode_jpeg(&[]).is_err());
        assert!(decode_jpeg(&[0xFF, 0xD8]).is_err());
        assert!(decode_jpeg(&[0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x02]).is_err());
        assert!(decode_jpeg(&[0xFF, 0xD8, 0xFF, 0xD9]).is_err());

        // Every prefix truncation and 200 deterministic single-byte mutations of a valid JPEG
        // must return Ok or Err without panicking.
        let valid = make_solid_gray_jpeg(128);
        for cut in 0..valid.len() {
            let _ = decode_jpeg(&valid[..cut]);
        }
        let mut rng = 0xdead_beef_cafe_babeu64;
        for _ in 0..200 {
            let mut mutated = valid.clone();
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let idx = (rng as usize) % mutated.len();
            mutated[idx] ^= ((rng >> 16) as u8).max(1);
            let _ = decode_jpeg(&mutated);
        }
    }
}
