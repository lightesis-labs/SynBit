//! A table of 32-bit columns in one file that describes itself ("SBCL" format version 2; version 1,
//! which has no chunk bounds, is still read). synbit/columns.py is the independent reference and its
//! docstring describes the layout: prefix (magic, version, header length, columns, rows, rows per
//! bounds chunk), one record per column, header CRC32, the chunk bounds of every column in one block,
//! then every column's values (and optional validity bits) at a multiple of 4096 bytes.
//! tests/data/sample.sbcl is written by both implementations from the same table: each
//! must reproduce it byte for byte and read it back.
use crate::Result;

const MAGIC: u32 = 0x4C43_4253;
const VERSION: u32 = 2;
const ALIGN: usize = 4096;
/// Rows per chunk of the bounds `write` records for the file server's use: the same default as Python's.
pub const ZONE_ROWS: u32 = 1 << 16;
const PREFIX: usize = 24;
const TAIL: usize = 26;
const ZONE_HEAD: usize = 4;
const ZONE_TAIL: usize = 12;
const MAX_NAME_BYTES: usize = 255;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    I32,
    U32,
    F32,
}

impl Kind {
    const ALL: [Kind; 3] = [Kind::I32, Kind::U32, Kind::F32];
    pub fn name(self) -> &'static str {
        ["i32", "u32", "f32"][self as usize]
    }
}

/// Values are kept as the 32-bit words of the file, whatever the type, as a kernel's table is.
/// `present` is one bit per row (least significant first, 1 = present); None: every row is.
#[derive(Clone, Debug, PartialEq)]
pub struct Column {
    pub name: String,
    pub kind: Kind,
    pub words: Vec<u32>,
    pub present: Option<Vec<u32>>,
}

const CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & 0u32.wrapping_sub(crc & 1));
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
};

fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0u32, |crc, &b| (crc >> 8) ^ CRC_TABLE[((crc ^ b as u32) & 255) as usize])
}

fn up_to(n: usize, to: usize) -> usize {
    n.div_ceil(to) * to
}

fn up(n: usize) -> usize {
    up_to(n, ALIGN)
}

/// The (low, high) words of every chunk of `zone_rows` rows, as the file stores them: the present
/// values only; no present row gives (largest, smallest); a float chunk with a NaN gives (-inf, +inf);
/// -0.0 is stored as +0.0.
fn zones(column: &Column, rows: usize, zone_rows: usize) -> Vec<u32> {
    let present = |i: usize| column.present.as_ref().map_or(true, |bits| bits[i / 32] >> (i % 32) & 1 == 1);
    let mut out = Vec::new();
    for start in (0..rows).step_by(zone_rows) {
        let end = (start + zone_rows).min(rows);
        let seen = (start..end).filter(|&i| present(i)).map(|i| column.words[i]);
        let (low, high) = match column.kind {
            Kind::I32 => {
                let (l, h) = seen.fold((i32::MAX, i32::MIN), |(l, h), w| (l.min(w as i32), h.max(w as i32)));
                (l as u32, h as u32)
            }
            Kind::U32 => seen.fold((u32::MAX, 0), |(l, h), w| (l.min(w), h.max(w))),
            Kind::F32 => {
                let mut nan = false;
                let (mut l, mut h) = (f32::INFINITY, f32::NEG_INFINITY);
                for w in seen {
                    let v = f32::from_bits(w);
                    if v.is_nan() {
                        nan = true;
                    } else {
                        l = if v < l { v } else { l };
                        h = if v > h { v } else { h };
                    }
                }
                let (l, h) = if nan { (f32::NEG_INFINITY, f32::INFINITY) } else { (l, h) };
                ((l + 0.0).to_bits(), (h + 0.0).to_bits())
            }
        };
        out.push(low);
        out.push(high);
    }
    out
}

fn words_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn word_count(rows: usize) -> usize {
    rows.div_ceil(32)
}

fn u16_at(b: &[u8], at: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(b.get(at..at + 2).ok_or("column record is damaged")?.try_into().unwrap()))
}

fn u32_at(b: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(b.get(at..at + 4).ok_or("column record is damaged")?.try_into().unwrap()))
}

fn u64_at(b: &[u8], at: usize) -> Result<u64> {
    Ok(u64::from_le_bytes(b.get(at..at + 8).ok_or("column record is damaged")?.try_into().unwrap()))
}

fn words_from(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect()
}

/// The bytes of a column file. Absent rows are written as zero, so equal tables give equal files.
/// `zone_rows` is the number of rows per chunk of the recorded bounds (0: none).
pub fn write(columns: &[Column], zone_rows: u32) -> Result<Vec<u8>> {
    let rows = columns.first().ok_or("a column file needs at least one column")?.words.len();
    let mut header_len = PREFIX + ZONE_HEAD + 4;
    for c in columns {
        if c.name.is_empty() || c.name.len() > MAX_NAME_BYTES {
            return Err(format!("column name must be 1 to {MAX_NAME_BYTES} bytes of UTF-8"));
        }
        if c.words.len() != rows {
            return Err(format!("column {:?} has {} rows, the others {rows}", c.name, c.words.len()));
        }
        if c.present.as_ref().is_some_and(|p| p.len() != word_count(rows)) {
            return Err(format!("validity of column {:?} does not match its length", c.name));
        }
        header_len += 2 + c.name.len() + TAIL + ZONE_TAIL;
    }
    let mut header = Vec::with_capacity(header_len);
    for v in [MAGIC, VERSION, header_len as u32, columns.len() as u32] {
        header.extend(v.to_le_bytes());
    }
    header.extend((rows as u64).to_le_bytes());
    header.extend(zone_rows.to_le_bytes());
    let mut bodies: Vec<(usize, Vec<u8>)> = Vec::new();
    let all_zones: Vec<Vec<u8>> = columns
        .iter()
        .map(|c| if zone_rows > 0 && rows > 0 { words_bytes(&zones(c, rows, zone_rows as usize)) } else { Vec::new() })
        .collect();
    let mut zone_at = up_to(header_len, 8);
    let zone_len: usize = all_zones.iter().map(Vec::len).sum();
    let mut at = up(zone_at + zone_len);
    if zone_len > 0 {
        bodies.push((zone_at, all_zones.concat()));
    }
    for (c, zone_body) in columns.iter().zip(&all_zones) {
        let values: Vec<u32> = match &c.present {
            None => c.words.clone(),
            Some(bits) => (0..rows)
                .map(|i| if bits[i / 32] >> (i % 32) & 1 == 1 { c.words[i] } else { 0 })
                .collect(),
        };
        let body = words_bytes(&values);
        let (data, mut valid, mut valid_crc) = (at, 0usize, 0u32);
        at = up(at + body.len());
        let data_crc = crc32(&body);
        bodies.push((data, body));
        if let Some(bits) = &c.present {
            // bits past the last row are part of the file and its checksum: clear them
            let mut bits = bits.clone();
            if rows % 32 != 0 {
                *bits.last_mut().unwrap() &= (1u32 << (rows % 32)) - 1;
            }
            let body = words_bytes(&bits);
            valid = at;
            valid_crc = crc32(&body);
            at = up(at + body.len());
            bodies.push((valid, body));
        }
        header.extend((c.name.len() as u16).to_le_bytes());
        header.extend(c.name.as_bytes());
        header.push(c.kind as u8);
        header.push(c.present.is_some() as u8);
        header.extend((data as u64).to_le_bytes());
        header.extend((valid as u64).to_le_bytes());
        header.extend(data_crc.to_le_bytes());
        header.extend(valid_crc.to_le_bytes());
        let (zone, zone_crc) = if zone_body.is_empty() { (0, 0) } else { (zone_at, crc32(zone_body)) };
        header.extend((zone as u64).to_le_bytes());
        header.extend(zone_crc.to_le_bytes());
        zone_at += zone_body.len();
    }
    header.extend(crc32(&header).to_le_bytes());
    let mut file = vec![0u8; at];
    file[..header.len()].copy_from_slice(&header);
    for (offset, body) in bodies {
        file[offset..offset + body.len()].copy_from_slice(&body);
    }
    Ok(file)
}

/// Every column of a file: the header, the file size and every column's checksum are checked.
pub fn read(bytes: &[u8]) -> Result<Vec<Column>> {
    if bytes.len() < PREFIX {
        return Err("file is too short to be a column file".into());
    }
    if u32_at(bytes, 0)? != MAGIC {
        return Err("not a column file (bad magic)".into());
    }
    let version = u32_at(bytes, 4)?;
    if version != 1 && version != VERSION {
        return Err(format!("column file version {version} is not supported (this reads [1, {VERSION}])"));
    }
    let head = PREFIX + if version >= 2 { ZONE_HEAD } else { 0 };
    let header_len = u32_at(bytes, 8)? as usize;
    if header_len < head + 4 || header_len > bytes.len() {
        return Err("header length is outside the file".into());
    }
    if crc32(&bytes[..header_len - 4]) != u32_at(bytes, header_len - 4)? {
        return Err("header checksum does not match: the file is damaged".into());
    }
    let count = u32_at(bytes, 12)? as usize;
    let rows = usize::try_from(u64_at(bytes, 16)?).map_err(|_| "row count does not fit in memory")?;
    let header = &bytes[..header_len - 4];
    let zone_rows = if version >= 2 { u32_at(header, PREFIX)? as usize } else { 0 };
    let chunks = if zone_rows > 0 { rows.div_ceil(zone_rows) } else { 0 };
    let (mut at, mut columns): (usize, Vec<Column>) = (head, Vec::new());
    for _ in 0..count {
        let length = u16_at(header, at)? as usize;
        let name = std::str::from_utf8(header.get(at + 2..at + 2 + length).ok_or("column record is damaged")?)
            .map_err(|e| format!("column record is damaged: {e}"))?
            .to_string();
        let tail = at + 2 + length;
        let kind = *header.get(tail).ok_or("column record is damaged")? as usize;
        let has_valid = *header.get(tail + 1).ok_or("column record is damaged")?;
        let (data, valid) = (u64_at(header, tail + 2)?, u64_at(header, tail + 10)?);
        let (data_crc, valid_crc) = (u32_at(header, tail + 18)?, u32_at(header, tail + 22)?);
        let (zone, zone_crc) =
            if version >= 2 { (u64_at(header, tail + TAIL)?, u32_at(header, tail + TAIL + 8)?) } else { (0, 0) };
        at = tail + TAIL + if version >= 2 { ZONE_TAIL } else { 0 };
        if kind >= Kind::ALL.len() || has_valid > 1 || columns.iter().any(|c| c.name == name) {
            return Err("column record is damaged".into());
        }
        let outside = || format!("column {name:?} lies outside the file (truncated?)");
        let region = |offset: u64, len: usize| -> Result<&[u8]> {
            let offset = usize::try_from(offset).map_err(|_| outside())?;
            if offset % ALIGN != 0 {
                return Err(outside());
            }
            bytes.get(offset..offset.checked_add(len).ok_or_else(outside)?).ok_or_else(outside)
        };
        if chunks > 0 {
            let lost = || format!("chunk bounds of column {name:?} lie outside the file (truncated?)");
            let zone = usize::try_from(zone).map_err(|_| lost())?;
            let len = chunks.checked_mul(8).ok_or_else(lost)?;
            if zone % 8 != 0 || zone < header_len {
                return Err(lost());
            }
            let block = bytes.get(zone..zone.checked_add(len).ok_or_else(lost)?).ok_or_else(lost)?;
            if crc32(block) != zone_crc {
                return Err(format!("chunk bounds of column {name:?} do not match their checksum"));
            }
        } else if zone != 0 || zone_crc != 0 {
            return Err("column record is damaged".into());
        }
        let values = region(data, rows.checked_mul(4).ok_or_else(outside)?)?;
        if crc32(values) != data_crc {
            return Err(format!("column {name:?} does not match its checksum"));
        }
        let present = if has_valid == 1 {
            let bits = region(valid, word_count(rows) * 4)?;
            if crc32(bits) != valid_crc {
                return Err(format!("validity of column {name:?} does not match its checksum"));
            }
            Some(words_from(bits))
        } else {
            None
        };
        columns.push(Column { name, kind: Kind::ALL[kind], words: words_from(values), present });
    }
    if at != header_len - 4 {
        return Err("column records do not fill the header".into());
    }
    Ok(columns)
}

/// The column called `name` of a file, for a kernel's table. A column with absent rows is refused:
/// its placeholders would be read as values.
pub fn read_dense(bytes: &[u8], name: &str) -> Result<Column> {
    let all = read(bytes)?;
    let names: Vec<&str> = all.iter().map(|c| c.name.as_str()).collect();
    let found = all.iter().position(|c| c.name == name).ok_or_else(|| format!("no column named {name:?} (has {names:?})"))?;
    let column = all.into_iter().nth(found).unwrap();
    if let Some(bits) = &column.present {
        let rows = column.words.len();
        let all_present = (0..rows).all(|i| bits[i / 32] >> (i % 32) & 1 == 1);
        if !all_present {
            return Err(format!("column {name:?} has absent rows: it cannot be used as a table"));
        }
    }
    Ok(column)
}

/// True when the bytes start like a column file.
pub fn is_columns(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && bytes[..4] == MAGIC.to_le_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_ZONE_ROWS: u32 = 16;

    fn bits_of(present: impl Fn(usize) -> bool) -> Vec<u32> {
        let mut bits = vec![0u32; word_count(70)];
        for i in (0..70).filter(|&i| present(i)) {
            bits[i / 32] |= 1 << (i % 32);
        }
        bits
    }

    fn sample() -> Vec<Column> {
        // the same table tests/test_columns.py writes into tests/data/sample.sbcl
        let ids: Vec<u32> = (0..70).collect();
        let prices: Vec<u32> = (0..70).map(|i| (i as f32 * 1.5 - 20.0).to_bits()).collect();
        let delta_present = |i: usize| i % 3 != 0;
        let deltas: Vec<u32> =
            (0..70).map(|i: usize| if delta_present(i) { (i as i32 * 7 - 200) as u32 } else { 0 }).collect();
        let gone_present = |i: usize| i < 16 || i >= 32;
        let gone: Vec<u32> = (0..70).map(|i: usize| if gone_present(i) { i as u32 * 3 } else { 0 }).collect();
        let mut mixed: Vec<u32> = (0..70).map(|i| (i as f32 - 35.0).to_bits()).collect();
        mixed[5] = f32::NAN.to_bits();
        mixed[20] = f32::INFINITY.to_bits();
        mixed[64..].fill((-0.0f32).to_bits());
        let swing: Vec<u32> = (0..70).map(|i: i64| (i * 1_000_003 % 97 - 48) as i32 as u32).collect();
        vec![
            Column { name: "id".into(), kind: Kind::U32, words: ids, present: None },
            Column { name: "prix_€".into(), kind: Kind::F32, words: prices, present: None },
            Column { name: "delta".into(), kind: Kind::I32, words: deltas, present: Some(bits_of(delta_present)) },
            Column { name: "gone".into(), kind: Kind::U32, words: gone, present: Some(bits_of(gone_present)) },
            Column { name: "mixed".into(), kind: Kind::F32, words: mixed, present: None },
            Column { name: "swing".into(), kind: Kind::I32, words: swing, present: None },
        ]
    }

    fn sample_file() -> Vec<u8> {
        write(&sample(), SAMPLE_ZONE_ROWS).unwrap()
    }

    #[test]
    fn crc_matches_the_standard_check_value() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
    }

    #[test]
    fn reproduces_the_file_python_wrote() {
        let python = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data/sample.sbcl")).unwrap();
        assert_eq!(sample_file(), python);
        assert_eq!(read(&python).unwrap(), sample());
    }

    #[test]
    fn a_version_1_file_is_still_read() {
        let old = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/data/sample_v1.sbcl")).unwrap();
        let columns = read(&old).unwrap();
        assert_eq!(columns, sample()[..3].to_vec());
    }

    #[test]
    fn bounds_are_the_extremes_of_the_present_values() {
        let table = sample();
        let by = |name: &str| table.iter().find(|c| c.name == name).unwrap();
        // gone: chunk 1 (rows 16..32) has no present row: (largest, smallest)
        let gone = zones(by("gone"), 70, 16);
        assert_eq!(&gone[2..4], &[u32::MAX, 0]);
        assert_eq!(&gone[..2], &[0, 15 * 3]);
        // mixed: chunk 0 holds a NaN: never skipped; chunk 4 is all negative zero: stored as +0.0
        let mixed = zones(by("mixed"), 70, 16);
        assert_eq!(&mixed[..2], &[f32::NEG_INFINITY.to_bits(), f32::INFINITY.to_bits()]);
        assert_eq!(&mixed[8..10], &[0, 0]);
        // swing: signed order
        let swing = zones(by("swing"), 70, 16);
        assert!((swing[0] as i32) < 0 && swing[0] as i32 >= -48 && swing[1] as i32 <= 48);
    }

    #[test]
    fn damage_is_refused() {
        let good = sample_file();
        let zone_at = up_to(u32_at(&good, 8).unwrap() as usize, 8);
        for at in [0, 4, 9, 30, zone_at, zone_at + 7, good.len() - ALIGN + 3, ALIGN + 3] {
            let mut bad = good.clone();
            bad[at] ^= 1;
            assert!(read(&bad).is_err(), "byte {at}");
        }
        assert!(read(&good[..good.len() - ALIGN]).is_err());
        assert!(read(&good[..10]).is_err());
        assert!(read(&[]).is_err());
    }

    #[test]
    fn a_column_with_absent_rows_is_not_a_table() {
        let file = sample_file();
        assert!(read_dense(&file, "delta").unwrap_err().contains("absent"));
        assert_eq!(read_dense(&file, "id").unwrap().words.len(), 70);
        assert!(read_dense(&file, "nope").is_err());
    }

    #[test]
    fn empty_tables_round_trip() {
        let empty = vec![Column { name: "x".into(), kind: Kind::U32, words: vec![], present: None }];
        assert_eq!(read(&write(&empty, SAMPLE_ZONE_ROWS).unwrap()).unwrap(), empty);
    }

    #[test]
    fn a_file_without_bounds_reads_the_same() {
        let with = sample_file();
        let without = write(&sample(), 0).unwrap();
        assert!(without.len() <= with.len());
        assert_ne!(without, with);
        assert_eq!(read(&without).unwrap(), sample());
    }

    #[test]
    fn a_future_version_is_refused() {
        let mut file = sample_file();
        file[4] = 3;
        assert!(read(&file).unwrap_err().contains("not supported"));
    }
}
