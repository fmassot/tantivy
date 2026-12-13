use std::cell::{Cell, OnceCell};
use std::io;

mod merger;

use std::iter::ExactSizeIterator;

use common::VInt;
use sstable::value::{ValueReader, ValueWriter};
use sstable::SSTable;
use tantivy_fst::automaton::AlwaysMatch;

pub use self::merger::TermMerger;
use crate::postings::TermInfo;

/// The term dictionary contains all of the terms in
/// `tantivy index` in a sorted manner.
///
/// The `Fst` crate is used to associate terms to their
/// respective `TermOrdinal`. The `TermInfoStore` then makes it
/// possible to fetch the associated `TermInfo`.
pub type TermDictionary = sstable::Dictionary<TermSSTable>;

/// Builder for the new term dictionary.
pub type TermDictionaryBuilder<W> = sstable::Writer<W, TermInfoValueWriter>;

/// `TermStreamer` acts as a cursor over a range of terms of a segment.
/// Terms are guaranteed to be sorted.
pub type TermStreamer<'a, A = AlwaysMatch, K = Vec<u8>> = sstable::Streamer<'a, TermSSTable, A, K>;

/// SSTable used to store TermInfo objects.
#[derive(Clone)]
pub struct TermSSTable;

pub type TermStreamerBuilder<'a, A = AlwaysMatch, K = Vec<u8>> =
    sstable::StreamerBuilder<'a, TermSSTable, A, K>;

impl SSTable for TermSSTable {
    type Value = TermInfo;
    type ValueReader = TermInfoValueReader;
    type ValueWriter = TermInfoValueWriter;
}

/// Lazily decodes `TermInfo` blocks on first `value()` access.
///
/// During automaton scans over large dictionaries (e.g. leading wildcards or unanchored regexes),
/// the vast majority of SSTable blocks contain zero matching keys. `load()` skips over the
/// serialized VInt block header in 64-bit SWAR chunks to find the exact byte boundary of the delta
/// keys, deferring `TermInfo` construction until `value()` is actually requested for a matching
/// term and recycling the `Vec<TermInfo>` capacity across blocks.
#[derive(Default)]
pub struct TermInfoValueReader {
    raw_values: Vec<u8>,
    num_els: usize,
    decoded: OnceCell<Vec<TermInfo>>,
    spare_term_infos: Cell<Vec<TermInfo>>,
}

/// Decodes a single `common::VInt` from the front of `data`, returning `(value, bytes_consumed)`.
#[inline(always)]
fn deserialize_vint_u64(data: &[u8]) -> io::Result<(u64, usize)> {
    if let Some(&first_byte) = data.first() {
        if first_byte >= 0x80 {
            return Ok((u64::from(first_byte & 0x7F), 1));
        }
    } else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Reach end of buffer while reading VInt",
        ));
    }
    deserialize_vint_u64_multibyte(data)
}

fn deserialize_vint_u64_multibyte(data: &[u8]) -> io::Result<(u64, usize)> {
    let mut result = 0u64;
    let mut shift = 0u32;
    for (idx, &byte) in data.iter().enumerate() {
        if shift < 64 {
            result |= u64::from(byte & 0x7F) << shift;
        }
        if byte >= 0x80 {
            return Ok((result, idx + 1));
        }
        shift += 7;
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "Reach end of buffer while reading VInt",
    ))
}

/// Returns the exact byte offset immediately following `num_vints` consecutive `common::VInt`
/// values at the start of `data`.
///
/// Contract: `common::VInt` sets bit 7 (`>= 0x80`) exclusively on the final byte of each encoded
/// integer. Counting bit-7 stop markers in 64-bit little-endian chunks locates the end of
/// `num_vints` integers without decoding them.
fn skip_vints(data: &[u8], num_vints: usize) -> io::Result<usize> {
    const STOP_BITS_MASK: u64 = 0x8080_8080_8080_8080;
    if num_vints == 0 {
        return Ok(0);
    }
    let mut remaining = num_vints;
    let mut offset = 0usize;
    while offset + 8 <= data.len() {
        let word = u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap());
        let stop_mask = word & STOP_BITS_MASK;
        let stop_count = stop_mask.count_ones() as usize;
        if remaining > stop_count {
            remaining -= stop_count;
            offset += 8;
        } else {
            let mut mask = stop_mask;
            for _ in 1..remaining {
                mask &= mask - 1;
            }
            let byte_in_word = (mask.trailing_zeros() >> 3) as usize;
            return Ok(offset + byte_in_word + 1);
        }
    }
    while offset < data.len() {
        if data[offset] >= 0x80 {
            remaining -= 1;
            if remaining == 0 {
                return Ok(offset + 1);
            }
        }
        offset += 1;
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "Reach end of buffer while reading VInt",
    ))
}

/// Decodes the next `common::VInt` from a slice already verified by [`skip_vints`] to contain a
/// terminating stop byte (`>= 0x80`).
#[inline(always)]
fn read_verified_vint(slice: &mut &[u8]) -> u64 {
    let bytes = *slice;
    let first_byte = bytes[0];
    if first_byte >= 0x80 {
        *slice = &bytes[1..];
        return u64::from(first_byte & 0x7F);
    }
    read_verified_vint_multibyte(slice)
}

fn read_verified_vint_multibyte(slice: &mut &[u8]) -> u64 {
    let bytes = *slice;
    let mut result = 0u64;
    let mut shift = 0u32;
    for (idx, &byte) in bytes.iter().enumerate() {
        if shift < 64 {
            result |= u64::from(byte & 0x7F) << shift;
        }
        if byte >= 0x80 {
            *slice = &bytes[idx + 1..];
            return result;
        }
        shift += 7;
    }
    unreachable!("skip_vints verified stop byte presence")
}

impl TermInfoValueReader {
    #[cold]
    fn decode_block(&self) -> Vec<TermInfo> {
        let mut term_infos = self.spare_term_infos.take();
        term_infos.clear();
        if self.num_els == 0 {
            return term_infos;
        }
        term_infos.reserve(self.num_els);
        let mut slice = self.raw_values.as_slice();
        let mut postings_start = read_verified_vint(&mut slice) as usize;
        let mut positions_start = read_verified_vint(&mut slice) as usize;
        for _ in 0..self.num_els {
            let doc_freq = read_verified_vint(&mut slice) as u32;
            let postings_num_bytes = read_verified_vint(&mut slice) as usize;
            let positions_num_bytes = read_verified_vint(&mut slice) as usize;
            let postings_end = postings_start + postings_num_bytes;
            let positions_end = positions_start + positions_num_bytes;
            term_infos.push(TermInfo {
                doc_freq,
                postings_range: postings_start..postings_end,
                positions_range: positions_start..positions_end,
            });
            postings_start = postings_end;
            positions_start = positions_end;
        }
        debug_assert!(slice.is_empty());
        term_infos
    }
}

impl ValueReader for TermInfoValueReader {
    type Value = TermInfo;

    #[inline(always)]
    fn value(&self, idx: usize) -> &TermInfo {
        let term_infos = self.decoded.get_or_init(|| self.decode_block());
        &term_infos[idx]
    }

    fn load(&mut self, data: &[u8]) -> io::Result<usize> {
        if let Some(mut previous) = self.decoded.take() {
            previous.clear();
            self.spare_term_infos.set(previous);
        }
        let (num_els_u64, header_len) = deserialize_vint_u64(data)?;
        let num_els = usize::try_from(num_els_u64).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "TermInfo block count overflow")
        })?;
        self.num_els = num_els;
        self.raw_values.clear();
        if num_els == 0 {
            return Ok(header_len);
        }
        let num_value_vints = num_els
            .checked_mul(3)
            .and_then(|count| count.checked_add(2))
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "TermInfo block count overflow")
            })?;
        let values_data = &data[header_len..];
        let values_len = skip_vints(values_data, num_value_vints)?;
        self.raw_values
            .extend_from_slice(&values_data[..values_len]);
        Ok(header_len + values_len)
    }

    #[inline(always)]
    fn block_len(&self) -> Option<usize> {
        Some(self.num_els)
    }
}

#[derive(Default)]
pub struct TermInfoValueWriter {
    term_infos: Vec<TermInfo>,
}

impl ValueWriter for TermInfoValueWriter {
    type Value = TermInfo;

    fn write(&mut self, term_info: &TermInfo) {
        self.term_infos.push(term_info.clone());
    }

    fn serialize_block(&self, buffer: &mut Vec<u8>) {
        VInt(self.term_infos.len() as u64).serialize_into_vec(buffer);
        if self.term_infos.is_empty() {
            return;
        }
        VInt(self.term_infos[0].postings_range.start as u64).serialize_into_vec(buffer);
        VInt(self.term_infos[0].positions_range.start as u64).serialize_into_vec(buffer);
        for term_info in &self.term_infos {
            VInt(term_info.doc_freq as u64).serialize_into_vec(buffer);
            VInt(term_info.postings_range.len() as u64).serialize_into_vec(buffer);
            VInt(term_info.positions_range.len() as u64).serialize_into_vec(buffer);
        }
    }

    fn clear(&mut self) {
        self.term_infos.clear();
    }
}

#[cfg(test)]
mod tests {
    use sstable::value::{ValueReader, ValueWriter};

    use crate::postings::TermInfo;
    use crate::termdict::sstable_termdict::TermInfoValueReader;

    #[test]
    fn test_block_terminfos() {
        let mut term_info_writer = super::TermInfoValueWriter::default();
        term_info_writer.write(&TermInfo {
            doc_freq: 120u32,
            postings_range: 17..45,
            positions_range: 10..122,
        });
        term_info_writer.write(&TermInfo {
            doc_freq: 10u32,
            postings_range: 45..450,
            positions_range: 122..1100,
        });
        term_info_writer.write(&TermInfo {
            doc_freq: 17u32,
            postings_range: 450..462,
            positions_range: 1100..1302,
        });
        let mut buffer = Vec::new();
        term_info_writer.serialize_block(&mut buffer);
        let mut term_info_reader = TermInfoValueReader::default();
        let num_bytes: usize = term_info_reader.load(&buffer[..]).unwrap();
        assert_eq!(
            term_info_reader.value(0),
            &TermInfo {
                doc_freq: 120u32,
                postings_range: 17..45,
                positions_range: 10..122
            }
        );
        assert_eq!(buffer.len(), num_bytes);
    }

    #[test]
    fn test_lazy_terminfo_skip_recycle_and_truncation() {
        let block_a = vec![
            TermInfo {
                doc_freq: 1,
                postings_range: 0..5,
                positions_range: 0..3,
            },
            TermInfo {
                doc_freq: 200_000,
                postings_range: 5..1_000_005,
                positions_range: 3..2_500_003,
            },
        ];
        let block_b = vec![
            TermInfo {
                doc_freq: u32::MAX,
                postings_range: 1_000_005..1_000_500,
                positions_range: 2_500_003..2_600_000,
            },
            TermInfo {
                doc_freq: 42,
                postings_range: 1_000_500..1_000_512,
                positions_range: 2_600_000..2_600_020,
            },
            TermInfo {
                doc_freq: 128,
                postings_range: 1_000_512..1_001_000,
                positions_range: 2_600_020..2_600_999,
            },
        ];

        let serialize_with_trailer = |infos: &[TermInfo]| -> (Vec<u8>, usize) {
            let mut writer = super::TermInfoValueWriter::default();
            for info in infos {
                writer.write(info);
            }
            let mut buf = Vec::new();
            writer.serialize_block(&mut buf);
            let expected_len = buf.len();
            buf.extend_from_slice(b"delta-keys-payload-after-values");
            (buf, expected_len)
        };

        let (buf_a, len_a) = serialize_with_trailer(&block_a);
        let (buf_b, len_b) = serialize_with_trailer(&block_b);
        let (buf_empty, len_empty) = serialize_with_trailer(&[]);

        let mut reader = TermInfoValueReader::default();

        // Block A: load and skip without ever calling `value()`.
        assert_eq!(reader.load(&buf_a).unwrap(), len_a);

        // Empty block: 0 elements consumes only the `VInt(0)` header byte.
        assert_eq!(reader.load(&buf_empty).unwrap(), len_empty);

        // Block B: load and decode lazily via `value()`.
        assert_eq!(reader.load(&buf_b).unwrap(), len_b);
        for (idx, expected) in block_b.iter().enumerate() {
            assert_eq!(reader.value(idx), expected);
        }

        // Reload Block A after decoding Block B to exercise spare capacity recycling.
        assert_eq!(reader.load(&buf_a).unwrap(), len_a);
        for (idx, expected) in block_a.iter().enumerate() {
            assert_eq!(reader.value(idx), expected);
        }

        // Any truncation inside the serialized VInt block must fail with `InvalidData`.
        for truncated_len in 0..len_b {
            let err = reader.load(&buf_b[..truncated_len]).unwrap_err();
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
        }
    }
}
