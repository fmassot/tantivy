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

#[derive(Default)]
pub struct TermInfoValueReader {
    term_infos: Vec<TermInfo>,
}

impl ValueReader for TermInfoValueReader {
    type Value = TermInfo;

    #[inline(always)]
    fn value(&self, idx: usize) -> &TermInfo {
        &self.term_infos[idx]
    }

    fn load(&mut self, mut data: &[u8]) -> io::Result<usize> {
        let len_before = data.len();
        self.term_infos.clear();
        let num_els = VInt::deserialize_u64(&mut data)?;
        let mut postings_start = VInt::deserialize_u64(&mut data)? as usize;
        let mut positions_start = VInt::deserialize_u64(&mut data)? as usize;
        for _ in 0..num_els {
            let doc_freq = VInt::deserialize_u64(&mut data)? as u32;
            let postings_num_bytes = VInt::deserialize_u64(&mut data)?;
            let positions_num_bytes = VInt::deserialize_u64(&mut data)?;
            let postings_end = postings_start + postings_num_bytes as usize;
            let positions_end = positions_start + positions_num_bytes as usize;
            let term_info = TermInfo {
                doc_freq,
                postings_range: postings_start..postings_end,
                positions_range: positions_start..positions_end,
            };
            self.term_infos.push(term_info);
            postings_start = postings_end;
            positions_start = positions_end;
        }
        let consumed_len = len_before - data.len();
        Ok(consumed_len)
    }

    fn skip(&self, mut data: &[u8]) -> io::Result<Option<usize>> {
        const STOP_BIT: u8 = 0x80;
        const STOP_BIT_MASK_U64: u64 = 0x8080_8080_8080_8080;

        let len_before = data.len();
        let num_els = VInt::deserialize_u64(&mut data)?;
        if num_els == 0 {
            return Ok(Some(len_before - data.len()));
        }
        // `postings_start`, `positions_start`, plus `(doc_freq, postings_len, positions_len)` per
        // element. `common::VInt` sets the high bit (`0x80`) on the final byte of each integer.
        let mut remaining = num_els
            .checked_mul(3)
            .and_then(|count| count.checked_add(2))
            .ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "term info block count overflow")
            })?;
        let mut pos = 0usize;
        while pos + 8 <= data.len() {
            let word = u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap());
            let stop_count = (word & STOP_BIT_MASK_U64).count_ones() as u64;
            if stop_count >= remaining {
                break;
            }
            remaining -= stop_count;
            pos += 8;
        }
        for &byte in &data[pos..] {
            pos += 1;
            if byte >= STOP_BIT {
                remaining -= 1;
                if remaining == 0 {
                    let header_len = len_before - data.len();
                    return Ok(Some(header_len + pos));
                }
            }
        }
        Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated term info block",
        ))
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
        assert_eq!(term_info_reader.skip(&buffer[..]).unwrap(), Some(num_bytes));
    }

    #[test]
    fn test_skip_terminfos_multibyte_and_eof() {
        let mut writer = super::TermInfoValueWriter::default();
        let mut pos_start = 100_000usize;
        let mut post_start = 50_000usize;
        for idx in 0..250u32 {
            let post_len = (idx as usize) * 137 + 1;
            let pos_len = (idx as usize) * 1021 + 3;
            writer.write(&TermInfo {
                doc_freq: idx * 500 + 1,
                postings_range: post_start..post_start + post_len,
                positions_range: pos_start..pos_start + pos_len,
            });
            post_start += post_len;
            pos_start += pos_len;
        }
        let mut buffer = Vec::new();
        writer.serialize_block(&mut buffer);
        let expected_len = buffer.len();
        buffer.extend_from_slice(b"trailing_key_bytes_0123456789");

        let mut reader = TermInfoValueReader::default();
        assert_eq!(reader.skip(&buffer).unwrap(), Some(expected_len));
        assert_eq!(reader.load(&buffer).unwrap(), expected_len);

        // Truncated block must fail with UnexpectedEof.
        assert!(reader.skip(&buffer[..expected_len - 1]).is_err());

        // Empty block.
        let mut empty_buf = Vec::new();
        super::TermInfoValueWriter::default().serialize_block(&mut empty_buf);
        assert_eq!(reader.skip(&empty_buf).unwrap(), Some(empty_buf.len()));
    }

    #[test]
    fn test_lazy_streamer_skips_unmatched_blocks_and_loads_matches() {
        use common::OwnedBytes;

        let mut builder = super::TermDictionaryBuilder::create(Vec::new()).unwrap();
        let mut expected = Vec::new();
        for idx in 0..4_000u32 {
            let key = if idx == 15 || idx == 2_500 || idx == 3_999 {
                format!("term_{idx:05}_tion")
            } else {
                format!("term_{idx:05}_xxxx")
            };
            let info = TermInfo {
                doc_freq: idx + 1,
                postings_range: (idx as usize * 10)..(idx as usize * 10 + 10),
                positions_range: (idx as usize * 20)..(idx as usize * 20 + 20),
            };
            builder.insert(&key, &info).unwrap();
            if key.ends_with("tion") {
                expected.push((key.into_bytes(), info));
            }
        }
        let bytes = builder.finish().unwrap();
        let dict = super::TermDictionary::from_bytes(OwnedBytes::new(bytes)).unwrap();
        let regex = tantivy_fst::Regex::new(".*tion").unwrap();
        let mut stream = dict.search(regex).into_stream().unwrap();
        let mut got = Vec::new();
        while let Some((key, info)) = stream.next() {
            got.push((key.to_vec(), info.clone()));
        }
        assert_eq!(got, expected);
    }
}
