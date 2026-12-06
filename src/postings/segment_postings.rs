#[cfg(test)]
use common::OwnedBytes;
use common::{HasLen, TinySet};

use crate::docset::{DocSet, BLOCK_NUM_TINYBITSETS, BLOCK_WINDOW, COLLECT_BLOCK_BUFFER_LEN};
use crate::fastfield::AliveBitSet;
use crate::positions::PositionReader;
use crate::postings::compression::COMPRESSION_BLOCK_SIZE;
use crate::postings::{BlockSegmentPostings, Postings};
use crate::{DocId, TERMINATED};

/// `SegmentPostings` represents the inverted list or postings associated with
/// a term in a `Segment`.
///
/// As we iterate through the `SegmentPostings`, the frequencies are optionally decoded.
/// Positions on the other hand, are optionally entirely decoded upfront.
#[derive(Clone)]
pub struct SegmentPostings {
    pub(crate) block_cursor: BlockSegmentPostings,
    cur: usize,
    position_reader: Option<PositionReader>,
    // Incremental prefix sum of `block_cursor.freqs()[..cached_freq_cur]` within the currently
    // loaded block, keyed by `block_cursor.doc(0)` (strictly unique across non-empty blocks).
    // Avoids O(block_len^2) re-summation when reading positions across dense matches.
    cached_freq_block_first_doc: DocId,
    cached_freq_cur: usize,
    cached_freq_sum: u64,
}

impl SegmentPostings {
    /// Returns an empty segment postings object
    pub fn empty() -> Self {
        SegmentPostings {
            block_cursor: BlockSegmentPostings::empty(),
            cur: 0,
            position_reader: None,
            cached_freq_block_first_doc: TERMINATED,
            cached_freq_cur: 0,
            cached_freq_sum: 0,
        }
    }

    /// Compute the number of non-deleted documents.
    ///
    /// This method will clone and scan through the posting lists.
    /// (this is a rather expensive operation).
    pub fn doc_freq_given_deletes(&self, alive_bitset: &AliveBitSet) -> u32 {
        let mut docset = self.clone();
        let mut doc_freq = 0;
        loop {
            let doc = docset.doc();
            if doc == TERMINATED {
                return doc_freq;
            }
            if alive_bitset.is_alive(doc) {
                doc_freq += 1u32;
            }
            docset.advance();
        }
    }

    /// Returns the overall number of documents in the block postings.
    /// It does not take in account whether documents are deleted or not.
    pub fn doc_freq(&self) -> u32 {
        self.block_cursor.doc_freq()
    }

    /// Creates a segment postings object with the given documents
    /// and no frequency encoded.
    ///
    /// This method is mostly useful for unit tests.
    ///
    /// It serializes the doc ids using tantivy's codec
    /// and returns a `SegmentPostings` object that embeds a
    /// buffer with the serialized data.
    #[cfg(test)]
    pub fn create_from_docs(docs: &[u32]) -> SegmentPostings {
        use crate::postings::serializer::PostingsSerializer;
        use crate::schema::IndexRecordOption;
        let mut buffer = Vec::new();
        {
            let mut postings_serializer =
                PostingsSerializer::new(0.0, IndexRecordOption::Basic, None);
            postings_serializer.new_term(docs.len() as u32, false);
            for &doc in docs {
                postings_serializer.write_doc(doc, 1u32);
            }
            postings_serializer
                .close_term(docs.len() as u32, &mut buffer)
                .expect("In memory Serialization should never fail.");
        }
        let block_segment_postings = BlockSegmentPostings::open(
            docs.len() as u32,
            OwnedBytes::new(buffer),
            IndexRecordOption::Basic,
            IndexRecordOption::Basic,
        )
        .unwrap();
        SegmentPostings::from_block_postings(block_segment_postings, None)
    }

    /// Helper functions to create `SegmentPostings` for tests.
    #[cfg(test)]
    pub fn create_from_docs_and_tfs(
        doc_and_tfs: &[(u32, u32)],
        fieldnorms: Option<&[u32]>,
    ) -> SegmentPostings {
        use crate::fieldnorm::FieldNormReader;
        use crate::postings::serializer::PostingsSerializer;
        use crate::schema::IndexRecordOption;
        use crate::Score;
        let mut buffer: Vec<u8> = Vec::new();
        let fieldnorm_reader = fieldnorms.map(FieldNormReader::for_test);
        let average_field_norm = fieldnorms
            .map(|fieldnorms| {
                if fieldnorms.is_empty() {
                    return 0.0;
                }
                let total_num_tokens: u64 = fieldnorms
                    .iter()
                    .map(|&fieldnorm| fieldnorm as u64)
                    .sum::<u64>();
                total_num_tokens as Score / fieldnorms.len() as Score
            })
            .unwrap_or(0.0);
        let mut postings_serializer = PostingsSerializer::new(
            average_field_norm,
            IndexRecordOption::WithFreqs,
            fieldnorm_reader,
        );
        postings_serializer.new_term(doc_and_tfs.len() as u32, true);
        for &(doc, tf) in doc_and_tfs {
            postings_serializer.write_doc(doc, tf);
        }
        postings_serializer
            .close_term(doc_and_tfs.len() as u32, &mut buffer)
            .unwrap();
        let block_segment_postings = BlockSegmentPostings::open(
            doc_and_tfs.len() as u32,
            OwnedBytes::new(buffer),
            IndexRecordOption::WithFreqs,
            IndexRecordOption::WithFreqs,
        )
        .unwrap();
        SegmentPostings::from_block_postings(block_segment_postings, None)
    }

    /// Reads a Segment postings from an &[u8]
    ///
    /// * `len` - number of document in the posting lists.
    /// * `data` - data array. The complete data is not necessarily used.
    /// * `freq_handler` - the freq handler is in charge of decoding frequencies and/or positions
    pub(crate) fn from_block_postings(
        segment_block_postings: BlockSegmentPostings,
        position_reader: Option<PositionReader>,
    ) -> SegmentPostings {
        SegmentPostings {
            block_cursor: segment_block_postings,
            cur: 0, // cursor within the block
            position_reader,
            cached_freq_block_first_doc: TERMINATED,
            cached_freq_cur: 0,
            cached_freq_sum: 0,
        }
    }
}

impl DocSet for SegmentPostings {
    // goes to the next element.
    // next needs to be called a first time to point to the correct element.
    #[inline]
    fn advance(&mut self) -> DocId {
        debug_assert!(self.block_cursor.block_is_loaded());
        if self.cur == COMPRESSION_BLOCK_SIZE - 1 {
            self.cur = 0;
            self.block_cursor.advance();
        } else {
            self.cur += 1;
        }
        self.doc()
    }

    #[inline]
    fn seek(&mut self, target: DocId) -> DocId {
        debug_assert!(self.doc() <= target);
        if self.doc() >= target {
            return self.doc();
        }

        // As an optimization, if the block is already loaded, we can
        // cheaply check the next doc.
        self.cur = (self.cur + 1).min(COMPRESSION_BLOCK_SIZE - 1);
        if self.doc() >= target {
            return self.doc();
        }

        // Delegate block-local search to BlockSegmentPostings::seek, which returns
        // the in-block index of the first doc >= target.
        self.cur = self.block_cursor.seek(target);
        let doc = self.doc();
        debug_assert!(doc >= target);
        doc
    }

    #[inline]
    fn fill_buffer(&mut self, buffer: &mut [DocId; COLLECT_BLOCK_BUFFER_LEN]) -> usize {
        let mut filled = 0;
        while filled < COLLECT_BLOCK_BUFFER_LEN {
            let docs = self.block_cursor.docs();
            if self.cur >= docs.len() {
                break;
            }
            let available = docs.len() - self.cur;
            let to_copy = available.min(COLLECT_BLOCK_BUFFER_LEN - filled);
            buffer[filled..filled + to_copy].copy_from_slice(&docs[self.cur..self.cur + to_copy]);
            filled += to_copy;
            self.cur += to_copy;
            if self.cur == COMPRESSION_BLOCK_SIZE {
                self.cur = 0;
                self.block_cursor.advance();
            } else if self.cur == docs.len() {
                // An incomplete block is always the final block; `output[self.cur]` is padded with
                // `TERMINATED`, matching `advance()`'s final cursor position.
                break;
            }
        }
        filled
    }

    /// Return the current document's `DocId`.
    #[inline]
    fn doc(&self) -> DocId {
        self.block_cursor.doc(self.cur)
    }

    fn size_hint(&self) -> u32 {
        self.len() as u32
    }

    fn fill_bitset_block(
        &mut self,
        min_doc: DocId,
        mask: &mut [TinySet; BLOCK_NUM_TINYBITSETS],
    ) -> DocId {
        if self.doc() < min_doc {
            self.seek(min_doc);
        }
        let horizon = min_doc.saturating_add(BLOCK_WINDOW).min(TERMINATED);
        loop {
            let docs = self.block_cursor.docs();
            if self.cur >= docs.len() {
                return TERMINATED;
            }
            let first_doc = docs[self.cur];
            if first_doc >= horizon {
                return first_doc;
            }
            let remaining = (docs.len() - self.cur) as u32;
            let last_doc = docs[docs.len() - 1];
            let is_contiguous = last_doc - first_doc == remaining - 1;
            if last_doc < horizon {
                if is_contiguous {
                    insert_contiguous_range(mask, first_doc - min_doc, remaining);
                } else {
                    for &doc in &docs[self.cur..] {
                        let delta = doc - min_doc;
                        mask[(delta / 64) as usize].insert_mut(delta % 64);
                    }
                }
                if docs.len() == COMPRESSION_BLOCK_SIZE {
                    self.cur = 0;
                    self.block_cursor.advance();
                } else {
                    self.cur = docs.len();
                    return TERMINATED;
                }
            } else if is_contiguous {
                let count = horizon - first_doc;
                insert_contiguous_range(mask, first_doc - min_doc, count);
                self.cur += count as usize;
                return horizon;
            } else {
                for (offset, &doc) in docs[self.cur..].iter().enumerate() {
                    if doc >= horizon {
                        self.cur += offset;
                        return doc;
                    }
                    let delta = doc - min_doc;
                    mask[(delta / 64) as usize].insert_mut(delta % 64);
                }
                unreachable!("last_doc >= horizon guarantees the loop returns");
            }
        }
    }
}

#[inline]
fn insert_contiguous_range(mask: &mut [TinySet; BLOCK_NUM_TINYBITSETS], start: u32, len: u32) {
    debug_assert!(len > 0 && start + len <= BLOCK_WINDOW);
    let end = start + len;
    let first_bucket = (start / 64) as usize;
    let last_bucket = ((end - 1) / 64) as usize;
    let first_bits = TinySet::range_greater_or_equal(start % 64);
    let end_rem = end % 64;
    let last_bits = if end_rem == 0 {
        TinySet::full()
    } else {
        TinySet::range_lower(end_rem)
    };
    if first_bucket == last_bucket {
        mask[first_bucket] = mask[first_bucket].union(first_bits.intersect(last_bits));
    } else {
        mask[first_bucket] = mask[first_bucket].union(first_bits);
        for bucket in &mut mask[first_bucket + 1..last_bucket] {
            *bucket = TinySet::full();
        }
        mask[last_bucket] = mask[last_bucket].union(last_bits);
    }
}

impl HasLen for SegmentPostings {
    fn len(&self) -> usize {
        self.block_cursor.doc_freq() as usize
    }
}

impl Postings for SegmentPostings {
    /// Returns the frequency associated with the current document.
    /// If the schema is set up so that no frequency have been encoded,
    /// this method should always return 1.
    ///
    /// # Panics
    ///
    /// Will panics if called without having called advance before.
    fn term_freq(&self) -> u32 {
        debug_assert!(
            // Here we do not use the len of `freqs()`
            // because it is actually ok to request for the freq of doc
            // even if no frequency were encoded for the field.
            //
            // In that case we hit the block just as if the frequency had been
            // decoded. The block is simply prefilled by the value 1.
            self.cur < COMPRESSION_BLOCK_SIZE,
            "Have you forgotten to call `.advance()` at least once before calling `.term_freq()`."
        );
        self.block_cursor.freq(self.cur)
    }

    fn append_positions_with_offset(&mut self, offset: u32, output: &mut Vec<u32>) {
        let term_freq = self.term_freq();
        let prev_len = output.len();
        if let Some(position_reader) = self.position_reader.as_mut() {
            let freqs = self.block_cursor.freqs();
            debug_assert!(!freqs.is_empty(), "No positions available");
            let block_first_doc = self.block_cursor.doc(0);
            if self.cached_freq_block_first_doc != block_first_doc
                || self.cur < self.cached_freq_cur
            {
                self.cached_freq_block_first_doc = block_first_doc;
                self.cached_freq_cur = 0;
                self.cached_freq_sum = 0;
            }
            for &freq in &freqs[self.cached_freq_cur..self.cur] {
                self.cached_freq_sum += freq as u64;
            }
            self.cached_freq_cur = self.cur;
            let read_offset = self.block_cursor.position_offset() + self.cached_freq_sum;
            if term_freq == 1 {
                let mut delta = 0u32;
                position_reader.read(read_offset, std::slice::from_mut(&mut delta));
                output.push(offset + delta);
                return;
            }
            // TODO: instead of zeroing the output, we could use MaybeUninit or similar.
            output.resize(prev_len + term_freq as usize, 0u32);
            position_reader.read(read_offset, &mut output[prev_len..]);
            let mut cum = offset;
            for output_mut in output[prev_len..].iter_mut() {
                cum += *output_mut;
                *output_mut = cum;
            }
        }
    }
}

#[cfg(test)]
mod tests {

    use common::HasLen;

    use super::SegmentPostings;
    use crate::docset::{DocSet, TERMINATED};
    use crate::fastfield::AliveBitSet;
    use crate::postings::postings::Postings;

    #[test]
    fn test_empty_segment_postings() {
        let mut postings = SegmentPostings::empty();
        assert_eq!(postings.advance(), TERMINATED);
        assert_eq!(postings.advance(), TERMINATED);
        assert_eq!(postings.len(), 0);
    }

    #[test]
    fn test_empty_postings_doc_returns_terminated() {
        let mut postings = SegmentPostings::empty();
        assert_eq!(postings.doc(), TERMINATED);
        assert_eq!(postings.advance(), TERMINATED);
    }

    #[test]
    fn test_empty_postings_doc_term_freq_returns_0() {
        let postings = SegmentPostings::empty();
        assert_eq!(postings.term_freq(), 1);
    }

    #[test]
    fn test_doc_freq() {
        let docs = SegmentPostings::create_from_docs(&[0, 2, 10]);
        assert_eq!(docs.doc_freq(), 3);
        let alive_bitset = AliveBitSet::for_test_from_deleted_docs(&[2], 12);
        assert_eq!(docs.doc_freq_given_deletes(&alive_bitset), 2);
        let all_deleted =
            AliveBitSet::for_test_from_deleted_docs(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], 12);
        assert_eq!(docs.doc_freq_given_deletes(&all_deleted), 0);
    }

    #[test]
    fn test_positions_incremental_prefix_sum_across_blocks() -> crate::Result<()> {
        use crate::schema::{IndexRecordOption, Schema, TEXT};
        use crate::{Index, Term};

        let mut schema_builder = Schema::builder();
        let body = schema_builder.add_text_field("body", TEXT);
        let schema = schema_builder.build();
        let index = Index::create_in_ram(schema);
        let mut writer = index.writer_for_tests()?;

        // Span multiple 128-doc blocks with varying term frequencies (1, 2, 3).
        let num_docs = 300usize;
        let mut expected: Vec<Vec<u32>> = Vec::with_capacity(num_docs);
        for doc_idx in 0..num_docs {
            let mut tokens = Vec::new();
            let mut positions = Vec::new();
            let count = (doc_idx % 3) + 1;
            for rep in 0..count {
                let pos = (rep * 3 + (doc_idx % 2)) as u32;
                while tokens.len() < pos as usize {
                    tokens.push("pad");
                }
                tokens.push("hit");
                positions.push(pos);
            }
            writer.add_document(doc!(body => tokens.join(" ")))?;
            expected.push(positions);
        }
        writer.commit()?;

        let reader = index.reader()?;
        let searcher = reader.searcher();
        let segment = searcher.segment_reader(0);
        let inv_idx = segment.inverted_index(body)?;
        let term = Term::from_field_text(body, "hit");

        // Dense sequential traversal, calling `positions` twice on every 5th doc.
        let mut postings = inv_idx
            .read_postings(&term, IndexRecordOption::WithFreqsAndPositions)?
            .unwrap();
        let mut buf = Vec::new();
        for (doc_idx, exp) in expected.iter().enumerate() {
            assert_eq!(postings.doc(), doc_idx as u32);
            postings.positions(&mut buf);
            assert_eq!(&buf, exp);
            if doc_idx % 5 == 0 {
                postings.positions_with_offset(10, &mut buf);
                let shifted: Vec<u32> = exp.iter().map(|pos| pos + 10).collect();
                assert_eq!(buf, shifted);
            }
            postings.advance();
        }
        assert_eq!(postings.doc(), TERMINATED);

        // Sparse seeks within and across blocks.
        let mut postings = inv_idx
            .read_postings(&term, IndexRecordOption::WithFreqsAndPositions)?
            .unwrap();
        for &target in &[0u32, 3, 127, 128, 130, 255, 256, 299] {
            assert_eq!(postings.seek(target), target);
            postings.positions(&mut buf);
            assert_eq!(&buf, &expected[target as usize]);
        }
        Ok(())
    }

    #[test]
    fn test_fill_buffer_boundaries_and_after_seek() {
        use crate::docset::COLLECT_BLOCK_BUFFER_LEN;

        for len in [0usize, 1, 63, 64, 65, 127, 128, 129, 255, 256, 300] {
            let expected: Vec<u32> = (0..len as u32).map(|idx| idx * 3 + 1).collect();
            let mut postings = if len == 0 {
                SegmentPostings::empty()
            } else {
                SegmentPostings::create_from_docs(&expected)
            };
            let mut got = Vec::new();
            let mut buf = [0u32; COLLECT_BLOCK_BUFFER_LEN];
            loop {
                let count = postings.fill_buffer(&mut buf);
                if count == 0 {
                    break;
                }
                got.extend_from_slice(&buf[..count]);
            }
            assert_eq!(got, expected, "failed for len={len}");
            assert_eq!(postings.doc(), TERMINATED, "not terminated for len={len}");
            assert_eq!(postings.fill_buffer(&mut buf), 0);
        }

        // Unaligned fill_buffer after seeking into the middle of a block and crossing block end.
        let expected: Vec<u32> = (0..260u32).map(|idx| idx * 2).collect();
        let mut postings = SegmentPostings::create_from_docs(&expected);
        assert_eq!(postings.seek(200), 200);
        let mut got = Vec::new();
        let mut buf = [0u32; COLLECT_BLOCK_BUFFER_LEN];
        loop {
            let count = postings.fill_buffer(&mut buf);
            if count == 0 {
                break;
            }
            got.extend_from_slice(&buf[..count]);
        }
        assert_eq!(got, expected[100..]);
        assert_eq!(postings.doc(), TERMINATED);
    }

    #[test]
    fn test_fill_bitset_block_contiguous_and_sparse() {
        use common::TinySet;

        use crate::docset::{BLOCK_NUM_TINYBITSETS, BLOCK_WINDOW};

        // Mix dense contiguous runs (crossing 64- and 1024-doc boundaries), sparse gaps, and a
        // partial tail block.
        let mut expected: Vec<u32> = (10..1_200).collect();
        expected.extend((1_200..2_600).step_by(3));
        expected.extend(2_600..2_650);
        expected.push(5_000);

        for start_offset in [0u32, 1, 10, 63, 64, 127, 128, 1_023] {
            let mut postings = SegmentPostings::create_from_docs(&expected);
            let mut got = Vec::new();
            let mut base = start_offset;
            while base < TERMINATED {
                let mut mask = [TinySet::empty(); BLOCK_NUM_TINYBITSETS];
                let next = postings.fill_bitset_block(base, &mut mask);
                for (bucket_idx, set) in mask.into_iter().enumerate() {
                    for bit in set {
                        got.push(base + bucket_idx as u32 * 64 + bit);
                    }
                }
                assert_eq!(postings.doc(), next);
                assert!(next == TERMINATED || next >= base + BLOCK_WINDOW);
                base = next;
            }
            let exp_slice: Vec<u32> = expected
                .iter()
                .copied()
                .filter(|&doc| doc >= start_offset)
                .collect();
            assert_eq!(got, exp_slice, "start_offset={start_offset}");
        }

        let mut empty = SegmentPostings::empty();
        let mut mask = [TinySet::empty(); BLOCK_NUM_TINYBITSETS];
        assert_eq!(empty.fill_bitset_block(0, &mut mask), TERMINATED);
        assert!(mask.iter().all(|set| set.is_empty()));
    }
}
