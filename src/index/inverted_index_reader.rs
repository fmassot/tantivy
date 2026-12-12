use std::io;
#[cfg(feature = "quickwit")]
use std::ops::Range;

#[cfg(all(test, feature = "quickwit"))]
mod automaton_bitset_tests;

use common::json_path_writer::JSON_END_OF_PATH;
use common::{BinarySerializable, ByteCount};
#[cfg(feature = "quickwit")]
use common::{BitSet, OwnedBytes, VInt};
#[cfg(feature = "quickwit")]
use futures_util::{FutureExt, StreamExt, TryStreamExt};
#[cfg(feature = "quickwit")]
use itertools::Itertools;
#[cfg(feature = "quickwit")]
use tantivy_fst::automaton::{AlwaysMatch, Automaton};

#[cfg(feature = "quickwit")]
use crate::directory::FileHandle;
use crate::directory::FileSlice;
use crate::positions::PositionReader;
#[cfg(feature = "quickwit")]
use crate::postings::compression::{vint as postings_vint, COMPRESSION_BLOCK_SIZE};
use crate::postings::{BlockSegmentPostings, SegmentPostings, TermInfo};
use crate::schema::{IndexRecordOption, Term, Type};
use crate::termdict::TermDictionary;

#[cfg(feature = "quickwit")]
// This is how many bytes we can hope to receive during a TTFB from S3 (~80MiB/s, 50ms).
const MERGE_HOLES_UNDER_BYTES: usize = (80 * 1024 * 1024 * 50) / 1000;

#[cfg(feature = "quickwit")]
struct CallbackExecutor<E>(E);

#[cfg(feature = "quickwit")]
impl<E, F> CallbackExecutor<E>
where
    E: Fn(Box<dyn FnOnce() -> io::Result<()> + Send>) -> F,
    F: std::future::Future<Output = io::Result<()>>,
{
    async fn spawn_blocking<T: Send + 'static>(
        &self,
        task: impl FnOnce() -> T + Send + 'static,
    ) -> io::Result<T> {
        let (sender, receiver) = oneshot::channel();
        (self.0)(Box::new(move || {
            let _ = sender.send(task());
            Ok(())
        }))
        .await?;
        receiver.await.map_err(|_| io::Error::other("task dropped"))
    }
}

#[cfg(feature = "quickwit")]
fn send_coalesced_posting_ranges(
    posting_ranges: impl Iterator<Item = std::ops::Range<usize>>,
    sender: futures_channel::mpsc::UnboundedSender<std::ops::Range<usize>>,
) -> io::Result<()> {
    let merged_posting_ranges = posting_ranges.coalesce(|range1, range2| {
        if range1.end + MERGE_HOLES_UNDER_BYTES >= range2.start {
            Ok(range1.start..range2.end)
        } else {
            Err((range1, range2))
        }
    });
    for posting_range in merged_posting_ranges {
        sender
            .unbounded_send(posting_range)
            .map_err(|_| io::Error::other("failed to send posting range back"))?;
    }
    Ok(())
}

/// An automaton can match millions of terms. To save memory until their postings are read,
/// we keep three VInts per match instead of a `TermInfo`.
#[cfg(feature = "quickwit")]
#[derive(Default)]
struct PostingListMetadata {
    metadata_bytes: Vec<u8>,
    byte_offset_after_previous_list: usize,
}

#[cfg(feature = "quickwit")]
impl PostingListMetadata {
    fn push(&mut self, info: &TermInfo) {
        let range = &info.postings_range;
        let gap = range.start - self.byte_offset_after_previous_list;
        for value in [gap as u64, range.len() as u64, u64::from(info.doc_freq)] {
            VInt(value).serialize_into_vec(&mut self.metadata_bytes);
        }
        self.byte_offset_after_previous_list = range.end;
    }

    fn into_contiguous_chunks(self, max_chunk_bytes: usize) -> PostingChunkCursor {
        PostingChunkCursor {
            metadata_bytes: OwnedBytes::new(self.metadata_bytes),
            previous_end: 0,
            max_chunk_bytes,
        }
    }
}

/// Groups strictly contiguous (`gap == 0`) matching posting lists from [`PostingListMetadata`]
/// into merged `.idx` byte ranges of at most `max_chunk_bytes`, paired with the zero-copy slice
/// of VInt `(gap, len, doc_freq)` triples describing the lists in each merged range.
///
/// Invariant: chunks NEVER bridge non-zero gaps (`gap > 0`), so no unmatched posting list bytes
/// are ever included in any emitted range.
#[cfg(feature = "quickwit")]
#[derive(Clone)]
struct PostingChunkCursor {
    metadata_bytes: OwnedBytes,
    previous_end: usize,
    max_chunk_bytes: usize,
}

#[cfg(feature = "quickwit")]
impl Iterator for PostingChunkCursor {
    type Item = (Range<usize>, OwnedBytes);

    fn next(&mut self) -> Option<Self::Item> {
        if self.metadata_bytes.is_empty() {
            return None;
        }
        let initial_bytes = self.metadata_bytes.clone();
        let gap = VInt::deserialize_u64(&mut self.metadata_bytes)
            .expect("complete posting list metadata") as usize;
        let first_len = VInt::deserialize_u64(&mut self.metadata_bytes)
            .expect("complete posting list metadata") as usize;
        let _first_doc_freq = VInt::deserialize_u64(&mut self.metadata_bytes)
            .expect("complete posting list metadata");

        let chunk_start = self.previous_end + gap;
        let mut chunk_end = chunk_start + first_len;
        let mut consumed_meta_len = initial_bytes.len() - self.metadata_bytes.len();

        while !self.metadata_bytes.is_empty() {
            let mut lookahead = self.metadata_bytes.as_slice();
            let next_gap = VInt::deserialize_u64(&mut lookahead)
                .expect("complete posting list metadata") as usize;
            if next_gap != 0 {
                break;
            }
            let next_len = VInt::deserialize_u64(&mut lookahead)
                .expect("complete posting list metadata") as usize;
            if (chunk_end - chunk_start) + next_len > self.max_chunk_bytes {
                break;
            }
            let _next_doc_freq =
                VInt::deserialize_u64(&mut lookahead).expect("complete posting list metadata");
            let triple_bytes = self.metadata_bytes.len() - lookahead.len();
            self.metadata_bytes.advance(triple_bytes);
            consumed_meta_len += triple_bytes;
            chunk_end += next_len;
        }

        self.previous_end = chunk_end;
        Some((
            chunk_start..chunk_end,
            initial_bytes.slice(0..consumed_meta_len),
        ))
    }
}

#[cfg(feature = "quickwit")]
async fn read_next_dictionary_batch(
    dictionary_blocks: &mut futures_util::stream::BoxStream<
        '_,
        io::Result<(OwnedBytes, sstable::TermOrdinal)>,
    >,
    target_bytes: usize,
) -> io::Result<Vec<(OwnedBytes, sstable::TermOrdinal)>> {
    let mut batch = Vec::new();
    let mut batch_bytes = 0usize;
    while let Some(block) = dictionary_blocks.try_next().await? {
        batch_bytes += block.0.len();
        batch.push(block);
        if batch_bytes >= target_bytes {
            break;
        }
    }
    Ok(batch)
}

#[cfg(feature = "quickwit")]
async fn read_next_postings_batch(
    posting_chunks: &mut futures_util::stream::Fuse<
        futures_util::stream::BoxStream<'_, io::Result<OwnedBytes>>,
    >,
    chunk_metadatas: &mut impl Iterator<Item = OwnedBytes>,
    target_bytes: usize,
) -> io::Result<Vec<(OwnedBytes, OwnedBytes)>> {
    let mut batch = Vec::new();
    let mut batch_bytes = 0usize;
    while let Some(chunk_bytes) = posting_chunks.try_next().await? {
        let chunk_metadata = chunk_metadatas
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "unexpected posting list"))?;
        batch_bytes += chunk_bytes.len() + std::mem::size_of::<(OwnedBytes, OwnedBytes)>();
        batch.push((chunk_bytes, chunk_metadata));
        if batch_bytes >= target_bytes {
            break;
        }
    }
    Ok(batch)
}

/// The inverted index reader is in charge of accessing
/// the inverted index associated with a specific field.
///
/// # Note
///
/// It is safe to delete the segment associated with
/// an `InvertedIndexReader`. As long as it is open,
/// the [`FileSlice`] it is relying on should
/// stay available.
///
/// `InvertedIndexReader` are created by calling
/// [`SegmentReader::inverted_index()`](crate::SegmentReader::inverted_index).
pub struct InvertedIndexReader {
    termdict: TermDictionary,
    postings_file_slice: FileSlice,
    positions_file_slice: FileSlice,
    record_option: IndexRecordOption,
    total_num_tokens: u64,
}

/// Object that records the amount of space used by a field in an inverted index.
pub(crate) struct InvertedIndexFieldSpace {
    pub field_name: String,
    pub field_type: Type,
    pub postings_size: ByteCount,
    pub positions_size: ByteCount,
    pub num_terms: u64,
}

/// Returns None if the term is not a valid JSON path.
fn extract_field_name_and_field_type_from_json_path(term: &[u8]) -> Option<(String, Type)> {
    let index = term.iter().position(|&byte| byte == JSON_END_OF_PATH)?;
    let field_type_code = term.get(index + 1).copied()?;
    let field_type = Type::from_code(field_type_code)?;
    // Let's flush the current field.
    let field_name = String::from_utf8_lossy(&term[..index]).to_string();
    Some((field_name, field_type))
}

impl InvertedIndexFieldSpace {
    fn record(&mut self, term_info: &TermInfo) {
        self.postings_size += ByteCount::from(term_info.posting_num_bytes() as u64);
        self.positions_size += ByteCount::from(term_info.positions_num_bytes() as u64);
        self.num_terms += 1;
    }
}

impl InvertedIndexReader {
    pub(crate) fn new(
        termdict: TermDictionary,
        postings_file_slice: FileSlice,
        positions_file_slice: FileSlice,
        record_option: IndexRecordOption,
    ) -> io::Result<InvertedIndexReader> {
        let (total_num_tokens_slice, postings_body) = postings_file_slice.split(8);
        let total_num_tokens = u64::deserialize(&mut total_num_tokens_slice.read_bytes()?)?;
        Ok(InvertedIndexReader {
            termdict,
            postings_file_slice: postings_body,
            positions_file_slice,
            record_option,
            total_num_tokens,
        })
    }

    /// Creates an empty `InvertedIndexReader` object, which
    /// contains no terms at all.
    pub fn empty(record_option: IndexRecordOption) -> InvertedIndexReader {
        InvertedIndexReader {
            termdict: TermDictionary::empty(),
            postings_file_slice: FileSlice::empty(),
            positions_file_slice: FileSlice::empty(),
            record_option,
            total_num_tokens: 0u64,
        }
    }

    /// Returns the term info associated with the term.
    pub fn get_term_info(&self, term: &Term) -> io::Result<Option<TermInfo>> {
        self.termdict.get(term.serialized_value_bytes())
    }

    /// Return the term dictionary datastructure.
    pub fn terms(&self) -> &TermDictionary {
        &self.termdict
    }

    /// Return the fields and types encoded in the dictionary in lexicographic order.
    /// Only valid on JSON fields.
    ///
    /// Notice: This requires a full scan and therefore **very expensive**.
    /// TODO: Move to sstable to use the index.
    pub(crate) fn list_encoded_json_fields(&self) -> io::Result<Vec<InvertedIndexFieldSpace>> {
        let mut stream = self.termdict.stream()?;
        let mut fields: Vec<InvertedIndexFieldSpace> = Vec::new();

        let mut current_field_opt: Option<InvertedIndexFieldSpace> = None;
        // Current field bytes, including the JSON_END_OF_PATH.
        let mut current_field_bytes: Vec<u8> = Vec::new();

        while let Some((term, term_info)) = stream.next() {
            if let Some(current_field) = &mut current_field_opt {
                if term.starts_with(&current_field_bytes) {
                    // We are still in the same field.
                    current_field.record(term_info);
                    continue;
                }
            }

            // This is a new field!
            // Let's flush the current field.
            fields.extend(current_field_opt.take());
            current_field_bytes.clear();

            // And create a new one.
            let Some((field_name, field_type)) =
                extract_field_name_and_field_type_from_json_path(term)
            else {
                error!(
                    "invalid term bytes encountered {term:?}. this only happens if the term \
                     dictionary is corrupted. please report"
                );
                continue;
            };
            let mut field_space = InvertedIndexFieldSpace {
                field_name,
                field_type,
                postings_size: ByteCount::default(),
                positions_size: ByteCount::default(),
                num_terms: 0u64,
            };
            field_space.record(term_info);

            // We include the json type and the json end of path to make sure the prefix check
            // is meaningful.
            current_field_bytes.extend_from_slice(&term[..field_space.field_name.len() + 2]);
            current_field_opt = Some(field_space);
        }

        // We need to flush the last field as well.
        fields.extend(current_field_opt.take());

        Ok(fields)
    }

    /// Resets the block segment to another position of the postings
    /// file.
    ///
    /// This is useful for enumerating through a list of terms,
    /// and consuming the associated posting lists while avoiding
    /// reallocating a [`BlockSegmentPostings`].
    ///
    /// # Warning
    ///
    /// This does not reset the positions list.
    pub fn reset_block_postings_from_terminfo(
        &self,
        term_info: &TermInfo,
        block_postings: &mut BlockSegmentPostings,
    ) -> io::Result<()> {
        let postings_slice = self
            .postings_file_slice
            .slice(term_info.postings_range.clone());
        let postings_bytes = postings_slice.read_bytes()?;
        block_postings.reset(term_info.doc_freq, postings_bytes)?;
        Ok(())
    }

    /// Returns a block postings given a `Term`.
    /// This method is for an advanced usage only.
    ///
    /// Most users should prefer using [`Self::read_postings()`] instead.
    pub fn read_block_postings(
        &self,
        term: &Term,
        option: IndexRecordOption,
    ) -> io::Result<Option<BlockSegmentPostings>> {
        self.get_term_info(term)?
            .map(move |term_info| self.read_block_postings_from_terminfo(&term_info, option))
            .transpose()
    }

    /// Returns a block postings given a `term_info`.
    /// This method is for an advanced usage only.
    ///
    /// Most users should prefer using [`Self::read_postings()`] instead.
    pub fn read_block_postings_from_terminfo(
        &self,
        term_info: &TermInfo,
        requested_option: IndexRecordOption,
    ) -> io::Result<BlockSegmentPostings> {
        let postings_data = self
            .postings_file_slice
            .slice(term_info.postings_range.clone());
        BlockSegmentPostings::open(
            term_info.doc_freq,
            postings_data.read_bytes()?,
            self.record_option,
            requested_option,
        )
    }

    /// Returns a posting object given a `term_info`.
    /// This method is for an advanced usage only.
    ///
    /// Most users should prefer using [`Self::read_postings()`] instead.
    pub fn read_postings_from_terminfo(
        &self,
        term_info: &TermInfo,
        option: IndexRecordOption,
    ) -> io::Result<SegmentPostings> {
        let option = option.downgrade(self.record_option);

        let block_postings = self.read_block_postings_from_terminfo(term_info, option)?;
        let position_reader = {
            if option.has_positions() {
                let positions_data = self
                    .positions_file_slice
                    .read_bytes_slice(term_info.positions_range.clone())?;
                let position_reader = PositionReader::open(positions_data)?;
                Some(position_reader)
            } else {
                None
            }
        };
        Ok(SegmentPostings::from_block_postings(
            block_postings,
            position_reader,
        ))
    }

    /// Returns the total number of tokens recorded for all documents
    /// (including deleted documents).
    pub fn total_num_tokens(&self) -> u64 {
        self.total_num_tokens
    }

    /// Returns the segment postings associated with the term, and with the given option,
    /// or `None` if the term has never been encountered and indexed.
    ///
    /// If the field was not indexed with the indexing options that cover
    /// the requested options, the returned [`SegmentPostings`] the method does not fail
    /// and returns a `SegmentPostings` with as much information as possible.
    ///
    /// For instance, requesting [`IndexRecordOption::WithFreqs`] for a
    /// [`TextOptions`](crate::schema::TextOptions) that does not index position
    /// will return a [`SegmentPostings`] with `DocId`s and frequencies.
    pub fn read_postings(
        &self,
        term: &Term,
        option: IndexRecordOption,
    ) -> io::Result<Option<SegmentPostings>> {
        self.get_term_info(term)?
            .map(move |term_info| self.read_postings_from_terminfo(&term_info, option))
            .transpose()
    }

    /// Returns the number of documents containing the term.
    pub fn doc_freq(&self, term: &Term) -> io::Result<u32> {
        Ok(self
            .get_term_info(term)?
            .map(|term_info| term_info.doc_freq)
            .unwrap_or(0u32))
    }
}

#[cfg(feature = "quickwit")]
impl InvertedIndexReader {
    pub(crate) async fn get_term_info_async(&self, term: &Term) -> io::Result<Option<TermInfo>> {
        self.termdict.get_async(term.serialized_value_bytes()).await
    }

    async fn get_term_range_async<'a, A: Automaton + 'a>(
        &'a self,
        terms: impl std::ops::RangeBounds<Term>,
        automaton: A,
        limit: Option<u64>,
        merge_holes_under_bytes: usize,
    ) -> io::Result<impl Iterator<Item = TermInfo> + 'a>
    where
        A::State: Clone,
    {
        use std::ops::Bound;
        // Matching terms are only used for their `TermInfo`.
        let range_builder = self.termdict.search(automaton).without_keys();
        let range_builder = match terms.start_bound() {
            Bound::Included(bound) => range_builder.ge(bound.serialized_value_bytes()),
            Bound::Excluded(bound) => range_builder.gt(bound.serialized_value_bytes()),
            Bound::Unbounded => range_builder,
        };
        let range_builder = match terms.end_bound() {
            Bound::Included(bound) => range_builder.le(bound.serialized_value_bytes()),
            Bound::Excluded(bound) => range_builder.lt(bound.serialized_value_bytes()),
            Bound::Unbounded => range_builder,
        };
        let range_builder = if let Some(limit) = limit {
            range_builder.limit(limit)
        } else {
            range_builder
        };

        let mut stream = range_builder
            .into_stream_async_merging_holes(merge_holes_under_bytes)
            .await?;

        let iter = std::iter::from_fn(move || stream.next_without_key().cloned());

        // limit on stream is only an optimization to load less data, the stream may still return
        // more than limit elements.
        let limit = limit.map(|limit| limit as usize).unwrap_or(usize::MAX);
        let iter = iter.take(limit);

        Ok(iter)
    }

    /// Warmup a block postings given a `Term`.
    /// This method is for an advanced usage only.
    ///
    /// returns a boolean, whether the term was found in the dictionary
    pub async fn warm_postings(&self, term: &Term, with_positions: bool) -> io::Result<bool> {
        let term_info_opt: Option<TermInfo> = self.get_term_info_async(term).await?;
        if let Some(term_info) = term_info_opt {
            let postings = self
                .postings_file_slice
                .read_bytes_slice_async(term_info.postings_range.clone());
            if with_positions {
                let positions = self
                    .positions_file_slice
                    .read_bytes_slice_async(term_info.positions_range.clone());
                futures_util::future::try_join(postings, positions).await?;
            } else {
                postings.await?;
            }
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Warmup a block postings given a range of `Term`s.
    /// This method is for an advanced usage only.
    ///
    /// returns a boolean, whether a term matching the range was found in the dictionary
    pub async fn warm_postings_range(
        &self,
        terms: impl std::ops::RangeBounds<Term>,
        limit: Option<u64>,
        with_positions: bool,
    ) -> io::Result<bool> {
        let mut term_info = self
            .get_term_range_async(terms, AlwaysMatch, limit, 0)
            .await?;

        let Some(first_terminfo) = term_info.next() else {
            // no key matches, nothing more to load
            return Ok(false);
        };

        let last_terminfo = term_info.last().unwrap_or_else(|| first_terminfo.clone());

        let postings_range = first_terminfo.postings_range.start..last_terminfo.postings_range.end;
        let positions_range =
            first_terminfo.positions_range.start..last_terminfo.positions_range.end;

        let postings = self
            .postings_file_slice
            .read_bytes_slice_async(postings_range);
        if with_positions {
            let positions = self
                .positions_file_slice
                .read_bytes_slice_async(positions_range);
            futures_util::future::try_join(postings, positions).await?;
        } else {
            postings.await?;
        }
        Ok(true)
    }

    async fn download_posting_ranges(
        &self,
        posting_ranges: futures_channel::mpsc::UnboundedReceiver<std::ops::Range<usize>>,
    ) -> io::Result<bool> {
        let slices_downloaded = posting_ranges
            .map(|posting_range| {
                self.postings_file_slice
                    .read_bytes_slice_async(posting_range)
                    .map(|result| result.map(|_slice| ()))
            })
            .buffer_unordered(5)
            .try_collect::<Vec<()>>()
            .await?;
        Ok(!slices_downloaded.is_empty())
    }

    /// Warmup a block postings given a range of `Term`s.
    /// This method is for an advanced usage only.
    ///
    /// returns a boolean, whether a term matching the range was found in the dictionary
    pub async fn warm_postings_automaton<
        A: Automaton + Clone + Send + 'static,
        E: FnOnce(Box<dyn FnOnce() -> io::Result<()> + Send>) -> F,
        F: std::future::Future<Output = io::Result<()>>,
    >(
        &self,
        automaton: A,
        executor: E,
    ) -> io::Result<bool>
    where
        A::State: Clone,
    {
        self.warm_postings_automaton_with_required_bytes(automaton, None, executor)
            .await
    }

    /// Same as [`Self::warm_postings_automaton`], with an optional [`sstable::RequiredBytes`]
    /// SSTable block pre-filter.
    pub async fn warm_postings_automaton_with_required_bytes<
        A: Automaton + Clone + Send + 'static,
        E: FnOnce(Box<dyn FnOnce() -> io::Result<()> + Send>) -> F,
        F: std::future::Future<Output = io::Result<()>>,
    >(
        &self,
        automaton: A,
        required_bytes: Option<sstable::RequiredBytes>,
        // with_positions: bool, at the moment we have no use for it, and supporting it would add
        // complexity to the coalesce
        executor: E,
    ) -> io::Result<bool>
    where
        A::State: Clone,
    {
        // We build a first iterator to download everything. Simply calling the function already
        // download everything we need from the sstable, but doesn't start iterating over it.
        let _term_info_iter = self
            .get_term_range_async(.., automaton.clone(), None, MERGE_HOLES_UNDER_BYTES)
            .await?;

        let (sender, posting_ranges_to_load_stream) = futures_channel::mpsc::unbounded();
        let termdict = self.termdict.clone();
        let cpu_bound_task = move || {
            // then we build a 2nd iterator, this one with no holes, so we don't go through blocks
            // we can't match.
            // This makes the assumption there is a caching layer below us, which gives sync read
            // for free after the initial async access. This might not always be true, but is in
            // Quickwit.
            // We build things from this closure otherwise we get into lifetime issues that can only
            // be solved with self referential strucs. Returning an io::Result from here is a bit
            // more leaky abstraction-wise, but a lot better than the alternative
            let mut stream = termdict
                .search(automaton)
                .without_keys()
                .with_required_bytes(required_bytes)
                .into_stream()?;

            let posting_ranges = std::iter::from_fn(move || {
                stream
                    .next_without_key()
                    .map(|value| value.postings_range.clone())
            });
            send_coalesced_posting_ranges(posting_ranges, sender)
        };
        let task_handle = executor(Box::new(cpu_bound_task));

        let (_, postings_found) = futures_util::future::try_join(
            task_handle,
            self.download_posting_ranges(posting_ranges_to_load_stream),
        )
        .await?;
        Ok(postings_found)
    }

    /// Reads postings matched by an automaton and unions their document IDs into a bitset.
    ///
    /// Streams selected dictionary blocks, then requests the matching posting ranges
    /// as one ordered stream.
    /// No synchronous body reads or directory cache are required. Dictionary blocks are released
    /// after enumerating each batch. Posting buffers are released after decoding each batch.
    ///
    /// `max_doc` must be the segment's maximum document ID plus one, including deleted documents.
    /// Deleted documents are included in the result.
    ///
    /// Term enumeration and postings decoding run via `executor`. Use a thread-pool executor
    /// to keep this CPU work off the calling thread.
    pub async fn create_bitset_for_automaton<A, E, F>(
        &self,
        automaton: A,
        max_doc: u32,
        executor: E,
    ) -> io::Result<BitSet>
    where
        A: Automaton + Send + 'static,
        A::State: Clone + Send + 'static,
        E: Fn(Box<dyn FnOnce() -> io::Result<()> + Send>) -> F,
        F: std::future::Future<Output = io::Result<()>>,
    {
        self.create_bitset_for_automaton_with_required_bytes(automaton, None, max_doc, executor)
            .await
    }

    /// Same as [`Self::create_bitset_for_automaton`], with an optional [`sstable::RequiredBytes`]
    /// SSTable block pre-filter to skip blocks whose delta-encoded key region cannot contain any
    /// matching term.
    pub async fn create_bitset_for_automaton_with_required_bytes<A, E, F>(
        &self,
        automaton: A,
        required_bytes: Option<sstable::RequiredBytes>,
        max_doc: u32,
        executor: E,
    ) -> io::Result<BitSet>
    where
        A: Automaton + Send + 'static,
        A::State: Clone + Send + 'static,
        E: Fn(Box<dyn FnOnce() -> io::Result<()> + Send>) -> F,
        F: std::future::Future<Output = io::Result<()>>,
    {
        const TARGET_DICT_BYTES_PER_CPU_TASK: usize = 512 * 1024;
        const TARGET_POSTINGS_BYTES_PER_CPU_TASK: usize = 1024 * 1024;
        let executor = &CallbackExecutor(executor);
        let termdict = self.termdict.clone();
        let (mut automaton, (byte_ranges, first_ordinals), mut bitset) = executor
            .spawn_blocking(move || {
                let candidate_blocks = termdict.candidate_block_ranges(&automaton);
                let bitset = BitSet::with_max_value(max_doc);
                (automaton, candidate_blocks, bitset)
            })
            .await?;
        if byte_ranges.is_empty() {
            return Ok(bitset);
        }
        let mut dictionary_blocks = self.termdict.stream_blocks(byte_ranges, first_ordinals);
        let mut postinglist_metadata = PostingListMetadata::default();
        let mut current_dict_batch =
            read_next_dictionary_batch(&mut dictionary_blocks, TARGET_DICT_BYTES_PER_CPU_TASK)
                .await?;
        while !current_dict_batch.is_empty() {
            let termdict = self.termdict.clone();
            let batch_to_scan = current_dict_batch;
            let scan_future = async {
                executor
                    .spawn_blocking(move || -> io::Result<(A, PostingListMetadata)> {
                        let mut terms = termdict
                            .search(automaton)
                            .without_keys()
                            .with_required_bytes(required_bytes)
                            .into_stream_from_delta_reader(
                                sstable::DeltaReader::from_multiple_blocks(batch_to_scan),
                            )?;
                        let mut metadata = postinglist_metadata;
                        while let Some(info) = terms.next_without_key() {
                            metadata.push(info);
                        }
                        Ok((terms.into_automaton(), metadata))
                    })
                    .await?
            };
            let next_batch_future =
                read_next_dictionary_batch(&mut dictionary_blocks, TARGET_DICT_BYTES_PER_CPU_TASK);
            let ((returned_automaton, returned_metadata), next_dict_batch) =
                futures_util::future::try_join(scan_future, next_batch_future).await?;
            automaton = returned_automaton;
            postinglist_metadata = returned_metadata;
            current_dict_batch = next_dict_batch;
        }
        drop(dictionary_blocks);

        let chunk_cursor =
            postinglist_metadata.into_contiguous_chunks(TARGET_POSTINGS_BYTES_PER_CPU_TASK);
        let posting_ranges = chunk_cursor.clone().map(|(range, _)| range);
        let mut chunk_metadatas = chunk_cursor.map(|(_, metadata)| metadata);
        let mut posting_chunks = self
            .postings_file_slice
            .stream_ranges(Box::new(posting_ranges))
            .fuse();
        let record_option = self.record_option;
        let mut current_postings_batch = read_next_postings_batch(
            &mut posting_chunks,
            &mut chunk_metadatas,
            TARGET_POSTINGS_BYTES_PER_CPU_TASK,
        )
        .await?;
        while !current_postings_batch.is_empty() {
            let batch_to_decode = current_postings_batch;
            let decode_future = async {
                executor
                    .spawn_blocking(move || -> io::Result<BitSet> {
                        // Reused across all short VInt posting lists (`doc_freq < 128`) in the
                        // batch to avoid zero-initializing 1.5 KiB of `BlockDecoder` arrays per
                        // singleton/rare term.
                        let mut short_docs = [0u32; COMPRESSION_BLOCK_SIZE];
                        for (chunk_bytes, chunk_metadata) in batch_to_decode {
                            let mut metadata_slice = chunk_metadata.as_slice();
                            let chunk_slice = chunk_bytes.as_slice();
                            let mut byte_offset = 0usize;
                            while !metadata_slice.is_empty() {
                                let _gap = VInt::deserialize_u64(&mut metadata_slice)
                                    .expect("complete posting list metadata");
                                let list_len = VInt::deserialize_u64(&mut metadata_slice)
                                    .expect("complete posting list metadata")
                                    as usize;
                                let doc_freq = VInt::deserialize_u64(&mut metadata_slice)
                                    .expect("complete posting list metadata")
                                    as u32;
                                let list_end = byte_offset + list_len;
                                let num_docs = doc_freq as usize;
                                if num_docs == 0 {
                                    byte_offset = list_end;
                                    continue;
                                }
                                if num_docs < COMPRESSION_BLOCK_SIZE {
                                    postings_vint::uncompress_sorted(
                                        &chunk_slice[byte_offset..list_end],
                                        &mut short_docs[..num_docs],
                                        0,
                                    );
                                    for &doc in &short_docs[..num_docs] {
                                        bitset.insert(doc);
                                    }
                                } else {
                                    let mut postings = BlockSegmentPostings::open(
                                        doc_freq,
                                        chunk_bytes.slice(byte_offset..list_end),
                                        record_option,
                                        IndexRecordOption::Basic,
                                    )?;
                                    while !postings.docs().is_empty() {
                                        for &doc in postings.docs() {
                                            bitset.insert(doc);
                                        }
                                        postings.advance();
                                    }
                                }
                                byte_offset = list_end;
                            }
                            debug_assert_eq!(byte_offset, chunk_slice.len());
                        }
                        Ok(bitset)
                    })
                    .await?
            };
            let next_batch_future = read_next_postings_batch(
                &mut posting_chunks,
                &mut chunk_metadatas,
                TARGET_POSTINGS_BYTES_PER_CPU_TASK,
            );
            let (returned_bitset, next_postings_batch) =
                futures_util::future::try_join(decode_future, next_batch_future).await?;
            bitset = returned_bitset;
            current_postings_batch = next_postings_batch;
        }
        Ok(bitset)
    }

    /// Warmup the block postings for all terms.
    /// This method is for an advanced usage only.
    ///
    /// If you know which terms to pre-load, prefer using [`Self::warm_postings`] or
    /// [`Self::warm_postings`] instead.
    pub async fn warm_postings_full(&self, with_positions: bool) -> io::Result<()> {
        self.postings_file_slice.read_bytes_async().await?;
        if with_positions {
            self.positions_file_slice.read_bytes_async().await?;
        }
        Ok(())
    }

    /// Returns the number of documents containing the term asynchronously.
    pub async fn doc_freq_async(&self, term: &Term) -> io::Result<u32> {
        Ok(self
            .get_term_info_async(term)
            .await?
            .map(|term_info| term_info.doc_freq)
            .unwrap_or(0u32))
    }
}
