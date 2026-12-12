use std::io;
use std::ops::Range;
use std::sync::Arc;

use common::HasLen;
use futures_util::stream::{self, BoxStream, StreamExt};
use tantivy_fst::Regex;

use super::InvertedIndexReader;
use crate::directory::{FileHandle, FileSlice, OwnedBytes};
use crate::schema::{Schema, STRING};
use crate::{Executor, Index, IndexWriter, TantivyDocument};

async fn run_on(
    executor: &Executor,
    task: Box<dyn FnOnce() -> io::Result<()> + Send>,
) -> io::Result<()> {
    executor
        .spawn_blocking(task)
        .await
        .map_err(|_| io::Error::other("task panicked"))?
}

#[test]
fn test_create_bitset_for_automaton() -> crate::Result<()> {
    let mut schema_builder = Schema::builder();
    let field = schema_builder.add_text_field("field", STRING);
    let index = Index::create_in_ram(schema_builder.build());
    let mut writer: IndexWriter = index.writer_for_tests()?;
    writer.add_document(doc!(field => "apple", field => "banana"))?;
    writer.add_document(doc!(field => "apricot"))?;
    writer.add_document(doc!(field => "banana", field => "berry"))?;
    writer.add_document(doc!(field => "carrot"))?;
    // Exercise full postings blocks as well as short lists and duplicate matches.
    for _ in 0..260 {
        writer.add_document(doc!(field => "apple", field => "apricot"))?;
    }
    writer.commit()?;
    let searcher = index.reader()?.searcher();
    let segment_reader = searcher.segment_reader(0);
    let inverted_index = segment_reader.inverted_index(field)?;
    let executor = Executor::multi_thread(1, "warmup-test-")?;
    for (pattern, expected) in [
        ("b.*", vec![0, 2]),
        ("z.*", vec![]),
        ("a.*", [vec![0, 1], (4..264).collect()].concat()),
        ("apple|berry", [vec![0, 2], (4..264).collect()].concat()),
        (".*", (0..264).collect()),
    ] {
        let bitset = futures::executor::block_on(inverted_index.create_bitset_for_automaton(
            Regex::new(pattern).unwrap(),
            segment_reader.max_doc(),
            |task| run_on(&executor, task),
        ))?;
        assert_eq!(bitset.len(), expected.len());
        let docs = (0..segment_reader.max_doc()).filter(|&doc| bitset.contains(doc));
        itertools::assert_equal(docs, expected);
    }
    Ok(())
}

#[test]
fn test_create_bitset_for_automaton_empty_index() -> crate::Result<()> {
    let inverted_index = InvertedIndexReader::empty(crate::schema::IndexRecordOption::Basic);
    let executor = Executor::single_thread();
    let bitset = futures::executor::block_on(inverted_index.create_bitset_for_automaton(
        Regex::new(".*").unwrap(),
        0,
        |task| run_on(&executor, task),
    ))?;
    assert_eq!(bitset.len(), 0);
    Ok(())
}

#[derive(Debug)]
struct StreamingPostings {
    postings_file_bytes: OwnedBytes,
    skipped: Range<usize>,
}

impl HasLen for StreamingPostings {
    fn len(&self) -> usize {
        self.postings_file_bytes.len()
    }
}

impl FileHandle for StreamingPostings {
    fn read_bytes(&self, _: Range<usize>) -> io::Result<OwnedBytes> {
        panic!("postings must be streamed");
    }

    fn stream_ranges(
        &self,
        ranges: Box<dyn Iterator<Item = Range<usize>> + Send>,
    ) -> BoxStream<'_, io::Result<OwnedBytes>> {
        stream::iter(ranges.map(|range| {
            assert!(range.end <= self.skipped.start || range.start >= self.skipped.end);
            Ok(self.postings_file_bytes.slice(range))
        }))
        .boxed()
    }
}

#[test]
fn streams_matching_lists_across_decode_batches() -> crate::Result<()> {
    let mut schema = Schema::builder();
    let field = schema.add_text_field("field", STRING);
    let index = Index::create_in_ram(schema.build());
    let mut writer: IndexWriter = index.writer_with_num_threads(1, 64_000_000)?;
    // Enough singleton lists to exceed the 1 MiB decode batch target.
    let mut doc = TantivyDocument::default();
    for i in 0..32_000 {
        doc.add_text(field, format!("match{i:05}"));
    }
    writer.add_document(doc)?;
    writer.add_document(doc!(field => "skip"))?;
    writer.add_document(doc!(field => "z"))?;
    writer.commit()?;

    let searcher = index.reader()?.searcher();
    assert_eq!(searcher.segment_readers().len(), 1);
    let source = searcher.segment_reader(0).inverted_index(field)?;
    let mut reader = InvertedIndexReader::empty(source.record_option);
    reader.termdict = source.termdict.clone();
    let skipped = reader.termdict.get(b"skip")?.unwrap().postings_range;
    let postings_file_bytes = source.postings_file_slice.read_bytes()?;
    let executor = Executor::multi_thread(1, "bitset-test-")?;
    reader.postings_file_slice = FileSlice::new(Arc::new(StreamingPostings {
        postings_file_bytes,
        skipped,
    }));
    let bitset = futures::executor::block_on(reader.create_bitset_for_automaton(
        Regex::new("match.*|z").unwrap(),
        3,
        |task| run_on(&executor, task),
    ))?;
    assert_eq!(bitset.len(), 2);
    assert!(bitset.contains(0) && bitset.contains(2));
    Ok(())
}

#[test]
fn merges_contiguous_candidate_blocks_and_pipelines_multi_batch_dictionary() -> crate::Result<()> {
    let mut schema = Schema::builder();
    let field = schema.add_text_field("field", STRING);
    let index = Index::create_in_ram(schema.build());
    let mut writer: IndexWriter = index.writer_with_num_threads(1, 64_000_000)?;
    // Populate enough distinct terms to span multiple 512 KiB merged SSTable dictionary batches
    // as well as pruned gaps in between.
    let mut doc_a = TantivyDocument::default();
    let mut doc_b = TantivyDocument::default();
    let mut doc_c = TantivyDocument::default();
    for i in 0..35_000u64 {
        let noise = i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        doc_a.add_text(field, format!("alpha_{i:06}_{noise:016x}_termdict_match"));
        doc_b.add_text(field, format!("middle_{i:06}_{noise:016x}_unmatched_gap"));
        doc_c.add_text(field, format!("omega_{i:06}_{noise:016x}_termdict_match"));
    }
    writer.add_document(doc_a)?;
    writer.add_document(doc_b)?;
    writer.add_document(doc_c)?;
    writer.commit()?;

    let searcher = index.reader()?.searcher();
    assert_eq!(searcher.segment_readers().len(), 1);
    let segment_reader = searcher.segment_reader(0);
    let reader = segment_reader.inverted_index(field)?;

    let match_all = Regex::new(".*_termdict_match").unwrap();
    let (all_ranges, all_ordinals) = reader.termdict.candidate_block_ranges(&match_all);
    assert_eq!(all_ranges.len(), all_ordinals.len());
    // Leading wildcard visits every SSTable block; merging contiguous ~4 KiB blocks into <= 512 KiB
    // slices collapses hundreds of blocks down to a handful of multi-block ranges.
    assert!(
        all_ranges.len() >= 2 && all_ranges.len() <= 16,
        "unexpected merged range count: {}",
        all_ranges.len()
    );

    let gapped = Regex::new("(alpha|omega)_.*").unwrap();
    let (gapped_ranges, gapped_ordinals) = reader.termdict.candidate_block_ranges(&gapped);
    assert_eq!(gapped_ranges.len(), gapped_ordinals.len());
    // Must leave a non-contiguous gap over the pruned `middle_*` blocks.
    assert!(gapped_ranges
        .windows(2)
        .any(|pair| pair[0].end < pair[1].start));

    let executor = Executor::multi_thread(2, "pipelined-bitset-test-")?;
    for pattern in [".*_termdict_match", "(alpha|omega)_.*"] {
        let bitset = futures::executor::block_on(reader.create_bitset_for_automaton(
            Regex::new(pattern).unwrap(),
            segment_reader.max_doc(),
            |task| run_on(&executor, task),
        ))?;
        assert_eq!(bitset.len(), 2);
        assert!(bitset.contains(0) && !bitset.contains(1) && bitset.contains(2));
    }
    Ok(())
}
