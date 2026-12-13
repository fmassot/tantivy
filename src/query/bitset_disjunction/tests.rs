use std::collections::BTreeMap;

use proptest::prelude::*;

use super::BitsetDisjunction;
use crate::docset::COLLECT_BLOCK_BUFFER_LEN;
use crate::fastfield::AliveBitSet;
use crate::query::{ConstScorer, VecDocSet};
use crate::{DocId, DocSet, TERMINATED};

fn expected_min_match(doc_lists: &[Vec<DocId>], min_match: usize) -> Vec<DocId> {
    let mut counts = BTreeMap::new();
    for docs in doc_lists {
        for &doc in docs {
            *counts.entry(doc).or_insert(0usize) += 1;
        }
    }
    counts
        .into_iter()
        .filter_map(|(doc, count)| (count >= min_match).then_some(doc))
        .collect()
}

fn make_disjunction(
    doc_lists: &[Vec<DocId>],
    min_match: usize,
) -> BitsetDisjunction<ConstScorer<VecDocSet>> {
    let scorers = doc_lists
        .iter()
        .cloned()
        .map(VecDocSet::from)
        .map(|docset| ConstScorer::new(docset, 1.0))
        .collect();
    BitsetDisjunction::build(scorers, min_match)
}

fn assert_all_operations_match(doc_lists: &[Vec<DocId>], min_match: usize) {
    let expected = expected_min_match(doc_lists, min_match);

    // 1. Sequential advance
    let mut scorer = make_disjunction(doc_lists, min_match);
    let mut actual_advance = Vec::new();
    while scorer.doc() != TERMINATED {
        actual_advance.push(scorer.doc());
        scorer.advance();
    }
    assert_eq!(actual_advance, expected);

    // 2. fill_buffer
    let mut scorer = make_disjunction(doc_lists, min_match);
    let mut actual_buffered = Vec::new();
    let mut buf = [0u32; COLLECT_BLOCK_BUFFER_LEN];
    loop {
        let filled = scorer.fill_buffer(&mut buf);
        if filled == 0 {
            break;
        }
        actual_buffered.extend_from_slice(&buf[..filled]);
    }
    assert_eq!(actual_buffered, expected);

    // 3. count_including_deleted (from start and after partial advance)
    assert_eq!(
        make_disjunction(doc_lists, min_match).count_including_deleted(),
        expected.len() as u32
    );
    if expected.len() >= 3 {
        let mut partial = make_disjunction(doc_lists, min_match);
        partial.advance();
        partial.advance();
        assert_eq!(
            partial.count_including_deleted(),
            (expected.len() - 2) as u32
        );
    }
}

#[test]
fn test_bitset_disjunction_edge_cases_and_near_terminated() {
    assert_all_operations_match(&[], 2);
    assert_all_operations_match(&[vec![1, 2, 3]], 2);
    assert_all_operations_match(
        &[
            vec![1, 3333, 100_000_000, TERMINATED - 5],
            vec![1, 2, 100_000_000, TERMINATED - 5],
            vec![2, 3333, TERMINATED - 1],
        ],
        2,
    );
    assert_all_operations_match(
        &[
            vec![1, 64, 1023, 1024, 50_000],
            vec![1, 64, 1024, 50_000],
            vec![64, 1023, 1024, 50_000],
            vec![64, 50_000],
        ],
        3,
    );
}

#[test]
fn test_bitset_disjunction_count_with_deleted_docs() {
    let doc_lists = vec![
        (0..3000).step_by(2).collect::<Vec<DocId>>(),
        (0..3000).step_by(3).collect::<Vec<DocId>>(),
        (0..3000).step_by(5).collect::<Vec<DocId>>(),
    ];
    let deleted: Vec<DocId> = (0..3000).step_by(7).collect();
    let alive_bitset = AliveBitSet::for_test_from_deleted_docs(&deleted, 3005);

    for min_match in [2, 3] {
        let expected = expected_min_match(&doc_lists, min_match)
            .into_iter()
            .filter(|&doc| alive_bitset.is_alive(doc))
            .count() as u32;
        let mut scorer = make_disjunction(&doc_lists, min_match);
        assert_eq!(scorer.count(&alive_bitset), expected);
    }
}

proptest! {
    #[test]
    fn proptest_bitset_disjunction_matches_reference(
        doc_lists in prop::collection::vec(
            prop::collection::vec(0u32..5000, 0..120).prop_map(|mut v| {
                v.sort_unstable();
                v.dedup();
                v
            }),
            0..8
        ),
        min_match in 2usize..6,
        seek_targets in prop::collection::vec(0u32..5200, 0..20).prop_map(|mut v| {
            v.sort_unstable();
            v
        })
    ) {
        assert_all_operations_match(&doc_lists, min_match);

        let expected = expected_min_match(&doc_lists, min_match);
        let mut reference = VecDocSet::from(expected);
        let mut scorer = make_disjunction(&doc_lists, min_match);
        for target in seek_targets {
            let expected_doc = if reference.doc() < target {
                reference.seek(target)
            } else {
                reference.doc()
            };
            let actual_doc = if scorer.doc() < target {
                scorer.seek(target)
            } else {
                scorer.doc()
            };
            prop_assert_eq!(actual_doc, expected_doc);
        }
    }
}
