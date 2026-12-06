use common::TinySet;

use crate::docset::{DocSet, COLLECT_BLOCK_BUFFER_LEN, TERMINATED};
use crate::query::score_combiner::DoNothingCombiner;
use crate::query::{ScoreCombiner, Scorer};
use crate::{DocId, Score};

const HORIZON: u32 = 64 * 64;
const HORIZON_NUM_TINYBITSETS: usize = HORIZON as usize / 64;

/// `Disjunction` merges multiple `Scorer`s and yields documents matched by at least
/// `minimum_matches_required` of them.
///
/// Mirrors [`BufferedUnionScorer`](crate::query::BufferedUnionScorer): accumulates hit counts and
/// combined scores over a 4096-doc sliding window instead of maintaining a per-doc binary heap.
pub struct Disjunction<TScorer, TScoreCombiner = DoNothingCombiner> {
    scorers: Vec<TScorer>,
    minimum_matches_required: usize,
    bitsets: Box<[TinySet; HORIZON_NUM_TINYBITSETS]>,
    counts: Box<[u32; HORIZON as usize]>,
    scores: Box<[TScoreCombiner; HORIZON as usize]>,
    bucket_idx: usize,
    window_start_doc: DocId,
    current_doc: DocId,
    current_score: Score,
}

#[inline(never)]
fn refill_window<TScorer: Scorer, TScoreCombiner: ScoreCombiner>(
    scorers: &mut Vec<TScorer>,
    minimum_matches_required: u32,
    bitsets: &mut [TinySet; HORIZON_NUM_TINYBITSETS],
    counts: &mut [u32; HORIZON as usize],
    scores: &mut [TScoreCombiner; HORIZON as usize],
    window_start_doc: DocId,
) -> bool {
    let horizon = window_start_doc.saturating_add(HORIZON).min(TERMINATED);
    counts.fill(0);
    let mut matched_any = false;
    for scorer in scorers.iter_mut() {
        loop {
            let doc = scorer.doc();
            if doc >= horizon {
                break;
            }
            let delta = (doc - window_start_doc) as usize;
            let prev_count = counts[delta];
            let next_count = prev_count + 1;
            counts[delta] = next_count;
            if prev_count == 0 {
                scores[delta].clear();
            }
            scores[delta].update(scorer);
            if next_count == minimum_matches_required {
                bitsets[delta / 64].insert_mut((delta % 64) as u32);
                matched_any = true;
            }
            scorer.advance();
        }
    }
    scorers.retain(|scorer| scorer.doc() != TERMINATED);
    matched_any
}

impl<TScorer: Scorer, TScoreCombiner: ScoreCombiner> Disjunction<TScorer, TScoreCombiner> {
    pub fn new<T: IntoIterator<Item = TScorer>>(
        docsets: T,
        score_combiner: TScoreCombiner,
        minimum_matches_required: usize,
    ) -> Self {
        debug_assert!(
            minimum_matches_required > 1,
            "union scorer works better if just one matches required"
        );
        let scorers: Vec<TScorer> = docsets
            .into_iter()
            .filter(|scorer| scorer.doc() != TERMINATED)
            .collect();
        let bitsets = Box::new([TinySet::empty(); HORIZON_NUM_TINYBITSETS]);
        let counts: Box<[u32; HORIZON as usize]> = vec![0u32; HORIZON as usize]
            .into_boxed_slice()
            .try_into()
            .ok()
            .unwrap();
        let scores: Box<[TScoreCombiner; HORIZON as usize]> =
            vec![score_combiner; HORIZON as usize]
                .into_boxed_slice()
                .try_into()
                .ok()
                .unwrap();
        let mut disjunction = Self {
            scorers,
            minimum_matches_required,
            bitsets,
            counts,
            scores,
            bucket_idx: HORIZON_NUM_TINYBITSETS,
            window_start_doc: 0,
            current_doc: TERMINATED,
            current_score: 0.0,
        };
        if disjunction.refill() {
            disjunction.advance();
        }
        disjunction
    }

    #[inline(never)]
    fn refill(&mut self) -> bool {
        let min_match = self.minimum_matches_required;
        while self.scorers.len() >= min_match {
            let min_doc = self.scorers.iter().map(DocSet::doc).min().unwrap();
            let horizon = min_doc.saturating_add(HORIZON).min(TERMINATED);
            // If fewer than `min_match` scorers land inside `[min_doc, horizon)`, no document in
            // this window can satisfy the threshold. Jump trailing scorers to the `min_match`-th
            // smallest doc directly.
            let in_window = self
                .scorers
                .iter()
                .filter(|scorer| scorer.doc() < horizon)
                .count();
            if in_window < min_match {
                let mut docs: Vec<DocId> = self.scorers.iter().map(DocSet::doc).collect();
                let (_, &mut pivot, _) = docs.select_nth_unstable(min_match - 1);
                for scorer in &mut self.scorers {
                    if scorer.doc() < pivot {
                        scorer.seek(pivot);
                    }
                }
                self.scorers.retain(|scorer| scorer.doc() != TERMINATED);
                continue;
            }
            self.window_start_doc = min_doc;
            self.bucket_idx = 0;
            if refill_window(
                &mut self.scorers,
                min_match as u32,
                &mut self.bitsets,
                &mut self.counts,
                &mut self.scores,
                min_doc,
            ) {
                return true;
            }
        }
        false
    }

    #[inline]
    fn advance_buffered(&mut self) -> bool {
        while self.bucket_idx < HORIZON_NUM_TINYBITSETS {
            if let Some(val) = self.bitsets[self.bucket_idx].pop_lowest() {
                let delta = val + (self.bucket_idx as u32) * 64;
                self.current_doc = self.window_start_doc + delta;
                self.current_score = self.scores[delta as usize].score();
                return true;
            }
            self.bucket_idx += 1;
        }
        false
    }
}

impl<TScorer: Scorer, TScoreCombiner: ScoreCombiner> DocSet
    for Disjunction<TScorer, TScoreCombiner>
{
    fn advance(&mut self) -> DocId {
        loop {
            if self.advance_buffered() {
                return self.current_doc;
            }
            if !self.refill() {
                self.current_doc = TERMINATED;
                self.current_score = 0.0;
                return TERMINATED;
            }
        }
    }

    fn fill_buffer(&mut self, buffer: &mut [DocId; COLLECT_BLOCK_BUFFER_LEN]) -> usize {
        if self.current_doc == TERMINATED {
            return 0;
        }
        buffer[0] = self.current_doc;
        let mut count = 1;
        loop {
            while self.bucket_idx < HORIZON_NUM_TINYBITSETS {
                let mut tinyset = self.bitsets[self.bucket_idx];
                while let Some(val) = tinyset.pop_lowest() {
                    let delta = val + (self.bucket_idx as u32) * 64;
                    self.current_doc = self.window_start_doc + delta;
                    if count >= COLLECT_BLOCK_BUFFER_LEN {
                        self.bitsets[self.bucket_idx] = tinyset;
                        return COLLECT_BLOCK_BUFFER_LEN;
                    }
                    buffer[count] = self.current_doc;
                    count += 1;
                }
                self.bitsets[self.bucket_idx] = TinySet::empty();
                self.bucket_idx += 1;
            }
            if !self.refill() {
                self.current_doc = TERMINATED;
                return count;
            }
        }
    }

    fn seek(&mut self, target: DocId) -> DocId {
        if self.current_doc >= target {
            return self.current_doc;
        }
        let gap = target - self.window_start_doc;
        if gap < HORIZON {
            let new_bucket_idx = gap as usize / 64;
            for obsolete in &mut self.bitsets[self.bucket_idx..new_bucket_idx] {
                obsolete.clear();
            }
            self.bucket_idx = new_bucket_idx;
            let mut doc = self.current_doc;
            while doc < target {
                doc = self.advance();
            }
            return doc;
        }
        for obsolete in &mut self.bitsets[self.bucket_idx..] {
            obsolete.clear();
        }
        self.bucket_idx = HORIZON_NUM_TINYBITSETS;
        for scorer in &mut self.scorers {
            if scorer.doc() < target {
                scorer.seek(target);
            }
        }
        self.scorers.retain(|scorer| scorer.doc() != TERMINATED);
        if !self.refill() {
            self.current_doc = TERMINATED;
            self.current_score = 0.0;
            return TERMINATED;
        }
        self.advance()
    }

    #[inline]
    fn doc(&self) -> DocId {
        self.current_doc
    }

    fn size_hint(&self) -> u32 {
        self.scorers
            .iter()
            .map(|docset| docset.size_hint())
            .max()
            .unwrap_or(0u32)
    }

    fn cost(&self) -> u64 {
        self.scorers
            .iter()
            .map(|docset| docset.cost())
            .max()
            .unwrap_or(0u64)
    }

    fn count_including_deleted(&mut self) -> u32 {
        if self.current_doc == TERMINATED {
            return 0;
        }
        let mut count = self.bitsets[self.bucket_idx..]
            .iter()
            .map(|bitset| bitset.len())
            .sum::<u32>()
            + 1;
        for bitset in &mut self.bitsets[self.bucket_idx..] {
            bitset.clear();
        }
        while self.refill() {
            count += self.bitsets.iter().map(|bitset| bitset.len()).sum::<u32>();
            for bitset in self.bitsets.iter_mut() {
                bitset.clear();
            }
        }
        self.bucket_idx = HORIZON_NUM_TINYBITSETS;
        self.current_doc = TERMINATED;
        count
    }
}

impl<TScorer: Scorer, TScoreCombiner: ScoreCombiner> Scorer
    for Disjunction<TScorer, TScoreCombiner>
{
    #[inline]
    fn score(&mut self) -> Score {
        self.current_score
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::Disjunction;
    use crate::query::score_combiner::DoNothingCombiner;
    use crate::query::{ConstScorer, Scorer, SumCombiner, VecDocSet};
    use crate::{DocId, DocSet, Score, TERMINATED};

    fn conjunct<T: Ord + Copy>(arrays: &[Vec<T>], pass_line: usize) -> Vec<T> {
        let mut counts = BTreeMap::new();
        for array in arrays {
            for &element in array {
                *counts.entry(element).or_insert(0) += 1;
            }
        }
        counts
            .iter()
            .filter_map(|(&element, &count)| {
                if count >= pass_line {
                    Some(element)
                } else {
                    None
                }
            })
            .collect()
    }

    fn aux_test_conjunction(vals: Vec<Vec<u32>>, min_match: usize) {
        let mut union_expected = VecDocSet::from(conjunct(&vals, min_match));
        let make_scorer = || {
            Disjunction::new(
                vals.iter()
                    .cloned()
                    .map(VecDocSet::from)
                    .map(|d| ConstScorer::new(d, 1.0)),
                DoNothingCombiner,
                min_match,
            )
        };
        let mut scorer: Disjunction<_, DoNothingCombiner> = make_scorer();
        let mut count = 0;
        while scorer.doc() != TERMINATED {
            assert_eq!(union_expected.doc(), scorer.doc());
            assert_eq!(union_expected.advance(), scorer.advance());
            count += 1;
        }
        assert_eq!(union_expected.advance(), TERMINATED);
        assert_eq!(count, make_scorer().count_including_deleted());
    }

    #[should_panic]
    #[test]
    fn test_arg_check1() {
        aux_test_conjunction(vec![], 0);
    }

    #[should_panic]
    #[test]
    fn test_arg_check2() {
        aux_test_conjunction(vec![], 1);
    }

    #[test]
    fn test_corner_case() {
        aux_test_conjunction(vec![], 2);
        aux_test_conjunction(vec![vec![]; 1000], 2);
        aux_test_conjunction(vec![vec![]; 100], usize::MAX);
        aux_test_conjunction(vec![vec![0xC0FFEE]; 10000], usize::MAX);
        aux_test_conjunction((1..10000u32).map(|i| vec![i]).collect::<Vec<_>>(), 2);
    }

    #[test]
    fn test_conjunction() {
        aux_test_conjunction(
            vec![
                vec![1, 3333, 100000000u32],
                vec![1, 2, 100000000u32],
                vec![1, 2, 100000000u32],
            ],
            2,
        );
        aux_test_conjunction(
            vec![vec![8], vec![3, 4, 0xC0FFEEu32], vec![1, 2, 100000000u32]],
            2,
        );
        aux_test_conjunction(
            vec![
                vec![1, 3333, 100000000u32],
                vec![1, 2, 100000000u32],
                vec![1, 2, 100000000u32],
            ],
            3,
        )
    }

    // This dummy scorer does nothing but yield doc id increasingly.
    // with constant score 1.0
    #[derive(Clone)]
    struct DummyScorer {
        cursor: usize,
        foo: Vec<(DocId, f32)>,
    }

    impl DummyScorer {
        fn new(doc_score: Vec<(DocId, f32)>) -> Self {
            Self {
                cursor: 0,
                foo: doc_score,
            }
        }
    }

    impl DocSet for DummyScorer {
        fn advance(&mut self) -> DocId {
            self.cursor += 1;
            self.doc()
        }

        fn doc(&self) -> DocId {
            self.foo.get(self.cursor).map(|x| x.0).unwrap_or(TERMINATED)
        }

        fn size_hint(&self) -> u32 {
            self.foo.len() as u32
        }
    }

    impl Scorer for DummyScorer {
        #[inline]
        fn score(&mut self) -> Score {
            self.foo.get(self.cursor).map(|x| x.1).unwrap_or(0.0)
        }
    }

    #[test]
    fn test_score_calculate() {
        let mut scorer = Disjunction::new(
            vec![
                DummyScorer::new(vec![(1, 1f32), (2, 1f32)]),
                DummyScorer::new(vec![(1, 1f32), (3, 1f32)]),
                DummyScorer::new(vec![(1, 1f32), (4, 1f32)]),
                DummyScorer::new(vec![(1, 1f32), (2, 1f32)]),
                DummyScorer::new(vec![(1, 1f32), (2, 1f32)]),
            ],
            SumCombiner::default(),
            3,
        );
        assert_eq!(scorer.score(), 5.0);
        assert_eq!(scorer.advance(), 2);
        assert_eq!(scorer.score(), 3.0);
    }

    #[test]
    fn test_score_calculate_corner_case() {
        let mut scorer = Disjunction::new(
            vec![
                DummyScorer::new(vec![(1, 1f32), (2, 1f32)]),
                DummyScorer::new(vec![(1, 1f32), (3, 1f32)]),
                DummyScorer::new(vec![(1, 1f32), (3, 1f32)]),
            ],
            SumCombiner::default(),
            2,
        );
        assert_eq!(scorer.doc(), 1);
        assert_eq!(scorer.score(), 3.0);
        assert_eq!(scorer.advance(), 3);
        assert_eq!(scorer.score(), 2.0);
    }

    #[test]
    fn test_seek_and_fill_buffer_across_windows() {
        use crate::docset::COLLECT_BLOCK_BUFFER_LEN;

        let list_a: Vec<u32> = (0..10_000).step_by(2).collect();
        let list_b: Vec<u32> = (0..10_000).step_by(3).collect();
        let list_c: Vec<u32> = vec![50, 4096, 4097, 50_000, 50_001];
        let list_d: Vec<u32> = vec![50_000, 100_000];
        let lists = vec![list_a, list_b, list_c, list_d];
        let expected = conjunct(&lists, 2);

        let make = || {
            Disjunction::new(
                lists
                    .iter()
                    .cloned()
                    .map(|docs| ConstScorer::new(VecDocSet::from(docs), 1.5)),
                SumCombiner::default(),
                2,
            )
        };

        // fill_buffer matches exact output.
        let mut buffered = make();
        let mut got = Vec::new();
        let mut buf = [0u32; COLLECT_BLOCK_BUFFER_LEN];
        loop {
            let filled = buffered.fill_buffer(&mut buf);
            if filled == 0 {
                break;
            }
            got.extend_from_slice(&buf[..filled]);
        }
        assert_eq!(got, expected);

        // count_including_deleted matches exact length.
        assert_eq!(make().count_including_deleted() as usize, expected.len());

        // seek within window, across windows, over large gap (pivot skip), and to TERMINATED.
        let mut seeker = make();
        for &target in &[0u32, 7, 50, 4095, 4096, 4097, 9996, 49_999, 50_000, 50_001] {
            let exp_doc = expected
                .iter()
                .copied()
                .find(|&doc| doc >= target)
                .unwrap_or(TERMINATED);
            assert_eq!(seeker.seek(target), exp_doc);
            if exp_doc != TERMINATED {
                let match_count = lists
                    .iter()
                    .filter(|l| l.binary_search(&exp_doc).is_ok())
                    .count();
                assert_eq!(seeker.score(), match_count as f32 * 1.5);
            }
        }
    }
}
