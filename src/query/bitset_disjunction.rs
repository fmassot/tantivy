use common::TinySet;

use crate::docset::{BLOCK_NUM_TINYBITSETS, BLOCK_WINDOW, COLLECT_BLOCK_BUFFER_LEN};
use crate::fastfield::AliveBitSet;
use crate::query::Scorer;
use crate::{DocId, DocSet, Score, TERMINATED};

const EMPTY_BLOCK: [TinySet; BLOCK_NUM_TINYBITSETS] = [TinySet::EMPTY; BLOCK_NUM_TINYBITSETS];

/// Block-bitset `minimum_should_match >= 2` matcher for unscored queries (`!scoring_enabled` and
/// `Weight::for_each_no_score`).
///
/// Instead of advancing sub-scorers one document at a time through a `BinaryHeap`, this matcher:
/// 1. Leapfrogs to `raw_base = d_{k-1}` (the `(k - 1)`-th smallest current `doc()` across active
///    scorers, where `k = minimum_matches_required`), because fewer than `k` scorers can match any
///    document `< raw_base`.
/// 2. Snaps `window_start_doc = raw_base & !63` to a 64-doc [`TinySet`] boundary so block words
///    align 1-to-1 with [`AliveBitSet`] words, seeks lagging scorers up to `raw_base`, and skips
///    windows where fewer than `k` scorers land inside `[window_start_doc, horizon)`.
/// 3. Fills 1,024-doc bitset blocks via [`DocSet::fill_bitset_block`] and combines them with a
///    thermometer bitset cascade (`seen_twice |= seen_once & bits; seen_once |= bits` for `k = 2`),
///    evaluating 64 documents per bitwise instruction.
pub(crate) struct BitsetDisjunction<TScorer> {
    scorers: Vec<TScorer>,
    minimum_matches_required: usize,
    /// Thermometer bitmask levels for `k >= 3` (`levels[m]` holds docs with `>= m + 1` matches).
    /// Empty when `minimum_matches_required == 2`, which uses two register-resident local arrays.
    levels: Vec<[TinySet; BLOCK_NUM_TINYBITSETS]>,
    /// Scratch buffer used to select the `(k - 1)`-th smallest `doc()` without reallocating.
    doc_positions: Vec<DocId>,
    matched: [TinySet; BLOCK_NUM_TINYBITSETS],
    bucket_idx: usize,
    window_start_doc: DocId,
    doc: DocId,
}

impl<TScorer: DocSet> BitsetDisjunction<TScorer> {
    pub(crate) fn build(
        scorers: Vec<TScorer>,
        minimum_matches_required: usize,
    ) -> BitsetDisjunction<TScorer> {
        debug_assert!(
            minimum_matches_required >= 2,
            "union scorer should be used when minimum_matches_required <= 1"
        );
        let active_scorers: Vec<TScorer> = scorers
            .into_iter()
            .filter(|scorer| scorer.doc() != TERMINATED)
            .collect();
        let levels =
            if minimum_matches_required >= 3 && active_scorers.len() >= minimum_matches_required {
                vec![EMPTY_BLOCK; minimum_matches_required]
            } else {
                Vec::new()
            };
        let doc_positions = Vec::with_capacity(active_scorers.len());
        let mut disjunction = BitsetDisjunction {
            scorers: active_scorers,
            minimum_matches_required,
            levels,
            doc_positions,
            matched: EMPTY_BLOCK,
            bucket_idx: BLOCK_NUM_TINYBITSETS,
            window_start_doc: 0,
            doc: TERMINATED,
        };
        if disjunction.refill() {
            disjunction.pop_next_buffered();
        }
        disjunction
    }

    #[inline]
    fn pop_next_buffered(&mut self) -> bool {
        while self.bucket_idx < BLOCK_NUM_TINYBITSETS {
            if let Some(bit_offset) = self.matched[self.bucket_idx].pop_lowest() {
                self.doc = self.window_start_doc + (self.bucket_idx as u32) * 64 + bit_offset;
                return true;
            }
            self.bucket_idx += 1;
        }
        false
    }

    /// Advances to the next 1,024-doc window containing at least one document matched by
    /// `>= self.minimum_matches_required` scorers.
    ///
    /// Precondition: all buffered bits in `self.matched[self.bucket_idx..]` have been consumed or
    /// discarded. On returning `true`, `self.matched[self.bucket_idx]` is non-empty and positioned
    /// before popping its lowest document.
    #[inline(never)]
    fn refill(&mut self) -> bool {
        let min_matches = self.minimum_matches_required;
        loop {
            if self.scorers.len() < min_matches {
                return false;
            }
            self.doc_positions.clear();
            self.doc_positions
                .extend(self.scorers.iter().map(DocSet::doc));
            let (_, &mut raw_base_doc, _) = self.doc_positions.select_nth_unstable(min_matches - 1);
            if raw_base_doc >= TERMINATED {
                self.scorers.clear();
                return false;
            }

            // Snap down to a 64-doc boundary so `self.matched` aligns with `AliveBitSet` words.
            // Because `TERMINATED = 2^31 - 1` (`% 64 == 63`) and `raw_base_doc < TERMINATED`,
            // `horizon` is strictly greater than `raw_base_doc`.
            let base_doc = raw_base_doc & !63;
            let horizon = (base_doc + BLOCK_WINDOW).min(TERMINATED);
            debug_assert!(horizon > raw_base_doc);

            let mut in_window_count = 0usize;
            for scorer in &mut self.scorers {
                let mut doc = scorer.doc();
                if doc < raw_base_doc {
                    doc = scorer.seek(raw_base_doc);
                }
                if doc < horizon {
                    in_window_count += 1;
                }
            }
            self.scorers.retain(|scorer| scorer.doc() != TERMINATED);

            if in_window_count < min_matches {
                // At least one lagging scorer jumped from `< raw_base_doc` to `>= horizon`, so
                // repeating immediately leapfrogs to the updated `(k - 1)`-th doc ID.
                continue;
            }

            if min_matches == 2 {
                self.accumulate_window_min2(base_doc, horizon);
            } else {
                self.accumulate_window_general(base_doc, horizon);
            }
            self.scorers.retain(|scorer| scorer.doc() != TERMINATED);

            if let Some(first_non_empty) =
                self.matched.iter().position(|tinyset| !tinyset.is_empty())
            {
                self.window_start_doc = base_doc;
                self.bucket_idx = first_non_empty;
                return true;
            }
        }
    }

    #[inline]
    fn accumulate_window_min2(&mut self, base_doc: DocId, horizon: DocId) {
        let mut seen_once = EMPTY_BLOCK;
        let mut seen_twice = EMPTY_BLOCK;
        for scorer in &mut self.scorers {
            if scorer.doc() >= horizon {
                continue;
            }
            let mut clause_mask = EMPTY_BLOCK;
            scorer.fill_bitset_block(base_doc, &mut clause_mask);
            for word_idx in 0..BLOCK_NUM_TINYBITSETS {
                let bits = clause_mask[word_idx];
                seen_twice[word_idx] =
                    seen_twice[word_idx].union(seen_once[word_idx].intersect(bits));
                seen_once[word_idx] = seen_once[word_idx].union(bits);
            }
        }
        self.matched = seen_twice;
    }

    #[inline]
    fn accumulate_window_general(&mut self, base_doc: DocId, horizon: DocId) {
        let min_matches = self.minimum_matches_required;
        self.levels.fill(EMPTY_BLOCK);
        for scorer in &mut self.scorers {
            if scorer.doc() >= horizon {
                continue;
            }
            let mut clause_mask = EMPTY_BLOCK;
            scorer.fill_bitset_block(base_doc, &mut clause_mask);
            for word_idx in 0..BLOCK_NUM_TINYBITSETS {
                let bits = clause_mask[word_idx];
                for level_idx in (1..min_matches).rev() {
                    let prev_level = self.levels[level_idx - 1][word_idx];
                    self.levels[level_idx][word_idx] =
                        self.levels[level_idx][word_idx].union(prev_level.intersect(bits));
                }
                self.levels[0][word_idx] = self.levels[0][word_idx].union(bits);
            }
        }
        self.matched = self.levels[min_matches - 1];
    }
}

impl<TScorer: DocSet> DocSet for BitsetDisjunction<TScorer> {
    #[inline]
    fn advance(&mut self) -> DocId {
        loop {
            if self.pop_next_buffered() {
                return self.doc;
            }
            if !self.refill() {
                self.doc = TERMINATED;
                return TERMINATED;
            }
        }
    }

    fn fill_buffer(&mut self, buffer: &mut [DocId; COLLECT_BLOCK_BUFFER_LEN]) -> usize {
        if self.doc == TERMINATED {
            return 0;
        }
        buffer[0] = self.doc;
        let mut count = 1usize;

        loop {
            while self.bucket_idx < BLOCK_NUM_TINYBITSETS {
                let mut tinyset = self.matched[self.bucket_idx];
                let bucket_base = self.window_start_doc + (self.bucket_idx as u32) * 64;
                while let Some(bit_offset) = tinyset.pop_lowest() {
                    self.doc = bucket_base + bit_offset;
                    if count >= COLLECT_BLOCK_BUFFER_LEN {
                        self.matched[self.bucket_idx] = tinyset;
                        return COLLECT_BLOCK_BUFFER_LEN;
                    }
                    buffer[count] = self.doc;
                    count += 1;
                }
                self.matched[self.bucket_idx] = TinySet::EMPTY;
                self.bucket_idx += 1;
            }
            if !self.refill() {
                self.doc = TERMINATED;
                return count;
            }
        }
    }

    fn seek(&mut self, target: DocId) -> DocId {
        if self.doc >= target {
            return self.doc;
        }
        let gap = target - self.window_start_doc;
        if gap < BLOCK_WINDOW {
            let target_bucket_idx = (gap / 64) as usize;
            for obsolete_bucket in &mut self.matched[self.bucket_idx..target_bucket_idx] {
                obsolete_bucket.clear();
            }
            self.bucket_idx = target_bucket_idx;
            let bucket_base = self.window_start_doc + (target_bucket_idx as u32) * 64;
            while let Some(bit_offset) = self.matched[target_bucket_idx].pop_lowest() {
                let candidate = bucket_base + bit_offset;
                if candidate >= target {
                    self.doc = candidate;
                    return candidate;
                }
            }
            self.bucket_idx = target_bucket_idx + 1;
            return self.advance();
        }

        self.matched = EMPTY_BLOCK;
        self.bucket_idx = BLOCK_NUM_TINYBITSETS;
        if target >= TERMINATED {
            self.scorers.clear();
            self.doc = TERMINATED;
            return TERMINATED;
        }
        for scorer in &mut self.scorers {
            if scorer.doc() < target {
                scorer.seek(target);
            }
        }
        self.scorers.retain(|scorer| scorer.doc() != TERMINATED);
        if !self.refill() {
            self.doc = TERMINATED;
            return TERMINATED;
        }
        self.advance()
    }

    #[inline]
    fn doc(&self) -> DocId {
        self.doc
    }

    fn size_hint(&self) -> u32 {
        if self.scorers.len() < self.minimum_matches_required {
            return 0;
        }
        let mut hints: Vec<u32> = self.scorers.iter().map(DocSet::size_hint).collect();
        hints.sort_unstable_by(|left, right| right.cmp(left));
        hints[self.minimum_matches_required - 1]
    }

    fn cost(&self) -> u64 {
        self.scorers.iter().map(DocSet::cost).sum()
    }

    fn count(&mut self, alive_bitset: &AliveBitSet) -> u32 {
        if self.doc == TERMINATED {
            return 0;
        }
        let raw_alive = alive_bitset.bitset();
        let mut count = u32::from(alive_bitset.is_alive(self.doc));
        let first_alive_bucket = self.window_start_doc / 64;
        for idx in self.bucket_idx..BLOCK_NUM_TINYBITSETS {
            let alive_word = raw_alive.tinyset(first_alive_bucket + idx as u32);
            count += self.matched[idx].intersect(alive_word).len();
            self.matched[idx].clear();
        }
        while self.refill() {
            let alive_bucket_base = self.window_start_doc / 64;
            for idx in self.bucket_idx..BLOCK_NUM_TINYBITSETS {
                let alive_word = raw_alive.tinyset(alive_bucket_base + idx as u32);
                count += self.matched[idx].intersect(alive_word).len();
                self.matched[idx].clear();
            }
        }
        self.bucket_idx = BLOCK_NUM_TINYBITSETS;
        self.doc = TERMINATED;
        count
    }

    fn count_including_deleted(&mut self) -> u32 {
        if self.doc == TERMINATED {
            return 0;
        }
        let mut count = 1 + self.matched[self.bucket_idx..BLOCK_NUM_TINYBITSETS]
            .iter()
            .map(|tinyset| tinyset.len())
            .sum::<u32>();
        self.matched = EMPTY_BLOCK;
        while self.refill() {
            count += self.matched[self.bucket_idx..BLOCK_NUM_TINYBITSETS]
                .iter()
                .map(|tinyset| tinyset.len())
                .sum::<u32>();
            self.matched = EMPTY_BLOCK;
        }
        self.bucket_idx = BLOCK_NUM_TINYBITSETS;
        self.doc = TERMINATED;
        count
    }
}

impl<TScorer: Scorer> Scorer for BitsetDisjunction<TScorer> {
    #[inline]
    fn score(&mut self) -> Score {
        1.0
    }
}

#[cfg(test)]
mod tests;
