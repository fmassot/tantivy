use std::cmp::Ordering;
use std::io;
use std::marker::PhantomData;
use std::ops::Bound;

use common::{ByteCount, KeyTracking, WithoutKeys};
use tantivy_fst::Automaton;
use tantivy_fst::automaton::AlwaysMatch;

use crate::delta::{DeltaKeyComparator, OrdinalJump, RequiredBytes};
use crate::dictionary::Dictionary;
use crate::{DeltaReader, SSTable, TermOrdinal};

/// `StreamerBuilder` is a helper object used to define
/// a range of terms that should be streamed.
pub struct StreamerBuilder<'a, TSSTable, A = AlwaysMatch, K = Vec<u8>>
where
    A: Automaton,
    A::State: Clone,
    TSSTable: SSTable,
    K: KeyTracking,
{
    term_dict: &'a Dictionary<TSSTable>,
    automaton: A,
    lower: Bound<Vec<u8>>,
    upper: Bound<Vec<u8>>,
    limit: Option<u64>,
    required_bytes: Option<RequiredBytes>,
    _key_tracking: PhantomData<K>,
}

fn bound_as_byte_slice(bound: &Bound<Vec<u8>>) -> Bound<&[u8]> {
    match bound.as_ref() {
        Bound::Included(key) => Bound::Included(key.as_slice()),
        Bound::Excluded(key) => Bound::Excluded(key.as_slice()),
        Bound::Unbounded => Bound::Unbounded,
    }
}

/// Same as `matches_upper_bound`, for a key given as `prefix + suffix` rather than as a delta.
fn prefix_and_suffix_match_upper_bound(
    comparator: &mut DeltaKeyComparator,
    upper_bound: &Bound<Vec<u8>>,
    prefix: &[u8],
    suffix: &[u8],
) -> bool {
    let (upper_bound_key, inclusive) = match upper_bound {
        Bound::Unbounded => return true,
        Bound::Included(upper_bound_key) => (upper_bound_key, true),
        Bound::Excluded(upper_bound_key) => (upper_bound_key, false),
    };
    let ordering = comparator.compare_prefix_and_suffix(upper_bound_key, prefix, suffix);
    ordering == Ordering::Less || inclusive && ordering == Ordering::Equal
}

#[inline(always)]
fn matches_upper_bound(
    comparator: &mut DeltaKeyComparator,
    upper_bound: &Bound<Vec<u8>>,
    common_prefix_len: usize,
    suffix: &[u8],
) -> bool {
    let (upper_bound_key, inclusive) = match upper_bound {
        Bound::Unbounded => return true,
        Bound::Included(upper_bound_key) => (upper_bound_key, true),
        Bound::Excluded(upper_bound_key) => (upper_bound_key, false),
    };
    let ordering = comparator.compare_across_blocks(upper_bound_key, common_prefix_len, suffix);
    ordering == Ordering::Less || inclusive && ordering == Ordering::Equal
}

impl<'a, TSSTable, A> StreamerBuilder<'a, TSSTable, A, Vec<u8>>
where
    A: Automaton,
    A::State: Clone,
    TSSTable: SSTable,
{
    pub(crate) fn new(term_dict: &'a Dictionary<TSSTable>, automaton: A) -> Self {
        StreamerBuilder {
            term_dict,
            automaton,
            lower: Bound::Unbounded,
            upper: Bound::Unbounded,
            limit: None,
            required_bytes: None,
            _key_tracking: PhantomData,
        }
    }

    /// Makes the resulting [`Streamer`] skip rebuilding keys (as an optimisation).
    pub fn without_keys(self) -> StreamerBuilder<'a, TSSTable, A, WithoutKeys> {
        StreamerBuilder {
            term_dict: self.term_dict,
            automaton: self.automaton,
            lower: self.lower,
            upper: self.upper,
            limit: self.limit,
            required_bytes: self.required_bytes,
            _key_tracking: PhantomData,
        }
    }
}

impl<'a, TSSTable, A, K> StreamerBuilder<'a, TSSTable, A, K>
where
    A: Automaton,
    A::State: Clone,
    TSSTable: SSTable,
    K: KeyTracking,
{
    /// Limit the range to terms greater or equal to the bound
    pub fn ge<T: AsRef<[u8]>>(mut self, bound: T) -> Self {
        self.lower = Bound::Included(bound.as_ref().to_owned());
        self
    }

    /// Limit the range to terms strictly greater than the bound
    pub fn gt<T: AsRef<[u8]>>(mut self, bound: T) -> Self {
        self.lower = Bound::Excluded(bound.as_ref().to_owned());
        self
    }

    /// Limit the range to terms lesser or equal to the bound
    pub fn le<T: AsRef<[u8]>>(mut self, bound: T) -> Self {
        self.upper = Bound::Included(bound.as_ref().to_owned());
        self
    }

    /// Limit the range to terms lesser or equal to the bound
    pub fn lt<T: AsRef<[u8]>>(mut self, bound: T) -> Self {
        self.upper = Bound::Excluded(bound.as_ref().to_owned());
        self
    }

    /// Load no more data than what's required to to get `limit`
    /// matching entries.
    ///
    /// The resulting [`Streamer`] can still return marginally
    /// more than `limit` elements.
    pub fn limit(mut self, limit: u64) -> Self {
        self.limit = Some(limit);
        self
    }

    /// Supplies an optional required-bytes pre-filter for whole-block SSTable skipping on
    /// unbounded automaton scans. See [`RequiredBytes`].
    pub fn with_required_bytes(mut self, required_bytes: Option<RequiredBytes>) -> Self {
        self.required_bytes = required_bytes;
        self
    }

    fn delta_reader(&self) -> io::Result<DeltaReader<TSSTable::ValueReader>> {
        let key_range = (
            bound_as_byte_slice(&self.lower),
            bound_as_byte_slice(&self.upper),
        );
        self.term_dict
            .sstable_delta_reader_for_key_range(key_range, self.limit, &self.automaton)
    }

    async fn delta_reader_async(
        &self,
        merge_holes_under_bytes: usize,
    ) -> io::Result<DeltaReader<TSSTable::ValueReader>> {
        let key_range = (
            bound_as_byte_slice(&self.lower),
            bound_as_byte_slice(&self.upper),
        );
        self.term_dict
            .sstable_delta_reader_for_key_range_async(
                key_range,
                self.limit,
                &self.automaton,
                merge_holes_under_bytes,
            )
            .await
    }

    /// Searches the supplied blocks. The stream owns the reader and does not borrow the dictionary.
    pub fn into_stream_from_delta_reader(
        self,
        delta_reader: DeltaReader<<TSSTable as SSTable>::ValueReader>,
    ) -> io::Result<Streamer<'static, TSSTable, A, K>> {
        let start_state = self.automaton.start();
        let start_key = bound_as_byte_slice(&self.lower);

        let first_term = match start_key {
            Bound::Included(key) | Bound::Excluded(key) => self
                .term_dict
                .sstable_index
                .get_block_with_key(key)
                .map(|block| block.first_ordinal)
                .unwrap_or(0),
            Bound::Unbounded => 0,
        };

        let always_match_at = if self.automaton.will_always_match(&start_state) {
            Some(0)
        } else {
            None
        };
        let active_required_bytes = if self.lower == Bound::Unbounded
            && self.upper == Bound::Unbounded
            && !self.automaton.is_match(&start_state)
        {
            self.required_bytes
        } else {
            None
        };
        let delta_reader = delta_reader.with_required_bytes(active_required_bytes);

        Ok(Streamer {
            automaton: self.automaton,
            states: vec![start_state],
            states_len: 1,
            always_match_at,
            delta_reader,
            key: K::make_default(),
            term_ord: first_term.wrapping_sub(1),
            lower_bound_reached: self.lower == Bound::Unbounded,
            lower_bound: self.lower,
            upper_bound: self.upper,
            upper_bound_comparator: DeltaKeyComparator::new(),
            _lifetime: std::marker::PhantomData,
        })
    }

    /// See `into_stream(..)`
    pub async fn into_stream_async(self) -> io::Result<Streamer<'a, TSSTable, A, K>> {
        self.into_stream_async_merging_holes(0).await
    }

    /// Same as `into_stream_async`, but tries to issue a single io operation when requesting
    /// blocks that are not consecutive, but also less than `merge_holes_under_bytes` bytes apart.
    pub async fn into_stream_async_merging_holes(
        self,
        merge_holes_under_bytes: usize,
    ) -> io::Result<Streamer<'a, TSSTable, A, K>> {
        let delta_reader = self.delta_reader_async(merge_holes_under_bytes).await?;
        self.into_stream_from_delta_reader(delta_reader)
    }

    /// Creates the stream corresponding to the range
    /// of terms defined using the `StreamerBuilder`.
    pub fn into_stream(self) -> io::Result<Streamer<'a, TSSTable, A, K>> {
        let delta_reader = self.delta_reader()?;
        self.into_stream_from_delta_reader(delta_reader)
    }

    /// Returns the size of the terms of the stream, decoded and concatenated, capped at `limit`.
    ///
    /// Only the terms the stream returns are counted: the bounds and the automaton are applied.
    ///
    /// Returns `limit` if the size is greater than `limit`. The blocks after that point are not
    /// read, so the cost of a call is bounded by `limit`.
    pub fn size_uncompressed_up_to(self, limit_byte_count: ByteCount) -> io::Result<ByteCount> {
        let limit = limit_byte_count.get_bytes();
        // The stream applies the bounds and the automaton. It does not need to rebuild the keys:
        // the length of a key is known from its delta.
        let builder_without_keys: StreamerBuilder<'a, TSSTable, A, WithoutKeys> = StreamerBuilder {
            term_dict: self.term_dict,
            automaton: self.automaton,
            lower: self.lower,
            upper: self.upper,
            limit: self.limit,
            required_bytes: self.required_bytes,
            _key_tracking: PhantomData,
        };
        let mut streamer = builder_without_keys.into_stream()?;
        let mut len: u64 = 0;
        while streamer.advance() {
            len += streamer.current_key_len() as u64;
            if len > limit {
                return Ok(limit_byte_count);
            }
        }
        Ok(ByteCount::from(len))
    }
}

/// `Streamer` acts as a cursor over a range of terms of a segment.
/// Terms are guaranteed to be sorted.
pub struct Streamer<'a, TSSTable, A = AlwaysMatch, K = Vec<u8>>
where
    A: Automaton,
    A::State: Clone,
    TSSTable: SSTable,
    K: KeyTracking,
{
    automaton: A,
    /// Pre-grown buffer of automaton states along the current key prefix (`states[0]` is
    /// `start()`, `states[..states_len]` holds the active states for the current key).
    /// Retaining capacity avoids per-byte `Vec::push` capacity checks and per-term
    /// `Vec::truncate` calls.
    states: Vec<A::State>,
    states_len: usize,
    delta_reader: crate::DeltaReader<TSSTable::ValueReader>,
    key: K,
    term_ord: TermOrdinal,
    lower_bound: Bound<Vec<u8>>,
    upper_bound: Bound<Vec<u8>>,
    upper_bound_comparator: DeltaKeyComparator,
    // this field is used to please the type-interface of a dictionary in tantivy
    _lifetime: std::marker::PhantomData<&'a ()>,
    lower_bound_reached: bool,
    always_match_at: Option<usize>,
}

impl<TSSTable> Streamer<'_, TSSTable, AlwaysMatch>
where TSSTable: SSTable
{
    pub fn empty() -> Self {
        Streamer {
            automaton: AlwaysMatch,
            states: vec![AlwaysMatch.start()],
            states_len: 1,
            always_match_at: Some(0),
            delta_reader: DeltaReader::empty(),
            key: Vec::new(),
            term_ord: u64::MAX,
            lower_bound_reached: true,
            lower_bound: Bound::Unbounded,
            upper_bound: Bound::Unbounded,
            upper_bound_comparator: DeltaKeyComparator::new(),
            _lifetime: std::marker::PhantomData,
        }
    }
}

impl<TSSTable, A, K> Streamer<'_, TSSTable, A, K>
where
    A: Automaton,
    A::State: Clone,
    TSSTable: SSTable,
    K: KeyTracking,
{
    /// Returns the automaton for use with the next batch of blocks.
    pub fn into_automaton(self) -> A {
        self.automaton
    }

    /// Returns the length of the current key, without rebuilding it.
    ///
    /// Precondition: the last call to `advance` returned true. The delta reader is then
    /// positioned on the current key, which is `common_prefix_len` bytes of the previous key
    /// followed by the suffix.
    #[inline]
    fn current_key_len(&self) -> usize {
        self.delta_reader.common_prefix_len() + self.delta_reader.suffix_len()
    }

    #[inline(always)]
    fn advance_delta_reader(&mut self) -> bool {
        if !self.delta_reader.advance().unwrap() {
            return false;
        }
        // An automaton prunes whole blocks, so the ordinal is not simply the previous one
        // plus one: on entering a new slice it jumps to that slice's first term ordinal.
        // Counting alone would report a term's position among the blocks actually scanned.
        // `pending_first_ordinal` can only be populated on a newly loaded block (`idx == 0`).
        if self.delta_reader.is_first_in_block() {
            match self.delta_reader.take_ordinal_jump() {
                OrdinalJump::Absolute(first_ordinal) => {
                    self.term_ord = first_ordinal;
                    return true;
                }
                OrdinalJump::Relative(skipped) => {
                    self.term_ord = self.term_ord.wrapping_add(1 + skipped);
                    return true;
                }
            }
        }
        self.term_ord = self.term_ord.wrapping_add(1);
        true
    }

    /// Make progress up to the lower bound
    ///
    /// Returns whether the reader was positioned on a key within both the lower and the upper
    /// bound. If false, there is no such key: either the delta_reader has been exhausted without
    /// reaching the lower bound, or the first key past the lower bound exceeds the upper bound.
    fn initialize(&mut self) -> bool {
        debug_assert!(!self.lower_bound_reached);
        let mut lower_bound_comparator = DeltaKeyComparator::new();
        while self.advance_delta_reader() {
            let common_prefix_len = self.delta_reader.common_prefix_len();
            let suffix = self.delta_reader.suffix();
            let (lower_bound_key, inclusive) = match &self.lower_bound {
                Bound::Unbounded => unreachable!("unbounded streamers do not need initialization"),
                Bound::Included(lower_bound_key) => (lower_bound_key, true),
                Bound::Excluded(lower_bound_key) => (lower_bound_key, false),
            };
            let ordering = lower_bound_comparator.compare_across_blocks(
                lower_bound_key,
                common_prefix_len,
                suffix,
            );
            let match_lower_bound =
                ordering == Ordering::Greater || inclusive && ordering == Ordering::Equal;
            if match_lower_bound {
                // The previous key is unknown, but the comparator guarantees it starts with
                // `implied_prefix`. Replaying `implied_prefix` as the previous key turns the
                // current entry into a regular delta.
                let implied_prefix = &lower_bound_key[..common_prefix_len];
                self.key.set_key(implied_prefix);
                self.key.update_with_prefix(common_prefix_len, suffix);
                let mut state: A::State = self.states[0].clone();
                let max_needed_len = 1 + implied_prefix.len() + suffix.len();
                if max_needed_len > self.states.len() {
                    self.states.resize(max_needed_len.max(64), state.clone());
                }
                let mut filled_len = 1usize;
                for (slot, byte) in self.states[1..max_needed_len]
                    .iter_mut()
                    .zip(implied_prefix.iter().copied().chain(suffix.iter().copied()))
                {
                    state = self.automaton.accept(&state, byte);
                    *slot = state.clone();
                    filled_len += 1;
                    if self.automaton.will_always_match(&state) {
                        self.always_match_at = Some(filled_len - 1);
                        break;
                    }
                }
                self.states_len = filled_len;
                self.lower_bound_reached = true;
                return prefix_and_suffix_match_upper_bound(
                    &mut self.upper_bound_comparator,
                    &self.upper_bound,
                    implied_prefix,
                    suffix,
                );
            }
        }
        self.lower_bound_reached = true;
        false
    }

    /// Advance position the stream on the next item.
    /// Before the first call to `.advance()`, the stream
    /// is an uninitialized state.
    pub fn advance(&mut self) -> bool {
        if !self.lower_bound_reached {
            if !self.initialize() {
                // no key within the bounds at all
                return false;
            }
            if self.automaton.is_match(&self.states[self.states_len - 1]) {
                return true;
            }
        }

        match (
            // we could check always_match_at == Some(0), but this actually gets
            // inlined into `true` with AlwaysMatch, which is even faster
            self.automaton
                .will_always_match(self.states.first().unwrap()),
            self.upper_bound == Bound::Unbounded,
        ) {
            (true, true) => self.advance_always_match::<true>(),
            (true, false) => self.advance_always_match::<false>(),
            (false, true) => self.advance_with_automaton::<true>(),
            (false, false) => self.advance_with_automaton::<false>(),
        }
    }

    fn advance_always_match<const NO_BOUND: bool>(&mut self) -> bool {
        if !self.advance_delta_reader() {
            return false;
        }
        self.reconstruct_key_and_check_upper_bound::<NO_BOUND>()
    }

    fn advance_with_automaton<const NO_BOUND: bool>(&mut self) -> bool {
        // fast path, check if prefix always match and we can skip Vec<state> management
        if let Some(always_match_at) = self.always_match_at.take() {
            if !self.advance_delta_reader() {
                return false;
            }
            let common_prefix_len = self.delta_reader.common_prefix_len();
            if always_match_at <= common_prefix_len {
                self.always_match_at = Some(always_match_at);
                return self.reconstruct_key_and_check_upper_bound::<NO_BOUND>();
            }
        } else if !self.advance_delta_reader() {
            return false;
        }

        'entry: loop {
            let common_prefix_len = self.delta_reader.common_prefix_len();
            let mut state: A::State = self.states[common_prefix_len].clone();
            let next_pos = common_prefix_len + 1;
            let mut dead_suffix_idx = None;
            let new_states_len = {
                let suffix = self.delta_reader.suffix();
                let needed_len = next_pos + suffix.len();
                if needed_len > self.states.len() {
                    self.states.resize(needed_len.max(64), state.clone());
                }
                let mut filled_len = needed_len;
                for (suffix_idx, (slot, &byte)) in self.states[next_pos..needed_len]
                    .iter_mut()
                    .zip(suffix.iter())
                    .enumerate()
                {
                    state = self.automaton.accept(&state, byte);
                    if !self.automaton.can_match(&state) {
                        dead_suffix_idx = Some(suffix_idx);
                        filled_len = next_pos + suffix_idx;
                        break;
                    }
                    *slot = state.clone();
                    if self.automaton.will_always_match(&state) {
                        let matched_len = next_pos + suffix_idx + 1;
                        self.states_len = matched_len;
                        self.always_match_at = Some(matched_len - 1);
                        return self.reconstruct_key_and_check_upper_bound::<NO_BOUND>();
                    }
                }
                filled_len
            };
            self.states_len = new_states_len;

            if let Some(suffix_idx) = dead_suffix_idx {
                let dead_prefix_len = common_prefix_len + suffix_idx + 1;
                debug_assert_eq!(self.states_len, dead_prefix_len);
                if NO_BOUND {
                    // Preserve the dead prefix of length `dead_prefix_len` in `self.key` so the
                    // first non-skipped entry (which has `common_prefix_len < dead_prefix_len`)
                    // finds its shared prefix intact in both `self.key` and `self.states`.
                    self.key.update_with_prefix(
                        common_prefix_len,
                        &self.delta_reader.suffix()[..=suffix_idx],
                    );
                    while self.advance_delta_reader() {
                        if self.delta_reader.common_prefix_len() < dead_prefix_len {
                            continue 'entry;
                        }
                    }
                    return false;
                }
                loop {
                    if !self.reconstruct_key_and_check_upper_bound::<false>() {
                        return false;
                    }
                    if !self.advance_delta_reader() {
                        return false;
                    }
                    if self.delta_reader.common_prefix_len() < dead_prefix_len {
                        continue 'entry;
                    }
                }
            }

            let matches = self.automaton.is_match(&state);
            if !self.reconstruct_key_and_check_upper_bound::<NO_BOUND>() {
                return false;
            }
            if matches {
                return true;
            }
            if !self.advance_delta_reader() {
                return false;
            }
        }
    }

    #[inline(always)]
    fn reconstruct_key_and_check_upper_bound<const NO_BOUND: bool>(&mut self) -> bool {
        let common_prefix_len = self.delta_reader.common_prefix_len();
        self.key
            .update_with_prefix(common_prefix_len, self.delta_reader.suffix());

        // TODO there is an idea where we only look at the upper bound when our delta_reader
        // reached the last block (if we pruned blocks beforehand (do we always?) we cannot
        // find that key before that block)
        NO_BOUND
            || matches_upper_bound(
                &mut self.upper_bound_comparator,
                &self.upper_bound,
                common_prefix_len,
                self.delta_reader.suffix(),
            )
    }

    /// Returns the `TermOrdinal` of the given term.
    ///
    /// May panic if the called as `.advance()` as never
    /// been called before.
    pub fn term_ord(&self) -> TermOrdinal {
        if self.term_ord == u64::MAX {
            0u64
        } else {
            self.term_ord
        }
    }

    /// Accesses the current value.
    ///
    /// Calling `.value()` after the end of the stream will return the
    /// last `.value()` encountered.
    /// `V::default()`.
    pub fn value(&self) -> &TSSTable::Value {
        self.delta_reader.value()
    }
}

impl<TSSTable, A> Streamer<'_, TSSTable, A, Vec<u8>>
where
    A: Automaton,
    A::State: Clone,
    TSSTable: SSTable,
{
    /// Accesses the current key.
    ///
    /// `.key()` should return the key that was returned
    /// by the `.next()` method.
    ///
    /// If the end of the stream as been reached, and `.next()`
    /// has been called and returned `None`, `.key()` remains
    /// the value of the last key encountered.
    ///
    /// Before any call to `.next()`, `.key()` returns an empty array.
    pub fn key(&self) -> &[u8] {
        &self.key
    }

    /// Return the next `(key, value)` pair.
    #[expect(clippy::should_implement_trait)]
    #[inline(always)]
    pub fn next(&mut self) -> Option<(&[u8], &TSSTable::Value)> {
        if self.advance() {
            Some((self.key(), self.value()))
        } else {
            None
        }
    }
}

impl<TSSTable, A, K> Streamer<'_, TSSTable, A, K>
where
    A: Automaton,
    A::State: Clone,
    TSSTable: SSTable,
    K: KeyTracking,
{
    /// Return the next `(key, value)` pair.
    #[inline(always)]
    pub fn next_without_key(&mut self) -> Option<&TSSTable::Value> {
        if self.advance() {
            Some(self.value())
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use common::{ByteCount, OwnedBytes};

    use crate::{Dictionary, MonotonicU64SSTable};

    fn create_test_dictionary() -> io::Result<Dictionary<MonotonicU64SSTable>> {
        let mut dict_builder = Dictionary::<MonotonicU64SSTable>::builder(Vec::new())?;
        dict_builder.insert(b"abaisance", &0)?;
        dict_builder.insert(b"abalation", &1)?;
        dict_builder.insert(b"abalienate", &2)?;
        dict_builder.insert(b"abandon", &3)?;
        let buffer = dict_builder.finish()?;
        let owned_bytes = OwnedBytes::new(buffer);
        Dictionary::from_bytes(owned_bytes)
    }

    #[test]
    fn test_size_uncompressed_up_to() {
        let dict = create_test_dictionary().unwrap();
        // "abaisance" + "abalation" + "abalienate" + "abandon"
        let expected_num_bytes: u64 = 9 + 9 + 10 + 7;
        let exact_limit = ByteCount::from(expected_num_bytes);
        assert_eq!(
            dict.range().size_uncompressed_up_to(exact_limit).unwrap(),
            exact_limit
        );
        let below_limit = ByteCount::from(expected_num_bytes - 1);
        assert_eq!(
            dict.range().size_uncompressed_up_to(below_limit).unwrap(),
            below_limit
        );
        let no_limit = ByteCount::from(u64::MAX);
        // "abalation" + "abalienate"
        assert_eq!(
            dict.range()
                .ge("abalation")
                .lt("abandon")
                .size_uncompressed_up_to(no_limit)
                .unwrap(),
            ByteCount::from(9u64 + 10)
        );
        // "abalation" + "abandon"
        let ends_with_on = tantivy_fst::Regex::new(".*on").unwrap();
        assert_eq!(
            dict.search(ends_with_on)
                .size_uncompressed_up_to(no_limit)
                .unwrap(),
            ByteCount::from(9u64 + 7)
        );
        // Bounds and automaton together: "abalation".
        let ends_with_on = tantivy_fst::Regex::new(".*on").unwrap();
        assert_eq!(
            dict.search(ends_with_on)
                .lt("abandon")
                .size_uncompressed_up_to(no_limit)
                .unwrap(),
            ByteCount::from(9u64)
        );
        // Capped at the limit.
        assert_eq!(
            dict.range()
                .ge("abalation")
                .size_uncompressed_up_to(ByteCount::from(5u64))
                .unwrap(),
            ByteCount::from(5u64)
        );
        // No term in the range.
        assert_eq!(
            dict.range()
                .gt("abaisance")
                .lt("abal")
                .size_uncompressed_up_to(no_limit)
                .unwrap(),
            ByteCount::from(0u64)
        );
    }

    #[test]
    fn test_sstable_stream() -> io::Result<()> {
        let dict = create_test_dictionary()?;
        let mut streamer = dict.stream()?;
        assert!(streamer.advance());
        assert_eq!(streamer.key(), b"abaisance");
        assert_eq!(streamer.value(), &0);
        assert!(streamer.advance());
        assert_eq!(streamer.key(), b"abalation");
        assert_eq!(streamer.value(), &1);
        assert!(streamer.advance());
        assert_eq!(streamer.key(), b"abalienate");
        assert_eq!(streamer.value(), &2);
        assert!(streamer.advance());
        assert_eq!(streamer.key(), b"abandon");
        assert_eq!(streamer.value(), &3);
        assert!(!streamer.advance());
        Ok(())
    }

    #[test]
    fn test_sstable_search() -> io::Result<()> {
        let term_dict = create_test_dictionary()?;
        let ptn = tantivy_fst::Regex::new("ab.*t.*").unwrap();
        let mut term_streamer = term_dict.search(ptn).into_stream()?;
        assert!(term_streamer.advance());
        assert_eq!(term_streamer.key(), b"abalation");
        assert_eq!(term_streamer.value(), &1u64);
        assert!(term_streamer.advance());
        assert_eq!(term_streamer.key(), b"abalienate");
        assert_eq!(term_streamer.value(), &2u64);
        assert!(!term_streamer.advance());
        Ok(())
    }

    #[test]
    fn test_sstable_search_without_keys() {
        let term_dict = create_test_dictionary().unwrap();
        let ptn = tantivy_fst::Regex::new("ab.*t.*").unwrap();
        let mut term_streamer = term_dict.search(ptn).without_keys().into_stream().unwrap();
        assert!(term_streamer.advance());
        assert_eq!(term_streamer.term_ord(), 1);
        assert_eq!(term_streamer.value(), &1u64);
        assert!(term_streamer.advance());
        assert_eq!(term_streamer.term_ord(), 2);
        assert_eq!(term_streamer.value(), &2u64);
        assert!(!term_streamer.advance());
    }

    #[test]
    fn test_sstable_range_first_key_past_upper_bound() {
        let term_dict = create_test_dictionary().unwrap();
        // "abalation" is the first key past the lower bound, and it already exceeds the upper
        // bound.
        let mut keyed_stream = term_dict
            .range()
            .gt("abaisance")
            .lt("abal")
            .into_stream()
            .unwrap();
        assert!(!keyed_stream.advance());
        let mut keyless_stream = term_dict
            .range()
            .gt("abaisance")
            .lt("abal")
            .without_keys()
            .into_stream()
            .unwrap();
        assert!(!keyless_stream.advance());
    }

    #[test]
    fn test_sstable_range_without_keys() {
        let term_dict = create_test_dictionary().unwrap();
        let mut term_streamer = term_dict
            .range()
            .ge("abal")
            .le("abalienate")
            .without_keys()
            .into_stream()
            .unwrap();
        assert!(term_streamer.advance());
        assert_eq!(term_streamer.term_ord(), 1);
        assert_eq!(term_streamer.value(), &1u64);
        assert!(term_streamer.advance());
        assert_eq!(term_streamer.term_ord(), 2);
        assert_eq!(term_streamer.value(), &2u64);
        assert!(!term_streamer.advance());
    }

    #[test]
    fn test_sstable_automaton_dead_prefix_and_always_match_across_blocks() -> io::Result<()> {
        let mut dict_builder = Dictionary::<MonotonicU64SSTable>::builder(Vec::new())?;
        let mut all_entries: Vec<(Vec<u8>, u64)> = Vec::new();
        for group in [
            "alpha",
            "conifer",
            "coniferous",
            "connection",
            "connector",
            "zebra",
        ] {
            for idx in 0..300u64 {
                let key =
                    format!("{group}_{idx:04}_payload_with_long_trailing_suffix").into_bytes();
                let ord = all_entries.len() as u64;
                dict_builder.insert(&key, &ord)?;
                all_entries.push((key, ord));
            }
        }
        let dict: Dictionary<MonotonicU64SSTable> =
            Dictionary::from_bytes(OwnedBytes::new(dict_builder.finish()?))?;

        type KeyPredicate = fn(&[u8]) -> bool;
        let test_cases: [(&str, KeyPredicate); 5] = [
            (".*nnec.*", |key| {
                key.windows(4).any(|window| window == b"nnec")
            }),
            ("connec.*", |key| key.starts_with(b"connec")),
            (".*0042.*", |key| {
                key.windows(4).any(|window| window == b"0042")
            }),
            ("conifer_01.*", |key| key.starts_with(b"conifer_01")),
            (".*trailing_suffix", |key| key.ends_with(b"trailing_suffix")),
        ];

        for (pattern, predicate) in test_cases {
            let expected: Vec<(&[u8], u64)> = all_entries
                .iter()
                .filter(|(key, _)| predicate(key))
                .map(|(key, ord)| (key.as_slice(), *ord))
                .collect();

            // Keyed stream (`K = Vec<u8>`).
            let automaton = tantivy_fst::Regex::new(pattern).unwrap();
            let mut keyed = dict.search(automaton).into_stream()?;
            let mut actual_keyed = Vec::new();
            while keyed.advance() {
                assert_eq!(keyed.term_ord(), *keyed.value());
                actual_keyed.push((keyed.key().to_vec(), *keyed.value()));
            }
            assert_eq!(actual_keyed.len(), expected.len(), "pattern={pattern}");
            for ((actual_key, actual_ord), (expected_key, expected_ord)) in
                actual_keyed.iter().zip(&expected)
            {
                assert_eq!(actual_key.as_slice(), *expected_key);
                assert_eq!(*actual_ord, *expected_ord);
            }

            // Keyless stream (`K = WithoutKeys`).
            let automaton = tantivy_fst::Regex::new(pattern).unwrap();
            let mut keyless = dict.search(automaton).without_keys().into_stream()?;
            let mut actual_ords = Vec::new();
            while keyless.advance() {
                assert_eq!(keyless.term_ord(), *keyless.value());
                actual_ords.push(*keyless.value());
            }
            let expected_ords: Vec<u64> = expected.iter().map(|(_, ord)| *ord).collect();
            assert_eq!(actual_ords, expected_ords, "pattern={pattern}");

            // Bounded stream (`ge` + `lt`, exercising `initialize()` and `NO_BOUND = false`).
            let lower = b"conifer_0050".as_slice();
            let upper = b"connector_0150".as_slice();
            let automaton = tantivy_fst::Regex::new(pattern).unwrap();
            let mut bounded = dict.search(automaton).ge(lower).lt(upper).into_stream()?;
            let mut actual_bounded = Vec::new();
            while bounded.advance() {
                actual_bounded.push((bounded.key().to_vec(), *bounded.value()));
            }
            let expected_bounded: Vec<(Vec<u8>, u64)> = expected
                .iter()
                .filter(|(key, _)| *key >= lower && *key < upper)
                .map(|(key, ord)| (key.to_vec(), *ord))
                .collect();
            assert_eq!(
                actual_bounded, expected_bounded,
                "bounded pattern={pattern}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_required_bytes_skips_blocks_preserving_exact_ordinals() {
        use crate::RequiredBytes;

        let mut builder = Dictionary::<MonotonicU64SSTable>::builder(Vec::new()).unwrap();
        // Force small ~64-byte blocks so the dictionary spans dozens of distinct blocks.
        builder.set_block_len(64);
        let mut expected_matches = Vec::new();
        for idx in 0u64..400 {
            let key = if idx % 67 == 13 {
                format!("hex{:04}_connection_reset", idx)
            } else {
                format!("hex{:04}_0123456789abcdef", idx)
            };
            if key.contains("nnec") {
                expected_matches.push((key.clone().into_bytes(), idx));
            }
            builder.insert(key.as_bytes(), &idx).unwrap();
        }
        let dict = Dictionary::<MonotonicU64SSTable>::from_bytes(OwnedBytes::new(
            builder.finish().unwrap(),
        ))
        .unwrap();

        for required in [
            None,
            Some(RequiredBytes::One(b'n')),
            Some(RequiredBytes::Two(b'N', b'n')),
            Some(RequiredBytes::Three(b'z', b'N', b'n')),
        ] {
            let re = tantivy_fst::Regex::new(".*nnec.*").unwrap();
            let mut stream = dict
                .search(re)
                .with_required_bytes(required)
                .into_stream()
                .unwrap();
            let mut observed = Vec::new();
            while stream.advance() {
                assert_eq!(*stream.value(), stream.term_ord());
                observed.push((stream.key().to_vec(), stream.term_ord()));
            }
            assert_eq!(observed, expected_matches);
        }
    }

    // TODO add test for sparse search with a block of poison (starts with 0xffffffff) => such a
    // block instantly causes an unexpected EOF error
}
