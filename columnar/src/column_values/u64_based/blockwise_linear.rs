use std::io;
use std::io::Write;
use std::ops::{Range, RangeInclusive};
use std::sync::{Arc, OnceLock};

use common::file_slice::FileSlice;
use common::{BinarySerializable, CountingWriter, DeserializeFrom, HasLen, OwnedBytes};
use fastdivide::DividerU64;
use tantivy_bitpacker::{BitPacker, BitUnpacker, compute_num_bits};

use crate::column_values::u64_based::line::Line;
use crate::column_values::u64_based::{
    ColumnCodec, ColumnCodecEstimator, ColumnStats, StatsCollector,
};
use crate::column_values::{ColumnValues, VecColumn};

const BLOCK_SIZE: u32 = 512u32;
/// Number of values per `BlockwiseLinear` block.
pub const BLOCKWISE_LINEAR_BLOCK_SIZE: u32 = BLOCK_SIZE;

#[derive(Debug, Default)]
struct Block {
    line: Line,
    bit_unpacker: BitUnpacker,
    data_start_offset: usize,
}

impl BinarySerializable for Block {
    fn serialize<W: Write + ?Sized>(&self, writer: &mut W) -> io::Result<()> {
        self.line.serialize(writer)?;
        self.bit_unpacker.bit_width().serialize(writer)?;
        Ok(())
    }

    fn deserialize<R: io::Read>(reader: &mut R) -> io::Result<Self> {
        let line = Line::deserialize(reader)?;
        let bit_width = u8::deserialize(reader)?;
        Ok(Block {
            line,
            bit_unpacker: BitUnpacker::new(bit_width),
            data_start_offset: 0,
        })
    }
}

fn compute_num_blocks(num_vals: u32) -> u32 {
    num_vals.div_ceil(BLOCK_SIZE)
}

pub struct BlockwiseLinearEstimator {
    block: Vec<u64>,
    stats_collector: StatsCollector,
    values_num_bytes: u64,
    meta_num_bytes: u64,
    nonconstant_rows: u64,
    sum_rows_times_log2_gcd: f64,
}

impl Default for BlockwiseLinearEstimator {
    fn default() -> Self {
        Self {
            block: Vec::with_capacity(BLOCK_SIZE as usize),
            stats_collector: StatsCollector::default(),
            values_num_bytes: 0u64,
            meta_num_bytes: 0u64,
            nonconstant_rows: 0u64,
            sum_rows_times_log2_gcd: 0.0,
        }
    }
}

impl BlockwiseLinearEstimator {
    fn flush_block_estimate(&mut self) {
        if self.block.is_empty() {
            return;
        }
        // Normalize the block with the running `(min_value, gcd)` seen so far so `Line::train`
        // operates on the same GCD-divided scale as `BlockwiseLinearCodec::serialize` instead of
        // bailing out when raw (e.g. nanosecond-encoded millisecond) deltas exceed `2^31`.
        let running_stats = self.stats_collector.stats();
        let running_gcd = running_stats.gcd.get();
        let gcd_divider = DividerU64::divide_by(running_gcd);
        let mut block_min = u64::MAX;
        let mut block_max = 0u64;
        for val in &mut self.block {
            let scaled = gcd_divider.divide(*val - running_stats.min_value);
            block_min = block_min.min(scaled);
            block_max = block_max.max(scaled);
            *val = scaled;
        }
        if block_min < block_max && running_gcd > 1 {
            let num_elems = self.block.len() as u64;
            self.nonconstant_rows += num_elems;
            self.sum_rows_times_log2_gcd += (num_elems as f64) * (running_gcd as f64).log2();
        }

        let column = VecColumn::from(std::mem::take(&mut self.block));
        let mut line = Line::train(&column);
        self.block = column.into();

        let mut max_value = 0u64;
        for (i, buffer_val) in self.block.iter().enumerate() {
            let interpolated_val = line.eval(i as u32);
            let val = buffer_val.wrapping_sub(interpolated_val);
            max_value = val.max(max_value);
        }
        let mut bit_width = compute_num_bits(max_value);
        let flat_bit_width = compute_num_bits(block_max - block_min);
        if line.slope != 0 && flat_bit_width <= bit_width {
            line = Line {
                slope: 0,
                intercept: block_min,
            };
            bit_width = flat_bit_width;
        }
        self.values_num_bytes += ((bit_width as usize) * self.block.len()).div_ceil(8) as u64;
        self.meta_num_bytes += 1 + line.num_bytes();
    }
}

impl ColumnCodecEstimator for BlockwiseLinearEstimator {
    fn collect(&mut self, value: u64) {
        self.stats_collector.collect(value);
        self.block.push(value);
        if self.block.len() == BLOCK_SIZE as usize {
            self.flush_block_estimate();
            self.block.clear();
        }
    }
    fn estimate(&self, stats: &ColumnStats) -> Option<u64> {
        let mut estimate = 4 + stats.num_bytes() + self.meta_num_bytes + self.values_num_bytes;
        if self.nonconstant_rows > 0 {
            // If an early block was estimated with a larger running GCD than the final column GCD,
            // add back `log2(running_gcd / final_gcd)` bits per non-constant element in that block.
            let final_gcd_log2 = (stats.gcd.get() as f64).log2();
            let extra_bits = (self.sum_rows_times_log2_gcd
                - (self.nonconstant_rows as f64) * final_gcd_log2)
                .max(0.0);
            estimate = estimate.saturating_add((extra_bits / 8.0).ceil() as u64);
        }
        Some(estimate)
    }

    fn finalize(&mut self) {
        self.flush_block_estimate();
    }

    fn serialize(
        &self,
        stats: &ColumnStats,
        vals: &mut dyn Iterator<Item = u64>,
        wrt: &mut dyn Write,
    ) -> io::Result<()> {
        // The estimate is not needed to serialize the column.
        BlockwiseLinearCodec::serialize(stats, vals, wrt)
    }
}

/// Blockwise linear interpolation codec (512 values per block).
pub struct BlockwiseLinearCodec;

impl BlockwiseLinearCodec {
    /// Serializes `vals` with the blockwise linear codec, without an estimation pass.
    ///
    /// Precondition: `vals` yields exactly `stats.num_rows` values, every value is at least
    /// `stats.min_value`, and `stats.gcd` divides every `value - stats.min_value`.
    /// `stats.max_value` is only stored, for `ColumnValues::max_value`: it should be exact.
    ///
    /// No codec type byte is written: see `load_u64_based_column_values` for the tagged format.
    pub fn serialize(
        stats: &ColumnStats,
        mut vals: impl Iterator<Item = u64>,
        wrt: &mut dyn Write,
    ) -> io::Result<()> {
        stats.serialize(wrt)?;
        let mut buffer = Vec::with_capacity(BLOCK_SIZE as usize);
        let num_blocks = compute_num_blocks(stats.num_rows) as usize;
        let mut blocks = Vec::with_capacity(num_blocks);

        let mut bit_packer = BitPacker::new();

        let gcd_divider = DividerU64::divide_by(stats.gcd.get());

        for _ in 0..num_blocks {
            buffer.clear();
            buffer.extend((&mut vals).take(BLOCK_SIZE as usize));

            let mut block_min = u64::MAX;
            let mut block_max = 0u64;
            for buffer_val in buffer.iter_mut() {
                let scaled = gcd_divider.divide(*buffer_val - stats.min_value);
                block_min = block_min.min(scaled);
                block_max = block_max.max(scaled);
                *buffer_val = scaled;
            }

            // Avoid copying the buffer: it is moved into the `VecColumn`, and back.
            let column = VecColumn::from(std::mem::take(&mut buffer));
            let mut line = Line::train(&column);
            buffer = column.into();

            assert!(!buffer.is_empty());

            let flat_bit_width = compute_num_bits(block_max - block_min);
            let mut max_residual = 0u64;
            for (i, &scaled_val) in buffer.iter().enumerate() {
                let residual = scaled_val.wrapping_sub(line.eval(i as u32));
                max_residual = max_residual.max(residual);
            }
            let mut bit_width = compute_num_bits(max_residual);
            if line.slope != 0 && flat_bit_width <= bit_width {
                // When linear interpolation does not reduce bit-width over a constant baseline
                // (common on step blocks), prefer `slope = 0`: it shrinks the VInt footer, avoids
                // wrapped-negative intercepts, and yields tighter block `[min, max]` bounds.
                line = Line {
                    slope: 0,
                    intercept: block_min,
                };
                bit_width = flat_bit_width;
                for buffer_val in buffer.iter_mut() {
                    *buffer_val -= block_min;
                }
            } else {
                for (i, buffer_val) in buffer.iter_mut().enumerate() {
                    let interpolated_val = line.eval(i as u32);
                    *buffer_val = buffer_val.wrapping_sub(interpolated_val);
                }
            }

            for &buffer_val in &buffer {
                bit_packer.write(buffer_val, bit_width, wrt)?;
            }

            blocks.push(Block {
                line,
                bit_unpacker: BitUnpacker::new(bit_width),
                data_start_offset: 0,
            });
        }

        bit_packer.close(wrt)?;

        assert_eq!(blocks.len(), num_blocks);

        let mut counting_wrt = CountingWriter::wrap(wrt);
        for block in &blocks {
            block.serialize(&mut counting_wrt)?;
        }
        let footer_len = counting_wrt.written_bytes();
        (footer_len as u32).serialize(&mut counting_wrt)?;

        Ok(())
    }
}

impl ColumnCodec<u64> for BlockwiseLinearCodec {
    type ColumnValues = BlockwiseLinearReader;

    type Estimator = BlockwiseLinearEstimator;

    fn load(mut bytes: OwnedBytes) -> io::Result<Self::ColumnValues> {
        let stats = ColumnStats::deserialize(&mut bytes)?;
        let footer_len: u32 = (&bytes[bytes.len() - 4..]).deserialize()?;
        let footer_offset = bytes
            .len()
            .checked_sub(4 + footer_len as usize)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "BlockwiseLinear footer length exceeds column slice",
                )
            })?;
        let blocks = Self::deserialize_blocks(
            &bytes.as_slice()[footer_offset..bytes.len() - 4],
            stats.num_rows,
            footer_offset,
        )?;
        Ok(BlockwiseLinearReader {
            blocks,
            data: BlockPayload::Eager(bytes),
            stats,
        })
    }
}

impl BlockwiseLinearCodec {
    fn deserialize_blocks(
        mut footer: &[u8],
        num_rows: u32,
        data_len: usize,
    ) -> io::Result<Arc<[Block]>> {
        let num_blocks = compute_num_blocks(num_rows) as usize;
        let mut blocks = Arc::<[Block]>::new_uninit_slice(num_blocks);
        let mut start_offset = 0usize;
        {
            let blocks_slice = Arc::get_mut(&mut blocks).unwrap();
            for (block_idx, block_slot) in blocks_slice.iter_mut().enumerate() {
                let mut block = Block::deserialize(&mut footer)?;
                block.data_start_offset = start_offset;
                let elems_in_block = if block_idx + 1 == num_blocks {
                    let rem = num_rows % BLOCK_SIZE;
                    if rem == 0 { BLOCK_SIZE } else { rem }
                } else {
                    BLOCK_SIZE
                };
                start_offset += ((block.bit_unpacker.bit_width() as usize)
                    * (elems_in_block as usize))
                    .div_ceil(8);
                block_slot.write(block);
            }
        }
        if start_offset > data_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "BlockwiseLinear block offsets exceed payload length",
            ));
        }
        // SAFETY: every element of `blocks` was initialized in the loop above.
        Ok(unsafe { blocks.assume_init() })
    }

    /// Opens a `BlockwiseLinearReader` whose block headers are parsed upfront while its bitpacked
    /// block payload remains in `data_slice` and is fetched on demand per 512-value block.
    pub(crate) fn load_lazy(
        stats: ColumnStats,
        footer_bytes: &[u8],
        data_slice: FileSlice,
    ) -> io::Result<BlockwiseLinearReader> {
        let blocks = Self::deserialize_blocks(footer_bytes, stats.num_rows, data_slice.len())?;
        let cached_blocks: Vec<OnceLock<OwnedBytes>> =
            (0..blocks.len()).map(|_| OnceLock::new()).collect();
        Ok(BlockwiseLinearReader {
            blocks,
            data: BlockPayload::Lazy {
                file_slice: data_slice,
                cached_blocks: Arc::from(cached_blocks),
            },
            stats,
        })
    }
}

#[derive(Clone)]
enum BlockPayload {
    Eager(OwnedBytes),
    Lazy {
        file_slice: FileSlice,
        cached_blocks: Arc<[OnceLock<OwnedBytes>]>,
    },
}

/// Column reader for [`CodecType::BlockwiseLinear`].
#[derive(Clone)]
pub struct BlockwiseLinearReader {
    blocks: Arc<[Block]>,
    data: BlockPayload,
    stats: ColumnStats,
}

impl BlockwiseLinearReader {
    /// Number of 512-element blocks in this column.
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Byte range `[start..end)` within the bitpacked data payload needed to unpack `block_id`
    /// (including up to 8 trailing padding bytes required by `BitUnpacker::get`'s 64-bit load).
    #[inline]
    pub fn block_data_range(&self, block_id: usize, data_len: usize) -> Range<usize> {
        let block = &self.blocks[block_id];
        let packed_len = (block.bit_unpacker.bit_width() as usize) * BLOCK_SIZE as usize / 8;
        let end = (block.data_start_offset + packed_len + 8).min(data_len);
        block.data_start_offset..end
    }

    #[inline(always)]
    fn block_bytes(&self, block_id: usize, block: &Block) -> &[u8] {
        match &self.data {
            BlockPayload::Eager(bytes) => &bytes[block.data_start_offset..],
            BlockPayload::Lazy {
                file_slice,
                cached_blocks,
            } => cached_blocks[block_id]
                .get_or_init(|| {
                    let range = self.block_data_range(block_id, file_slice.len());
                    file_slice
                        .read_bytes_slice(range)
                        .expect("BlockwiseLinear block slice must be readable")
                })
                .as_slice(),
        }
    }

    /// Computes sound `(min_val, max_val)` bounds for `block_id` from block metadata alone,
    /// returning `None` if `block_id` is out of bounds or arithmetic could wrap `u64`.
    #[inline]
    pub fn compute_block_bounds(&self, block_id: usize) -> Option<(u64, u64)> {
        const TWO_POW_64: i128 = 1i128 << 64;

        let block = self.blocks.get(block_id)?;
        let block_start = (block_id as u32).checked_mul(BLOCK_SIZE)?;
        if block_start >= self.stats.num_rows {
            return None;
        }
        let block_len = (self.stats.num_rows - block_start).min(BLOCK_SIZE);
        let bit_width = block.bit_unpacker.bit_width();
        if bit_width >= 63 {
            return None;
        }
        let max_diff = ((1u64 << bit_width) - 1) as i128;
        let last_x = (block_len - 1) as u64;
        let slope = block.line.slope;
        let (min_lin, max_lin): (i128, i128) = if last_x == 0 || slope == 0 {
            (0, 0)
        } else if (slope as i64) >= 0 {
            let max_prod = last_x.checked_mul(slope)?;
            let max_delta = max_prod >> 32;
            if max_delta > i32::MAX as u64 {
                return None;
            }
            (0, max_delta as i128)
        } else {
            let neg_slope = slope.wrapping_neg();
            let max_prod = last_x.checked_mul(neg_slope)?;
            if max_prod == 0 {
                (0, 0)
            } else {
                let max_drop = 1u64.checked_add((max_prod - 1) >> 32)?;
                if max_drop > (1u64 << 31) {
                    return None;
                }
                (-(max_drop as i128), 0)
            }
        };

        let gcd = self.stats.gcd.get();
        let scaled_amplitude = (self.stats.max_value - self.stats.min_value) / gcd;
        let intercept = block.line.intercept;
        // `Line::train` computes `intercept` modulo `2^64`, so blocks near `stats.min_value` whose
        // positive slope dips below `y` at `x > 0` store a small negative intercept wrapped near
        // `u64::MAX`. Choose the representative closest to `[0, scaled_amplitude]` and verify in
        // exact `i128` arithmetic that `y ≡ S (mod 2^64)` with `y ∈ [0, scaled_amplitude]` admits
        // only `y == S` (`|y - S| < 2^64`).
        let intercept_signed = if intercept <= scaled_amplitude {
            intercept as i128
        } else {
            (intercept as i128) - TWO_POW_64
        };
        let s_min = intercept_signed + min_lin;
        let s_max = intercept_signed + max_lin + max_diff;
        let amp_i128 = scaled_amplitude as i128;
        if s_min <= amp_i128 - TWO_POW_64 || s_max >= TWO_POW_64 {
            return None;
        }
        let min_scaled = s_min.max(0);
        let max_scaled = s_max.min(amp_i128);
        if min_scaled > max_scaled {
            return None;
        }
        let min_val = self
            .stats
            .min_value
            .checked_add(gcd.checked_mul(min_scaled as u64)?)?;
        let max_val = self
            .stats
            .min_value
            .checked_add(gcd.checked_mul(max_scaled as u64)?)?;
        Some((min_val, max_val))
    }
}

impl ColumnValues for BlockwiseLinearReader {
    #[inline(always)]
    fn get_val(&self, idx: u32) -> u64 {
        let block_id = (idx / BLOCK_SIZE) as usize;
        let idx_within_block = idx % BLOCK_SIZE;
        let block = &self.blocks[block_id];
        let interpoled_val: u64 = block.line.eval(idx_within_block);
        let bitpacked_diff = if block.bit_unpacker.bit_width() == 0 {
            0
        } else {
            let block_bytes = self.block_bytes(block_id, block);
            block.bit_unpacker.get(idx_within_block, block_bytes)
        };
        // TODO optimize me! the line parameters could be tweaked to include the multiplication and
        // remove the dependency.
        self.stats.min_value
            + self
                .stats
                .gcd
                .get()
                .wrapping_mul(interpoled_val.wrapping_add(bitpacked_diff))
    }

    #[inline(always)]
    fn get_pair(&self, idx: u32) -> (u64, u64) {
        let block_id = (idx / BLOCK_SIZE) as usize;
        let idx_within_block = idx % BLOCK_SIZE;
        if idx_within_block + 1 < BLOCK_SIZE {
            let block = &self.blocks[block_id];
            let interp0 = block.line.eval(idx_within_block);
            let interp1 = block.line.eval(idx_within_block + 1);
            let (diff0, diff1) = if block.bit_unpacker.bit_width() == 0 {
                (0, 0)
            } else {
                let block_bytes = self.block_bytes(block_id, block);
                (
                    block.bit_unpacker.get(idx_within_block, block_bytes),
                    block.bit_unpacker.get(idx_within_block + 1, block_bytes),
                )
            };
            let gcd = self.stats.gcd.get();
            let min_val = self.stats.min_value;
            (
                min_val + gcd.wrapping_mul(interp0.wrapping_add(diff0)),
                min_val + gcd.wrapping_mul(interp1.wrapping_add(diff1)),
            )
        } else {
            (self.get_val(idx), self.get_val(idx + 1))
        }
    }

    #[inline(always)]
    fn block_len(&self) -> Option<u32> {
        Some(BLOCK_SIZE)
    }

    #[inline(always)]
    fn block_value_bounds(&self, block_id: usize) -> Option<(u64, u64)> {
        self.compute_block_bounds(block_id)
    }

    fn get_row_ids_for_value_range(
        &self,
        value_range: RangeInclusive<u64>,
        row_id_range: Range<u32>,
        row_id_hits: &mut Vec<u32>,
    ) {
        let end_row = row_id_range.end.min(self.stats.num_rows);
        if row_id_range.start >= end_row {
            return;
        }
        let first_block = (row_id_range.start / BLOCK_SIZE) as usize;
        let last_block = ((end_row - 1) / BLOCK_SIZE) as usize;
        let req_lo = *value_range.start();
        let req_hi = *value_range.end();
        for block_id in first_block..=last_block {
            let block_start = (block_id as u32 * BLOCK_SIZE).max(row_id_range.start);
            let block_end = ((block_id as u32 + 1) * BLOCK_SIZE).min(end_row);
            if let Some((blk_lo, blk_hi)) = self.compute_block_bounds(block_id) {
                if blk_hi < req_lo || blk_lo > req_hi {
                    continue;
                }
                if blk_lo >= req_lo && blk_hi <= req_hi {
                    row_id_hits.extend(block_start..block_end);
                    continue;
                }
            }
            for idx in block_start..block_end {
                if value_range.contains(&self.get_val(idx)) {
                    row_id_hits.push(idx);
                }
            }
        }
    }

    #[inline(always)]
    fn min_value(&self) -> u64 {
        self.stats.min_value
    }

    #[inline(always)]
    fn max_value(&self) -> u64 {
        self.stats.max_value
    }

    #[inline(always)]
    fn num_vals(&self) -> u32 {
        self.stats.num_rows
    }

    #[inline(always)]
    fn constant_block_value_at(&self, idx: u32) -> Option<(u64, u32)> {
        if idx >= self.stats.num_rows {
            return None;
        }
        let block_id = (idx / BLOCK_SIZE) as usize;
        let block = &self.blocks[block_id];
        if block.bit_unpacker.bit_width() != 0 || block.line.slope != 0 {
            return None;
        }
        let val = self.stats.min_value + self.stats.gcd.get().wrapping_mul(block.line.intercept);
        let block_end = ((block_id as u32) + 1)
            .saturating_mul(BLOCK_SIZE)
            .min(self.stats.num_rows);
        Some((val, block_end))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column_values::u64_based::tests::create_and_validate;

    // A block boundary where a high run ends and a low run begins: y0 ≈ 2^32, y511 ≈ 0.
    // This large jump used to cause an overflow which made us render all value on 64b
    // when 32 was enough.
    fn large_descending_jump_vals() -> Vec<u64> {
        let high_start: u64 = 4_294_967_039; // ≈ 2^32 - 257
        (0u64..256)
            .map(|i| high_start + i)
            .chain(0u64..256)
            .collect()
    }

    #[test]
    fn test_blockwise_linear_large_descending_jump_uses_at_most_32bit() {
        let vals = large_descending_jump_vals();
        let (_, actual_rate) =
            create_and_validate::<BlockwiseLinearCodec>(&vals, "large descending jump").unwrap();
        assert!(
            actual_rate <= 0.6,
            "compression rate {actual_rate:.3} is too high (bug: 64-bit residuals)"
        );
    }

    #[test]
    fn test_with_codec_data_sets_simple() {
        create_and_validate::<BlockwiseLinearCodec>(
            &[11, 20, 40, 20, 10, 10, 10, 10, 10, 10],
            "simple test",
        )
        .unwrap();
    }

    #[test]
    fn test_with_codec_data_sets_simple_gcd() {
        let (_, actual_compression_rate) = create_and_validate::<BlockwiseLinearCodec>(
            &[10, 20, 40, 20, 10, 10, 10, 10, 10, 10],
            "name",
        )
        .unwrap();
        assert_eq!(actual_compression_rate, 0.175);
    }

    #[test]
    fn test_with_codec_data_sets() {
        let data_sets = crate::column_values::u64_based::tests::get_codec_test_datasets();
        for (mut data, name) in data_sets {
            create_and_validate::<BlockwiseLinearCodec>(&data, name);
            data.reverse();
            create_and_validate::<BlockwiseLinearCodec>(&data, name);
        }
    }

    #[test]
    fn test_blockwise_linear_fast_field_rand() {
        for _ in 0..500 {
            let mut data = (0..1 + rand::random::<u8>() as usize)
                .map(|_| rand::random::<i64>() as u64 / 2)
                .collect::<Vec<_>>();
            create_and_validate::<BlockwiseLinearCodec>(&data, "rand");
            data.reverse();
            create_and_validate::<BlockwiseLinearCodec>(&data, "rand");
        }
    }

    #[test]
    fn test_blockwise_linear_get_pair_and_arc_forwarding() {
        use crate::column_values::{CodecType, serialize_and_load_u64_based_column_values};

        // Spans more than 2 blocks (BLOCK_SIZE = 512) to cover within-block pairs and exact
        // block boundaries (511 -> 512, 1023 -> 1024).
        let offsets: Vec<u64> = (0..1_200u64).map(|i| i * 3 + (i % 7)).collect();
        let column_u32: Arc<dyn ColumnValues<u32>> = serialize_and_load_u64_based_column_values::<
            u32,
        >(
            &&offsets[..], &[CodecType::BlockwiseLinear]
        );
        for idx in 0..(offsets.len() as u32 - 1) {
            let expected = (
                offsets[idx as usize] as u32,
                offsets[idx as usize + 1] as u32,
            );
            assert_eq!(column_u32.get_pair(idx), expected, "idx={idx}");
        }
    }

    #[test]
    fn test_blockwise_linear_block_bounds_and_value_range() {
        use crate::column_values::{CodecType, serialize_and_load_u64_based_column_values};

        let mut datasets: Vec<Vec<u64>> = vec![
            (0..1_300u64)
                .map(|idx| 1_000_000 + idx * 10 + (idx % 5))
                .collect(),
            (0..1_300u64)
                .rev()
                .map(|idx| 1_000_000 + idx * 10 + (idx % 5))
                .collect(),
            vec![42_000u64; 1_100],
            large_descending_jump_vals(),
        ];
        for _ in 0..50 {
            let len = 513 + (rand::random::<u16>() as usize % 1_200);
            let data: Vec<u64> = (0..len)
                .map(|_| 1_700_000_000_000 + (rand::random::<u32>() as u64 % 60_000))
                .collect();
            datasets.push(data);
        }

        for vals in &datasets {
            let col: Arc<dyn ColumnValues<u64>> = serialize_and_load_u64_based_column_values::<u64>(
                &&vals[..],
                &[CodecType::BlockwiseLinear],
            );
            assert_eq!(col.block_len(), Some(BLOCK_SIZE));
            let num_blocks = compute_num_blocks(vals.len() as u32) as usize;
            for block_id in 0..num_blocks {
                let Some((lo, hi)) = col.block_value_bounds(block_id) else {
                    continue;
                };
                let start = block_id * BLOCK_SIZE as usize;
                let end = ((block_id + 1) * BLOCK_SIZE as usize).min(vals.len());
                for (offset_idx, &actual) in vals[start..end].iter().enumerate() {
                    assert!(
                        lo <= actual && actual <= hi,
                        "block {block_id} idx {offset_idx}: actual {actual} outside [{lo}, {hi}]"
                    );
                }
            }
            assert!(col.block_value_bounds(num_blocks).is_none());

            let min_v = *vals.iter().min().unwrap();
            let max_v = *vals.iter().max().unwrap();
            let mid_lo = min_v + (max_v - min_v) / 4;
            let mid_hi = min_v + 3 * (max_v - min_v) / 4;
            for row_range in [
                0..vals.len() as u32,
                100..(vals.len() as u32).saturating_sub(77),
            ] {
                let mut fast_hits = Vec::new();
                col.get_row_ids_for_value_range(mid_lo..=mid_hi, row_range.clone(), &mut fast_hits);
                let expected_hits: Vec<u32> = row_range
                    .filter(|&row_idx| (mid_lo..=mid_hi).contains(&vals[row_idx as usize]))
                    .collect();
                assert_eq!(fast_hits, expected_hits);
            }
        }
    }

    #[test]
    fn test_blockwise_linear_estimator_selects_blockwise_on_millisecond_timestamps() {
        use crate::column_values::u64_based::{CodecType, serialize_u64_based_column_values};

        // Millisecond-precision timestamps stored as nanoseconds (`gcd = 1_000_000`) where each
        // 512-doc block spans ~5 seconds (`5_000_000_000 ns > 2^31`), matching log splits.
        let base_u64: u64 = (1u64 << 63) + 1_758_585_600_000_000_000;
        let num_docs: usize = 8_192;
        let vals: Vec<u64> = (0..num_docs)
            .map(|idx| {
                let linear_ms = (idx as u64) * 10; // ~5.12s per 512-doc block (> 2.15s!)
                let jitter_ms = (idx as u64).wrapping_mul(2_654_435_761) % 32;
                base_u64 + (linear_ms + jitter_ms) * 1_000_000
            })
            .collect();

        let mut out = Vec::new();
        serialize_u64_based_column_values(
            &&vals[..],
            &[CodecType::Bitpacked, CodecType::BlockwiseLinear],
            &mut out,
        )
        .unwrap();
        assert_eq!(
            out[0],
            CodecType::BlockwiseLinear.to_code(),
            "expected BlockwiseLinear to beat Bitpacked on monotonic millisecond timestamps"
        );
        // Bitpacked needs ~17 bits/doc (~17.4 KiB); BlockwiseLinear needs ~6 bits/doc (~6.4 KiB).
        assert!(
            out.len() < num_docs,
            "expected < 1 byte/doc with BlockwiseLinear, got {} bytes for {num_docs} docs",
            out.len()
        );
    }

    #[test]
    fn test_compute_block_bounds_handles_wrapped_negative_intercept_and_step_blocks() {
        use std::num::NonZeroU64;

        use crate::column_values::{CodecType, serialize_and_load_u64_based_column_values};

        // 1. Construct a block whose positive slope dips to `y = 0` mid-block so `Line::train`
        // produces a wrapped-negative `intercept` near `u64::MAX`, plus a second block raising
        // `stats.max_value` to a 60-second millisecond-precision split span (`57_000 ms`).
        let base_ts: u64 = (1u64 << 63) + 1_758_585_600_000_000_000;
        let gcd = 1_000_000u64;
        let mut block0_scaled: Vec<u64> = (0..512u64)
            .map(|idx| {
                if idx == 0 {
                    10
                } else if idx == 256 {
                    0
                } else {
                    10 + (idx * 200) / 511
                }
            })
            .collect();
        let col0 = VecColumn::from(block0_scaled.clone());
        let trained_line = Line::train(&col0);
        assert!(
            trained_line.intercept > (1u64 << 63),
            "expected wrapped-negative intercept, got {}",
            trained_line.intercept
        );
        // Directly construct a reader with that wrapped-negative-intercept block (matching
        // pre-existing on-disk splits) and verify `compute_block_bounds` returns tight `Some`.
        for (idx, val) in block0_scaled.iter_mut().enumerate() {
            *val = val.wrapping_sub(trained_line.eval(idx as u32));
        }
        let bit_width = block0_scaled
            .iter()
            .copied()
            .map(compute_num_bits)
            .max()
            .unwrap();
        let mut packed = Vec::new();
        let mut packer = BitPacker::new();
        for &residual in &block0_scaled {
            packer.write(residual, bit_width, &mut packed).unwrap();
        }
        packer.close(&mut packed).unwrap();
        let reader = BlockwiseLinearReader {
            blocks: Arc::from(vec![Block {
                line: trained_line,
                bit_unpacker: BitUnpacker::new(bit_width),
                data_start_offset: 0,
            }]),
            data: BlockPayload::Eager(OwnedBytes::new(packed)),
            stats: ColumnStats {
                min_value: base_ts,
                max_value: base_ts + 57_000 * gcd,
                num_rows: 512,
                gcd: NonZeroU64::new(gcd).unwrap(),
            },
        };
        let (lo, hi) = reader
            .compute_block_bounds(0)
            .expect("wrapped-negative intercept block must return sound bounds");
        for row_idx in 0..512u32 {
            let actual = reader.get_val(row_idx);
            assert!(
                lo <= actual && actual <= hi,
                "row {row_idx}: {actual} outside [{lo}, {hi}]"
            );
        }
        assert!(hi - lo < 1_000 * gcd);

        // 2. Step block (`400` values at `1000`, `112` values at `1004`, `512` at `50001` so
        // `stats.gcd == gcd`): serializer must prefer `slope == 0` so `compute_block_bounds`
        // spans `[1000, 1007]` instead of adding a sloped `max_delta`.
        let mut step_vals: Vec<u64> = vec![base_ts + 1_000 * gcd; 400];
        step_vals.extend(std::iter::repeat_n(base_ts + 1_004 * gcd, 112));
        step_vals.extend(std::iter::repeat_n(base_ts + 50_001 * gcd, 512));
        let step_col = serialize_and_load_u64_based_column_values::<u64>(
            &&step_vals[..],
            &[CodecType::BlockwiseLinear],
        );
        let (step_lo, step_hi) = step_col.block_value_bounds(0).unwrap();
        assert_eq!(step_lo, base_ts + 1_000 * gcd);
        assert_eq!(step_hi, base_ts + 1_007 * gcd);
    }
}
