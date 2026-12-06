use std::io;
use std::io::Write;
use std::sync::Arc;

use common::{BinarySerializable, CountingWriter, DeserializeFrom, OwnedBytes};
use fastdivide::DividerU64;
use tantivy_bitpacker::{BitPacker, BitUnpacker, compute_num_bits};

use crate::column_values::u64_based::line::Line;
use crate::column_values::u64_based::{ColumnCodec, ColumnCodecEstimator, ColumnStats};
use crate::column_values::{ColumnValues, VecColumn};

const BLOCK_SIZE: u32 = 512u32;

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
    values_num_bytes: u64,
    meta_num_bytes: u64,
}

impl Default for BlockwiseLinearEstimator {
    fn default() -> Self {
        Self {
            block: Vec::with_capacity(BLOCK_SIZE as usize),
            values_num_bytes: 0u64,
            meta_num_bytes: 0u64,
        }
    }
}

impl BlockwiseLinearEstimator {
    fn flush_block_estimate(&mut self) {
        if self.block.is_empty() {
            return;
        }
        let column = VecColumn::from(std::mem::take(&mut self.block));
        let line = Line::train(&column);
        self.block = column.into();

        let mut max_value = 0u64;
        for (i, buffer_val) in self.block.iter().enumerate() {
            let interpolated_val = line.eval(i as u32);
            let val = buffer_val.wrapping_sub(interpolated_val);
            max_value = val.max(max_value);
        }
        let bit_width = compute_num_bits(max_value) as usize;
        self.values_num_bytes += (bit_width * self.block.len() + 7) as u64 / 8;
        self.meta_num_bytes += 1 + line.num_bytes();
    }
}

impl ColumnCodecEstimator for BlockwiseLinearEstimator {
    fn collect(&mut self, value: u64) {
        self.block.push(value);
        if self.block.len() == BLOCK_SIZE as usize {
            self.flush_block_estimate();
            self.block.clear();
        }
    }
    fn estimate(&self, stats: &ColumnStats) -> Option<u64> {
        let mut estimate = 4 + stats.num_bytes() + self.meta_num_bytes + self.values_num_bytes;
        if stats.gcd.get() > 1 {
            let estimate_gain_from_gcd =
                (stats.gcd.get() as f32).log2().floor() * stats.num_rows as f32 / 8.0f32;
            estimate = estimate.saturating_sub(estimate_gain_from_gcd as u64);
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

            for buffer_val in buffer.iter_mut() {
                *buffer_val = gcd_divider.divide(*buffer_val - stats.min_value);
            }

            // Avoid copying the buffer: it is moved into the `VecColumn`, and back.
            let column = VecColumn::from(std::mem::take(&mut buffer));
            let line = Line::train(&column);
            buffer = column.into();

            assert!(!buffer.is_empty());

            for (i, buffer_val) in buffer.iter_mut().enumerate() {
                let interpolated_val = line.eval(i as u32);
                *buffer_val = buffer_val.wrapping_sub(interpolated_val);
            }

            let bit_width = buffer.iter().copied().map(compute_num_bits).max().unwrap();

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
        let footer_offset = bytes.len() - 4 - footer_len as usize;
        let num_blocks = compute_num_blocks(stats.num_rows) as usize;
        let mut blocks = Arc::<[Block]>::new_uninit_slice(num_blocks);
        let mut start_offset = 0;
        {
            let mut footer: &[u8] = &bytes.as_slice()[footer_offset..bytes.len() - 4];
            let blocks_slice = Arc::get_mut(&mut blocks).unwrap();
            for block_slot in blocks_slice.iter_mut() {
                let mut block = Block::deserialize(&mut footer)?;
                block.data_start_offset = start_offset;
                start_offset += (block.bit_unpacker.bit_width() as usize) * BLOCK_SIZE as usize / 8;
                block_slot.write(block);
            }
        }
        // SAFETY: every element of `blocks` was initialized in the loop above.
        let blocks = unsafe { blocks.assume_init() };
        Ok(BlockwiseLinearReader {
            blocks,
            data: bytes,
            stats,
        })
    }
}

#[derive(Clone)]
pub struct BlockwiseLinearReader {
    blocks: Arc<[Block]>,
    data: OwnedBytes,
    stats: ColumnStats,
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
            let block_bytes = &self.data[block.data_start_offset..];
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

    fn get_vals(&self, indexes: &[u32], output: &mut [u64]) {
        assert_eq!(indexes.len(), output.len());
        let min_val = self.stats.min_value;
        let gcd = self.stats.gcd.get();
        let mut pos = 0;
        while pos < indexes.len() {
            let block_id = indexes[pos] / BLOCK_SIZE;
            let mut end = pos + 1;
            while end < indexes.len() && indexes[end] / BLOCK_SIZE == block_id {
                end += 1;
            }
            let block = &self.blocks[block_id as usize];
            if block.bit_unpacker.bit_width() == 0 {
                if block.line.slope == 0 {
                    let const_val = min_val + gcd.wrapping_mul(block.line.intercept);
                    output[pos..end].fill(const_val);
                } else {
                    for (out, &idx) in output[pos..end].iter_mut().zip(&indexes[pos..end]) {
                        *out = min_val + gcd.wrapping_mul(block.line.eval(idx % BLOCK_SIZE));
                    }
                }
            } else {
                let block_bytes = &self.data[block.data_start_offset..];
                for (out, &idx) in output[pos..end].iter_mut().zip(&indexes[pos..end]) {
                    let within = idx % BLOCK_SIZE;
                    let interpolated = block.line.eval(within);
                    let diff = block.bit_unpacker.get(within, block_bytes);
                    *out = min_val + gcd.wrapping_mul(interpolated.wrapping_add(diff));
                }
            }
            pos = end;
        }
    }

    #[inline(always)]
    fn get_pair(&self, idx: u32) -> (u64, u64) {
        let block_id = (idx / BLOCK_SIZE) as usize;
        let idx_within_block = idx % BLOCK_SIZE;
        if idx_within_block + 1 < BLOCK_SIZE {
            let block = &self.blocks[block_id];
            let block_bytes = &self.data[block.data_start_offset..];
            let interp0 = block.line.eval(idx_within_block);
            let interp1 = block.line.eval(idx_within_block + 1);
            let diff0 = block.bit_unpacker.get(idx_within_block, block_bytes);
            let diff1 = block.bit_unpacker.get(idx_within_block + 1, block_bytes);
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
    fn test_blockwise_linear_get_vals_mixed_blocks() {
        // Block 0: constant (bit_width == 0, slope == 0)
        // Block 1: exact linear (bit_width == 0, slope != 0)
        // Block 2: non-zero residuals (bit_width > 0)
        // All multiples of 5 with min = 100 to also exercise min_value and gcd > 1.
        let mut vals = Vec::with_capacity(1600);
        vals.extend(std::iter::repeat_n(150u64, 512));
        vals.extend((0..512u64).map(|i| 100 + i * 10));
        vals.extend((0..576u64).map(|i| 100 + ((i * 37) % 19) * 5));

        let mut bytes = Vec::new();
        let stats = ColumnStats {
            gcd: std::num::NonZeroU64::new(5).unwrap(),
            min_value: *vals.iter().min().unwrap(),
            max_value: *vals.iter().max().unwrap(),
            num_rows: vals.len() as u32,
        };
        BlockwiseLinearCodec::serialize(&stats, vals.iter().copied(), &mut bytes).unwrap();
        let reader = BlockwiseLinearCodec::load(OwnedBytes::new(bytes)).unwrap();
        assert_eq!(reader.blocks[0].bit_unpacker.bit_width(), 0);
        assert_eq!(reader.blocks[0].line.slope, 0);
        assert_eq!(reader.blocks[1].bit_unpacker.bit_width(), 0);
        assert_ne!(reader.blocks[1].line.slope, 0);
        assert!(reader.blocks[2].bit_unpacker.bit_width() > 0);

        // Sorted batch crossing all three block types (plus tail block).
        let sorted_idxs: Vec<u32> = (0..vals.len() as u32).step_by(3).collect();
        let mut out = vec![0u64; sorted_idxs.len()];
        reader.get_vals(&sorted_idxs, &mut out);
        for (&idx, &got) in sorted_idxs.iter().zip(&out) {
            assert_eq!(got, vals[idx as usize], "sorted mismatch at idx={idx}");
            assert_eq!(reader.get_val(idx), vals[idx as usize]);
        }

        // Unsorted batch jumping across blocks.
        let unsorted_idxs = vec![1599, 0, 511, 512, 700, 1023, 1024, 12, 13, 14, 1500, 512];
        let mut unsorted_out = vec![0u64; unsorted_idxs.len()];
        reader.get_vals(&unsorted_idxs, &mut unsorted_out);
        for (&idx, &got) in unsorted_idxs.iter().zip(&unsorted_out) {
            assert_eq!(got, vals[idx as usize], "unsorted mismatch at idx={idx}");
        }

        // Empty batch.
        reader.get_vals(&[], &mut []);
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
}
