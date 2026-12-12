use std::net::Ipv6Addr;
use std::ops::Range;
use std::sync::Arc;
use std::{fmt, io};

use common::file_slice::FileSlice;
use common::{BinarySerializable, ByteCount, DateTime, HasLen, OwnedBytes};
use serde::{Deserialize, Serialize};

use crate::column::{BytesColumn, Column, StrColumn};
#[cfg(feature = "plain_codec")]
use crate::column::{PlainBytesColumn, PlainStrColumn};
use crate::column_values::monotonic_mapping::{
    StrictlyMonotonicMappingInverter, StrictlyMonotonicMappingToInternal,
};
use crate::column_values::{
    BlockwiseLinearCodec, BlockwiseLinearReader, CodecType, ColumnStats, StrictlyMonotonicFn,
    monotonic_map_column,
};
use crate::columnar::{ColumnType, ColumnTypeAndCodec, StrColumnCodec};
use crate::{Cardinality, ColumnIndex, ColumnValues, NumericalType, Version};

const LAZY_BLOCKWISE_MIN_COLUMN_BYTES: usize = 64 * 1024;
const LAZY_BLOCKWISE_HEAD_PROBE_BYTES: usize = 4 * 1024;
const LAZY_BLOCKWISE_TAIL_PROBE_BYTES: usize = 384 * 1024;

/// Parsed header and block-footer metadata for a full single-valued `BlockwiseLinear` column.
///
/// Enables async callers to inspect per-block `(min, max)` value bounds and selectively warm only
/// the 512-doc block byte ranges that straddle query or histogram boundaries.
#[derive(Clone)]
pub struct BlockwiseLinearColumnMeta {
    reader: BlockwiseLinearReader,
    column_type: ColumnType,
    data_start_in_column: usize,
    data_len: usize,
}

impl BlockwiseLinearColumnMeta {
    /// Physical column type (`DateTime`, `I64`, `U64`, `F64`, or `Bool`).
    #[inline]
    pub fn column_type(&self) -> ColumnType {
        self.column_type
    }

    /// Number of 512-doc blocks in the column.
    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.reader.num_blocks()
    }

    /// Global minimum `u64`-encoded value of the column.
    #[inline]
    pub fn min_value(&self) -> u64 {
        self.reader.min_value()
    }

    /// Global maximum `u64`-encoded value of the column.
    #[inline]
    pub fn max_value(&self) -> u64 {
        self.reader.max_value()
    }

    /// Sound `(min_u64, max_u64)` bounds for `block_id` derived solely from the block footer.
    #[inline]
    pub fn block_value_bounds(&self, block_id: usize) -> Option<(u64, u64)> {
        self.reader.compute_block_bounds(block_id)
    }

    /// Byte range `[start..end)` relative to [`DynamicColumnHandle::file_slice`] required to
    /// unpack `block_id`.
    #[inline]
    pub fn block_byte_range_in_column(&self, block_id: usize) -> Range<usize> {
        let rel = self.reader.block_data_range(block_id, self.data_len);
        (self.data_start_in_column + rel.start)..(self.data_start_in_column + rel.end)
    }
}

#[derive(Clone)]
pub enum DynamicColumn {
    Bool(Column<bool>),
    I64(Column<i64>),
    U64(Column<u64>),
    F64(Column<f64>),
    IpAddr(Column<Ipv6Addr>),
    DateTime(Column<DateTime>),
    Bytes(BytesColumn),
    Str(StrColumn),
    /// A `Bytes` column using the plain codec.
    #[cfg(feature = "plain_codec")]
    PlainBytes(PlainBytesColumn),
    /// A `Str` column using the plain codec.
    #[cfg(feature = "plain_codec")]
    PlainStr(PlainStrColumn),
}

impl fmt::Debug for DynamicColumn {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "[{} {} |", self.get_cardinality(), self.column_type())?;
        match self {
            DynamicColumn::Bool(col) => write!(f, " {col:?}")?,
            DynamicColumn::I64(col) => write!(f, " {col:?}")?,
            DynamicColumn::U64(col) => write!(f, " {col:?}")?,
            DynamicColumn::F64(col) => write!(f, "{col:?}")?,
            DynamicColumn::IpAddr(col) => write!(f, "{col:?}")?,
            DynamicColumn::DateTime(col) => write!(f, "{col:?}")?,
            DynamicColumn::Bytes(col) => write!(f, "{col:?}")?,
            DynamicColumn::Str(col) => write!(f, "{col:?}")?,
            #[cfg(feature = "plain_codec")]
            DynamicColumn::PlainBytes(col) => write!(f, "{col:?}")?,
            #[cfg(feature = "plain_codec")]
            DynamicColumn::PlainStr(col) => write!(f, "{col:?}")?,
        }
        write!(f, "]")
    }
}

impl DynamicColumn {
    pub fn column_index(&self) -> &ColumnIndex {
        match self {
            DynamicColumn::Bool(c) => &c.index,
            DynamicColumn::I64(c) => &c.index,
            DynamicColumn::U64(c) => &c.index,
            DynamicColumn::F64(c) => &c.index,
            DynamicColumn::IpAddr(c) => &c.index,
            DynamicColumn::DateTime(c) => &c.index,
            DynamicColumn::Bytes(c) => &c.ords().index,
            DynamicColumn::Str(c) => &c.ords().index,
            #[cfg(feature = "plain_codec")]
            DynamicColumn::PlainBytes(c) => c.column_index(),
            #[cfg(feature = "plain_codec")]
            DynamicColumn::PlainStr(c) => c.column_index(),
        }
    }

    /// Consumes the dynamic column and returns its underlying column index.
    pub fn into_column_index(self) -> ColumnIndex {
        match self {
            DynamicColumn::Bool(c) => c.index,
            DynamicColumn::I64(c) => c.index,
            DynamicColumn::U64(c) => c.index,
            DynamicColumn::F64(c) => c.index,
            DynamicColumn::IpAddr(c) => c.index,
            DynamicColumn::DateTime(c) => c.index,
            DynamicColumn::Bytes(c) => c.into_column_index(),
            DynamicColumn::Str(c) => c.into_column_index(),
            #[cfg(feature = "plain_codec")]
            DynamicColumn::PlainBytes(c) => c.into_column_index(),
            #[cfg(feature = "plain_codec")]
            DynamicColumn::PlainStr(c) => PlainBytesColumn::from(c).into_column_index(),
        }
    }

    pub fn get_cardinality(&self) -> Cardinality {
        self.column_index().get_cardinality()
    }

    pub fn num_values(&self) -> u32 {
        match self {
            DynamicColumn::Bool(c) => c.values.num_vals(),
            DynamicColumn::I64(c) => c.values.num_vals(),
            DynamicColumn::U64(c) => c.values.num_vals(),
            DynamicColumn::F64(c) => c.values.num_vals(),
            DynamicColumn::IpAddr(c) => c.values.num_vals(),
            DynamicColumn::DateTime(c) => c.values.num_vals(),
            DynamicColumn::Bytes(c) => c.ords().values.num_vals(),
            DynamicColumn::Str(c) => c.ords().values.num_vals(),
            #[cfg(feature = "plain_codec")]
            DynamicColumn::PlainBytes(c) => c.num_values(),
            #[cfg(feature = "plain_codec")]
            DynamicColumn::PlainStr(c) => c.num_values(),
        }
    }

    pub fn column_type(&self) -> ColumnType {
        match self {
            DynamicColumn::Bool(_) => ColumnType::Bool,
            DynamicColumn::I64(_) => ColumnType::I64,
            DynamicColumn::U64(_) => ColumnType::U64,
            DynamicColumn::F64(_) => ColumnType::F64,
            DynamicColumn::IpAddr(_) => ColumnType::IpAddr,
            DynamicColumn::DateTime(_) => ColumnType::DateTime,
            DynamicColumn::Bytes(_) => ColumnType::Bytes,
            DynamicColumn::Str(_) => ColumnType::Str,
            #[cfg(feature = "plain_codec")]
            DynamicColumn::PlainBytes(_) => ColumnType::Bytes,
            #[cfg(feature = "plain_codec")]
            DynamicColumn::PlainStr(_) => ColumnType::Str,
        }
    }

    /// Returns the codec of `Str` and `Bytes` columns, and `None` for other column types.
    pub fn str_codec(&self) -> Option<StrColumnCodec> {
        match self {
            DynamicColumn::Bytes(_) | DynamicColumn::Str(_) => Some(StrColumnCodec::Dictionary),
            #[cfg(feature = "plain_codec")]
            DynamicColumn::PlainBytes(_) | DynamicColumn::PlainStr(_) => {
                Some(StrColumnCodec::Plain)
            }
            DynamicColumn::Bool(_)
            | DynamicColumn::I64(_)
            | DynamicColumn::U64(_)
            | DynamicColumn::F64(_)
            | DynamicColumn::IpAddr(_)
            | DynamicColumn::DateTime(_) => None,
        }
    }

    pub fn coerce_numerical(self, target_numerical_type: NumericalType) -> Option<Self> {
        match target_numerical_type {
            NumericalType::I64 => self.coerce_to_i64(),
            NumericalType::U64 => self.coerce_to_u64(),
            NumericalType::F64 => self.coerce_to_f64(),
        }
    }

    pub fn is_numerical(&self) -> bool {
        self.column_type().numerical_type().is_some()
    }

    pub fn is_f64(&self) -> bool {
        self.column_type().numerical_type() == Some(NumericalType::F64)
    }
    pub fn is_i64(&self) -> bool {
        self.column_type().numerical_type() == Some(NumericalType::I64)
    }
    pub fn is_u64(&self) -> bool {
        self.column_type().numerical_type() == Some(NumericalType::U64)
    }

    fn coerce_to_f64(self) -> Option<DynamicColumn> {
        match self {
            DynamicColumn::I64(column) => Some(DynamicColumn::F64(Column {
                index: column.index,
                values: monotonic_map_column(column.values, MapI64ToF64),
            })),
            DynamicColumn::U64(column) => Some(DynamicColumn::F64(Column {
                index: column.index,
                values: monotonic_map_column(column.values, MapU64ToF64),
            })),
            DynamicColumn::F64(_) => Some(self),
            _ => None,
        }
    }
    fn coerce_to_i64(self) -> Option<DynamicColumn> {
        match self {
            DynamicColumn::U64(column) => {
                if column.max_value() > i64::MAX as u64 {
                    return None;
                }
                Some(DynamicColumn::I64(Column {
                    index: column.index,
                    values: monotonic_map_column(column.values, MapU64ToI64),
                }))
            }
            DynamicColumn::I64(_) => Some(self),
            _ => None,
        }
    }
    fn coerce_to_u64(self) -> Option<DynamicColumn> {
        match self {
            DynamicColumn::I64(column) => {
                if column.min_value() < 0 {
                    return None;
                }
                Some(DynamicColumn::U64(Column {
                    index: column.index,
                    values: monotonic_map_column(column.values, MapI64ToU64),
                }))
            }
            DynamicColumn::U64(_) => Some(self),
            _ => None,
        }
    }
}

struct MapI64ToF64;
impl StrictlyMonotonicFn<i64, f64> for MapI64ToF64 {
    #[inline(always)]
    fn mapping(&self, inp: i64) -> f64 {
        inp as f64
    }
    #[inline(always)]
    fn inverse(&self, out: f64) -> i64 {
        out as i64
    }
}

struct MapU64ToF64;
impl StrictlyMonotonicFn<u64, f64> for MapU64ToF64 {
    #[inline(always)]
    fn mapping(&self, inp: u64) -> f64 {
        inp as f64
    }
    #[inline(always)]
    fn inverse(&self, out: f64) -> u64 {
        out as u64
    }
}

struct MapU64ToI64;
impl StrictlyMonotonicFn<u64, i64> for MapU64ToI64 {
    #[inline(always)]
    fn mapping(&self, inp: u64) -> i64 {
        inp as i64
    }
    #[inline(always)]
    fn inverse(&self, out: i64) -> u64 {
        out as u64
    }
}

struct MapI64ToU64;
impl StrictlyMonotonicFn<i64, u64> for MapI64ToU64 {
    #[inline(always)]
    fn mapping(&self, inp: i64) -> u64 {
        inp as u64
    }
    #[inline(always)]
    fn inverse(&self, out: u64) -> i64 {
        out as i64
    }
}

macro_rules! static_dynamic_conversions {
    ($typ:ty, $enum_name:ident) => {
        impl From<DynamicColumn> for Option<$typ> {
            fn from(dynamic_column: DynamicColumn) -> Option<$typ> {
                if let DynamicColumn::$enum_name(col) = dynamic_column {
                    Some(col)
                } else {
                    None
                }
            }
        }

        impl From<$typ> for DynamicColumn {
            fn from(typed_column: $typ) -> Self {
                DynamicColumn::$enum_name(typed_column)
            }
        }
    };
}

static_dynamic_conversions!(Column<bool>, Bool);
static_dynamic_conversions!(Column<u64>, U64);
static_dynamic_conversions!(Column<i64>, I64);
static_dynamic_conversions!(Column<f64>, F64);
static_dynamic_conversions!(Column<DateTime>, DateTime);
static_dynamic_conversions!(StrColumn, Str);
static_dynamic_conversions!(BytesColumn, Bytes);
static_dynamic_conversions!(Column<Ipv6Addr>, IpAddr);
#[cfg(feature = "plain_codec")]
static_dynamic_conversions!(PlainStrColumn, PlainStr);
#[cfg(feature = "plain_codec")]
static_dynamic_conversions!(PlainBytesColumn, PlainBytes);

#[derive(Clone, Debug)]
pub struct DynamicColumnHandle {
    pub(crate) file_slice: FileSlice,
    pub(crate) column_type_and_codec: ColumnTypeAndCodec,
    pub(crate) format_version: Version,
}

fn plain_column_has_no_u64_representation() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "a plain-encoded column has no term ordinals and cannot be read as u64",
    )
}

impl DynamicColumnHandle {
    // TODO rename load
    pub fn open(&self) -> io::Result<DynamicColumn> {
        // Only the metadata of a plain column is read: its blocks are read lazily.
        #[cfg(feature = "plain_codec")]
        match self.column_type_and_codec {
            ColumnTypeAndCodec::Str(StrColumnCodec::Plain) => {
                let plain_column =
                    PlainBytesColumn::open(self.file_slice.clone(), self.format_version)?;
                return Ok(DynamicColumn::PlainStr(PlainStrColumn::wrap(plain_column)));
            }
            ColumnTypeAndCodec::Bytes(StrColumnCodec::Plain) => {
                let plain_column =
                    PlainBytesColumn::open(self.file_slice.clone(), self.format_version)?;
                return Ok(DynamicColumn::PlainBytes(plain_column));
            }
            _ => {}
        }
        #[cfg(not(feature = "plain_codec"))]
        assert!(
            !self.column_type_and_codec.is_plain(),
            "opening a plain-encoded column requires the `plain_codec` feature"
        );
        if matches!(
            self.column_type(),
            ColumnType::Bool
                | ColumnType::I64
                | ColumnType::U64
                | ColumnType::F64
                | ColumnType::DateTime
        ) && let Some(lazy_reader) = self.try_open_full_blockwise_linear_lazy()?
        {
            return Ok(self.wrap_lazy_blockwise_dynamic_column(lazy_reader));
        }
        let column_bytes: OwnedBytes = self.file_slice.read_bytes()?;
        self.open_internal(column_bytes)
    }

    fn wrap_lazy_blockwise_dynamic_column(&self, reader: BlockwiseLinearReader) -> DynamicColumn {
        match self.column_type() {
            ColumnType::U64 => DynamicColumn::U64(Column {
                index: ColumnIndex::Full,
                values: Arc::new(reader),
            }),
            ColumnType::I64 => DynamicColumn::I64(Column {
                index: ColumnIndex::Full,
                values: monotonic_map_column(
                    reader,
                    StrictlyMonotonicMappingInverter::from(
                        StrictlyMonotonicMappingToInternal::<i64>::new(),
                    ),
                ),
            }),
            ColumnType::F64 => DynamicColumn::F64(Column {
                index: ColumnIndex::Full,
                values: monotonic_map_column(
                    reader,
                    StrictlyMonotonicMappingInverter::from(
                        StrictlyMonotonicMappingToInternal::<f64>::new(),
                    ),
                ),
            }),
            ColumnType::Bool => DynamicColumn::Bool(Column {
                index: ColumnIndex::Full,
                values: monotonic_map_column(
                    reader,
                    StrictlyMonotonicMappingInverter::from(StrictlyMonotonicMappingToInternal::<
                        bool,
                    >::new()),
                ),
            }),
            ColumnType::DateTime => DynamicColumn::DateTime(Column {
                index: ColumnIndex::Full,
                values: monotonic_map_column(
                    reader,
                    StrictlyMonotonicMappingInverter::from(StrictlyMonotonicMappingToInternal::<
                        DateTime,
                    >::new()),
                ),
            }),
            _ => unreachable!("guarded by numeric/datetime column_type check"),
        }
    }

    fn parse_lazy_blockwise_header(
        &self,
        head_bytes: &OwnedBytes,
        column_index_num_bytes: usize,
        footer_len: usize,
        total_len: usize,
    ) -> io::Result<Option<(ColumnStats, usize, usize)>> {
        if column_index_num_bytes + 2 > head_bytes.len() {
            return Ok(None);
        }
        let column_index = crate::column_index::open_column_index(
            head_bytes.slice(0..column_index_num_bytes),
            self.format_version,
        )?;
        if !matches!(column_index, ColumnIndex::Full) {
            return Ok(None);
        }
        if head_bytes.as_slice()[column_index_num_bytes] != CodecType::BlockwiseLinear.to_code() {
            return Ok(None);
        }
        let stats_slice_start = column_index_num_bytes + 1;
        let mut stats_cursor: &[u8] = &head_bytes.as_slice()[stats_slice_start..];
        let before_len = stats_cursor.len();
        let Ok(stats) = ColumnStats::deserialize(&mut stats_cursor) else {
            return Ok(None);
        };
        let stats_consumed = before_len - stats_cursor.len();
        let data_start_in_column = stats_slice_start + stats_consumed;
        let Some(footer_start_in_column) = total_len.checked_sub(8 + footer_len) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "BlockwiseLinear footer length exceeds column length",
            ));
        };
        if footer_start_in_column < data_start_in_column {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "BlockwiseLinear footer overlaps column header",
            ));
        }
        Ok(Some((stats, data_start_in_column, footer_start_in_column)))
    }

    fn try_open_full_blockwise_linear_lazy(&self) -> io::Result<Option<BlockwiseLinearReader>> {
        let total_len = self.file_slice.len();
        if total_len < LAZY_BLOCKWISE_MIN_COLUMN_BYTES {
            return Ok(None);
        }
        let last8 = self.file_slice.read_bytes_slice(total_len - 8..total_len)?;
        let footer_len = u32::from_le_bytes(last8.as_slice()[0..4].try_into().unwrap()) as usize;
        let column_index_num_bytes =
            u32::from_le_bytes(last8.as_slice()[4..8].try_into().unwrap()) as usize;
        if column_index_num_bytes + 48 > LAZY_BLOCKWISE_HEAD_PROBE_BYTES {
            return Ok(None);
        }
        let head_end = (column_index_num_bytes + 48).min(total_len - 8);
        let head_bytes = self.file_slice.read_bytes_slice(0..head_end)?;
        let Some((stats, data_start_in_column, footer_start_in_column)) = self
            .parse_lazy_blockwise_header(
                &head_bytes,
                column_index_num_bytes,
                footer_len,
                total_len,
            )?
        else {
            return Ok(None);
        };
        let footer_bytes = self
            .file_slice
            .read_bytes_slice(footer_start_in_column..total_len - 8)?;
        let data_slice = self
            .file_slice
            .slice(data_start_in_column..footer_start_in_column);
        let reader = BlockwiseLinearCodec::load_lazy(stats, footer_bytes.as_slice(), data_slice)?;
        Ok(Some(reader))
    }

    /// Asynchronously reads only the header and block-footer of this column if it is a `>= 64 KiB`
    /// `ColumnIndex::Full` `BlockwiseLinear` numeric/datetime column, returning `Ok(None)`
    /// otherwise so callers fall back to warming the full column slice.
    pub async fn inspect_full_blockwise_linear_async(
        &self,
    ) -> io::Result<Option<BlockwiseLinearColumnMeta>> {
        if !matches!(
            self.column_type(),
            ColumnType::Bool
                | ColumnType::I64
                | ColumnType::U64
                | ColumnType::F64
                | ColumnType::DateTime
        ) {
            return Ok(None);
        }
        let total_len = self.file_slice.len();
        if total_len < LAZY_BLOCKWISE_MIN_COLUMN_BYTES {
            return Ok(None);
        }
        let head_end = LAZY_BLOCKWISE_HEAD_PROBE_BYTES.min(total_len);
        let tail_probe_len = (total_len / 16).clamp(
            LAZY_BLOCKWISE_HEAD_PROBE_BYTES,
            LAZY_BLOCKWISE_TAIL_PROBE_BYTES,
        );
        let tail_start = total_len.saturating_sub(tail_probe_len);
        let head_bytes = self.file_slice.read_bytes_slice_async(0..head_end).await?;
        let tail_bytes = self
            .file_slice
            .read_bytes_slice_async(tail_start..total_len)
            .await?;
        let tail_slice = tail_bytes.as_slice();
        let footer_len = u32::from_le_bytes(
            tail_slice[tail_slice.len() - 8..tail_slice.len() - 4]
                .try_into()
                .unwrap(),
        ) as usize;
        let column_index_num_bytes =
            u32::from_le_bytes(tail_slice[tail_slice.len() - 4..].try_into().unwrap()) as usize;
        if column_index_num_bytes + 48 > LAZY_BLOCKWISE_HEAD_PROBE_BYTES {
            return Ok(None);
        }
        let Some((stats, data_start_in_column, footer_start_in_column)) = self
            .parse_lazy_blockwise_header(
                &head_bytes,
                column_index_num_bytes,
                footer_len,
                total_len,
            )?
        else {
            return Ok(None);
        };
        let owned_footer;
        let footer_slice: &[u8] = if footer_start_in_column >= tail_start {
            let rel_start = footer_start_in_column - tail_start;
            let rel_end = (total_len - 8) - tail_start;
            &tail_slice[rel_start..rel_end]
        } else {
            owned_footer = self
                .file_slice
                .read_bytes_slice_async(footer_start_in_column..total_len - 8)
                .await?;
            owned_footer.as_slice()
        };
        let data_len = footer_start_in_column - data_start_in_column;
        let data_slice = self
            .file_slice
            .slice(data_start_in_column..footer_start_in_column);
        let reader = BlockwiseLinearCodec::load_lazy(stats, footer_slice, data_slice)?;
        Ok(Some(BlockwiseLinearColumnMeta {
            reader,
            column_type: self.column_type(),
            data_start_in_column,
            data_len,
        }))
    }

    /// Returns the codec of `Str` and `Bytes` columns, and `None` for other column types.
    pub fn str_codec(&self) -> Option<StrColumnCodec> {
        self.column_type_and_codec.str_codec()
    }

    #[doc(hidden)]
    pub fn file_slice(&self) -> &FileSlice {
        &self.file_slice
    }

    /// Returns the `u64` fast field reader reader associated with `fields` of types
    /// Str, u64, i64, f64, bool, ip, or datetime.
    ///
    /// Notice that for IpAddr, the fastfield reader will return the u64 representation of the
    /// IpAddr.
    /// In order to convert to u128 back cast to `CompactSpaceU64Accessor` and call
    /// `compact_to_u128`.
    ///
    /// If not, the fastfield reader will returns the u64-value associated with the original
    /// FastValue.
    ///
    /// Plain-encoded columns have no `u64` representation: this method returns an
    /// `InvalidInput` error for them.
    pub fn open_u64_lenient(&self) -> io::Result<Option<Column<u64>>> {
        if self.column_type_and_codec.is_plain() {
            return Err(plain_column_has_no_u64_representation());
        }
        if matches!(
            self.column_type(),
            ColumnType::Bool
                | ColumnType::I64
                | ColumnType::U64
                | ColumnType::F64
                | ColumnType::DateTime
        ) && let Some(lazy_reader) = self.try_open_full_blockwise_linear_lazy()?
        {
            return Ok(Some(Column {
                index: ColumnIndex::Full,
                values: Arc::new(lazy_reader),
            }));
        }
        let column_bytes = self.file_slice.read_bytes()?;
        match self.column_type() {
            ColumnType::Str | ColumnType::Bytes => {
                let column: BytesColumn = crate::column::open_dictionary_encoded_column_bytes(
                    column_bytes,
                    self.format_version,
                )?;
                Ok(Some(column.term_ord_column))
            }
            ColumnType::IpAddr => {
                let column = crate::column::open_column_u128_as_compact_u64(
                    column_bytes,
                    self.format_version,
                )?;
                Ok(Some(column))
            }
            ColumnType::Bool
            | ColumnType::I64
            | ColumnType::U64
            | ColumnType::F64
            | ColumnType::DateTime => {
                let column =
                    crate::column::open_column_u64::<u64>(column_bytes, self.format_version)?;
                Ok(Some(column))
            }
        }
    }

    fn open_internal(&self, column_bytes: OwnedBytes) -> io::Result<DynamicColumn> {
        let dynamic_column: DynamicColumn = match self.column_type() {
            ColumnType::Bytes => crate::column::open_dictionary_encoded_column_bytes(
                column_bytes,
                self.format_version,
            )?
            .into(),
            ColumnType::Str => {
                crate::column::open_column_str(column_bytes, self.format_version)?.into()
            }
            ColumnType::I64 => {
                crate::column::open_column_u64::<i64>(column_bytes, self.format_version)?.into()
            }
            ColumnType::U64 => {
                crate::column::open_column_u64::<u64>(column_bytes, self.format_version)?.into()
            }
            ColumnType::F64 => {
                crate::column::open_column_u64::<f64>(column_bytes, self.format_version)?.into()
            }
            ColumnType::Bool => {
                crate::column::open_column_u64::<bool>(column_bytes, self.format_version)?.into()
            }
            ColumnType::IpAddr => {
                crate::column::open_column_u128::<Ipv6Addr>(column_bytes, self.format_version)?
                    .into()
            }
            ColumnType::DateTime => {
                crate::column::open_column_u64::<DateTime>(column_bytes, self.format_version)?
                    .into()
            }
        };
        Ok(dynamic_column)
    }

    pub fn num_bytes(&self) -> ByteCount {
        self.file_slice.num_bytes()
    }

    /// Legacy helper returning the column space usage.
    pub fn column_and_dictionary_num_bytes(&self) -> io::Result<ColumnSpaceUsage> {
        self.space_usage()
    }

    /// Return the space usage of the column, optionally broken down by dictionary and column
    /// values.
    ///
    /// For dictionary encoded columns (strings and bytes), this splits the total footprint into
    /// the dictionary and the remaining column data (including index and values).
    /// For all other column types, the dictionary size is `None` and the column size
    /// equals the total bytes.
    pub fn space_usage(&self) -> io::Result<ColumnSpaceUsage> {
        let total_num_bytes = self.num_bytes();
        let dynamic_column = self.open()?;
        let dictionary_num_bytes = match &dynamic_column {
            DynamicColumn::Bytes(bytes_column) => bytes_column.dictionary().num_bytes(),
            DynamicColumn::Str(str_column) => str_column.dictionary().num_bytes(),
            _ => {
                return Ok(ColumnSpaceUsage::new(self.num_bytes(), None));
            }
        };
        assert!(dictionary_num_bytes <= total_num_bytes);
        let column_num_bytes =
            ByteCount::from(total_num_bytes.get_bytes() - dictionary_num_bytes.get_bytes());
        Ok(ColumnSpaceUsage::new(
            column_num_bytes,
            Some(dictionary_num_bytes),
        ))
    }

    pub fn column_type(&self) -> ColumnType {
        self.column_type_and_codec.column_type()
    }
}

/// Represents space usage of a column.
///
/// `column_num_bytes` tracks the column payload (index, values and footer).
/// For dictionary encoded columns, `dictionary_num_bytes` captures the dictionary footprint.
/// [`ColumnSpaceUsage::total_num_bytes`] returns the sum of both parts.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ColumnSpaceUsage {
    column_num_bytes: ByteCount,
    dictionary_num_bytes: Option<ByteCount>,
}

impl ColumnSpaceUsage {
    pub(crate) fn new(
        column_num_bytes: ByteCount,
        dictionary_num_bytes: Option<ByteCount>,
    ) -> Self {
        ColumnSpaceUsage {
            column_num_bytes,
            dictionary_num_bytes,
        }
    }

    pub fn column_num_bytes(&self) -> ByteCount {
        self.column_num_bytes
    }

    pub fn dictionary_num_bytes(&self) -> Option<ByteCount> {
        self.dictionary_num_bytes
    }

    pub fn total_num_bytes(&self) -> ByteCount {
        self.column_num_bytes + self.dictionary_num_bytes.unwrap_or_default()
    }

    /// Merge two space usage values by summing their components.
    pub fn merge(&self, other: &ColumnSpaceUsage) -> ColumnSpaceUsage {
        let dictionary_num_bytes = match (self.dictionary_num_bytes, other.dictionary_num_bytes) {
            (Some(lhs), Some(rhs)) => Some(lhs + rhs),
            (Some(val), None) | (None, Some(val)) => Some(val),
            (None, None) => None,
        };
        ColumnSpaceUsage {
            column_num_bytes: self.column_num_bytes + other.column_num_bytes,
            dictionary_num_bytes,
        }
    }
}
