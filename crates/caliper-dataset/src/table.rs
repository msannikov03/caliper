//! `meta/` tables as Arrow rows: reading them whole, and giving rows made here
//! the exact columns of a table somebody else wrote.

use crate::Error;
use arrow::array::{Array, ArrayRef, AsArray, Float64Array, RecordBatchOptions, new_null_array};
use arrow::compute::{cast, concat_batches};
use arrow::datatypes::{DataType, Field, Float64Type, Schema, SchemaRef};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Every row of a parquet file as one batch (for `meta/`; data files are
/// streamed).
pub(crate) fn read_parquet(path: &Path) -> Result<RecordBatch, Error> {
    let file = File::open(path)
        .map_err(|e| Error::Format(format!("cannot open {}: {e}", path.display())))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| Error::Format(format!("cannot read {}: {e}", path.display())))?;
    let schema = builder.schema().clone();
    let batches = builder.build()?.collect::<Result<Vec<_>, _>>()?;
    Ok(concat_batches(&schema, &batches)?)
}

/// The files of the episode table, in the order LeRobot reads them (sorted
/// `meta/episodes/*/*.parquet`).
pub(crate) fn episode_files(root: &Path) -> Result<Vec<PathBuf>, Error> {
    parquet_files(&root.join("meta/episodes"))
}

/// Sorted `dir/*/*.parquet`: what LeRobot loads from `data/` and
/// `meta/episodes/`. Empty when `dir` does not exist. The `._name` files macOS
/// adds beside each file on a USB stick are not among them.
pub(crate) fn parquet_files(dir: &Path) -> Result<Vec<PathBuf>, Error> {
    let mut files = Vec::new();
    if dir.is_dir() {
        for chunk in sorted_dir(dir)? {
            if chunk.is_dir() {
                files.extend(
                    sorted_dir(&chunk)?
                        .into_iter()
                        .filter(|f| f.extension().is_some_and(|e| e == "parquet"))
                        .filter(|f| {
                            f.file_name()
                                .is_some_and(|n| !n.to_string_lossy().starts_with("._"))
                        }),
                );
            }
        }
    }
    Ok(files)
}

fn sorted_dir(dir: &Path) -> Result<Vec<PathBuf>, Error> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)?
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .map(|e| e.path())
        .collect();
    entries.sort();
    Ok(entries)
}

/// The numbers in `.../chunk-003/file-012.parquet`: `(3, 12)`.
pub(crate) fn chunk_and_file(path: &Path) -> Option<(u64, u64)> {
    let number = |name: Option<&std::ffi::OsStr>, prefix: &str| -> Option<u64> {
        name?.to_str()?.strip_prefix(prefix)?.parse().ok()
    };
    Some((
        number(path.parent()?.file_name(), "chunk-")?,
        number(path.file_stem(), "file-")?,
    ))
}

/// `rows` with exactly the columns of `target`, in its order and types. LeRobot
/// takes the column set of the first file and refuses a later file that
/// differs, so rows added to a table must look like the rows already there.
///
/// A column of `target` that `rows` does not have is taken from `inherit` (same
/// number of rows) and is null without one; a column only `rows` has is
/// dropped.
pub(crate) fn conform(
    rows: &RecordBatch,
    target: &SchemaRef,
    inherit: Option<&RecordBatch>,
) -> Result<RecordBatch, Error> {
    let n = rows.num_rows();
    let mut fields = Vec::with_capacity(target.fields().len());
    let mut columns: Vec<ArrayRef> = Vec::with_capacity(target.fields().len());
    for field in target.fields() {
        let have = rows
            .column_by_name(field.name())
            .or_else(|| inherit.and_then(|b| b.column_by_name(field.name())));
        let column = match have {
            Some(c) if c.data_type() == field.data_type() => c.clone(),
            Some(c) => cast(c, field.data_type()).map_err(|e| {
                Error::Format(format!(
                    "column '{}' of the existing table is {:?}, which the new rows cannot be \
                     written as ({e})",
                    field.name(),
                    field.data_type()
                ))
            })?,
            None => new_null_array(field.data_type(), n),
        };
        fields.push(field.as_ref().clone().with_nullable(true));
        columns.push(column);
    }
    let schema = Arc::new(Schema::new_with_metadata(fields, target.metadata().clone()));
    Ok(RecordBatch::try_new_with_options(
        schema,
        columns,
        &RecordBatchOptions::new().with_row_count(Some(n)),
    )?)
}

/// Two batches of the same columns, one after the other.
pub(crate) fn stack(first: &RecordBatch, second: &RecordBatch) -> Result<RecordBatch, Error> {
    let second = conform(second, &first.schema(), None)?;
    let first = conform(first, &first.schema(), None)?;
    Ok(concat_batches(&first.schema(), [&first, &second])?)
}

/// Every number in row `row` of a (nested) list column, in order: `[1, 2]` and
/// LeRobot's image shape `[[[1]], [[2]]]` both give `[1, 2]`. `None` for a null
/// anywhere, or for a column that does not hold numbers.
pub(crate) fn flat_numbers(column: &ArrayRef, row: usize) -> Option<Vec<f64>> {
    fn push(array: &ArrayRef, out: &mut Vec<f64>) -> Option<()> {
        if array.null_count() > 0 {
            return None;
        }
        match array.data_type() {
            DataType::List(_) => {
                let list = array.as_list::<i32>();
                (0..list.len()).try_for_each(|i| push(&list.value(i), out))
            }
            DataType::LargeList(_) => {
                let list = array.as_list::<i64>();
                (0..list.len()).try_for_each(|i| push(&list.value(i), out))
            }
            DataType::FixedSizeList(..) => {
                let list = array.as_fixed_size_list();
                (0..list.len()).try_for_each(|i| push(&list.value(i), out))
            }
            t if t.is_numeric() => {
                let numbers = cast(array, &DataType::Float64).ok()?;
                let numbers: &Float64Array = numbers.as_primitive::<Float64Type>();
                out.extend(numbers.values());
                Some(())
            }
            _ => None,
        }
    }
    let mut out = Vec::new();
    push(&column.slice(row, 1), &mut out)?;
    Some(out)
}

/// A field of a table written here; every column may hold nulls, as in the
/// files LeRobot writes.
pub(crate) fn field(name: &str, data_type: &DataType) -> Field {
    Field::new(name, data_type.clone(), true)
}
