//! [`DatasetReader`] — opens a LeRobotDataset v3.0 from disk, resolving
//! episodes purely from the `meta/episodes` offset columns and honoring the
//! per-dataset `info.json` path template. Reads both this crate's output and
//! datasets produced by lerobot's own tooling (the v2.1→v3.0 converter emits
//! `List<Float32>` vector columns where we write `FixedSizeList<Float32>`;
//! both layouts are handled).

use crate::meta::{Info, format_chunk_file_path};
use crate::table::{episode_files, read_parquet};
use crate::{CODEBASE_VERSION, Error};
use arrow::array::{
    Array, BinaryArray, FixedSizeListArray, Float32Array, Float64Array, Int64Array,
    LargeBinaryArray, LargeListArray, LargeStringArray, ListArray, StringArray, StructArray,
};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};

/// Where one episode's frames of one camera live: a stretch of one mp4, the
/// four `videos/{key}/*` columns of its `meta/episodes` row. LeRobot decodes
/// frame `t` of the episode at `from_timestamp + t` inside that file.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoSpan {
    pub chunk_index: u64,
    pub file_index: u64,
    /// Seconds into the mp4 at which the episode starts.
    pub from_timestamp: f64,
    /// Seconds into the mp4 one frame past the episode's last frame.
    pub to_timestamp: f64,
}

/// One row of `meta/episodes` (the offset columns; per-episode stats columns
/// are present on disk but not surfaced here).
#[derive(Clone, Debug)]
pub struct EpisodeMeta {
    pub episode_index: i64,
    pub tasks: Vec<String>,
    pub length: u64,
    pub data_chunk_index: u64,
    pub data_file_index: u64,
    /// Global frame index of this episode's first frame.
    pub dataset_from_index: i64,
    /// Global frame index one past this episode's last frame.
    pub dataset_to_index: i64,
    /// Per `dtype: "video"` feature, the stretch of mp4 holding this episode.
    /// A video feature whose columns are missing from the episode table has no
    /// entry (the frame data still reads); empty for datasets without videos.
    pub videos: BTreeMap<String, VideoSpan>,
}

/// All frames of one episode, column-major.
#[derive(Clone, Debug)]
pub struct EpisodeData {
    pub episode_index: i64,
    pub tasks: Vec<String>,
    pub timestamps: Vec<f64>,
    pub frame_indices: Vec<i64>,
    pub global_indices: Vec<i64>,
    pub task_indices: Vec<i64>,
    /// `float32` vector features (e.g. `observation.state`, `action`), one
    /// `Vec<f32>` per frame, keyed by feature name.
    pub features: BTreeMap<String, Vec<Vec<f32>>>,
    /// `dtype: "image"` features: the encoded image file bytes (PNG for
    /// lerobot-written and Caliper-written datasets) of each frame, verbatim
    /// from the parquet `struct<bytes, path>` column, keyed by feature name.
    /// Empty map for image-less datasets.
    pub images: BTreeMap<String, Vec<Vec<u8>>>,
}

impl EpisodeData {
    pub fn len(&self) -> usize {
        self.timestamps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.timestamps.is_empty()
    }
}

/// LeRobotDataset v3.0 reader. See the [module docs](self).
pub struct DatasetReader {
    root: PathBuf,
    info: Info,
    episodes: Vec<EpisodeMeta>,
    tasks: Vec<String>,
    /// First global frame index of each data file, by (chunk, file).
    file_start: HashMap<(u64, u64), i64>,
}

impl DatasetReader {
    pub fn open(root: impl AsRef<Path>) -> Result<Self, Error> {
        let root = root.as_ref().to_path_buf();
        let info_path = root.join("meta/info.json");
        let raw = std::fs::read_to_string(&info_path)
            .map_err(|e| Error::Format(format!("cannot read {}: {e}", info_path.display())))?;
        // Version-gate FIRST, on a lenient parse: a v2.x dataset is missing
        // v3.0-only fields, and the typed deserialization would report those
        // (e.g. `missing field data_files_size_in_mb`) instead of the real
        // story — the dataset is an older format generation.
        let version = serde_json::from_str::<serde_json::Value>(&raw)
            .ok()
            .and_then(|v| {
                v.get("codebase_version")
                    .and_then(|c| c.as_str().map(String::from))
            });
        if let Some(v) = &version
            && !v.starts_with("v3.")
        {
            return Err(Error::Format(format!(
                "codebase_version '{v}' is not {CODEBASE_VERSION} (convert v2.x datasets with \
                 lerobot's converter first)"
            )));
        }
        let info: Info = serde_json::from_str(&raw)?;
        if !info.codebase_version.starts_with("v3.") {
            return Err(Error::Format(format!(
                "codebase_version '{}' is not {CODEBASE_VERSION} (convert v2.x datasets with \
                 lerobot's converter first)",
                info.codebase_version
            )));
        }
        let video_keys: Vec<&str> = info
            .features
            .iter()
            .filter(|(_, f)| f.dtype == "video")
            .map(|(name, _)| name.as_str())
            .collect();
        let mut episodes = load_episodes(&root, &video_keys)?;
        episodes.sort_by_key(|e| e.episode_index);
        drop_unfinished(&root, &info, &mut episodes)?;
        // A dataset without episodes may not have a task table yet (LeRobot's
        // `create` and a recorder's first commit both start with info.json).
        let tasks = if info.total_episodes == 0
            && episodes.is_empty()
            && !root.join("meta/tasks.parquet").exists()
        {
            Vec::new()
        } else {
            load_tasks(&root)?
        };
        let mut file_start = HashMap::new();
        for e in &episodes {
            let start = file_start
                .entry((e.data_chunk_index, e.data_file_index))
                .or_insert(e.dataset_from_index);
            *start = e.dataset_from_index.min(*start);
        }
        Ok(Self {
            root,
            info,
            episodes,
            tasks,
            file_start,
        })
    }

    pub fn info(&self) -> &Info {
        &self.info
    }

    /// Dataset root directory this reader was opened on.
    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn fps(&self) -> u32 {
        self.info.fps
    }

    pub fn total_episodes(&self) -> usize {
        self.episodes.len()
    }

    /// Episode metadata rows, sorted by `episode_index`.
    pub fn episodes(&self) -> &[EpisodeMeta] {
        &self.episodes
    }

    /// Task strings ordered by `task_index`.
    pub fn tasks(&self) -> &[String] {
        &self.tasks
    }

    /// Read every frame of episode `idx` (position in [`episodes`](Self::episodes)).
    ///
    /// The episode's rows are located purely from the `meta/episodes` offsets:
    /// its data file comes from `data/chunk_index` + `data/file_index` via the
    /// dataset's own `data_path` template, and the row range inside that file
    /// is `dataset_from_index..dataset_to_index` rebased to the file's first
    /// frame (the minimum `dataset_from_index` among episodes in the file).
    pub fn read_episode(&self, idx: usize) -> Result<EpisodeData, Error> {
        let ep = self
            .episodes
            .get(idx)
            .ok_or_else(|| Error::Format(format!("episode {idx} of {}", self.episodes.len())))?;
        let file_start = self.file_start[&(ep.data_chunk_index, ep.data_file_index)];
        let start = usize::try_from(ep.dataset_from_index - file_start)
            .map_err(|_| Error::Format("negative episode offset".into()))?;
        let end = usize::try_from(ep.dataset_to_index - file_start)
            .map_err(|_| Error::Format("negative episode offset".into()))?;

        let rel = format_chunk_file_path(
            &self.info.data_path,
            ep.data_chunk_index,
            ep.data_file_index,
        )?;
        let path = self.root.join(rel);
        let file = File::open(&path)
            .map_err(|e| Error::Format(format!("cannot open {}: {e}", path.display())))?;
        let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
        // Decode only the row groups the episode lies in: most writers put one
        // episode in each, so a long file is not read from its start.
        let mut groups = Vec::new();
        let mut row_offset = 0usize; // file row at which the first of them starts
        let mut row = 0usize;
        for (i, group) in builder.metadata().row_groups().iter().enumerate() {
            let next = row + usize::try_from(group.num_rows()).unwrap_or(0);
            if row < end && next > start {
                if groups.is_empty() {
                    row_offset = row;
                }
                groups.push(i);
            }
            row = next;
        }
        let reader = builder.with_row_groups(groups).build()?;

        let mut out = EpisodeData {
            episode_index: ep.episode_index,
            tasks: ep.tasks.clone(),
            timestamps: Vec::new(),
            frame_indices: Vec::new(),
            global_indices: Vec::new(),
            task_indices: Vec::new(),
            features: BTreeMap::new(),
            images: BTreeMap::new(),
        };
        let vector_features: Vec<&String> = self
            .info
            .features
            .iter()
            .filter(|(name, f)| f.dtype == "float32" && name.as_str() != "timestamp")
            .map(|(name, _)| name)
            .collect();
        for name in &vector_features {
            out.features.insert((*name).clone(), Vec::new());
        }
        let image_features: Vec<&String> = self
            .info
            .features
            .iter()
            .filter(|(_, f)| f.dtype == "image")
            .map(|(name, _)| name)
            .collect();
        for name in &image_features {
            out.images.insert((*name).clone(), Vec::new());
        }

        for batch in reader {
            let batch = batch?;
            let rows = batch.num_rows();
            let lo = start.max(row_offset);
            let hi = end.min(row_offset + rows);
            if lo < hi {
                let slice = batch.slice(lo - row_offset, hi - lo);
                self.extract_rows(&slice, &vector_features, &image_features, &mut out)?;
            }
            row_offset += rows;
            if row_offset >= end {
                break;
            }
        }
        if out.timestamps.len() != ep.length as usize {
            return Err(Error::Format(format!(
                "episode {}: expected {} frames from offsets, data file yielded {}",
                ep.episode_index,
                ep.length,
                out.timestamps.len()
            )));
        }
        Ok(out)
    }

    fn extract_rows(
        &self,
        batch: &RecordBatch,
        vector_features: &[&String],
        image_features: &[&String],
        out: &mut EpisodeData,
    ) -> Result<(), Error> {
        extract_f64_scalars(
            column(batch, "timestamp")?,
            "timestamp",
            &mut out.timestamps,
        )?;
        for (name, dst) in [
            ("frame_index", &mut out.frame_indices),
            ("index", &mut out.global_indices),
            ("task_index", &mut out.task_indices),
        ] {
            extract_i64_scalars(column(batch, name)?, name, dst)?;
        }
        // Consistency guard: every extracted row must belong to this episode.
        let mut ep_col = Vec::new();
        extract_i64_scalars(
            column(batch, "episode_index")?,
            "episode_index",
            &mut ep_col,
        )?;
        if ep_col.iter().any(|&e| e != out.episode_index) {
            return Err(Error::Format(format!(
                "rows resolved for episode {} carry a different episode_index — \
                 meta/episodes offsets disagree with the data file",
                out.episode_index
            )));
        }
        for name in vector_features {
            let arr = column(batch, name.as_str())?;
            let dst = out.features.get_mut(*name).expect("pre-inserted");
            extract_f32_rows(arr, name, dst)?;
        }
        for name in image_features {
            let arr = column(batch, name.as_str())?;
            let dst = out.images.get_mut(*name).expect("pre-inserted");
            extract_image_rows(arr, name, dst)?;
        }
        Ok(())
    }
}

fn column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a dyn Array, Error> {
    let idx = batch
        .schema()
        .index_of(name)
        .map_err(|_| Error::Format(format!("data file missing column '{name}'")))?;
    Ok(batch.column(idx).as_ref())
}

fn extract_f32_rows(arr: &dyn Array, name: &str, out: &mut Vec<Vec<f32>>) -> Result<(), Error> {
    // Null slots have NO value — `Array::value` on one returns whatever sits
    // in the buffer (typically 0.0), silently fabricating data. Refuse loudly
    // at both levels: null rows here, null elements in `values_of`.
    if arr.null_count() > 0 {
        return Err(Error::Format(format!(
            "column '{name}': {} null rows — a null has no f32 value and would silently \
             decode as a fabricated 0.0",
            arr.null_count()
        )));
    }
    let values_of = |v: arrow::array::ArrayRef| -> Result<Vec<f32>, Error> {
        if v.null_count() > 0 {
            return Err(Error::Format(format!(
                "column '{name}': {} null elements — a null has no f32 value and would \
                 silently decode as a fabricated 0.0",
                v.null_count()
            )));
        }
        if let Some(f) = v.as_any().downcast_ref::<Float32Array>() {
            Ok((0..f.len()).map(|j| f.value(j)).collect())
        } else if let Some(f) = v.as_any().downcast_ref::<Float64Array>() {
            Ok((0..f.len()).map(|j| f.value(j) as f32).collect())
        } else {
            Err(Error::Format(format!(
                "column '{name}': unsupported list element type"
            )))
        }
    };
    if let Some(a) = arr.as_any().downcast_ref::<FixedSizeListArray>() {
        for i in 0..a.len() {
            out.push(values_of(a.value(i))?);
        }
    } else if let Some(a) = arr.as_any().downcast_ref::<ListArray>() {
        for i in 0..a.len() {
            out.push(values_of(a.value(i))?);
        }
    } else if let Some(a) = arr.as_any().downcast_ref::<LargeListArray>() {
        for i in 0..a.len() {
            out.push(values_of(a.value(i))?);
        }
    } else if let Some(a) = arr.as_any().downcast_ref::<Float32Array>() {
        // shape [1] scalar float feature stored as a plain column
        for i in 0..a.len() {
            out.push(vec![a.value(i)]);
        }
    } else {
        return Err(Error::Format(format!(
            "column '{name}': expected a float32 list column, got {:?}",
            arr.data_type()
        )));
    }
    Ok(())
}

/// `dtype: "image"` column: `struct<bytes: binary, path: string>` (the HF
/// `datasets.Image` storage) → the raw encoded bytes of each row. `path` is
/// ignored — lerobot embeds only a basename there.
fn extract_image_rows(arr: &dyn Array, name: &str, out: &mut Vec<Vec<u8>>) -> Result<(), Error> {
    let s = arr.as_any().downcast_ref::<StructArray>().ok_or_else(|| {
        Error::Format(format!(
            "column '{name}': expected a struct<bytes, path> image column, got {:?}",
            arr.data_type()
        ))
    })?;
    let bytes_col = s.column_by_name("bytes").ok_or_else(|| {
        Error::Format(format!(
            "column '{name}': image struct has no 'bytes' field"
        ))
    })?;
    refuse_nulls(arr, name)?;
    // bytes null with only a `path` set = an image stored as a file, which this
    // reader does not resolve; reading it would give an empty image
    refuse_nulls(bytes_col.as_ref(), &format!("{name}.bytes"))?;
    if let Some(b) = bytes_col.as_any().downcast_ref::<BinaryArray>() {
        for i in 0..b.len() {
            out.push(b.value(i).to_vec());
        }
    } else if let Some(b) = bytes_col.as_any().downcast_ref::<LargeBinaryArray>() {
        for i in 0..b.len() {
            out.push(b.value(i).to_vec());
        }
    } else {
        return Err(Error::Format(format!(
            "column '{name}': image 'bytes' field is {:?}, expected binary",
            bytes_col.data_type()
        )));
    }
    Ok(())
}

fn extract_f64_scalars(arr: &dyn Array, name: &str, out: &mut Vec<f64>) -> Result<(), Error> {
    refuse_nulls(arr, name)?;
    if let Some(a) = arr.as_any().downcast_ref::<Float32Array>() {
        out.extend((0..a.len()).map(|i| f64::from(a.value(i))));
    } else if let Some(a) = arr.as_any().downcast_ref::<Float64Array>() {
        out.extend((0..a.len()).map(|i| a.value(i)));
    } else {
        return Err(Error::Format(format!(
            "column '{name}': expected float, got {:?}",
            arr.data_type()
        )));
    }
    Ok(())
}

fn extract_i64_scalars(arr: &dyn Array, name: &str, out: &mut Vec<i64>) -> Result<(), Error> {
    let a = arr.as_any().downcast_ref::<Int64Array>().ok_or_else(|| {
        Error::Format(format!(
            "column '{name}': expected int64, got {:?}",
            arr.data_type()
        ))
    })?;
    refuse_nulls(a, name)?;
    out.extend((0..a.len()).map(|i| a.value(i)));
    Ok(())
}

fn extract_strings(arr: &dyn Array, i: usize) -> Result<Vec<String>, Error> {
    if arr.is_null(i) {
        return Err(Error::Format(format!("'tasks': row {i} is null")));
    }
    let list_values = |v: arrow::array::ArrayRef| -> Result<Vec<String>, Error> {
        refuse_nulls(v.as_ref(), "tasks")?;
        if let Some(s) = v.as_any().downcast_ref::<StringArray>() {
            Ok((0..s.len()).map(|j| s.value(j).to_string()).collect())
        } else if let Some(s) = v.as_any().downcast_ref::<LargeStringArray>() {
            Ok((0..s.len()).map(|j| s.value(j).to_string()).collect())
        } else {
            Err(Error::Format("'tasks' list has non-string elements".into()))
        }
    };
    if let Some(a) = arr.as_any().downcast_ref::<ListArray>() {
        list_values(a.value(i))
    } else if let Some(a) = arr.as_any().downcast_ref::<LargeListArray>() {
        list_values(a.value(i))
    } else if let Some(a) = arr.as_any().downcast_ref::<StringArray>() {
        Ok(vec![a.value(i).to_string()])
    } else if let Some(a) = arr.as_any().downcast_ref::<LargeStringArray>() {
        Ok(vec![a.value(i).to_string()])
    } else {
        Err(Error::Format(format!(
            "'tasks': unsupported type {:?}",
            arr.data_type()
        )))
    }
}

/// Take out the episodes a commit did not finish. The writer puts the episode
/// table in place before the frames it names (see `writer::publish_all`), so a
/// kill between the two leaves rows for a data file that is not there yet.
/// Only rows past `info.json`'s count qualify, which is written last: a data
/// file missing from under a finished episode stays an error when it is read.
fn drop_unfinished(root: &Path, info: &Info, episodes: &mut Vec<EpisodeMeta>) -> Result<(), Error> {
    while let Some(last) = episodes.last() {
        let counted = u64::try_from(last.episode_index).is_ok_and(|i| i < info.total_episodes);
        let data =
            format_chunk_file_path(&info.data_path, last.data_chunk_index, last.data_file_index)?;
        if counted || root.join(data).is_file() {
            break;
        }
        episodes.pop();
    }
    Ok(())
}

/// Read the whole episode table and pull the offset columns.
fn load_episodes(root: &Path, video_keys: &[&str]) -> Result<Vec<EpisodeMeta>, Error> {
    let mut episodes = Vec::new();
    for path in episode_files(root)? {
        let batch = read_parquet(&path)?;
        let get = |name: &str| -> Result<Vec<i64>, Error> {
            let idx = batch
                .schema()
                .index_of(name)
                .map_err(|_| Error::Format(format!("meta/episodes missing column '{name}'")))?;
            let mut v = Vec::new();
            extract_i64_scalars(batch.column(idx).as_ref(), name, &mut v)?;
            Ok(v)
        };
        let episode_index = get("episode_index")?;
        let chunk_index = get("data/chunk_index")?;
        let file_index = get("data/file_index")?;
        let from_index = get("dataset_from_index")?;
        let to_index = get("dataset_to_index")?;
        let length = get("length")?;
        let tasks_idx = batch
            .schema()
            .index_of("tasks")
            .map_err(|_| Error::Format("meta/episodes missing column 'tasks'".into()))?;
        let mut spans: Vec<(&str, Vec<VideoSpan>)> = Vec::new();
        for key in video_keys {
            if let Some(v) = video_spans(&batch, key)? {
                spans.push((key, v));
            }
        }
        for i in 0..batch.num_rows() {
            episodes.push(EpisodeMeta {
                videos: spans
                    .iter()
                    .map(|(key, v)| (key.to_string(), v[i]))
                    .collect(),
                episode_index: episode_index[i],
                tasks: extract_strings(batch.column(tasks_idx).as_ref(), i)?,
                length: u64::try_from(length[i])
                    .map_err(|_| Error::Format("negative episode length".into()))?,
                data_chunk_index: u64::try_from(chunk_index[i])
                    .map_err(|_| Error::Format("negative chunk index".into()))?,
                data_file_index: u64::try_from(file_index[i])
                    .map_err(|_| Error::Format("negative file index".into()))?,
                dataset_from_index: from_index[i],
                dataset_to_index: to_index[i],
            });
        }
    }
    Ok(episodes)
}

/// The four `videos/{key}/*` columns of an episode table as one span per row;
/// `None` when the table does not have them all.
fn video_spans(batch: &RecordBatch, key: &str) -> Result<Option<Vec<VideoSpan>>, Error> {
    let col = |suffix: &str| batch.column_by_name(&format!("videos/{key}/{suffix}"));
    let (Some(chunk), Some(file), Some(from), Some(to)) = (
        col("chunk_index"),
        col("file_index"),
        col("from_timestamp"),
        col("to_timestamp"),
    ) else {
        return Ok(None);
    };
    let index = |arr: &dyn Array, suffix: &str| -> Result<Vec<u64>, Error> {
        let name = format!("videos/{key}/{suffix}");
        let mut v = Vec::new();
        extract_i64_scalars(arr, &name, &mut v)?;
        v.into_iter()
            .map(|x| u64::try_from(x).map_err(|_| Error::Format(format!("negative {name}"))))
            .collect()
    };
    let chunk = index(chunk.as_ref(), "chunk_index")?;
    let file = index(file.as_ref(), "file_index")?;
    let seconds = |arr: &dyn Array, suffix: &str| -> Result<Vec<f64>, Error> {
        let mut v = Vec::new();
        extract_f64_scalars(arr, &format!("videos/{key}/{suffix}"), &mut v)?;
        Ok(v)
    };
    let from = seconds(from.as_ref(), "from_timestamp")?;
    let to = seconds(to.as_ref(), "to_timestamp")?;
    Ok(Some(
        (0..batch.num_rows())
            .map(|i| VideoSpan {
                chunk_index: chunk[i],
                file_index: file[i],
                from_timestamp: from[i],
                to_timestamp: to[i],
            })
            .collect(),
    ))
}

/// Read `meta/tasks.parquet` → task strings ordered by `task_index`. The task
/// string lives in the pandas index column (usually `__index_level_0__`); we
/// take the first string-typed column that is not `task_index`.
fn load_tasks(root: &Path) -> Result<Vec<String>, Error> {
    let path = root.join("meta/tasks.parquet");
    let file = File::open(&path)
        .map_err(|e| Error::Format(format!("cannot open {}: {e}", path.display())))?;
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)?.build()?;
    let mut pairs: Vec<(i64, String)> = Vec::new();
    for batch in reader {
        let batch = batch?;
        let ti = batch
            .schema()
            .index_of("task_index")
            .map_err(|_| Error::Format("tasks.parquet missing 'task_index'".into()))?;
        let mut indices = Vec::new();
        extract_i64_scalars(batch.column(ti).as_ref(), "task_index", &mut indices)?;
        let string_col = (0..batch.num_columns())
            .find(|&c| {
                c != ti
                    && (batch.column(c).as_any().is::<StringArray>()
                        || batch.column(c).as_any().is::<LargeStringArray>())
            })
            .ok_or_else(|| Error::Format("tasks.parquet has no task string column".into()))?;
        for (i, &task_index) in indices.iter().enumerate() {
            let task = extract_strings(batch.column(string_col).as_ref(), i)?
                .pop()
                .unwrap_or_default();
            pairs.push((task_index, task));
        }
    }
    pairs.sort_by_key(|(i, _)| *i);
    // Callers index the returned list by `task_index`, so the ids must be
    // exactly 0..n. A gap or a repeat would shift every later task onto the
    // wrong frames: refuse rather than mislabel.
    for (k, (ti, _)) in pairs.iter().enumerate() {
        if *ti != k as i64 {
            return Err(Error::Format(format!(
                "tasks.parquet: task_index values must be 0..{} with no gaps or repeats; \
                 position {k} holds {ti}",
                pairs.len()
            )));
        }
    }
    Ok(pairs.into_iter().map(|(_, t)| t).collect())
}

/// A null slot has no value: `Array::value` on one returns whatever sits in
/// the buffer (0, an empty string, an empty image), fabricating data.
fn refuse_nulls(arr: &dyn Array, name: &str) -> Result<(), Error> {
    if arr.null_count() > 0 {
        return Err(Error::Format(format!(
            "column '{name}': {} null values — a null has no value and would silently \
             decode as a fabricated one",
            arr.null_count()
        )));
    }
    Ok(())
}
