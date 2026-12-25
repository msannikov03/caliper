//! Going on with a dataset that is already there: is it the same kind of
//! recording, and what of it does the writer have to know.

use super::{
    DatasetSpec, DatasetWriter, FeatureKind, FeatureSpec, ImageFrame, Prior, RESERVED_FEATURES,
    VideoTotal, decode_png_stats, flat_json_numbers, fold_image_stats, read_json_object, validate,
};
use crate::fsops;
use crate::lock::Lock;
use crate::meta::{
    DEFAULT_EPISODES_PATH, FeatureInfo, format_chunk_file_path, format_video_path, next_chunk_file,
};
use crate::reader::{DatasetReader, EpisodeData};
use crate::stats::{FeatureStats, Quantile, aggregate_quantiles};
use crate::table::{chunk_and_file, episode_files, flat_numbers, parquet_files, read_parquet};
use crate::{CODEBASE_VERSION, Error};
use arrow::array::{Array, AsArray, Int64Array, UInt32Array};
use arrow::compute::take_record_batch;
use arrow::datatypes::{DataType, Int64Type, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ffi::OsString;
use std::fs::{self, File};
use std::path::{Path, PathBuf};

impl DatasetWriter {
    /// Open the dataset at `root` and go on writing episodes after its last
    /// one. It must already hold what `spec` describes: a different fps, robot
    /// type, feature set, feature kind, size, element names, video codec or
    /// pixel format is refused, with every difference named and both values
    /// given. (`chunks_size` and `data_files_size_in_mb` are not compared: the
    /// dataset's own are used.)
    ///
    /// Works on datasets written by this crate and by LeRobot. Nothing already
    /// recorded is rewritten: new frames go to a new data file, new episode
    /// rows to a new `meta/episodes` file (as LeRobot does when it resumes),
    /// and the caller puts new videos where
    /// [`next_video_file`](Self::next_video_file) says. Keys of `info.json`
    /// and files under `meta/` this crate does not know stay. Until the first
    /// episode is saved the folder is left exactly as it was found.
    ///
    /// One thing it does finish: a run killed after its last episode was in
    /// place and before `meta/` said so. Readers of this crate count such an
    /// episode, LeRobot does not. `meta/stats.json` and `meta/info.json` are
    /// brought up to date, and it and they are on the disk when this returns.
    ///
    /// Data files and mp4s a killed run left behind stay where they are and
    /// their file numbers are not used again; see
    /// [`set_aside_orphans`](Self::set_aside_orphans) for the one kind LeRobot
    /// trips over.
    ///
    /// While something else records into the dataset or edits it, this is
    /// [`Error::Busy`]; it holds the dataset the same way itself, see
    /// [`create`](Self::create).
    pub fn append(root: impl AsRef<Path>, spec: DatasetSpec) -> Result<Self, Error> {
        validate(&spec, false)?;
        let root = root.as_ref().to_path_buf();
        if !root.is_dir() {
            return Err(Error::Format(format!("there is no {}", root.display())));
        }
        let lock = Lock::take(&root)?; // before anything is read
        let reader = DatasetReader::open(&root)?;
        let info_json = read_json_object(&root.join("meta/info.json"))?;
        let differences = differences(&spec, &reader, &info_json);
        if !differences.is_empty() {
            return Err(Error::State(format!(
                "cannot add episodes to {}: it does not hold what is being recorded\n  - {}\n\
                 Record with the settings of the dataset, or into a new one",
                root.display(),
                differences.join("\n  - ")
            )));
        }
        check_numbering(&reader)?;
        check_templates(&reader)?;

        let info = reader.info();
        let spec = DatasetSpec {
            chunks_size: info.chunks_size,
            data_files_size_in_mb: info.data_files_size_in_mb,
            ..spec
        };
        validate(&spec, false)?;
        let table = EpisodeTable::load(&root, &reader)?;
        let prior = load_prior(&reader, &spec, &table)?;
        let video_totals = load_video_totals(&prior, &spec, &table, &reader)?;

        let last_data = reader
            .episodes()
            .iter()
            .map(|e| (e.data_chunk_index, e.data_file_index))
            .max();
        let episode_file = table.next_file(info.chunks_size)?;
        let mut writer = Self::start(root, spec, prior, Some(lock));
        (writer.next_chunk, writer.next_file) = last_data.map_or((0, 0), |(chunk, file)| {
            next_chunk_file(chunk, file, info.chunks_size)
        });
        writer.episode_file = episode_file;
        writer.data_path = info.data_path.clone();
        if let Some(template) = &info.video_path {
            writer.video_path = template.clone();
        }
        writer.tasks = reader.tasks().to_vec();
        writer.tasks_on_disk = writer
            .prior
            .task_table
            .is_some()
            .then_some(writer.tasks.len());
        writer.video_totals = video_totals;
        writer.published = Some(info.total_episodes);
        if (info.total_episodes as usize) < reader.total_episodes() {
            writer.finish_interrupted(&reader).map_err(|e| {
                Error::Format(format!(
                    "the last recording into {} was cut off before its end was noted, and this \
                     could not be done now: {e}",
                    writer.root.display()
                ))
            })?;
        }
        Ok(writer)
    }

    /// `info.json` counts fewer episodes than are there: do what the commit
    /// that was cut off still had to do, whether or not this writer will save
    /// anything.
    fn finish_interrupted(&mut self, reader: &DatasetReader) -> Result<(), Error> {
        let counted = reader.info().total_episodes as usize;
        let mut files = Vec::new();
        for (i, e) in reader.episodes().iter().enumerate().skip(counted) {
            // It is about to be vouched for.
            reader
                .read_episode(i)
                .map_err(|e| Error::Format(format!("episode {i} does not read: {e}")))?;
            let (chunk, file) = (e.data_chunk_index, e.data_file_index);
            files.push(
                self.root
                    .join(format_chunk_file_path(&self.data_path, chunk, file)?),
            );
            files.extend(self.video_files(&e.videos)?);
        }
        files.extend(episode_files(&self.root)?);
        files.push(self.root.join("meta/tasks.parquet"));
        for path in files.iter().filter(|p| p.is_file()) {
            self.sync_path(path)?;
        }
        let chosen = std::mem::replace(&mut self.commit_every_episode, true);
        let done = self
            .stage_counts()
            .and_then(|(stats, info)| self.publish_counts(&stats, &info));
        self.commit_every_episode = chosen;
        done
    }

    /// The first free `(chunk_index, file_index)` for a new mp4 of the video
    /// feature `key`: after every file an episode points at, and skipping any
    /// number a file on disk already carries (finished, `.partial`, or left by
    /// a killed run). Write the mp4 there, then
    /// [`register_episode_video`](Self::register_episode_video) it.
    pub fn next_video_file(&self, key: &str) -> Result<(u64, u64), Error> {
        if !self.video_feature_names().contains(&key) {
            return Err(Error::State(format!("'{key}' is not a video feature")));
        }
        let last = self
            .pending_videos
            .get(key)
            .or_else(|| self.episodes.last().and_then(|e| e.videos.get(key)))
            .map(|v| (v.chunk_index, v.file_index))
            .or_else(|| self.prior.last_video.get(key).copied());
        let mut next = last.map_or((0, 0), |(chunk, file)| {
            next_chunk_file(chunk, file, self.spec.chunks_size)
        });
        loop {
            let rel = format_video_path(&self.video_path, key, next.0, next.1)?;
            if !is_taken(&self.root.join(rel))? {
                return Ok(next);
            }
            next = next_chunk_file(next.0, next.1, self.spec.chunks_size);
        }
    }

    /// Rename every parquet file under `data/` that no episode points at to
    /// `<name>.orphan`, and return the new paths. Nothing is deleted.
    ///
    /// Such a file is what a recorder that puts its frames in place before its
    /// episode table (this crate up to 0.5, LeRobot) leaves behind when it is
    /// killed between the two. This crate ignores it, but LeRobot loads every
    /// `data/*/*.parquet` and takes frames by position, so once episodes are
    /// recorded after an orphan it hands out wrong frames without an error. A
    /// recorder that resumes should call this right after
    /// [`append`](Self::append).
    pub fn set_aside_orphans(&mut self) -> Result<Vec<PathBuf>, Error> {
        let mut used = self.prior.data_files.clone();
        for e in &self.episodes {
            used.insert((e.chunk_index, e.file_index));
        }
        let used = used
            .into_iter()
            .map(|(chunk, file)| {
                let rel = format_chunk_file_path(&self.data_path, chunk, file)?;
                Ok(self.root.join(rel))
            })
            .collect::<Result<HashSet<PathBuf>, Error>>()?;
        let mut moved = Vec::new();
        for path in parquet_files(&self.root.join("data"))? {
            if used.contains(&path) {
                continue;
            }
            let dir = fsops::parent(&path);
            let target = dir.join(orphan_name(&path, &[dir]));
            fsops::rename(&path, &target)?;
            fsops::sync_dir(dir)?;
            moved.push(target);
        }
        Ok(moved)
    }

    /// Move `next_chunk`/`next_file` past every number a file in `data/`
    /// carries, whatever its state.
    pub(super) fn skip_taken_data_files(&mut self) -> Result<(), Error> {
        loop {
            let rel = format_chunk_file_path(&self.data_path, self.next_chunk, self.next_file)?;
            if !is_taken(&self.root.join(rel))? {
                return Ok(());
            }
            (self.next_chunk, self.next_file) =
                next_chunk_file(self.next_chunk, self.next_file, self.spec.chunks_size);
        }
    }
}

/// What a data file that no episode points at is called, so that LeRobot does
/// not load it: `<name>.orphan`, or a number after that where one of `dirs`
/// has it already.
pub(crate) fn orphan_name(path: &Path, dirs: &[&Path]) -> OsString {
    let mut name = path.file_name().unwrap_or_default().to_os_string();
    name.push(".orphan");
    fsops::free_name(&name, dirs)
}

/// True if `path`, or a file named after it (`file-003.parquet.partial`,
/// `file-003.mp4.orphan`, …), is there.
fn is_taken(path: &Path) -> Result<bool, Error> {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return Ok(true);
    };
    let entries = match fs::read_dir(fsops::parent(path)) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(e.into()),
    };
    for entry in entries {
        let name = entry?.file_name();
        let rest = name.to_string_lossy();
        if rest.strip_prefix(stem).is_some_and(|r| r.starts_with('.')) {
            return Ok(true);
        }
    }
    Ok(false)
}

// ===== is it the same kind of recording? =====

/// Every way the dataset is not what `spec` describes, one line each with both
/// values.
fn differences(
    spec: &DatasetSpec,
    reader: &DatasetReader,
    info_json: &Map<String, Value>,
) -> Vec<String> {
    let info = reader.info();
    let mut out = Vec::new();
    if info.codebase_version != CODEBASE_VERSION {
        out.push(format!(
            "format version: the dataset is {}, this writes {CODEBASE_VERSION}",
            info.codebase_version
        ));
    }
    if let Some(format) = info_json.get("storage_format").and_then(Value::as_str)
        && format != "lerobot"
    {
        out.push(format!(
            "storage format: the dataset uses '{format}', this writes parquet files"
        ));
    }
    if info.fps != spec.fps {
        out.push(format!(
            "fps: the dataset has {}, the recording {}",
            info.fps, spec.fps
        ));
    }
    let robot = info.robot_type.as_deref().unwrap_or("");
    if robot != spec.robot_type {
        let show = |s: &str| {
            if s.is_empty() {
                "none".to_string()
            } else {
                format!("'{s}'")
            }
        };
        out.push(format!(
            "robot type: the dataset has {}, the recording {}",
            show(robot),
            show(&spec.robot_type)
        ));
    }
    for (name, f) in &info.features {
        if !RESERVED_FEATURES.contains(&name.as_str())
            && !spec.features.iter().any(|s| s.name == *name)
        {
            out.push(format!(
                "feature '{name}': the dataset has it ({}), the recording does not",
                describe_info(f)
            ));
        }
    }
    for s in &spec.features {
        match info.features.get(&s.name) {
            None => out.push(format!(
                "feature '{}': the recording has it ({}), the dataset does not",
                s.name,
                describe_spec(&s.kind)
            )),
            Some(f) => feature_differences(s, f, &mut out),
        }
    }
    out
}

fn feature_differences(spec: &FeatureSpec, info: &FeatureInfo, out: &mut Vec<String>) {
    let name = &spec.name;
    let mut differ = |what: &str, dataset: String, recording: String| {
        out.push(format!(
            "feature '{name}': {what} is {dataset} in the dataset, {recording} in the recording"
        ));
    };
    let (dtype, shape) = match &spec.kind {
        FeatureKind::Vector { dim, .. } => ("float32", vec![*dim as u64]),
        FeatureKind::Image {
            height,
            width,
            channels,
        } => (
            "image",
            vec![*height as u64, *width as u64, *channels as u64],
        ),
        FeatureKind::Video {
            height,
            width,
            channels,
            ..
        } => (
            "video",
            vec![*height as u64, *width as u64, *channels as u64],
        ),
    };
    if info.dtype != dtype {
        differ("the kind", describe_info(info), describe_spec(&spec.kind));
        return; // nothing below means the same for two kinds
    }
    let found = height_width_channels(info);
    if found != shape {
        differ("the size", show_shape(&found), show_shape(&shape));
    }
    match &spec.kind {
        FeatureKind::Vector { names, .. } => {
            let recorded = names.clone().unwrap_or_default();
            let found = element_names(&info.names);
            if found.as_ref() != Some(&recorded) {
                let show = |names: &[String]| {
                    if names.is_empty() {
                        "not given".to_string()
                    } else {
                        format!("[{}]", names.join(", "))
                    }
                };
                differ(
                    "the list of names",
                    found.map_or_else(|| info.names.to_string(), |n| show(&n)),
                    show(&recorded),
                );
            }
        }
        FeatureKind::Image { .. } => {}
        FeatureKind::Video { codec, pix_fmt, .. } => {
            for (key, recorded) in [("codec", codec), ("pix_fmt", pix_fmt)] {
                // LeRobot fills this in from the first mp4; a dataset without
                // it says nothing about its videos to compare with.
                if let Some(found) = video_fact(info, key).and_then(Value::as_str)
                    && found != recorded
                {
                    let what = if key == "codec" {
                        "the video codec"
                    } else {
                        "the video pixel format"
                    };
                    differ(what, format!("'{found}'"), format!("'{recorded}'"));
                }
            }
            if video_fact(info, "is_depth_map").and_then(Value::as_bool) == Some(true) {
                differ("the video", "a depth map".into(), "a colour picture".into());
            }
        }
    }
}

/// `video.codec` and the like, from where LeRobot versions have put it.
pub(crate) fn video_fact<'a>(info: &'a FeatureInfo, key: &str) -> Option<&'a Value> {
    let facts = info.info.as_ref()?;
    facts
        .get(format!("video.{key}"))
        .or_else(|| facts.get(key))
        .filter(|v| !v.is_null())
}

/// The shape of a camera feature as (height, width, channels), whichever way
/// round the dataset lists it; any other shape as it is.
pub(crate) fn height_width_channels(info: &FeatureInfo) -> Vec<u64> {
    let channels_first = info
        .names
        .get(0)
        .and_then(Value::as_str)
        .is_some_and(|n| n.starts_with("channel"));
    match info.shape[..] {
        [c, h, w] if channels_first => vec![h, w, c],
        _ => info.shape.clone(),
    }
}

/// The names of a vector's elements: a list, or LeRobot's `{"motors": [...]}`;
/// none given is an empty list. `None` for anything else.
pub(crate) fn element_names(names: &Value) -> Option<Vec<String>> {
    let strings = |list: &Vec<Value>| {
        list.iter()
            .map(|v| v.as_str().map(String::from))
            .collect::<Option<Vec<_>>>()
    };
    match names {
        Value::Null => Some(Vec::new()),
        Value::Array(list) => strings(list),
        Value::Object(map) if map.len() == 1 => map.values().next()?.as_array().and_then(strings),
        _ => None,
    }
}

fn show_shape(shape: &[u64]) -> String {
    let parts: Vec<String> = shape.iter().map(u64::to_string).collect();
    parts.join("x")
}

fn describe_info(f: &FeatureInfo) -> String {
    format!("{} {}", f.dtype, show_shape(&height_width_channels(f)))
}

fn describe_spec(kind: &FeatureKind) -> String {
    match kind {
        FeatureKind::Vector { dim, .. } => format!("float32 {dim}"),
        FeatureKind::Image {
            height,
            width,
            channels,
        } => format!("image {height}x{width}x{channels}"),
        FeatureKind::Video {
            height,
            width,
            channels,
            ..
        } => format!("video {height}x{width}x{channels}"),
    }
}

/// New episodes are numbered after the old ones, so those must be numbered
/// 0, 1, 2, … with their frames end to end, and all be there.
fn check_numbering(reader: &DatasetReader) -> Result<(), Error> {
    let counted = reader.info().total_episodes;
    let listed = reader.total_episodes();
    if (listed as u64) < counted {
        return Err(Error::Format(format!(
            "info.json counts {counted} episodes but meta/episodes lists {listed}: the dataset \
             is incomplete, so new episodes cannot be numbered after its last"
        )));
    }
    let mut next_frame = 0;
    for (i, e) in reader.episodes().iter().enumerate() {
        if e.episode_index != i as i64
            || e.dataset_from_index != next_frame
            || e.dataset_to_index - e.dataset_from_index != e.length as i64
        {
            return Err(Error::Format(format!(
                "meta/episodes row {i} is episode {} with frames {}..{} (length {}), expected \
                 episode {i} starting at frame {next_frame}: new episodes cannot be numbered \
                 after a table with gaps",
                e.episode_index, e.dataset_from_index, e.dataset_to_index, e.length
            )));
        }
        next_frame = e.dataset_to_index;
        for (name, f) in &reader.info().features {
            if f.dtype == "video" && !e.videos.contains_key(name) {
                return Err(Error::Format(format!(
                    "episode {i} does not say where its '{name}' video is (no videos/{name}/* \
                     columns in meta/episodes)"
                )));
            }
        }
    }
    Ok(())
}

/// New files are numbered after the ones that are there, so the paths in
/// `info.json` must be different for different numbers, and for each camera.
fn check_templates(reader: &DatasetReader) -> Result<(), Error> {
    const NUMBERS: [(u64, u64); 3] = [(0, 0), (0, 1), (1, 0)];
    let info = reader.info();
    let check = |key: &str, template: &str, paths: Vec<String>| {
        let different: BTreeSet<&String> = paths.iter().collect();
        if different.len() == paths.len() {
            return Ok(());
        }
        Err(Error::Format(format!(
            "info.json's {key} is '{template}', which names the same file for different chunk and \
             file numbers or cameras, so there is no place for new episodes"
        )))
    };
    let data = NUMBERS
        .iter()
        .map(|&(chunk, file)| format_chunk_file_path(&info.data_path, chunk, file))
        .collect::<Result<_, _>>()?;
    check("data_path", &info.data_path, data)?;
    let cameras = || info.features.iter().filter(|(_, f)| f.dtype == "video");
    if let Some(template) = &info.video_path {
        let videos = cameras()
            .flat_map(|(name, _)| NUMBERS.map(|(chunk, file)| (name, chunk, file)))
            .map(|(name, chunk, file)| format_video_path(template, name, chunk, file))
            .collect::<Result<_, _>>()?;
        check("video_path", template, videos)?;
    }
    Ok(())
}

// ===== what the writer has to know of it =====

/// `meta/episodes`, file by file, without the rows of an unfinished commit.
pub(crate) struct EpisodeTable {
    /// Each file with its finished rows, in LeRobot's order.
    files: Vec<(PathBuf, RecordBatch)>,
    /// The file (of the above) that also holds unfinished rows.
    unfinished: Option<usize>,
}

impl EpisodeTable {
    pub(crate) fn load(root: &Path, reader: &DatasetReader) -> Result<Self, Error> {
        let n = reader.total_episodes() as i64;
        let mut files = Vec::new();
        let mut unfinished = None;
        for path in episode_files(root)? {
            let rows = read_parquet(&path)?;
            let index = episode_index(&rows)?;
            let keep: UInt32Array = (0..rows.num_rows() as u32)
                .filter(|&i| index.value(i as usize) < n)
                .collect();
            if keep.len() < rows.num_rows() {
                if unfinished.is_some() {
                    return Err(Error::Format(format!(
                        "{}: episodes from {n} on have no frames, in more than one file of \
                         meta/episodes; this is not what an interrupted recording leaves",
                        path.display()
                    )));
                }
                unfinished = Some(files.len());
            }
            let rows = take_record_batch(&rows, &keep)?;
            files.push((path, rows));
        }
        Ok(Self { files, unfinished })
    }

    /// Columns every file of the table must have; `None` while it has no rows
    /// to agree with.
    pub(super) fn schema(&self) -> Option<arrow::datatypes::SchemaRef> {
        self.files
            .iter()
            .find(|(_, rows)| rows.num_rows() > 0)
            .map(|(_, rows)| rows.schema())
    }

    /// Where the rows of the new episodes go: a file of their own, except
    /// after a kill inside a commit. The rows that commit left without frames
    /// are then in the way of the new ones, so the new ones replace them in
    /// the same file.
    fn next_file(&self, chunks_size: u64) -> Result<(u64, u64), Error> {
        let mut last = None;
        for (path, _) in &self.files {
            let at = chunk_and_file(path).ok_or_else(|| {
                Error::Format(format!(
                    "{} is not named chunk-NNN/file-NNN.parquet, so the next file cannot be \
                     numbered after it",
                    path.display()
                ))
            })?;
            last = last.max(Some(at));
        }
        if let Some(i) = self.unfinished {
            return Ok(chunk_and_file(&self.files[i].0).expect("checked above"));
        }
        let mut next = last.map_or((0, 0), |(c, f)| next_chunk_file(c, f, chunks_size));
        // A staged file a killed run left there keeps its number.
        if let Some((path, _)) = self.files.first() {
            let root = path.ancestors().nth(4).unwrap_or(path);
            while is_taken(&root.join(format_chunk_file_path(
                DEFAULT_EPISODES_PATH,
                next.0,
                next.1,
            )?))? {
                next = next_chunk_file(next.0, next.1, chunks_size);
            }
        }
        Ok(next)
    }

    /// The numbers of column `name` for every episode, in episode order;
    /// `None` where there are none.
    fn cells(&self, name: &str) -> Vec<Option<Vec<f64>>> {
        let mut out = BTreeMap::new();
        for (_, rows) in &self.files {
            let Ok(index) = episode_index(rows) else {
                continue; // `load` has seen to it that there is one
            };
            let column = rows.column_by_name(name);
            for i in 0..rows.num_rows() {
                out.insert(index.value(i), column.and_then(|c| flat_numbers(c, i)));
            }
        }
        out.into_values().collect()
    }

    /// The numbers of column `name` for every episode, in episode order.
    /// `None` when one of them is not there.
    fn numbers(&self, name: &str) -> Option<Vec<Vec<f64>>> {
        self.cells(name).into_iter().collect()
    }

    /// The `stats/{feature}/*` columns, one entry per episode; `None` unless
    /// every episode has all five.
    fn stats(&self, feature: &str) -> Option<Vec<FeatureStats>> {
        let all: Vec<FeatureStats> = self
            .stats_by_episode(feature)
            .into_iter()
            .collect::<Option<_>>()?;
        (!all.is_empty()).then_some(all)
    }

    /// The `stats/{feature}/*` columns, one entry per episode; `None` where
    /// one of the five is missing or makes no sense.
    pub(crate) fn stats_by_episode(&self, feature: &str) -> Vec<Option<FeatureStats>> {
        let get = |stat: &str| self.cells(&format!("stats/{feature}/{stat}"));
        let (min, max, mean, std, count) = (
            get("min"),
            get("max"),
            get("mean"),
            get("std"),
            get("count"),
        );
        let columns = min.into_iter().zip(max).zip(mean).zip(std).zip(count);
        let one = |((((min, max), mean), std), count)| {
            let (min, max, mean, std, count): (Vec<f64>, _, _, _, Vec<f64>) =
                (min?, max?, mean?, std?, count?);
            let width = min.len();
            let odd = |v: &Vec<f64>| v.len() != width;
            if width == 0
                || [&max, &mean, &std].into_iter().any(odd)
                || count.is_empty()
                || count.iter().any(|&c| c < 1.0)
            {
                return None;
            }
            Some(FeatureStats {
                min,
                max,
                mean,
                std,
                count: count.into_iter().map(|c| c as u64).collect(),
            })
        };
        columns.map(one).collect()
    }

    /// One quantile of `feature` over the episodes `which`, if all have it.
    pub(crate) fn quantile(
        &self,
        feature: &str,
        q: &Quantile,
        which: &[usize],
    ) -> Option<Vec<f64>> {
        let cells = self.cells(&format!("stats/{feature}/{}", q.key));
        let parts: Vec<Vec<f64>> = which
            .iter()
            .map(|&e| cells.get(e)?.clone())
            .collect::<Option<_>>()?;
        aggregate_quantiles(q, &parts)
    }

    /// All rows as one table in episode order, for an edit to take columns
    /// from.
    pub(super) fn rows(&self) -> Result<RecordBatch, Error> {
        let mut all: Option<RecordBatch> = None;
        for (_, rows) in &self.files {
            if rows.num_rows() == 0 {
                continue;
            }
            all = Some(match all {
                None => rows.clone(),
                Some(sofar) => crate::table::stack(&sofar, rows)?,
            });
        }
        let all = all.ok_or_else(|| Error::Format("meta/episodes lists no episodes".into()))?;
        let index = episode_index(&all)?;
        let mut order: Vec<u32> = (0..all.num_rows() as u32).collect();
        order.sort_by_key(|&i| index.value(i as usize));
        Ok(take_record_batch(&all, &UInt32Array::from(order))?)
    }
}

fn episode_index(rows: &RecordBatch) -> Result<Int64Array, Error> {
    rows.column_by_name("episode_index")
        .and_then(|c| c.as_primitive_opt::<Int64Type>())
        .filter(|c| c.null_count() == 0)
        .cloned()
        .ok_or_else(|| Error::Format("meta/episodes has no usable 'episode_index' column".into()))
}

/// The column of a task table that holds the task strings.
pub(super) fn task_column(rows: &RecordBatch) -> Result<usize, Error> {
    rows.schema()
        .fields()
        .iter()
        .position(|f| {
            f.name() != "task_index"
                && matches!(
                    f.data_type(),
                    DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                )
        })
        .ok_or_else(|| Error::Format("meta/tasks.parquet has no column of task strings".into()))
}

/// The quantiles the dataset carries, in its stats or its episode table.
pub(super) fn known_quantiles(
    stats_json: &Map<String, Value>,
    schema: Option<&Schema>,
) -> Vec<Quantile> {
    let in_stats = stats_json
        .values()
        .filter_map(Value::as_object)
        .flat_map(|entry| entry.keys().map(String::as_str));
    let in_table = schema
        .into_iter()
        .flat_map(|s| s.fields())
        .filter_map(|f| f.name().strip_prefix("stats/")?.rsplit('/').next());
    let keys: BTreeSet<&str> = in_stats.chain(in_table).collect();
    keys.into_iter().filter_map(Quantile::parse).collect()
}

pub(super) fn read_stats_json(root: &Path) -> Result<Map<String, Value>, Error> {
    let path = root.join("meta/stats.json");
    if path.is_file() {
        read_json_object(&path)
    } else {
        Ok(Map::new())
    }
}

/// How many episodes `meta/stats.json` speaks for. It is written between the
/// episode table and `info.json`, so where those two agree it is all of them,
/// and after a commit that was cut off there it says itself how far it goes.
/// (Only then: LeRobot's merged datasets give the highest episode number of
/// one of the parts.)
fn episodes_in_stats(stats_json: &Map<String, Value>, reader: &DatasetReader) -> usize {
    let there = reader.total_episodes();
    let counted = (reader.info().total_episodes as usize).min(there);
    stats_json
        .get("episode_index")
        .and_then(|e| e.get("max"))
        .and_then(flat_json_numbers)
        .and_then(|v| v.first().map(|&last| last as usize + 1))
        .unwrap_or(counted)
        .clamp(counted, there)
}

fn load_prior(
    reader: &DatasetReader,
    spec: &DatasetSpec,
    table: &EpisodeTable,
) -> Result<Prior, Error> {
    let root = reader.root();
    let episodes = reader.episodes();
    let task_path = root.join("meta/tasks.parquet");
    let task_table = if task_path.exists() {
        Some(read_parquet(&task_path)?)
    } else {
        None
    };
    let mut stats_json = read_stats_json(root)?;
    let schema = table.schema();
    let quantiles = known_quantiles(&stats_json, schema.as_deref());

    let mut last_video: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    for e in episodes {
        for (name, v) in &e.videos {
            let last = last_video.entry(name.clone()).or_default();
            *last = (*last).max((v.chunk_index, v.file_index));
        }
    }

    let covered = episodes_in_stats(&stats_json, reader);
    for (name, entry) in &mut stats_json {
        for q in &quantiles {
            let Some(old) = entry.get(&q.key).and_then(flat_json_numbers) else {
                continue;
            };
            let Some(rows) = table.numbers(&format!("stats/{name}/{}", q.key)) else {
                continue;
            };
            let mut parts = vec![old];
            parts.extend(rows.into_iter().skip(covered));
            if parts.len() > 1
                && let Some(v) = aggregate_quantiles(q, &parts)
            {
                let nested = spec
                    .features
                    .iter()
                    .any(|f| f.name == *name && !matches!(f.kind, FeatureKind::Vector { .. }));
                entry[&q.key] = super::stat_json(&v, nested);
            }
        }
    }

    Ok(Prior {
        resumed: true,
        episodes: episodes.len(),
        frames: episodes.last().map_or(0, |e| e.dataset_to_index),
        data_files: episodes
            .iter()
            .map(|e| (e.data_chunk_index, e.data_file_index))
            .collect(),
        data_schema: data_schema(reader)?,
        task_table,
        stats: load_stats(reader, spec, table)?,
        stats_json,
        quantiles,
        episode_schema: schema,
        kept_rows: table
            .unfinished
            .map(|i| table.files[i].1.clone())
            .filter(|rows| rows.num_rows() > 0),
        last_video,
        source_rows: None,
    })
}

/// The columns of the last data file (it may not have been downloaded).
pub(super) fn data_schema(
    reader: &DatasetReader,
) -> Result<Option<arrow::datatypes::SchemaRef>, Error> {
    let Some(last) = reader.episodes().last() else {
        return Ok(None);
    };
    let rel = format_chunk_file_path(
        &reader.info().data_path,
        last.data_chunk_index,
        last.data_file_index,
    )?;
    let path = reader.root().join(rel);
    if !path.is_file() {
        return Ok(None);
    }
    let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
    Ok(Some(builder.schema().clone()))
}

/// Stats over all episodes of every feature in the data files: from the
/// episode table, and from the frames themselves where it has none.
fn load_stats(
    reader: &DatasetReader,
    spec: &DatasetSpec,
    table: &EpisodeTable,
) -> Result<BTreeMap<String, FeatureStats>, Error> {
    let mut out = BTreeMap::new();
    if reader.episodes().is_empty() {
        return Ok(out);
    }
    let mut from_frames: Vec<(&str, Option<&FeatureKind>)> = Vec::new();
    let features = spec
        .features
        .iter()
        .filter(|f| !f.is_video())
        .map(|f| (f.name.as_str(), Some(&f.kind)))
        .chain(RESERVED_FEATURES.map(|name| (name, None)));
    for (name, kind) in features {
        let width = match kind {
            Some(FeatureKind::Vector { dim, .. }) => *dim,
            Some(FeatureKind::Image { channels, .. }) => *channels,
            _ => 1,
        };
        match table.stats(name) {
            Some(parts) if parts.iter().all(|p| p.min.len() == width) => {
                let parts: Vec<&FeatureStats> = parts.iter().collect();
                out.insert(name.to_string(), FeatureStats::merged(&parts));
            }
            _ => from_frames.push((name, kind)),
        }
    }
    if from_frames.is_empty() {
        return Ok(out);
    }
    let mut parts: BTreeMap<&str, Vec<FeatureStats>> = BTreeMap::new();
    for i in 0..reader.total_episodes() {
        let episode = reader.read_episode(i).map_err(|e| {
            Error::Format(format!(
                "meta/episodes has no statistics for {}, and they cannot be computed from the \
                 frames: {e}",
                from_frames
                    .iter()
                    .map(|(name, _)| format!("'{name}'"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        })?;
        for (name, kind) in &from_frames {
            let stats = stats_of_frames(name, *kind, &episode)?;
            parts.entry(name).or_default().push(stats);
        }
    }
    for (name, parts) in parts {
        let parts: Vec<&FeatureStats> = parts.iter().collect();
        out.insert(name.to_string(), FeatureStats::merged(&parts));
    }
    Ok(out)
}

fn stats_of_frames(
    name: &str,
    kind: Option<&FeatureKind>,
    episode: &EpisodeData,
) -> Result<FeatureStats, Error> {
    if let Some(FeatureKind::Image {
        height,
        width,
        channels,
    }) = kind
    {
        let frames = episode.images[name]
            .iter()
            .map(|png| {
                Ok(ImageFrame {
                    stats: decode_png_stats(name, png, [*height, *width, *channels])?,
                    png: Vec::new(),
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        return Ok(fold_image_stats(&frames));
    }
    let of_index = |v: &[i64]| v.iter().map(|&x| vec![x as f64]).collect();
    let rows: Vec<Vec<f64>> = match name {
        "timestamp" => episode.timestamps.iter().map(|&t| vec![t]).collect(),
        "frame_index" => of_index(&episode.frame_indices),
        "episode_index" => vec![vec![episode.episode_index as f64]; episode.len()],
        "index" => of_index(&episode.global_indices),
        "task_index" => of_index(&episode.task_indices),
        _ => episode.features[name]
            .iter()
            .map(|row| row.iter().map(|&x| f64::from(x)).collect())
            .collect(),
    };
    let width = rows.first().map_or(0, Vec::len);
    Ok(FeatureStats::compute(&rows, width))
}

/// The pixel stats the dataset has for its videos: the entry in stats.json,
/// brought up to date from the episode table if a kill left it behind, or the
/// episode table alone.
fn load_video_totals(
    prior: &Prior,
    spec: &DatasetSpec,
    table: &EpisodeTable,
    reader: &DatasetReader,
) -> Result<BTreeMap<String, VideoTotal>, Error> {
    let covered = episodes_in_stats(&prior.stats_json, reader);
    let mut out = BTreeMap::new();
    for f in spec.features.iter().filter(|f| f.is_video()) {
        let rows = table.stats(&f.name).unwrap_or_default();
        let whole = prior
            .stats_json
            .get(&f.name)
            .and_then(|entry| stats_from_json(entry, f));
        let late = whole.is_some() && rows.len() > covered;
        let parts: Vec<&FeatureStats> = match &whole {
            Some(whole) => std::iter::once(whole)
                .chain(rows.iter().skip(covered))
                .collect(),
            None => rows.iter().collect(),
        };
        if parts.is_empty() {
            continue;
        }
        let total = VideoTotal {
            stats: FeatureStats::merged(&parts),
            upto: 0,
            replaces: late,
        };
        out.insert(f.name.clone(), total);
    }
    Ok(out)
}

/// A camera's entry of stats.json, if it has the five numbers per channel.
fn stats_from_json(entry: &Value, feature: &FeatureSpec) -> Option<FeatureStats> {
    let FeatureKind::Video { channels, .. } = feature.kind else {
        return None;
    };
    let get = |key: &str| flat_json_numbers(entry.get(key)?).filter(|v| v.len() == channels);
    let count = flat_json_numbers(entry.get("count")?)?;
    if count.is_empty() || count.iter().any(|&c| c < 1.0) {
        return None;
    }
    Some(FeatureStats {
        min: get("min")?,
        max: get("max")?,
        mean: get("mean")?,
        std: get("std")?,
        count: count.into_iter().map(|c| c as u64).collect(),
    })
}
