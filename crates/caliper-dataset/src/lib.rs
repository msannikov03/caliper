//! Native LeRobotDataset **v3.0** writer/reader.
//!
//! Writes and reads the on-disk format of `lerobot` 0.4.4 (`codebase_version`
//! `"v3.0"`). Cameras are stored as lerobot's `dtype: "image"` (pre-encoded
//! PNG bytes inline in the data parquet as `struct<bytes, path>`, the HF
//! `datasets.Image` layout) or as `dtype: "video"`: the caller writes the
//! mp4s, this crate everything that says which episode is where in them. No
//! video is encoded or decoded here. The format was reverse-engineered from
//! two ground truths:
//!
//! 1. the installed `lerobot` sources (`datasets/lerobot_dataset.py`,
//!    `datasets/utils.py`, `datasets/compute_stats.py`,
//!    `datasets/v30/convert_dataset_v21_to_v30.py`), and
//! 2. a reference dataset produced by recording through Caliper's v2.1
//!    `Recorder` and running lerobot's official v2.1→v3.0 converter — checked
//!    in at `oracle/fixtures/datasets/ref_v30/` (see its `README.md`; the
//!    reader-vs-converter test runs against it hermetically).
//!
//! On-disk layout written by [`DatasetWriter`]:
//!
//! ```text
//! meta/info.json                          # codebase_version, features, sizes, templates
//! meta/tasks.parquet                      # task_index + task string (pandas index column)
//! meta/stats.json                         # aggregated min/max/mean/std/count per feature
//! meta/episodes/chunk-000/file-000.parquet# episode offsets + per-episode stats columns
//! data/chunk-XXX/file-XXX.parquet         # episodes concatenated, size-rolled
//! videos/<camera>/chunk-XXX/file-XXX.mp4  # written by the caller
//! ```
//!
//! A dataset can be gone on with another day, whoever wrote it:
//! [`DatasetWriter::append`]. A live recorder commits each episode as it is
//! saved ([`DatasetWriter::set_commit_every_episode`]) and then loses, by a
//! kill or a power cut, only the take in progress. A dataset has one writer or
//! edit at a time, across programs ([`Error::Busy`]); reading is always free.
//!
//! Offline edit operations (delete / split / merge episodes + a tags sidecar
//! lerobot ignores) live in [`edit`] — they rewrite through the same
//! writer/reader pair and swap atomically, so every edit yields a valid,
//! lerobot-loadable dataset. Videos are carried along without re-encoding.
//!
//! Pre-train diagnostics (the "dataset doctor" — stale stats.json, dead
//! joints, contradictory demos, coverage holes, frozen tails, dead cameras,
//! double-records) live in [`analyze`].
//!
//! The **lerobot footgun** — forgetting `finalize()` and losing the parquet
//! footer plus all episode metadata — is structurally impossible here: the
//! writer auto-finalizes on `Drop` (footers flushed, buffered episode
//! metadata written). An explicit [`DatasetWriter::finalize`] is still the
//! right way to end a recording because it can report errors.

pub mod analyze;
pub mod edit;
mod error;
mod fsops;
mod lock;
mod meta;
mod reader;
mod review;
mod settle;
mod stats;
mod table;
mod writer;

pub use analyze::{AnalyzeOptions, DataReport, FeatureSummary, Finding, Severity, analyze};
pub use error::Error;
pub use meta::{DEFAULT_VIDEO_PATH, FeatureInfo, Info, format_chunk_file_path, format_video_path};
pub use reader::{DatasetReader, EpisodeData, EpisodeMeta, VideoSpan};
pub use review::EpisodeReview;
pub use stats::{FeatureStats, aggregate_stats};
pub use writer::{DatasetSpec, DatasetWriter, FeatureKind, FeatureSpec};

/// `codebase_version` this crate writes and accepts.
pub const CODEBASE_VERSION: &str = "v3.0";
