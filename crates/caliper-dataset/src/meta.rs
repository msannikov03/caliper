//! `meta/info.json` model and the v3.0 path templates.

use crate::Error;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Default max data-parquet file size before rolling to the next file
/// (`lerobot.datasets.utils.DEFAULT_DATA_FILE_SIZE_IN_MB`).
pub const DEFAULT_DATA_FILE_SIZE_IN_MB: f64 = 100.0;
/// Default `video_files_size_in_mb` (`DEFAULT_VIDEO_FILE_SIZE_IN_MB`); recorded
/// in `info.json` even for video-less datasets, exactly like lerobot.
pub const DEFAULT_VIDEO_FILE_SIZE_IN_MB: f64 = 200.0;
/// Default max number of files per `chunk-XXX` directory
/// (`lerobot.datasets.utils.DEFAULT_CHUNK_SIZE`).
pub const DEFAULT_CHUNK_SIZE: u64 = 1000;
/// v3.0 data path template (`lerobot.datasets.utils.DEFAULT_DATA_PATH`).
pub const DEFAULT_DATA_PATH: &str = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet";
/// v3.0 episodes-metadata path template (`DEFAULT_EPISODES_PATH`).
pub const DEFAULT_EPISODES_PATH: &str =
    "meta/episodes/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet";
/// v3.0 video path template (`lerobot.datasets.utils.DEFAULT_VIDEO_PATH`) —
/// the `video_path` written into `info.json` for datasets with `dtype:
/// "video"` features. Format it with [`format_video_path`].
pub const DEFAULT_VIDEO_PATH: &str =
    "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4";

/// One entry of `info.json`'s `features` map.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FeatureInfo {
    pub dtype: String,
    pub shape: Vec<u64>,
    /// `null`, a list of element names, or (for cameras) a nested mapping —
    /// kept as raw JSON to stay lossless.
    #[serde(default)]
    pub names: serde_json::Value,
    /// lerobot's converter stamps every feature with the dataset fps (some
    /// hub datasets write it as a float, `10.0`: read as the whole number).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "whole_fps::de_opt"
    )]
    pub fps: Option<u32>,
    /// `dtype: "video"` features carry the container facts lerobot's
    /// `get_video_info` reads back (`video.codec`, `video.pix_fmt`, …); absent
    /// for every other dtype. Raw JSON to stay lossless across writers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub info: Option<serde_json::Value>,
}

/// `meta/info.json` — field set matches what lerobot 0.4.4 writes for v3.0
/// (NO v2.1 `total_chunks` / `total_videos`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Info {
    pub codebase_version: String,
    /// `null` is legal (lerobot's `robot_type: str | None`).
    pub robot_type: Option<String>,
    pub total_episodes: u64,
    pub total_frames: u64,
    pub total_tasks: u64,
    pub chunks_size: u64,
    /// Integral values serialize as JSON integers (matching lerobot);
    /// fractional targets are allowed so tests can roll files at tiny sizes.
    #[serde(with = "mb_size")]
    pub data_files_size_in_mb: f64,
    #[serde(with = "mb_size")]
    pub video_files_size_in_mb: f64,
    #[serde(deserialize_with = "whole_fps::de")]
    pub fps: u32,
    pub splits: BTreeMap<String, String>,
    pub data_path: String,
    pub video_path: Option<String>,
    pub features: BTreeMap<String, FeatureInfo>,
}

/// Read an fps written as an integer (`10`) or a whole float (`10.0`, as some
/// lerobot hub datasets store it); a fractional fps is an error, not rounded.
mod whole_fps {
    use serde::de::Error;
    use serde::{Deserialize, Deserializer};

    fn whole<E: Error>(v: f64) -> Result<u32, E> {
        if v.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&v) {
            Ok(v as u32)
        } else {
            Err(E::custom(format!("fps {v} is not a whole number")))
        }
    }
    pub fn de<'de, D: Deserializer<'de>>(d: D) -> Result<u32, D::Error> {
        whole(f64::deserialize(d)?)
    }
    pub fn de_opt<'de, D: Deserializer<'de>>(d: D) -> Result<Option<u32>, D::Error> {
        Option::<f64>::deserialize(d)?.map(whole).transpose()
    }
}

/// Serialize an `f64` megabyte size as a JSON integer when integral (lerobot
/// writes `100`, not `100.0`), while still accepting/producing fractions.
mod mb_size {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &f64, s: S) -> Result<S::Ok, S::Error> {
        if v.fract() == 0.0 && *v >= 0.0 && *v <= u64::MAX as f64 {
            s.serialize_u64(*v as u64)
        } else {
            s.serialize_f64(*v)
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        f64::deserialize(d)
    }
}

/// Render a v3.0 path template — Python `str.format` restricted to the
/// `{chunk_index}` / `{file_index}` placeholders with an optional `:0Nd` spec,
/// which is all lerobot's data/episodes templates use.
pub fn format_chunk_file_path(
    template: &str,
    chunk_index: u64,
    file_index: u64,
) -> Result<String, Error> {
    format_path(template, chunk_index, file_index, None)
}

/// Render a v3.0 video path template ([`DEFAULT_VIDEO_PATH`]) — the
/// chunk/file placeholders plus the `{video_key}` one lerobot's video
/// template adds.
pub fn format_video_path(
    template: &str,
    video_key: &str,
    chunk_index: u64,
    file_index: u64,
) -> Result<String, Error> {
    format_path(template, chunk_index, file_index, Some(video_key))
}

fn format_path(
    template: &str,
    chunk_index: u64,
    file_index: u64,
    video_key: Option<&str>,
) -> Result<String, Error> {
    let mut out = String::with_capacity(template.len() + 8);
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let close = after.find('}').ok_or_else(|| {
            Error::Format(format!("unbalanced '{{' in path template '{template}'"))
        })?;
        let placeholder = &after[..close];
        // `{video_key}` substitutes a string verbatim (no format spec), so it
        // short-circuits the integer padding below.
        if placeholder == "video_key"
            && let Some(key) = video_key
        {
            out.push_str(key);
            rest = &after[close + 1..];
            continue;
        }
        let (name, spec) = match placeholder.split_once(':') {
            Some((n, s)) => (n, s),
            None => (placeholder, "d"),
        };
        let value = match name {
            "chunk_index" => chunk_index,
            "file_index" => file_index,
            other => {
                return Err(Error::Format(format!(
                    "unsupported placeholder '{{{other}}}' in path template '{template}'"
                )));
            }
        };
        let width = spec
            .strip_suffix('d')
            .and_then(|w| {
                if w.is_empty() {
                    Some(0)
                } else {
                    w.parse::<usize>().ok()
                }
            })
            .ok_or_else(|| {
                Error::Format(format!(
                    "unsupported format spec '{spec}' in path template '{template}'"
                ))
            })?;
        out.push_str(&format!("{value:0width$}"));
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

/// lerobot's `update_chunk_file_indices`: advance to the next file, wrapping
/// into the next chunk directory after `chunks_size` files.
pub fn next_chunk_file(chunk_index: u64, file_index: u64, chunks_size: u64) -> (u64, u64) {
    if file_index + 1 >= chunks_size {
        (chunk_index + 1, 0)
    } else {
        (chunk_index, file_index + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_default_templates() {
        assert_eq!(
            format_chunk_file_path(DEFAULT_DATA_PATH, 0, 0).unwrap(),
            "data/chunk-000/file-000.parquet"
        );
        assert_eq!(
            format_chunk_file_path(DEFAULT_DATA_PATH, 12, 345).unwrap(),
            "data/chunk-012/file-345.parquet"
        );
        assert_eq!(
            format_chunk_file_path(DEFAULT_EPISODES_PATH, 1, 2).unwrap(),
            "meta/episodes/chunk-001/file-002.parquet"
        );
    }

    #[test]
    fn formats_video_template() {
        assert_eq!(
            format_video_path(DEFAULT_VIDEO_PATH, "observation.images.cam", 1, 23).unwrap(),
            "videos/observation.images.cam/chunk-001/file-023.mp4"
        );
        // `{video_key}` is only substitutable through the video formatter; the
        // data/episodes one still rejects it as an unknown placeholder.
        assert!(format_chunk_file_path(DEFAULT_VIDEO_PATH, 0, 0).is_err());
    }

    #[test]
    fn formats_nonstandard_specs() {
        assert_eq!(
            format_chunk_file_path("x/{chunk_index}/{file_index:d}", 3, 4).unwrap(),
            "x/3/4"
        );
        assert!(format_chunk_file_path("x/{episode_index:03d}", 0, 0).is_err());
        assert!(format_chunk_file_path("x/{chunk_index:03f}", 0, 0).is_err());
        assert!(format_chunk_file_path("x/{chunk_index", 0, 0).is_err());
    }

    #[test]
    fn chunk_file_advance_wraps() {
        assert_eq!(next_chunk_file(0, 0, 1000), (0, 1));
        assert_eq!(next_chunk_file(0, 998, 1000), (0, 999));
        assert_eq!(next_chunk_file(0, 999, 1000), (1, 0));
        assert_eq!(next_chunk_file(2, 1, 2), (3, 0));
    }

    #[test]
    fn mb_size_serializes_integers_as_json_integers() {
        let mut info = Info {
            codebase_version: "v3.0".into(),
            robot_type: Some("t".into()),
            total_episodes: 0,
            total_frames: 0,
            total_tasks: 0,
            chunks_size: DEFAULT_CHUNK_SIZE,
            data_files_size_in_mb: DEFAULT_DATA_FILE_SIZE_IN_MB,
            video_files_size_in_mb: DEFAULT_VIDEO_FILE_SIZE_IN_MB,
            fps: 50,
            splits: BTreeMap::new(),
            data_path: DEFAULT_DATA_PATH.into(),
            video_path: None,
            features: BTreeMap::new(),
        };
        let s = serde_json::to_string(&info).unwrap();
        assert!(s.contains("\"data_files_size_in_mb\":100"), "{s}");
        assert!(!s.contains("100.0"), "{s}");
        info.data_files_size_in_mb = 0.25;
        let s = serde_json::to_string(&info).unwrap();
        assert!(s.contains("\"data_files_size_in_mb\":0.25"), "{s}");
        let back: Info = serde_json::from_str(&s).unwrap();
        assert_eq!(back.data_files_size_in_mb, 0.25);
        assert_eq!(back.video_files_size_in_mb, 200.0);
    }

    #[test]
    fn fps_written_as_a_whole_float_reads() {
        // lerobot/pusht (a v3.0 hub dataset) stamps every feature `"fps": 10.0`
        let f: FeatureInfo =
            serde_json::from_str(r#"{"dtype":"float32","shape":[2],"names":null,"fps":10.0}"#)
                .unwrap();
        assert_eq!(f.fps, Some(10));
        let f: FeatureInfo =
            serde_json::from_str(r#"{"dtype":"float32","shape":[2],"names":null}"#).unwrap();
        assert_eq!(f.fps, None);
        let f: FeatureInfo =
            serde_json::from_str(r#"{"dtype":"float32","shape":[2],"names":null,"fps":null}"#)
                .unwrap();
        assert_eq!(f.fps, None);
        let err = serde_json::from_str::<FeatureInfo>(
            r#"{"dtype":"float32","shape":[2],"names":null,"fps":29.97}"#,
        )
        .unwrap_err();
        assert!(err.to_string().contains("whole number"), "{err}");
        // written back as an integer, as lerobot's own writer does
        assert!(
            serde_json::to_string(&FeatureInfo {
                fps: Some(10),
                ..f_info()
            })
            .unwrap()
            .contains("\"fps\":10}")
        );
    }

    fn f_info() -> FeatureInfo {
        FeatureInfo {
            dtype: "float32".into(),
            shape: vec![2],
            names: serde_json::Value::Null,
            fps: None,
            info: None,
        }
    }
}
