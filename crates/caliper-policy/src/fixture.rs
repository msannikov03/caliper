//! Checkpoint directories for the tests, with the numbers of real ones.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};

use crate::checkpoint::{self, Checkpoint, Error};

/// One tensor to write: its name, type and bytes.
pub type Row = (String, &'static str, Vec<u8>);

pub fn f32s(name: &str, numbers: &[f64]) -> Row {
    let bytes = numbers.iter().flat_map(|n| (*n as f32).to_le_bytes());
    (name.into(), "F32", bytes.collect())
}

/// A safetensors file.
pub fn tensors(rows: &[Row]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    header.insert("__metadata__".into(), json!({"format": "pt"}));
    let mut numbers: Vec<u8> = Vec::new();
    for (name, kind, bytes) in rows {
        let from = numbers.len();
        numbers.extend(bytes);
        let one = if *kind == "F32" { 4 } else { 8 };
        let about = json!({"dtype": kind, "shape": [bytes.len() / one], "data_offsets": [from, numbers.len()]});
        header.insert(name.clone(), about);
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header);
    file.extend(numbers);
    file
}

/// A checkpoint to be changed, then written.
pub struct Fixture {
    pub name: String,
    pub files: BTreeMap<&'static str, Value>,
    /// Training numbers by name ("observation.state.mean"), of both state files.
    pub stats: BTreeMap<String, Vec<f64>>,
    /// The postprocessor's own, where they differ.
    pub stats_after: BTreeMap<String, Vec<f64>>,
}

pub const PRE_STATS: &str = "policy_preprocessor_step_3_normalizer_processor.safetensors";
pub const POST_STATS: &str = "policy_postprocessor_step_0_unnormalizer_processor.safetensors";

impl Fixture {
    /// An ACT with two cameras, degrees, from fifty demonstrations with an SO-101.
    pub fn act(name: &str) -> Self {
        let norm = json!({"VISUAL": "MEAN_STD", "STATE": "MEAN_STD", "ACTION": "MEAN_STD"});
        let picture = json!({"type": "VISUAL", "shape": [3, 480, 640]});
        let config = json!({
            "type": "act", "n_obs_steps": 1, "chunk_size": 100, "n_action_steps": 100,
            "use_peft": false,
            "input_features": {
                "observation.state": {"type": "STATE", "shape": [6]},
                "observation.images.top": picture,
                "observation.images.wrist": picture,
            },
            "output_features": {"action": {"type": "ACTION", "shape": [6]}},
            "normalization_mapping": norm,
        });
        let pre = json!({"name": "policy_preprocessor", "steps": [
            {"registry_name": "rename_observations_processor", "config": {"rename_map": {}}},
            {"registry_name": "to_batch_processor", "config": {}},
            {"registry_name": "device_processor", "config": {"device": "cuda", "float_dtype": null}},
            {"registry_name": "normalizer_processor", "config": {"eps": 1e-8, "norm_map": norm}, "state_file": PRE_STATS},
        ]});
        let post = json!({"name": "policy_postprocessor", "steps": [
            {"registry_name": "unnormalizer_processor", "config": {"eps": 1e-8, "norm_map": norm}, "state_file": POST_STATS},
            {"registry_name": "device_processor", "config": {"device": "cpu", "float_dtype": null}},
        ]});
        let train =
            json!({"dataset": {"repo_id": "someone/red_cube"}, "steps": 20000, "rename_map": {}});
        let mut f = Self {
            name: name.into(),
            files: [
                ("config.json", config),
                ("policy_preprocessor.json", pre),
                ("policy_postprocessor.json", post),
                ("train_config.json", train),
            ]
            .into(),
            stats: BTreeMap::new(),
            stats_after: BTreeMap::new(),
        };
        f.state([
            [12.14, -25.005, 43.404, 65.01, 6.561, 7.644],
            [24.928, 40.585, 30.825, 8.763, 11.75, 8.236],
            [-45.231, -76.44, -22.11, 23.473, -30.989, 0.487],
            [56.659, 44.264, 88.22, 80.264, 36.527, 30.641],
        ]);
        f.action([
            [12.265, -25.914, 41.433, 64.663, 6.57, 4.782],
            [24.954, 40.297, 31.602, 9.04, 11.782, 8.545],
            [-45.495, -77.187, -26.066, 22.857, -31.604, 0.0],
            [57.187, 43.78, 90.33, 94.857, 36.791, 31.359],
        ]);
        f.pictures(&["top", "wrist"]);
        f
    }

    /// A SmolVLA fine-tuned from the base model, whose three cameras it still names; its own data
    /// had two, renamed.
    pub fn smolvla(name: &str) -> Self {
        let mut f = Self::act(name);
        let picture = json!({"type": "VISUAL", "shape": [3, 256, 256]});
        let config = f.at("config.json");
        config["type"] = json!("smolvla");
        config["chunk_size"] = json!(50);
        config["n_action_steps"] = json!(50);
        config["resize_imgs_with_padding"] = json!([512, 512]);
        config["empty_cameras"] = json!(0);
        config["input_features"] = json!({
            "observation.state": {"type": "STATE", "shape": [6]},
            "observation.images.camera1": picture,
            "observation.images.camera2": picture,
            "observation.images.camera3": picture,
        });
        let steps = f.at("policy_preprocessor.json")["steps"]
            .as_array_mut()
            .unwrap();
        steps[0]["config"]["rename_map"] = json!({
            "observation.images.top": "observation.images.camera1",
            "observation.images.wrist": "observation.images.camera2",
        });
        steps.insert(
            2,
            json!({"registry_name": "tokenizer_processor", "config": {}}),
        );
        f.pictures(&["camera1", "camera2"]);
        f
    }

    /// Recorded with an older LeRobot: −100…100, where two joints reach the end.
    pub fn hundred(name: &str) -> Self {
        let mut f = Self::act(name);
        f.state([
            [7.987, -55.181, 66.776, 69.253, -53.439, 8.112],
            [44.492, 36.827, 27.708, 13.013, 17.703, 8.405],
            [-92.655, -98.911, 16.809, 34.04, -92.283, 1.208],
            [88.104, 8.794, 99.372, 98.643, -20.195, 32.685],
        ]);
        f.action([
            [8.021, -55.962, 65.256, 69.182, -53.42, 6.849],
            [44.563, 36.485, 29.012, 13.238, 17.764, 8.999],
            [-93.456, -100.0, 12.972, 33.532, -92.772, 0.0],
            [88.015, 8.126, 100.0, 99.49, -20.0, 32.998],
        ]);
        f
    }

    pub fn at(&mut self, file: &'static str) -> &mut Value {
        self.files.get_mut(file).unwrap()
    }

    fn four(&mut self, what: &str, rows: [[f64; 6]; 4]) {
        for (stat, row) in ["mean", "std", "min", "max"].into_iter().zip(rows) {
            self.stats.insert(format!("{what}.{stat}"), row.to_vec());
        }
    }

    /// The state's mean, std, min and max.
    pub fn state(&mut self, rows: [[f64; 6]; 4]) {
        self.four("observation.state", rows);
    }

    pub fn action(&mut self, rows: [[f64; 6]; 4]) {
        self.four("action", rows);
    }

    /// One number of the stats.
    pub fn set(&mut self, row: &str, joint: usize, to: f64) {
        self.stats.get_mut(row).unwrap()[joint] = to;
    }

    /// The cameras the training data had.
    pub fn pictures(&mut self, names: &[&str]) {
        self.stats
            .retain(|key, _| !key.starts_with("observation.images"));
        for name in names {
            let key = format!("observation.images.{name}.mean");
            self.stats.insert(key, vec![0.485, 0.456, 0.406]);
        }
    }

    /// Writes it, with small weights.
    pub fn write(&self) -> Folder {
        let dir = folder(&self.name);
        for (file, content) in &self.files {
            std::fs::write(dir.join(file), serde_json::to_vec(content).unwrap()).unwrap();
        }
        let before: Vec<Row> = self.stats.iter().map(|(k, v)| f32s(k, v)).collect();
        let mut after = self.stats.clone();
        after.extend(self.stats_after.clone());
        let after: Vec<Row> = after.iter().map(|(k, v)| f32s(k, v)).collect();
        std::fs::write(dir.join(PRE_STATS), tensors(&before)).unwrap();
        std::fs::write(dir.join(POST_STATS), tensors(&after)).unwrap();
        let weights = tensors(&[f32s("model.action_head.weight", &[0.5; 32])]);
        std::fs::write(dir.join("model.safetensors"), weights).unwrap();
        dir
    }

    pub fn try_open(&self) -> Result<Checkpoint, Error> {
        checkpoint::open(&self.write())
    }

    pub fn open(&self) -> Checkpoint {
        self.try_open().unwrap()
    }
}

/// A new empty folder, gone again with the test.
pub struct Folder(PathBuf);

pub fn folder(name: &str) -> Folder {
    static COUNT: AtomicUsize = AtomicUsize::new(0);
    let id = (std::process::id(), COUNT.fetch_add(1, Ordering::Relaxed));
    let dir = std::env::temp_dir().join(format!("caliper-policy-{}-{}-{name}", id.0, id.1));
    std::fs::create_dir_all(&dir).unwrap();
    Folder(dir)
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl std::ops::Deref for Folder {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}
