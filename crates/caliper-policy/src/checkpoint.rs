//! What a LeRobot checkpoint directory says of itself, read without Python.
//!
//! JSON and safetensors only, and nothing in them is run: a checkpoint may come from
//! anybody. Its files are untrusted, so a damaged or a made-up one is an error, never a panic
//! or a huge allocation.
//!
//! | file | what is read |
//! |---|---|
//! | `config.json` | the kind of policy, its inputs and outputs, how many actions at a time |
//! | `policy_preprocessor.json` + its normalizer's state file | the renamed cameras, the training numbers of the state |
//! | `policy_postprocessor.json` + its unnormalizer's state file | the training numbers of the actions |
//! | `train_config.json` | the dataset it was trained on (not every checkpoint has it) |
//! | `model.safetensors`, or `adapter_model.safetensors` | only that it is all there |

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

const CONFIG: &str = "config.json";
const PRE: &str = "policy_preprocessor.json";
const POST: &str = "policy_postprocessor.json";
const TRAIN: &str = "train_config.json";
const ADAPTER: &str = "adapter_config.json";
const STATE: &str = "observation.state";
const ACTION: &str = "action";

/// The biggest JSON file that is read. Real ones have a few kilobytes.
const MAX_JSON: u64 = 4 << 20;
/// The longest safetensors header that is read. A big model's has a few hundred kilobytes.
const MAX_HEADER: u64 = 16 << 20;
/// The most bytes one row of training numbers may have (a real one: 24).
const MAX_ROW: u64 = 1 << 16;

/// Why a directory cannot be used as a policy.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("no policy in {}: it has no config.json, nor a pretrained_model or checkpoints/last/pretrained_model with one{hint}", .dir.display())]
    NotFound { dir: PathBuf, hint: String },
    #[error("{file} is not a LeRobot policy's: {what}")]
    NotAPolicy { file: String, what: String },
    /// Trained with a LeRobot before 0.4, which kept the training numbers inside the weights.
    #[error("this checkpoint is from a LeRobot before 0.4: it has no {PRE}. Convert it first, in the Python that has LeRobot: python -m lerobot.processor.migrate_policy_normalization --pretrained-path '{}' (the new one is put next to it, as {}_migrated)", .dir.display(), .dir.file_name().unwrap_or_default().display())]
    Old { dir: PathBuf },
    #[error(
        "the weights are only here as {file}. That is a pickle: loading one runs whatever code is inside it, so it is not used. Ask for the policy as model.safetensors"
    )]
    Pickle { file: String },
    #[error("{file}: {what}")]
    Damaged { file: String, what: String },
    #[error("there are no weights in {}: the download is not complete", .dir.display())]
    NoWeights { dir: PathBuf },
    #[error("{file}: {what}")]
    Io { file: String, what: std::io::Error },
}

/// A trained policy, as its directory describes it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Checkpoint {
    /// Where config.json is.
    pub dir: PathBuf,
    /// LeRobot's name for the kind of policy: act, smolvla, pi0, diffusion, …
    pub kind: String,
    /// How many actions it gives at once.
    pub chunk: usize,
    /// How many of them LeRobot carries out before it asks again.
    pub steps: usize,
    /// How many moments it looks at: 1, or more for one that needs the past as well.
    pub history: usize,
    /// How many numbers of the arm's state it reads: as many as it has training numbers for, as
    /// a fine-tuned policy's config may still have its base model's (LeRobot #4517).
    pub state: Option<usize>,
    /// How many numbers one action has.
    pub action: usize,
    pub names: Option<Vec<String>>,
    pub cameras: Vec<CameraInput>,
    /// Inputs an arm with cameras cannot give (`observation.environment_state`, depth, …).
    pub others: Vec<String>,
    /// Reads a text: what to do.
    pub takes_task: bool,
    /// Its actions are relative to the state; LeRobot turns them back into positions itself.
    pub relative: bool,
    /// Only the changes to a base model, which is needed too.
    pub adapter: bool,
    /// The adapter's base model: a Hugging Face name or a directory.
    pub base: Option<String>,
    /// Whether it brings pictures to its own size itself. None: not known for this kind.
    pub resizes: Option<bool>,
    /// Of the preprocessor's normalizer. None also when a step before it changes the joints'
    /// units or order: the numbers are not this arm's then.
    pub state_stats: Option<Stats>,
    /// Of the postprocessor's unnormalizer (None as above).
    pub action_stats: Option<Stats>,
    /// The same as the preprocessor has it. Normally equal.
    pub action_stats_in: Option<Stats>,
    /// How the numbers are scaled (`STATE` → `MEAN_STD`), as the steps with the stats have it.
    /// Empty when the policy does not use LeRobot's own two steps.
    pub norm: BTreeMap<String, String>,
    pub trained_on: Option<String>,
    /// The folder its dataset was in, on the computer it was trained on.
    pub trained_in: Option<PathBuf>,
    pub train_steps: Option<u64>,
    /// Actions a second it was trained at. Most kinds do not say.
    pub fps: Option<f64>,
    /// The files with the weights. Empty: they are missing.
    pub weights: Vec<PathBuf>,
}

/// One picture the policy takes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CameraInput {
    /// The name the robot's camera has ("top"): before the renaming.
    pub robot: String,
    /// The checkpoint's own key ("observation.images.camera1").
    pub input: String,
    /// As the config says: for a policy that resizes, it may be its base model's.
    pub width: u32,
    pub height: u32,
    pub renamed: bool,
    /// It had no picture in training either: nothing is to be given for it.
    pub empty: bool,
}

/// Training numbers, one per joint.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Stats {
    pub mean: Option<Vec<f64>>,
    pub std: Option<Vec<f64>>,
    pub min: Option<Vec<f64>>,
    pub max: Option<Vec<f64>>,
    pub q01: Option<Vec<f64>>,
    pub q99: Option<Vec<f64>>,
}

impl Stats {
    fn len(&self) -> Option<usize> {
        [
            &self.mean, &self.std, &self.min, &self.max, &self.q01, &self.q99,
        ]
        .into_iter()
        .flatten()
        .map(Vec::len)
        .next()
    }
}

/// Reads what `dir` says of itself: a checkpoint, a `pretrained_model` inside it, or a whole
/// training run (its last checkpoint).
pub fn open(dir: &Path) -> Result<Checkpoint, Error> {
    let dir = home(dir)?;
    let config = json(&dir.join(CONFIG))?;
    let not = |what: &str| Error::NotAPolicy {
        file: CONFIG.into(),
        what: what.into(),
    };
    let kind = config["type"]
        .as_str()
        .ok_or_else(|| not("it has no \"type\""))?
        .to_string();
    let action = shape(&config["output_features"][ACTION])
        .and_then(|s| s.first().copied())
        .filter(|n| *n > 0)
        .ok_or_else(|| not("it does not say what an action is"))?;

    let (weights, adapter) = weights(&dir, &config)?;
    let (pre, post) = match (dir.join(PRE).exists(), dir.join(POST).exists()) {
        (false, false) => return Err(Error::Old { dir }),
        _ => (steps(&dir, PRE)?, steps(&dir, POST)?),
    };
    // (LeRobot opens each of them)
    for (pipeline, all) in [(PRE, &pre), (POST, &post)] {
        for step in all {
            state_file(&dir, pipeline, step)?;
        }
    }
    // It only tells where the policy comes from, and LeRobot does not read it to run one: a
    // damaged one is as good as none.
    let train = json(&dir.join(TRAIN)).unwrap_or_default();

    let normalizer = find(&pre, "normalizer_processor");
    let unnormalizer = find(&post, "unnormalizer_processor");
    let ours = gets_the_arms_joints(&pre);
    let mut before = read_stats(&dir, PRE, normalizer.filter(|_| ours))?;
    let mut after = read_stats(&dir, POST, unnormalizer.filter(|_| ours))?;

    let mut norm = BTreeMap::new();
    for (step, what) in [(normalizer, "STATE"), (unnormalizer, "ACTION")] {
        if let Some(how) = step.and_then(|s| s["config"]["norm_map"][what].as_str()) {
            norm.insert(what.to_string(), how.to_string());
        }
    }
    if !ours {
        norm.clear();
    }

    let mut renames =
        rename_map(find(&pre, "rename_observations_processor").map(|s| &s["config"]["rename_map"]));
    if renames.is_empty() {
        renames = rename_map(Some(&train["rename_map"]));
    }

    let mut state = None;
    let mut cameras = Vec::new();
    let mut others = Vec::new();
    for (key, feature) in config["input_features"].as_object().into_iter().flatten() {
        let size = shape(feature);
        match feature["type"].as_str() {
            Some("STATE") if key == STATE => state = size.and_then(|s| s.first().copied()),
            Some("VISUAL") => match size.and_then(|s| colour(&s)) {
                Some((width, height)) if !key.ends_with("depth") => {
                    cameras.push(camera(key, width, height, &renames));
                }
                _ => others.push(key.clone()),
            },
            // the preprocessor makes it from the task
            Some("LANGUAGE") => {}
            _ => others.push(key.clone()),
        }
    }
    mark_empty(&mut cameras, &before.pictures, &kind);

    let state_stats = before.rows.remove(STATE);
    if state.is_some() {
        state = state_stats.as_ref().and_then(Stats::len).or(state);
    }
    let number = |key: &str| config[key].as_u64().map(|n| n.max(1) as usize);
    let remembers = ["use_visual_memory", "use_proprioceptive_memory"]
        .iter()
        .any(|key| config[key] == true);
    let history = match remembers {
        // (one that remembers looks back, whether it says how far or not)
        true => number("memory_frames").unwrap_or(2).max(2),
        false => number("n_obs_steps").unwrap_or(1),
    };
    // (a horizon begins at the first moment it looks at)
    let ahead = |horizon: usize| horizon.saturating_sub(history - 1).max(1);
    let chunk = number("chunk_size").or(number("horizon").map(ahead));
    let chunk = chunk.unwrap_or(1);
    let relative = match find(&pre, "relative_actions_processor") {
        Some(step) => step["config"]["enabled"] == true,
        None => config["use_relative_actions"] == true,
    };
    let base = match adapter {
        true => json(&dir.join(ADAPTER))?["base_model_name_or_path"]
            .as_str()
            .filter(|name| !name.is_empty())
            .map(String::from),
        false => None,
    };

    Ok(Checkpoint {
        chunk,
        steps: number("n_action_steps").unwrap_or(chunk).min(chunk),
        history,
        state,
        action,
        names: strings(&config["action_feature_names"]),
        cameras,
        others,
        takes_task: takes_task(&kind, &pre),
        relative,
        adapter,
        base,
        resizes: resizes(&kind, &config),
        state_stats,
        action_stats: after.rows.remove(ACTION),
        action_stats_in: before.rows.remove(ACTION),
        norm,
        trained_on: train["dataset"]["repo_id"].as_str().map(String::from),
        trained_in: train["dataset"]["root"].as_str().map(PathBuf::from),
        train_steps: step_of(&dir).or(train["steps"].as_u64()),
        fps: config["fps"].as_f64().filter(|fps| *fps > 0.0),
        weights,
        kind,
        dir,
    })
}

/// 12 hex digits over the config, the processors with their numbers, and the weights: any change
/// changes it. Slow, as it reads the weights. An adapter's base model is not in it.
pub fn fingerprint(c: &Checkpoint) -> Result<String, Error> {
    if c.weights.is_empty() {
        return Err(Error::NoWeights { dir: c.dir.clone() });
    }
    let mut files = vec![c.dir.join(CONFIG)];
    for pipeline in [PRE, POST] {
        files.push(c.dir.join(pipeline));
        for step in steps(&c.dir, pipeline)? {
            files.extend(state_file(&c.dir, pipeline, &step)?);
        }
    }
    if c.adapter {
        files.push(c.dir.join(ADAPTER));
    }
    files.extend(c.weights.iter().cloned());

    let mut hash = Sha256::new();
    let mut buffer = vec![0; 1 << 20];
    for path in files {
        let io = |what| Error::Io {
            file: name(&path),
            what,
        };
        let (mut file, len) = file(&path)?;
        // its length first, so that a byte cannot go from the end of one to the start of the next
        hash.update(len.to_le_bytes());
        loop {
            match file.read(&mut buffer).map_err(io)? {
                0 => break,
                n => hash.update(&buffer[..n]),
            }
        }
    }
    let digest = hash.finalize();
    Ok(digest[..6].iter().map(|b| format!("{b:02x}")).collect())
}

/// The directory that has the config.json.
fn home(dir: &Path) -> Result<PathBuf, Error> {
    let inside = [
        "pretrained_model",
        "last/pretrained_model",
        "checkpoints/last/pretrained_model",
    ];
    std::iter::once(dir.to_path_buf())
        .chain(inside.iter().map(|sub| dir.join(sub)))
        .find(|d| d.join(CONFIG).is_file())
        .ok_or_else(|| Error::NotFound {
            dir: dir.to_path_buf(),
            hint: runs(dir),
        })
}

/// A run copied without its `last` link: the checkpoints there are to choose from.
fn runs(dir: &Path) -> String {
    let mut found: Vec<String> = std::fs::read_dir(dir.join("checkpoints"))
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().join("pretrained_model").join(CONFIG).is_file())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    found.sort();
    match found.is_empty() {
        true => String::new(),
        false => format!(". Pick one of its checkpoints: {}", found.join(", ")),
    }
}

/// LeRobot names a checkpoint's directory by its step (`checkpoints/005000/pretrained_model`);
/// train_config.json only has the number of steps that were planned.
fn step_of(dir: &Path) -> Option<u64> {
    let dir = dir.canonicalize().ok()?;
    let step = dir.parent()?;
    if step.parent()?.file_name()? != "checkpoints" {
        return None;
    }
    step.file_name()?.to_str()?.parse().ok()
}

fn name(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}

fn damaged(path: &Path, what: impl Into<String>) -> Error {
    Error::Damaged {
        file: name(path),
        what: what.into(),
    }
}

/// Opens a file, and only a file: a pipe would never end.
fn file(path: &Path) -> Result<(File, u64), Error> {
    let io = |what| Error::Io {
        file: name(path),
        what,
    };
    match std::fs::metadata(path) {
        Ok(m) if !m.is_file() => return Err(damaged(path, "it is not a file")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(damaged(path, "it is missing: the download is not complete"));
        }
        Err(e) => return Err(io(e)),
        Ok(_) => {}
    }
    let file = File::open(path).map_err(io)?;
    let len = file.metadata().map_err(io)?.len();
    Ok((file, len))
}

fn json(path: &Path) -> Result<Value, Error> {
    let (file, len) = file(path)?;
    if len == 0 {
        let what = "it is empty: the download did not work (some models ask you to accept their licence first)";
        return Err(damaged(path, what));
    }
    if len > MAX_JSON {
        return Err(damaged(path, "it is far too big for what it should be"));
    }
    let mut text = Vec::new();
    file.take(MAX_JSON)
        .read_to_end(&mut text)
        .map_err(|what| Error::Io {
            file: name(path),
            what,
        })?;
    serde_json::from_slice(&text).map_err(|e| damaged(path, format!("it is not JSON ({e})")))
}

fn steps(dir: &Path, pipeline: &str) -> Result<Vec<Value>, Error> {
    let path = dir.join(pipeline);
    match json(&path)?.get_mut("steps").map(Value::take) {
        Some(Value::Array(steps)) => Ok(steps),
        _ => Err(damaged(&path, "it has no list of steps")),
    }
}

fn find<'a>(steps: &'a [Value], name: &str) -> Option<&'a Value> {
    steps.iter().find(|s| s["registry_name"] == name)
}

/// Whether the normalizer gets the arm's joints as the arm has them: LeRobot has steps that
/// change their units or order before it, or fill them up to a width of the policy's own (G0.5,
/// MolmoAct2). One that is not known here may.
fn gets_the_arms_joints(pre: &[Value]) -> bool {
    let normalizer = |s: &&Value| s["registry_name"] != "normalizer_processor";
    pre.iter().take_while(normalizer).all(|step| {
        let config = &step["config"];
        match step["registry_name"].as_str() {
            Some("joint_affine_processor") => {
                config["scales"].as_array().is_none_or(|s| s.is_empty())
            }
            Some("joint_reorder_processor") => config["observation_indices"][STATE].is_null(),
            Some(name) => LEAVE_JOINTS.contains(&name),
            None => false,
        }
    })
}

/// Steps that leave the state as it is (LeRobot 0.4.4 to 0.7.1).
const LEAVE_JOINTS: [&str; 15] = [
    "rename_observations_processor",
    "to_batch_processor",
    "device_processor",
    "relative_actions_processor",
    "tokenizer_processor",
    "smolvla_new_line_processor",
    "pi0_new_line_processor",
    "multi_task_dit_task_tokenizer",
    "render_runtime_messages_processor",
    "render_training_messages_processor",
    "image_augmentation_processor",
    "xvla_add_domain_id",
    "xvla_image_to_float",
    "xvla_image_scale",
    "xvla_imagenet_normalize",
];

/// The file with a step's numbers: a plain name, in the checkpoint's own directory.
fn state_file(dir: &Path, pipeline: &str, step: &Value) -> Result<Option<PathBuf>, Error> {
    let Some(file) = step["state_file"].as_str() else {
        return Ok(None);
    };
    let mut parts = Path::new(file).components();
    match (parts.next(), parts.next()) {
        (Some(Component::Normal(plain)), None) if plain == file && !file.contains('\\') => {
            Ok(Some(dir.join(file)))
        }
        _ => Err(damaged(
            &dir.join(pipeline),
            format!("it names a file outside the checkpoint ({file:?})"),
        )),
    }
}

#[derive(Default)]
struct StepStats {
    /// Of the state and of the action.
    rows: BTreeMap<&'static str, Stats>,
    /// The pictures it has numbers for: those the training data had.
    pictures: BTreeSet<String>,
}

fn read_stats(dir: &Path, pipeline: &str, step: Option<&Value>) -> Result<StepStats, Error> {
    let mut out = StepStats::default();
    let Some(path) = step
        .map(|s| state_file(dir, pipeline, s))
        .transpose()?
        .flatten()
    else {
        return Ok(out);
    };
    let mut file = Tensors::open(&path)?;
    out.pictures = file
        .entries
        .keys()
        .filter(|key| key.starts_with("observation.image"))
        .filter_map(|key| Some(key.rsplit_once('.')?.0.to_string()))
        .collect();
    for what in [STATE, ACTION] {
        let mut row = |stat: &str| file.row(&format!("{what}.{stat}"));
        let stats = Stats {
            mean: row("mean")?,
            std: row("std")?,
            min: row("min")?,
            max: row("max")?,
            q01: row("q01")?,
            q99: row("q99")?,
        };
        if stats.len().is_some() {
            out.rows.insert(what, stats);
        }
    }
    Ok(out)
}

fn shape(feature: &Value) -> Option<Vec<usize>> {
    let sizes = feature["shape"].as_array()?.iter();
    sizes.map(|n| n.as_u64()?.try_into().ok()).collect()
}

/// Width and height of a colour picture. Channels come first; old datasets had them last.
fn colour(shape: &[usize]) -> Option<(u32, u32)> {
    let (height, width) = match *shape {
        [3, height, width] | [height, width, 3] => (height, width),
        _ => return None,
    };
    Some((width.try_into().ok()?, height.try_into().ok()?))
}

fn strings(list: &Value) -> Option<Vec<String>> {
    list.as_array()?
        .iter()
        .map(|v| v.as_str().map(String::from))
        .collect()
}

fn rename_map(map: Option<&Value>) -> BTreeMap<String, String> {
    map.and_then(Value::as_object)
        .into_iter()
        .flatten()
        .filter_map(|(from, to)| Some((from.clone(), to.as_str()?.to_string())))
        .collect()
}

fn camera(input: &str, width: u32, height: u32, renames: &BTreeMap<String, String>) -> CameraInput {
    let from = renames.iter().find(|(_, to)| *to == input).map(|(f, _)| f);
    let key = from.map_or(input, String::as_str);
    let robot = key
        .strip_prefix("observation.images.")
        .or(key.strip_prefix("observation."))
        .unwrap_or(key);
    CameraInput {
        robot: robot.into(),
        input: input.into(),
        width,
        height,
        renamed: from.is_some(),
        empty: false,
    }
}

impl Checkpoint {
    /// What the camera of the input `key` is called in the dataset it was trained on.
    pub fn dataset_key(&self, key: &str) -> String {
        let renamed = |c: &&CameraInput| c.input == key && c.renamed;
        let own = self.cameras.iter().find(renamed);
        own.map_or(key.into(), |c| format!("observation.images.{}", c.robot))
    }
}

/// Marks the inputs that had no picture in training. A fine-tuned policy keeps all of its base
/// model's inputs (SmolVLA's camera1 to camera3), however many cameras its own data had.
fn mark_empty(cameras: &mut [CameraInput], pictures: &BTreeSet<String>, kind: &str) {
    // these go on without a picture (`prepare_images` and the like in LeRobot 0.7.1); any other
    // stops with an error, in training too: it had them all (GO_WITHOUT in the host's script)
    if !["smolvla", "pi0", "pi05", "pi0_fast", "xvla"].contains(&kind) {
        return;
    }
    // the training numbers have the names of before or after the renaming, by LeRobot's version
    let seen = |c: &CameraInput| {
        pictures.contains(&c.input) || pictures.contains(&format!("observation.images.{}", c.robot))
    };
    let known = cameras.iter().any(seen);
    let renamed = cameras.iter().any(|c| c.renamed);
    for c in cameras {
        c.empty = match known {
            true => !seen(c),
            false => c.robot.starts_with("empty_camera_") || renamed && !c.renamed,
        };
    }
}

/// Policies that take no text. Any other is asked for one, as a policy that reads a text and
/// gets none moves the arm all the same.
fn takes_task(kind: &str, pre: &[Value]) -> bool {
    let tokenizer = |s: &Value| {
        let name = s["registry_name"].as_str().unwrap_or_default();
        name.contains("tokenizer") && !name.contains("action_tokenizer")
    };
    pre.iter().any(tokenizer) || !["act", "diffusion", "vqbet", "tdmpc"].contains(&kind)
}

/// From each policy's own code in LeRobot 0.7.1.
fn resizes(kind: &str, config: &Value) -> Option<bool> {
    let set = |key: &str| !config[key].is_null();
    match kind {
        "act" | "vqbet" | "tdmpc" => Some(false),
        "diffusion" => Some(set("resize_shape")),
        "multi_task_dit" => Some(set("image_resize_shape")),
        "xvla" => Some(set("resize_imgs_with_padding")),
        "vla_jepa" => Some(set("resize_images_to")),
        // on unless it is switched off
        "smolvla" => Some(config.get("resize_imgs_with_padding") != Some(&Value::Null)),
        "pi0" | "pi05" | "pi0_fast" | "groot" => Some(true),
        _ => None,
    }
}

/// The files with the weights, each checked to be whole, and whether they are an adapter's.
/// The same choice as LeRobot's.
fn weights(dir: &Path, config: &Value) -> Result<(Vec<PathBuf>, bool), Error> {
    let adapter = config["use_peft"] == true && dir.join(ADAPTER).is_file();
    let single = dir.join(match adapter {
        true => "adapter_model.safetensors",
        false => "model.safetensors",
    });
    let index = dir.join("model.safetensors.index.json");
    let files = if single.exists() {
        vec![single]
    } else if !adapter && index.exists() {
        shards(dir, &index)?
    } else {
        match pickle(dir) {
            Some(file) => return Err(Error::Pickle { file }),
            None => vec![],
        }
    };
    for file in &files {
        Tensors::open(file)?;
    }
    Ok((files, adapter))
}

fn shards(dir: &Path, index: &Path) -> Result<Vec<PathBuf>, Error> {
    let index_json = json(index)?;
    let names: BTreeSet<&str> = index_json["weight_map"]
        .as_object()
        .into_iter()
        .flatten()
        .filter_map(|(_, file)| file.as_str())
        .collect();
    let plain = |file: &&str| {
        Path::new(file)
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
    };
    if names.is_empty() || !names.iter().all(plain) {
        return Err(damaged(index, "it does not name the files of the weights"));
    }
    Ok(names.into_iter().map(|file| dir.join(file)).collect())
}

fn pickle(dir: &Path) -> Option<String> {
    let mut found: Vec<String> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let kind = p.extension().unwrap_or_default().to_ascii_lowercase();
            ["bin", "pt", "pth", "ckpt", "pkl", "pickle"]
                .iter()
                .any(|k| kind == *k)
        })
        .map(|p| name(&p))
        .collect();
    found.sort();
    found.into_iter().next()
}

/// A safetensors file: 8 bytes with the header's length, the header (JSON: each tensor's type,
/// shape and place), then the numbers.
struct Tensors {
    path: PathBuf,
    file: File,
    /// Where the numbers begin.
    start: u64,
    entries: BTreeMap<String, Entry>,
}

struct Entry {
    kind: String,
    from: u64,
    to: u64,
}

/// A tensor in the header. `__metadata__` has neither of the two.
#[derive(Deserialize)]
struct Described {
    dtype: Option<String>,
    data_offsets: Option<[u64; 2]>,
}

impl Tensors {
    /// Reads the header, and checks that the numbers are all there.
    fn open(path: &Path) -> Result<Self, Error> {
        let (mut file, len) = file(path)?;
        let bad = |what: &str| damaged(path, what);
        let io = |what| Error::Io {
            file: name(path),
            what,
        };
        let mut head = [0; 8];
        if len < 8 {
            return Err(bad("it is cut short: download it again"));
        }
        file.read_exact(&mut head).map_err(io)?;
        if &head == b"version " {
            return Err(bad(
                "only Git's placeholder for the file is here: run `git lfs pull` in the checkpoint, or download it with `hf download`",
            ));
        }
        let size = u64::from_le_bytes(head);
        if size > MAX_HEADER || size > len - 8 {
            return Err(bad("it is cut short, or not a safetensors file"));
        }
        let mut text = Vec::new();
        (&mut file).take(size).read_to_end(&mut text).map_err(io)?;
        let header: BTreeMap<String, Described> =
            serde_json::from_slice(&text).map_err(|_| bad("its header is damaged"))?;

        let start = 8 + size;
        let mut entries = BTreeMap::new();
        let mut end = 0;
        for (key, tensor) in header {
            if key == "__metadata__" {
                continue;
            }
            match (tensor.dtype, tensor.data_offsets) {
                (Some(kind), Some([from, to])) if from <= to => {
                    end = end.max(to);
                    entries.insert(key, Entry { kind, from, to });
                }
                _ => return Err(bad("its header is damaged")),
            }
        }
        if end > len - start {
            return Err(damaged(
                path,
                format!(
                    "it is cut short ({len} bytes of {}): download it again",
                    start.saturating_add(end)
                ),
            ));
        }
        Ok(Self {
            path: path.into(),
            file,
            start,
            entries,
        })
    }

    /// One row of numbers, None if the file has none by that name.
    fn row(&mut self, key: &str) -> Result<Option<Vec<f64>>, Error> {
        let Some(entry) = self.entries.get(key) else {
            return Ok(None);
        };
        let bad = |what: String| damaged(&self.path, format!("{key} {what}"));
        let io = |what| Error::Io {
            file: name(&self.path),
            what,
        };
        let size = entry.to - entry.from;
        let one = match entry.kind.as_str() {
            "F32" => 4,
            "F64" | "I64" => 8,
            other => return Err(bad(format!("is in a format that is not read ({other})"))),
        };
        if size == 0 || size % one != 0 || size > MAX_ROW {
            return Err(bad(format!("has a wrong length ({size} bytes)")));
        }
        let mut raw = vec![0; size as usize];
        self.file
            .seek(SeekFrom::Start(self.start + entry.from))
            .map_err(io)?;
        self.file.read_exact(&mut raw).map_err(io)?;
        let numbers: Vec<f64> = match entry.kind.as_str() {
            "F32" => raw
                .as_chunks()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b).into())
                .collect(),
            "F64" => (raw.as_chunks().0.iter())
                .map(|b| f64::from_le_bytes(*b))
                .collect(),
            _ => (raw.as_chunks().0.iter())
                .map(|b| i64::from_le_bytes(*b) as f64)
                .collect(),
        };
        if numbers.iter().any(|n| !n.is_finite()) {
            return Err(bad(
                "is not a finite number: the policy was saved without its data's numbers".into(),
            ));
        }
        Ok(Some(numbers))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{Fixture, POST_STATS, PRE_STATS, Row, f32s, folder, tensors};
    use serde_json::json;

    /// What opening it says went wrong.
    fn why(f: &Fixture) -> String {
        f.try_open().unwrap_err().to_string()
    }

    /// A file with these bytes, opened as safetensors.
    fn raw(name: &str, bytes: &[u8]) -> Result<Tensors, Error> {
        let dir = folder(name);
        std::fs::write(dir.join("x.safetensors"), bytes).unwrap();
        Tensors::open(&dir.join("x.safetensors"))
    }

    fn with_header(header: &str) -> Vec<u8> {
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header.as_bytes());
        file
    }

    fn step<'a>(f: &'a mut Fixture, file: &'static str, name: &str) -> &'a mut Value {
        let steps = f.at(file)["steps"].as_array_mut().unwrap();
        steps
            .iter_mut()
            .find(|s| s["registry_name"] == name)
            .unwrap()
    }

    fn by_input<'a>(c: &'a Checkpoint, name: &str) -> &'a CameraInput {
        let input = format!("observation.images.{name}");
        c.cameras.iter().find(|cam| cam.input == input).unwrap()
    }

    #[test]
    fn an_act_says_what_it_takes_and_gives() {
        let c = Fixture::act("act").open();
        assert_eq!(
            (c.kind.as_str(), c.chunk, c.steps, c.history),
            ("act", 100, 100, 1)
        );
        assert_eq!((c.state, c.action), (Some(6), 6));
        assert_eq!(c.trained_on.as_deref(), Some("someone/red_cube"));
        assert_eq!((c.train_steps, c.fps), (Some(20000), None));
        assert!(!c.takes_task && !c.relative && !c.adapter);
        assert_eq!(c.resizes, Some(false));
        assert_eq!(c.norm["STATE"], "MEAN_STD");
        assert_eq!(c.norm["ACTION"], "MEAN_STD");
        let top = by_input(&c, "top");
        assert_eq!(
            (top.robot.as_str(), top.width, top.height),
            ("top", 640, 480)
        );
        assert!(!top.renamed && !top.empty);
        assert_eq!(c.cameras.len(), 2);

        let state = c.state_stats.unwrap();
        assert!((state.min.unwrap()[1] - -76.44).abs() < 1e-4);
        assert!((state.max.unwrap()[2] - 88.22).abs() < 1e-4);
        assert_eq!(state.q01, None);
        let action = c.action_stats.unwrap();
        assert!((action.mean.as_ref().unwrap()[3] - 64.663).abs() < 1e-4);
        assert_eq!(c.action_stats_in.unwrap(), action);
        assert_eq!(c.weights, [c.dir.join("model.safetensors")]);
    }

    #[test]
    fn the_numbers_of_the_actions_are_the_postprocessors() {
        let mut f = Fixture::act("after");
        f.stats_after.insert("action.mean".into(), vec![1.0; 6]);
        let c = f.open();
        assert_eq!(c.action_stats.unwrap().mean, Some(vec![1.0; 6]));
        assert_ne!(c.action_stats_in.unwrap().mean, Some(vec![1.0; 6]));
    }

    #[test]
    fn a_renamed_camera_has_the_robots_name() {
        let c = Fixture::smolvla("renamed").open();
        let (one, two) = (by_input(&c, "camera1"), by_input(&c, "camera2"));
        assert_eq!((one.robot.as_str(), one.renamed), ("top", true));
        assert_eq!((two.robot.as_str(), two.renamed), ("wrist", true));
        // its dataset has the pictures under the robot's name
        assert_eq!(c.dataset_key(&two.input), "observation.images.wrist");
        let other = "observation.images.camera3";
        assert_eq!(c.dataset_key(other), other);
        assert!(!one.empty && !two.empty);
        assert!(c.takes_task);
        assert_eq!(c.resizes, Some(true));
    }

    #[test]
    fn the_renaming_is_taken_from_the_training_if_the_preprocessor_has_none() {
        let mut f = Fixture::smolvla("train-rename");
        let rename = step(&mut f, PRE, "rename_observations_processor");
        let map = rename["config"]["rename_map"].take();
        f.at(TRAIN)["rename_map"] = map;
        assert_eq!(by_input(&f.open(), "camera1").robot, "top");
    }

    #[test]
    fn a_camera_without_training_numbers_was_empty_in_training() {
        // SmolVLA's third camera, with the numbers under the new names or (older) the old ones
        for (name, seen) in [("new", ["camera1", "camera2"]), ("old", ["top", "wrist"])] {
            let mut f = Fixture::smolvla(name);
            f.pictures(&seen);
            let c = f.open();
            assert!(by_input(&c, "camera3").empty, "{name}");
            assert!(!by_input(&c, "camera1").empty, "{name}");
        }
        // the old names, and the wrist camera was not there either
        let mut f = Fixture::smolvla("top-only");
        f.pictures(&["top"]);
        let c = f.open();
        assert!(!by_input(&c, "camera1").empty && by_input(&c, "camera2").empty);
        // one that had all three
        let mut f = Fixture::smolvla("three");
        f.pictures(&["camera1", "camera2", "camera3"]);
        assert!(!by_input(&f.open(), "camera3").empty);
    }

    #[test]
    fn without_any_pictures_numbers_the_names_decide() {
        let mut f = Fixture::smolvla("names");
        f.pictures(&[]);
        let c = f.open();
        assert!(by_input(&c, "camera3").empty);
        assert!(!by_input(&c, "camera2").empty);

        // nothing renamed: all three may have been there
        step(&mut f, PRE, "rename_observations_processor")["config"]["rename_map"] = json!({});
        assert!(f.open().cameras.iter().all(|cam| !cam.empty));
        let picture = f.at(CONFIG)["input_features"]["observation.images.camera1"].clone();
        f.at(CONFIG)["input_features"]["observation.images.empty_camera_0"] = picture;
        assert!(by_input(&f.open(), "empty_camera_0").empty);

        // an ACT stops with an error when one is missing, so it had them all
        f.at(CONFIG)["type"] = json!("act");
        assert!(f.open().cameras.iter().all(|cam| !cam.empty));
        f.pictures(&["camera1"]);
        assert!(f.open().cameras.iter().all(|cam| !cam.empty));
        // nor is it known of any other kind that it goes without (the host would refuse it)
        f.at(CONFIG)["type"] = json!("groot");
        assert!(f.open().cameras.iter().all(|cam| !cam.empty));
    }

    #[test]
    fn the_state_is_as_long_as_its_training_numbers() {
        // #4517: the config of a fine-tuned SmolVLA keeps its base model's
        let mut f = Fixture::smolvla("stale");
        for stat in ["mean", "std", "min", "max"] {
            f.stats
                .insert(format!("observation.state.{stat}"), vec![1.0; 8]);
        }
        assert_eq!(f.open().state, Some(8));
        // one that does not read the state at all has the numbers too
        let inputs = f.at(CONFIG)["input_features"].as_object_mut().unwrap();
        inputs.remove(STATE);
        assert_eq!(f.open().state, None);
    }

    #[test]
    fn inputs_the_arm_cannot_give_are_listed() {
        let mut f = Fixture::act("others");
        let inputs = &mut f.at(CONFIG)["input_features"];
        inputs["observation.environment_state"] = json!({"type": "ENV", "shape": [3]});
        inputs["observation.images.top_depth"] = json!({"type": "VISUAL", "shape": [1, 480, 640]});
        // a depth picture saved as a colour one
        inputs["observation.images.wrist_depth"] =
            json!({"type": "VISUAL", "shape": [3, 480, 640]});
        inputs["observation.effort"] = json!({"type": "STATE", "shape": [6]});
        inputs["observation.words"] = json!({"type": "LANGUAGE", "shape": [48]});
        // channels last, from an old dataset
        inputs["observation.images.side"] = json!({"type": "VISUAL", "shape": [720, 1280, 3]});
        let c = f.open();
        assert_eq!(
            c.others,
            [
                "observation.effort",
                "observation.environment_state",
                "observation.images.top_depth",
                "observation.images.wrist_depth"
            ]
        );
        let side = by_input(&c, "side");
        assert_eq!((side.width, side.height), (1280, 720));
    }

    #[test]
    fn what_a_kind_does_with_pictures() {
        let of = |kind: &str, config: Value| resizes(kind, &config);
        assert_eq!(of("act", json!({})), Some(false));
        assert_eq!(of("pi05", json!({})), Some(true));
        assert_eq!(of("smolvla", json!({})), Some(true));
        assert_eq!(
            of("smolvla", json!({"resize_imgs_with_padding": null})),
            Some(false)
        );
        assert_eq!(
            of(
                "diffusion",
                json!({"resize_shape": null, "crop_shape": [84, 84]})
            ),
            Some(false)
        );
        assert_eq!(
            of("diffusion", json!({"resize_shape": [240, 320]})),
            Some(true)
        );
        assert_eq!(of("next_year", json!({})), None);
    }

    #[test]
    fn a_text_is_asked_for_unless_the_kind_takes_none() {
        assert!(!takes_task("act", &[]));
        assert!(takes_task("groot", &[]));
        assert!(takes_task(
            "act",
            &[json!({"registry_name": "tokenizer_processor"})]
        ));
        assert!(!takes_task(
            "act",
            &[json!({"registry_name": "action_tokenizer_processor"})]
        ));
    }

    #[test]
    fn chunks_history_and_rate() {
        let mut f = Fixture::act("diffusion");
        let config = f.at(CONFIG);
        config["type"] = json!("diffusion");
        config.as_object_mut().unwrap().remove("chunk_size");
        config["horizon"] = json!(16);
        config["n_action_steps"] = json!(8);
        config["n_obs_steps"] = json!(2);
        config["fps"] = json!(30.0);
        let c = f.open();
        assert_eq!((c.chunk, c.steps, c.history, c.fps), (15, 8, 2, Some(30.0)));
        f.at(CONFIG)["n_action_steps"] = json!(99);
        f.at(CONFIG)["fps"] = json!(0);
        let c = f.open();
        assert_eq!((c.steps, c.fps), (15, None));

        // π0.5's memory
        let config = f.at(CONFIG);
        config["n_obs_steps"] = json!(1);
        config["memory_frames"] = json!(6);
        config["use_visual_memory"] = json!(false);
        assert_eq!(f.open().history, 1);
        f.at(CONFIG)["use_visual_memory"] = json!(true);
        assert_eq!(f.open().history, 6);
        // it does not say how far: LeRobot's own number, more than the present all the same
        f.at(CONFIG)["memory_frames"] = Value::Null;
        assert_eq!(f.open().history, 2);
    }

    #[test]
    fn relative_actions() {
        let mut f = Fixture::act("relative");
        f.at(CONFIG)["use_relative_actions"] = json!(true);
        assert!(f.open().relative);
        // the step is what LeRobot runs
        let relative =
            json!({"registry_name": "relative_actions_processor", "config": {"enabled": false}});
        f.at(PRE)["steps"]
            .as_array_mut()
            .unwrap()
            .insert(2, relative);
        assert!(!f.open().relative);
        step(&mut f, PRE, "relative_actions_processor")["config"]["enabled"] = json!(true);
        assert!(f.open().relative);
    }

    #[test]
    fn an_adapter_names_its_base_model() {
        let mut f = Fixture::smolvla("adapter");
        f.at(CONFIG)["use_peft"] = json!(true);
        // without its own config LeRobot loads it as a whole policy
        assert!(!f.open().adapter);
        f.files.insert(
            ADAPTER,
            json!({"base_model_name_or_path": "lerobot/smolvla_base"}),
        );
        let dir = f.write();
        // only a base model's weights are there: the adapter's are missing
        assert!(open(&dir).unwrap().weights.is_empty());
        let adapter = dir.join("adapter_model.safetensors");
        std::fs::copy(dir.join("model.safetensors"), &adapter).unwrap();
        let c = open(&dir).unwrap();
        assert!(c.adapter);
        assert_eq!(c.base.as_deref(), Some("lerobot/smolvla_base"));
        assert_eq!(c.weights, [adapter]);

        let first = fingerprint(&c).unwrap();
        std::fs::write(dir.join(ADAPTER), r#"{"base_model_name_or_path": ""}"#).unwrap();
        let c = open(&dir).unwrap();
        assert_eq!(c.base, None);
        assert_ne!(fingerprint(&c).unwrap(), first);
    }

    #[test]
    fn no_step_names_a_file_outside() {
        let mut f = Fixture::act("outside");
        for (pipeline, step) in [(PRE, 0), (POST, 1)] {
            f.at(pipeline)["steps"][step]["state_file"] = json!("../../numbers.safetensors");
            let e = open(&f.write()).unwrap_err().to_string();
            assert!(e.contains("outside the checkpoint"), "{pipeline}: {e}");
            f.at(pipeline)["steps"][step]["state_file"] = Value::Null;
        }
        open(&f.write()).unwrap();
    }

    // A pipe has no end, and would never let go of who reads it.
    #[test]
    fn a_step_that_names_no_file_has_no_fingerprint() {
        let mut f = Fixture::act("no-file");
        f.at(PRE)["steps"][0]["state_file"] = json!("numbers.safetensors");
        let dir = f.write();
        std::fs::create_dir(dir.join("numbers.safetensors")).unwrap();
        let e = fingerprint(&open(&dir).unwrap()).unwrap_err().to_string();
        assert!(e.contains("it is not a file"), "{e}");
    }

    #[test]
    fn a_base_model_has_no_numbers() {
        // smolvla_base's are under the names of the datasets it was made from
        let mut f = Fixture::smolvla("base");
        f.stats = [("so100.buffer.action.mean".to_string(), vec![1.0; 6])].into();
        let c = f.open();
        assert_eq!((&c.state_stats, &c.action_stats), (&None, &None));
        assert_eq!(c.norm["ACTION"], "MEAN_STD");
        // pi0_base's steps have no file
        for (file, name) in [
            (PRE, "normalizer_processor"),
            (POST, "unnormalizer_processor"),
        ] {
            let step = step(&mut f, file, name).as_object_mut().unwrap();
            step.remove("state_file");
        }
        assert_eq!(f.open().action_stats, None);
    }

    #[test]
    fn numbers_in_other_units_than_the_arms_are_not_used() {
        let mut f = Fixture::act("affine");
        let affine = json!({"registry_name": "joint_affine_processor", "config": {"scales": []}});
        f.at(PRE)["steps"].as_array_mut().unwrap().insert(2, affine);
        assert!(f.open().state_stats.is_some());
        step(&mut f, PRE, "joint_affine_processor")["config"]["scales"] = json!([0.0175]);
        let c = f.open();
        assert_eq!((&c.state_stats, &c.action_stats), (&None, &None));
        assert!(c.norm.is_empty());

        // the joints in another order than the arm's
        let mut f = Fixture::act("reorder");
        let reorder = json!({"registry_name": "joint_reorder_processor", "config": {"observation_indices": null}});
        f.at(PRE)["steps"]
            .as_array_mut()
            .unwrap()
            .insert(2, reorder);
        assert!(f.open().state_stats.is_some());
        step(&mut f, PRE, "joint_reorder_processor")["config"]["observation_indices"] =
            json!({"observation.state": [5, 4, 3, 2, 1, 0]});
        assert_eq!(f.open().state_stats, None);
    }

    // lerobot/g05_so101: it takes the arm's 6 numbers, and makes 20 of them for itself.
    #[test]
    fn training_numbers_of_a_state_of_its_own_are_not_the_arms() {
        let mut f = Fixture::act("own-state");
        for stat in ["mean", "std", "min", "max"] {
            f.stats
                .insert(format!("observation.state.{stat}"), vec![1.0; 20]);
        }
        let own = json!({"registry_name": "g05_embodiment_projection", "config": {}});
        f.at(PRE)["steps"].as_array_mut().unwrap().insert(2, own);
        let c = f.open();
        assert_eq!((c.state, c.state_stats, c.norm.len()), (Some(6), None, 0));
        // after the normalizer it is nobody's business
        let steps = f.at(PRE)["steps"].as_array_mut().unwrap();
        let own = steps.remove(2);
        steps.push(own);
        assert_eq!(f.open().state, Some(20));
    }

    #[test]
    fn a_training_run_opens_at_its_last_checkpoint() {
        let run = folder("run");
        let at = |step: &str| run.join("checkpoints").join(step).join("pretrained_model");
        for step in ["005000", "010000"] {
            std::fs::create_dir_all(at(step).parent().unwrap()).unwrap();
            std::fs::rename(&*Fixture::act("run-part").write(), at(step)).unwrap();
        }
        // copied without its link
        let e = open(&run).unwrap_err().to_string();
        assert!(
            e.contains("Pick one of its checkpoints: 005000, 010000"),
            "{e}"
        );
        assert_eq!(
            open(&run.join("checkpoints/005000")).unwrap().dir,
            at("005000")
        );

        std::fs::rename(run.join("checkpoints/010000"), run.join("checkpoints/last")).unwrap();
        let c = open(&run).unwrap();
        assert_eq!(c.dir, at("last"));
        assert_eq!(c.train_steps, Some(20000));
        // the directory's own step, not what was planned
        assert_eq!(open(&at("005000")).unwrap().train_steps, Some(5000));
        #[cfg(unix)]
        {
            let last = run.join("checkpoints/last");
            std::fs::rename(&last, run.join("aside")).unwrap();
            std::os::unix::fs::symlink("005000", &last).unwrap();
            assert_eq!(open(&run).unwrap().train_steps, Some(5000));
        }
    }

    #[test]
    fn what_is_not_a_policy_says_so() {
        let e = open(&folder("nothing")).unwrap_err().to_string();
        assert!(e.contains("no policy in") && !e.contains("Pick one"), "{e}");

        let mut f = Fixture::act("transformers");
        f.at(CONFIG).as_object_mut().unwrap().remove("type");
        assert!(why(&f).contains("it has no \"type\""), "{}", why(&f));
        let mut f = Fixture::act("no-action");
        f.at(CONFIG)["output_features"] = json!({});
        assert!(why(&f).contains("what an action is"), "{}", why(&f));
        for shape in [json!([]), json!([0]), json!([-6]), json!("6")] {
            f.at(CONFIG)["output_features"] = json!({"action": {"shape": shape}});
            assert!(why(&f).contains("what an action is"));
        }

        let dir = Fixture::act("json").write();
        for (bytes, says) in [
            (&b""[..], "config.json: it is empty"),
            (b"{", "config.json: it is not JSON"),
            (b"[1]", "it has no \"type\""),
        ] {
            std::fs::write(dir.join(CONFIG), bytes).unwrap();
            let e = open(&dir).unwrap_err().to_string();
            assert!(e.contains(says), "{e}");
        }
        let big = File::create(dir.join(CONFIG)).unwrap();
        big.set_len(MAX_JSON + 1).unwrap();
        assert!(open(&dir).unwrap_err().to_string().contains("far too big"));
    }

    #[test]
    fn processors_that_are_no_lists_of_steps() {
        for (i, content) in [json!([1]), json!(1), json!({}), json!({"steps": 1})]
            .into_iter()
            .enumerate()
        {
            let mut f = Fixture::act(&format!("steps-{i}"));
            *f.at(PRE) = content;
            assert!(why(&f).contains("policy_preprocessor.json: it has no list of steps"));
        }
        // steps that are nothing are only not found
        let mut f = Fixture::act("odd-steps");
        *f.at(PRE) = json!({"steps": [null, 1, "x", {"registry_name": 5}]});
        assert_eq!(f.open().state_stats, None);
    }

    #[test]
    fn an_old_checkpoint_gets_the_command_that_converts_it() {
        let mut f = Fixture::act("old-lerobot");
        f.files.remove(PRE);
        f.files.remove(POST);
        let e = why(&f);
        assert!(
            e.contains(
                "python -m lerobot.processor.migrate_policy_normalization --pretrained-path '"
            ),
            "{e}"
        );
        assert!(e.contains("old-lerobot_migrated"), "{e}");
        // only one of the two is gone: that is no old checkpoint
        let mut f = Fixture::act("half");
        f.files.remove(POST);
        assert_eq!(
            why(&f),
            "policy_postprocessor.json: it is missing: the download is not complete"
        );
    }

    #[test]
    fn a_pickle_is_refused() {
        let dir = Fixture::act("pickle").write();
        std::fs::write(dir.join("training_state.pt"), "x").unwrap();
        // next to real weights nothing reads it
        assert!(open(&dir).is_ok());
        std::fs::rename(dir.join("model.safetensors"), dir.join("pytorch_model.bin")).unwrap();
        let e = open(&dir).unwrap_err();
        assert!(
            matches!(&e, Error::Pickle { file } if file == "pytorch_model.bin"),
            "{e}"
        );
        assert!(
            e.to_string().contains("runs whatever code is inside"),
            "{e}"
        );
    }

    #[test]
    fn missing_weights_are_not_hidden() {
        let dir = Fixture::act("weightless").write();
        std::fs::rename(dir.join("model.safetensors"), dir.join("elsewhere")).unwrap();
        let c = open(&dir).unwrap();
        assert!(c.weights.is_empty());
        assert!(matches!(fingerprint(&c), Err(Error::NoWeights { .. })));
    }

    #[test]
    fn weights_in_several_files() {
        let dir = Fixture::act("shards").write();
        let one = dir.join("model-00001-of-00002.safetensors");
        std::fs::rename(dir.join("model.safetensors"), &one).unwrap();
        let index = |second: &str| {
            let map = json!({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": second, "c": second}});
            std::fs::write(dir.join("model.safetensors.index.json"), map.to_string()).unwrap();
            open(&dir)
        };
        let e = index("model-00002-of-00002.safetensors")
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("model-00002-of-00002.safetensors: it is missing"),
            "{e}"
        );
        let e = index("../two.safetensors").unwrap_err().to_string();
        assert!(e.contains("does not name the files"), "{e}");
        let two = dir.join("model-00002-of-00002.safetensors");
        std::fs::copy(&one, &two).unwrap();
        let c = index("model-00002-of-00002.safetensors").unwrap();
        assert_eq!(c.weights, [one, two]);
    }

    #[test]
    fn weights_that_are_not_all_there() {
        let dir = Fixture::act("cut").write();
        let path = dir.join("model.safetensors");
        let whole = std::fs::read(&path).unwrap();
        std::fs::write(&path, &whole[..whole.len() - 1]).unwrap();
        let e = open(&dir).unwrap_err().to_string();
        let size = whole.len();
        let says = format!(
            "model.safetensors: it is cut short ({} bytes of {size})",
            size - 1
        );
        assert!(e.contains(&says), "{e}");
        let pointer = "version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 206699736\n";
        std::fs::write(&path, pointer).unwrap();
        let e = open(&dir).unwrap_err().to_string();
        assert!(e.contains("git lfs pull"), "{e}");
    }

    #[test]
    fn a_made_up_header_is_an_error() {
        let long = |n: u64| [&n.to_le_bytes()[..], b"{}"].concat();
        for bytes in [
            vec![],
            vec![1; 7],
            long(u64::MAX),
            long(MAX_HEADER),
            long(3),
            with_header("[]"),
            with_header("{"),
            with_header(&"[".repeat(1 << 16)),
            with_header(r#"{"a": 1}"#),
            with_header(r#"{"a": {}}"#),
            with_header(r#"{"a": {"dtype": "F32", "data_offsets": [0]}}"#),
            with_header(r#"{"a": {"dtype": "F32", "data_offsets": [-1, 0]}}"#),
            with_header(r#"{"a": {"dtype": "F32", "data_offsets": [1, 0]}}"#),
            with_header(r#"{"a": {"dtype": "F32", "data_offsets": [0, 4]}}"#),
            with_header(r#"{"a": {"dtype": "F32", "data_offsets": [0, 18446744073709551615]}}"#),
        ] {
            let e = raw("made-up", &bytes).err();
            assert!(matches!(e, Some(Error::Damaged { .. })), "{bytes:?}: {e:?}");
        }
        // a header of 1 GB, in a file that is long enough for it (it takes no room on the disk)
        let dir = folder("long");
        let path = dir.join("x.safetensors");
        std::fs::write(&path, long(1 << 30)).unwrap();
        let sparse = File::options().write(true).open(&path).unwrap();
        sparse.set_len(1 << 31).unwrap();
        let e = Tensors::open(&path).err().unwrap().to_string();
        assert!(e.contains("not a safetensors file"), "{e}");
        assert!(
            raw(
                "fine",
                &with_header(r#"{"__metadata__": {"format": "pt"}}"#)
            )
            .is_ok()
        );
    }

    #[test]
    fn no_damage_to_the_numbers_makes_it_panic() {
        let whole = tensors(&[
            f32s("action.mean", &[1.0; 6]),
            f32s("action.std", &[2.0; 6]),
        ]);
        let dir = folder("damage");
        let path = dir.join("x.safetensors");
        let read = |bytes: &[u8]| {
            std::fs::write(&path, bytes).unwrap();
            Tensors::open(&path).and_then(|mut t| Ok((t.row("action.mean")?, t.row("action.std")?)))
        };
        assert!(read(&whole).is_ok());
        for end in 0..whole.len() {
            assert!(read(&whole[..end]).is_err(), "{end} bytes");
        }
        for at in 0..whole.len() {
            for flip in [0x01, 0x80, 0xff] {
                let mut bytes = whole.clone();
                bytes[at] ^= flip;
                let _ = read(&bytes);
            }
        }
    }

    #[test]
    fn the_kinds_of_numbers() {
        let eight =
            |kind: &'static str, bytes: [u8; 8]| -> Row { (kind.into(), kind, bytes.into()) };
        let mut file = raw(
            "kinds",
            &tensors(&[
                f32s("F32", &[1.5, -2.0]),
                eight("F64", 0.1f64.to_le_bytes()),
                eight("I64", (-7i64).to_le_bytes()),
                eight("U64", [0; 8]),
                f32s("none", &[]),
                f32s("nan", &[1.0, f64::NAN]),
                f32s("long", &vec![0.0; 1 << 15]),
                ("odd".into(), "F32", vec![0; 6]),
            ]),
        )
        .unwrap();
        assert_eq!(file.row("F32").unwrap(), Some(vec![1.5, -2.0]));
        assert_eq!(file.row("F64").unwrap(), Some(vec![0.1]));
        assert_eq!(file.row("I64").unwrap(), Some(vec![-7.0]));
        assert_eq!(file.row("nothing").unwrap(), None);
        let mut why = |key: &str| file.row(key).unwrap_err().to_string();
        assert!(why("U64").contains("U64 is in a format that is not read"));
        assert!(why("nan").contains("nan is not a finite number"));
        for key in ["none", "long", "odd"] {
            assert!(why(key).contains("wrong length"), "{key}");
        }
    }

    #[test]
    fn a_state_file_stays_inside_the_checkpoint() {
        let mut f = Fixture::act("outside");
        for file in [
            "../x.safetensors",
            "/etc/passwd",
            "a/b",
            "..",
            ".",
            "",
            "./x",
            "x/",
            "a\\b",
        ] {
            step(&mut f, PRE, "normalizer_processor")["state_file"] = json!(file);
            assert!(
                why(&f).contains("names a file outside the checkpoint"),
                "{file}"
            );
        }
        step(&mut f, PRE, "normalizer_processor")["state_file"] = json!("gone.safetensors");
        assert!(why(&f).contains("gone.safetensors: it is missing"));
        // (it is a directory)
        let dir = Fixture::act("dir").write();
        std::fs::rename(dir.join(PRE_STATS), dir.join("aside")).unwrap();
        std::fs::create_dir(dir.join(PRE_STATS)).unwrap();
        assert!(
            open(&dir)
                .unwrap_err()
                .to_string()
                .contains("it is not a file")
        );
    }

    #[test]
    fn the_fingerprint_is_of_everything_that_matters() {
        let f = Fixture::act("print");
        let of = |dir: &Path| fingerprint(&open(dir).unwrap()).unwrap();
        let first = of(&f.write());
        assert!(
            first.len() == 12 && first.chars().all(|c| c.is_ascii_hexdigit()),
            "{first}"
        );
        assert_eq!(of(&f.write()), first);
        for file in [
            CONFIG,
            PRE,
            POST,
            PRE_STATS,
            POST_STATS,
            "model.safetensors",
        ] {
            let dir = f.write();
            let mut bytes = std::fs::read(dir.join(file)).unwrap();
            match file.ends_with("json") {
                true => bytes.push(b' '),
                false => *bytes.last_mut().unwrap() ^= 1,
            }
            std::fs::write(dir.join(file), bytes).unwrap();
            assert_ne!(of(&dir), first, "{file}");
        }
        // a space at the end of one file, or at the start of the next
        let moved = [(CONFIG, " ", ""), (PRE, "", " ")].map(|(file, after, before)| {
            let dir = f.write();
            let text = std::fs::read_to_string(dir.join(file)).unwrap();
            std::fs::write(dir.join(file), format!("{before}{text}{after}")).unwrap();
            of(&dir)
        });
        assert_ne!(moved[0], moved[1]);
        // where it was trained does not change what it does
        let dir = f.write();
        std::fs::write(dir.join(TRAIN), "{}").unwrap();
        assert_eq!(of(&dir), first);
    }
}
