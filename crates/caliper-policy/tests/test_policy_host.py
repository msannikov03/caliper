"""The script that runs a policy, against LeRobot itself. Nothing here is trained: the policies have
random weights, which is all it takes to compare numbers.

    PYTHON -B -m pytest crates/caliper-policy/tests/test_policy_host.py

with a PYTHON that has LeRobot (0.4.4 to 0.7.1). CALIPER_REAL_POLICY=DIR also runs a real checkpoint.
"""

import builtins
import importlib.util
import io
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("lerobot")
import torch  # noqa: E402
from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature  # noqa: E402
from lerobot.policies.act.configuration_act import ACTConfig  # noqa: E402
from lerobot.policies.factory import get_policy_class, make_pre_post_processors  # noqa: E402
from lerobot.policies.utils import prepare_observation_for_inference  # noqa: E402
from PIL import Image  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

HOST = Path(__file__).parents[1] / "host" / "caliper_policy_host.py"
FRONT, WRIST = "observation.images.front", "observation.images.wrist"
SIZE = (128, 96)
JOINTS = [f"{j}.pos" for j in "shoulder_pan shoulder_lift elbow_flex wrist_flex wrist_roll gripper".split()]
MPS = torch.backends.mps.is_available()
DEVICES = ["cpu", pytest.param("mps", marks=pytest.mark.skipif(not MPS, reason="no mps"))]
CUDA = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no cuda"))

spec = importlib.util.spec_from_file_location("caliper_policy_host", HOST)
host = importlib.util.module_from_spec(spec)
spec.loader.exec_module(host)


# ---- policies ----


def features(cameras=(FRONT, WRIST)):
    inputs = {"observation.state": PolicyFeature(FeatureType.STATE, (6,))}
    inputs |= {key: PolicyFeature(FeatureType.VISUAL, (3, SIZE[1], SIZE[0])) for key in cameras}
    return {"input_features": inputs, "output_features": {"action": PolicyFeature(FeatureType.ACTION, (6,))}}


def act_config(**more):
    small = {"dim_model": 64, "n_heads": 4, "dim_feedforward": 128, "n_encoder_layers": 1}
    small |= {"n_vae_encoder_layers": 1, "latent_dim": 8, "pretrained_backbone_weights": None}
    return ACTConfig(**{**features(), "chunk_size": 12, "n_action_steps": 8, "device": "cpu", **small, **more})


def made_up_stats(config):
    rng, stats = np.random.default_rng(3), {}
    for key, f in {**config.input_features, **config.output_features}.items():
        shape = (3, 1, 1) if f.type is FeatureType.VISUAL else f.shape
        low, wide = rng.uniform(-40, 0, shape), rng.uniform(5, 40, shape)
        if f.type is FeatureType.VISUAL:
            low, wide = rng.uniform(0, 0.2, shape), rng.uniform(0.5, 0.8, shape)
        numbers = {"min": low, "max": low + wide, "mean": low + wide / 2, "std": wide / 4}
        numbers |= {"q01": low + wide / 100, "q99": low + wide * 0.99}
        stats[key] = {name: torch.tensor(v, dtype=torch.float32) for name, v in numbers.items()}
    return stats


def save(config, directory, processors=None):
    torch.manual_seed(1)
    policy = get_policy_class(config.type)(config)
    policy.save_pretrained(directory)
    stats = made_up_stats(config)
    pre, post = processors(config, stats) if processors else make_pre_post_processors(config, dataset_stats=stats)
    pre.save_pretrained(directory)
    post.save_pretrained(directory)
    # As training leaves it: the name of the ImageNet weights, and a device this machine may not have.
    edit(directory / "config.json", device="cuda")
    if hasattr(config, "pretrained_backbone_weights"):
        edit(directory / "config.json", pretrained_backbone_weights="ResNet18_Weights.IMAGENET1K_V1")
    return directory


def edit(file, **values):
    file.write_text(json.dumps({**json.loads(file.read_text()), **values}))


@pytest.fixture(scope="session")
def act(tmp_path_factory):
    return save(act_config(), tmp_path_factory.mktemp("act"))


@pytest.fixture
def copy_of_act(act, tmp_path):
    for f in act.iterdir():
        (tmp_path / f.name).write_bytes(f.read_bytes())
    return tmp_path


# ---- observations ----


def jpeg(seed, size=SIZE):
    pixels = np.random.default_rng(seed).integers(0, 256, (6, 8, 3), dtype=np.uint8)
    out = io.BytesIO()
    Image.fromarray(pixels).resize(size, Image.BICUBIC).save(out, "JPEG", quality=90)
    return out.getvalue()


def observation(n, size=SIZE, keys=(FRONT, WRIST)):
    state = np.random.default_rng(n).uniform(-30, 30, 6).round(3).tolist()
    return {"state": state, "pictures": {key: jpeg(10 * n + i, size) for i, key in enumerate(keys)}}


def message(obs, n=1, task="pick", size=SIZE, before=()):
    """An observation as the script has it once it has read an ask, with those `before` it."""

    def moment(obs):
        images = [{"key": k, "width": size[0], "height": size[1]} for k in obs["pictures"]]
        return {"state": obs["state"], "images": images, "pictures": [*obs["pictures"].values()]}

    return {"id": n, "task": task, **moment(obs), "before": [moment(o) for o in before]}


def lerobots_own(directory, observations, device="cpu", policy=None, before=lambda n: None):
    """What LeRobot's own loop does: an observation and an action a step."""
    config = PreTrainedConfig.from_pretrained(str(directory))
    config.device, config.pretrained_path = device, Path(directory)
    if hasattr(config, "pretrained_backbone_weights"):
        config.pretrained_backbone_weights = None
    policy = policy or get_policy_class(config.type).from_pretrained(str(directory), config=config)
    pre, post = make_pre_post_processors(
        config, str(directory), preprocessor_overrides={"device_processor": {"device": device}}
    )
    try:
        from lerobot.processor import bind_relative_anchor
    except ImportError:
        pass
    else:
        bind_relative_anchor(policy, pre)
    policy.reset()
    actions = []
    for n, obs in enumerate(observations):
        before(n)
        frame = {"observation.state": np.array(obs["state"], dtype=np.float32)}
        for key, data in obs["pictures"].items():
            frame[key] = np.array(Image.open(io.BytesIO(data)))
        amp = device == "cuda" and getattr(config, "use_amp", False)
        with torch.inference_mode(), torch.autocast("cuda", enabled=amp):
            frame = prepare_observation_for_inference(frame, torch.device(device), "pick", "so101_follower")
            actions.append(post(policy.select_action(pre(frame))).squeeze(0).cpu().numpy())
    return np.array(actions)


# ---- the process ----


class Process:
    """The script as the app runs it. `patch` is code that runs in it before `main`, for what no
    policy does on request."""

    def __init__(self, directory, device="cpu", patch=None, tmp=None, options=(), **env):
        command = [sys.executable, "-E", "-u", *options]
        if patch:
            load = f"import importlib.util as u; s = u.spec_from_file_location('h', {str(HOST)!r})\n"
            load += "h = u.module_from_spec(s); s.loader.exec_module(h)\n"
            command += ["-c", f"{load}{patch}\nh.main()"]
        else:
            command.append(str(HOST))
        self.errors = open(os.path.join(tmp, "stderr"), "w+b") if tmp else subprocess.DEVNULL
        self.child = subprocess.Popen(
            [*command, str(directory), "--device", device],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.errors,
            env={**os.environ, **env},
        )
        self.lines = queue.Queue()
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.child.stdout:
            self.lines.put(line)
        self.lines.put(b"")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.child.kill()
        self.child.wait()

    def send(self, data):
        self.child.stdin.write(data if isinstance(data, bytes) else json.dumps(data).encode() + b"\n")
        self.child.stdin.flush()

    def hear(self, seconds=120):
        """The next message; None when stdout has closed."""
        line = self.lines.get(timeout=seconds)
        return json.loads(line) if line else None

    def ask(self, n, obs, before=(), size=SIZE, **more):
        asked = message(obs, n, size=size, before=before)
        pictures = []
        for moment in [*asked["before"], asked]:
            for image, data in zip(moment["images"], moment["pictures"], strict=True):
                image["bytes"] = len(data)
            pictures += moment.pop("pictures")
        if not before:
            del asked["before"]
        self.send({"type": "ask", **asked, **more})
        self.send(b"".join(pictures))

    def answer(self, n, obs, **more):
        self.ask(n, obs, **more)
        return self.hear()

    def said(self):
        self.errors.seek(0)
        return self.errors.read().decode()


# ---- the same numbers ----


@pytest.mark.parametrize("device", DEVICES)
def test_a_chunk_is_what_lerobot_plays_step_by_step(act, device):
    observations = [observation(n) for n in range(16)]
    own = lerobots_own(act, observations, device)
    with Process(act, device) as p:
        ready = p.hear()
        assert ready.pop("warmMs") > 0
        version = importlib.import_module("lerobot").__version__
        assert ready == {
            "type": "ready", "kind": "act", "device": device, "chunk": 12, "steps": 8, "lerobot": version
        }  # fmt: skip
        for n, first in enumerate((0, 8)):
            chunk = p.answer(n + 5, observations[first])
            assert (chunk["type"], chunk["id"]) == ("chunk", n + 5)
            actions = np.array(chunk["actions"])
            assert actions.shape == (12, 6)
            np.testing.assert_allclose(actions[:8], own[first : first + 8], atol=2e-3)
            ms = chunk["ms"]
            assert 0 < ms["pictures"] < ms["total"] and 0 < ms["policy"] < ms["total"]
    # (Not the same answer whatever it sees.)
    assert np.abs(own[0] - own[8]).max() > 0.02


def test_all_of_a_chunk_is_what_lerobots_runner_predicts(act):
    prediction = pytest.importorskip("lerobot.inference.prediction")
    runner = host.Runner(act, "cpu")
    obs = message(observation(1))
    rows, _ = runner.answer(obs)
    spec = runner.policy.chunk_inference_spec()
    prepared = runner.pre(runner.observation(obs))
    own = prediction.predict_chunk(
        runner.policy, runner.post, prepared, spec=spec, mode=prediction.ExecutionMode.CHUNK,
        canonical_action_dim=6, model_action_dim=None, device="cpu",
    )  # fmt: skip
    # Its rows are the ones to play; ours are all of them.
    assert (spec.prediction_steps, spec.execution_steps) == (len(rows), 8)
    np.testing.assert_allclose(rows[:8], own.canonical_actions.numpy(), atol=1e-4)


def test_actions_relative_to_the_state_are_turned_back(tmp_path):
    steps = pytest.importorskip("lerobot.processor.relative_action_processor")
    from lerobot.processor import (
        AddBatchDimensionProcessorStep,
        DeviceProcessorStep,
        NormalizerProcessorStep,
        PolicyProcessorPipeline,
        UnnormalizerProcessorStep,
    )
    from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action

    def relative(config, stats):
        known = {**config.input_features, **config.output_features}
        norm = config.normalization_mapping
        step = steps.RelativeActionsProcessorStep(True, ["gripper"], JOINTS)
        pre = [AddBatchDimensionProcessorStep(), step, DeviceProcessorStep("cpu")]
        pre.append(NormalizerProcessorStep(features=known, norm_map=norm, stats=stats))
        post = [UnnormalizerProcessorStep(features=config.output_features, norm_map=norm, stats=stats)]
        post += [steps.AbsoluteActionsProcessorStep(True, step), DeviceProcessorStep("cpu")]
        return (
            PolicyProcessorPipeline(steps=pre, name="policy_preprocessor"),
            PolicyProcessorPipeline(
                steps=post, name="policy_postprocessor",
                to_transition=policy_action_to_transition, to_output=transition_to_policy_action,
            ),
        )  # fmt: skip

    save(act_config(), tmp_path / "relative", relative)
    save(act_config(), tmp_path / "absolute")
    # The state goes on changing while the chunk is played; what counts is the one it was asked with.
    observations = [observation(n) for n in range(8)]
    own = lerobots_own(tmp_path / "relative", observations)
    runner = host.Runner(tmp_path / "relative", "cpu")
    runner.warm_up()
    assert runner.whole
    rows = np.array(runner.answer(message(observations[0]))[0])
    np.testing.assert_allclose(rows[:8], own, atol=1e-3)
    plain = np.array(host.Runner(tmp_path / "absolute", "cpu").answer(message(observations[0]))[0])
    added = np.array(observations[0]["state"][:5] + [0])
    np.testing.assert_allclose(rows, plain + added, atol=1e-3)


def test_quantiles_too(tmp_path):
    modes = dict.fromkeys(["VISUAL", "STATE", "ACTION"], NormalizationMode.QUANTILES)
    modes["VISUAL"] = NormalizationMode.IDENTITY
    save(act_config(normalization_mapping=modes), tmp_path)
    own = lerobots_own(tmp_path, [observation(2)] * 8)
    rows, _ = host.Runner(tmp_path, "cpu").answer(message(observation(2)))
    np.testing.assert_allclose(rows[:8], own, atol=1e-3)


def test_a_postprocessor_that_cannot_take_a_chunk_gets_row_by_row(act):
    want = host.Runner(act, "cpu").answer(message(observation(1)))[0]

    def last_row_only(post):
        return lambda actions: post(actions[:, -1] if actions.ndim == 3 else actions)

    def no_chunk(post):
        def one(actions):
            assert actions.ndim == 2
            return post(actions)

        return one

    def every_row_the_first(post):  # right in shape, wrong in numbers
        return lambda actions: post(actions if actions.ndim == 2 else actions[:, :1].expand_as(actions))

    for spoil in (last_row_only, no_chunk, every_row_the_first):
        runner = host.Runner(act, "cpu")
        runner.post = spoil(runner.post)
        np.testing.assert_allclose(runner.answer(message(observation(1)))[0], want, atol=1e-4)
        assert not runner.whole
        np.testing.assert_allclose(runner.answer(message(observation(1)))[0], want, atol=1e-4)


def diffusion_config(**more):
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig

    small = {"down_dims": (32, 64), "num_inference_steps": 3, "spatial_softmax_num_keypoints": 8}
    small |= {"horizon": 16, "n_action_steps": 6, "crop_shape": None, "diffusion_step_embed_dim": 32}
    small |= {"pretrained_backbone_weights": None}
    return DiffusionConfig(**{**features(), "n_obs_steps": 1, "device": "cpu", **small, **more})


@pytest.mark.parametrize("moments", [1, 2, 3])
def test_diffusion_looks_back_as_in_lerobot(tmp_path, moments):
    pytest.importorskip("diffusers")
    save(diffusion_config(n_obs_steps=moments), tmp_path)
    observations = [observation(n) for n in range(12)]
    own = lerobots_own(tmp_path, observations, before=lambda n: n % 6 or torch.manual_seed(n))
    runner = host.Runner(tmp_path, "cpu")
    runner.warm_up()
    for first in (0, 6):
        # (before the first one there is only itself)
        before = [observations[max(first - k, 0)] for k in range(moments - 1, 0, -1)]
        torch.manual_seed(first)
        rows, _ = runner.answer(message(observations[first], before=before))
        # all there is from the present on, not only the six that LeRobot plays
        assert np.shape(rows) == (16 - (moments - 1), 6)
        np.testing.assert_allclose(rows[:6], own[first : first + 6], atol=1e-3)
        if moments > 1:
            torch.manual_seed(first)
            still, _ = runner.answer(message(observations[first], before=[observations[first + 3]] * len(before)))
            assert np.abs(np.array(still) - rows).max() > 1e-3, "it does not go by the earlier ones"
    with pytest.raises(host.Refused, match=f"looks at {moments - 1} earlier moments, not {moments}"):
        runner.answer(message(observations[0], before=observations[:moments]))


def test_the_earlier_moments_come_over_the_wire(tmp_path):
    pytest.importorskip("diffusers")
    save(diffusion_config(n_obs_steps=2), tmp_path)
    seen = "answer = h.Runner.answer\ndef seeded(self, m):\n    h.sys.modules['torch'].manual_seed(5)\n"
    seen += "    return answer(self, m)\nh.Runner.answer = seeded"
    with Process(tmp_path, patch=seen) as p:
        ready = p.hear()
        assert (ready["chunk"], ready["steps"]) == (15, 6)
        got = p.answer(1, observation(4), before=[observation(3)])
        runner = host.Runner(tmp_path, "cpu")
        torch.manual_seed(5)
        want, _ = runner.answer(message(observation(4), before=[observation(3)]))
        np.testing.assert_allclose(got["actions"], want, atol=1e-3)
        # without them that ask fails, and the next is understood
        assert "looks at 1 earlier moments, not 0" in p.answer(2, observation(4))["message"]
        assert p.answer(3, observation(4), before=[observation(3)])["type"] == "chunk"


def smolvla_config(home, cameras):
    """SmolVLA around a language model of a few thousand numbers, with a tokenizer of a few words. All
    of it is made here: nothing comes from the Hub."""
    transformers = pytest.importorskip("transformers")
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from tokenizers import Tokenizer, models, pre_tokenizers

    special = ["<pad>", "<unk>", "<bos>", "<eos>", "<image>", "<fake_token_around_image>", "<global-img>"]
    words = {w: n for n, w in enumerate([*special, "<end_of_utterance>", "pick", "place", "\n"])}
    tokenizer = Tokenizer(models.WordLevel(words, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("\n", "isolated")
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", unk_token="<unk>", bos_token="<bos>", eos_token="<eos>",
        extra_special_tokens={
            "image_token": "<image>", "fake_image_token": "<fake_token_around_image>",
            "global_image_token": "<global-img>", "end_of_utterance_token": "<end_of_utterance>",
        },
    )  # fmt: skip
    text = {"model_type": "llama", "hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 2}
    text |= {"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "vocab_size": len(words)}
    text |= {"pad_token_id": 0, "bos_token_id": 2, "eos_token_id": 3}
    eyes = {"hidden_size": 32, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2}
    eyes |= {"image_size": 64, "patch_size": 16}
    transformers.SmolVLMConfig(
        text_config=text, vision_config=eyes, scale_factor=2, image_token_id=4, pad_token_id=0
    ).save_pretrained(home)
    transformers.SmolVLMProcessor(
        transformers.SmolVLMImageProcessor(), tokenizer, transformers.SmolVLMVideoProcessor(), image_seq_len=4
    ).save_pretrained(home)
    return SmolVLAConfig(
        **features(cameras), chunk_size=12, n_action_steps=8, device="cpu", num_steps=2, num_vlm_layers=2,
        resize_imgs_with_padding=(64, 64), vlm_model_name=str(home), load_vlm_weights=False,
    )  # fmt: skip


def test_smolvla_goes_on_without_the_camera_it_never_had(tmp_path):
    """A fine-tuned one keeps its base's three inputs, whatever its own arm had."""
    keys = [f"observation.images.camera{n}" for n in (1, 2, 3)]
    config = smolvla_config(tmp_path / "vlm", keys)
    save(config, tmp_path / "policy")
    runner = host.Runner(tmp_path / "policy", "cpu")
    runner.warm_up()
    played = []
    for there in (keys[:2], keys[:1], keys):
        obs = observation(1, keys=there)
        own = lerobots_own(tmp_path / "policy", [obs] * 8, before=lambda n: n or torch.manual_seed(5))
        torch.manual_seed(5)
        rows, _ = runner.answer(message(obs))
        assert np.shape(rows) == (12, 6)
        np.testing.assert_allclose(rows[:8], own, atol=1e-3)
        played.append(own)
    # (Each picture counts.)
    assert np.abs(played[0] - played[1]).max() > 1e-3 and np.abs(played[0] - played[2]).max() > 1e-3
    with pytest.raises(host.Refused, match="at least one picture of .*camera1, .*camera3"):
        runner.answer(message(observation(1, keys=())))
    with Process(tmp_path / "policy", HF_HUB_OFFLINE="1") as p:
        assert p.hear()["kind"] == "smolvla"
        assert p.answer(1, observation(1, keys=keys[:2]))["type"] == "chunk"


@pytest.mark.parametrize("kind", ["smolvla", "pi0", "pi05", "pi0_fast", "xvla", "act", "groot", "evo1", "dm05"])
def test_who_goes_on_without_a_picture(act, kind):
    """The rule alone, for the kinds too big to build here."""
    runner = host.Runner(act, "cpu")
    runner.config = type("Config", (), {"type": kind})()
    assert set(runner.observation(message(observation(1)))) >= {FRONT, WRIST}
    one, none = message(observation(1, keys=(FRONT,))), message(observation(1, keys=()))
    if kind in ("smolvla", "pi0", "pi05", "pi0_fast", "xvla"):
        batch = runner.observation(one)
        assert FRONT in batch and WRIST not in batch
        with pytest.raises(host.Refused, match="at least one picture"):
            runner.observation(none)
    else:
        for asked in (one, none):
            with pytest.raises(host.Refused, match=f"also needs the picture .*{WRIST}"):
                runner.observation(asked)


def test_an_adapter_goes_on_top_of_its_base(copy_of_act, tmp_path_factory):
    peft = pytest.importorskip("peft")
    base, adapter = copy_of_act, tmp_path_factory.mktemp("adapter")
    for f in base.iterdir():
        if f.suffix != ".safetensors" or "processor" in f.name:
            (adapter / f.name).write_bytes(f.read_bytes())
    edit(adapter / "config.json", use_peft=True)
    config = PreTrainedConfig.from_pretrained(str(base))
    config.device, config.pretrained_backbone_weights = "cpu", None
    policy = get_policy_class("act").from_pretrained(str(base), config=config)
    policy.name_or_path = str(base)
    lora = peft.LoraConfig(r=4, target_modules=["linear1", "linear2"], init_lora_weights=False)
    policy = peft.get_peft_model(policy, lora).eval()
    policy.save_pretrained(adapter)

    observations = [observation(1)] * 8
    own = lerobots_own(adapter, observations, policy=policy)
    with Process(adapter) as p:
        assert p.hear()["kind"] == "act"
        rows = np.array(p.answer(1, observations[0])["actions"])
    np.testing.assert_allclose(rows[:8], own, atol=1e-3)
    assert np.abs(rows[:8] - lerobots_own(base, observations)).max() > 0.01

    (base / "old.pt").touch()
    with pytest.raises(host.Refused, match="has old.pt"):
        host.Runner(adapter, "cpu")


def test_an_adapter_without_peft_says_what_to_install(copy_of_act, monkeypatch):
    edit(copy_of_act / "config.json", use_peft=True)
    (copy_of_act / "adapter_config.json").write_text("{}")
    monkeypatch.setitem(sys.modules, "peft", None)
    with pytest.raises(host.Refused, match="pip install peft"):
        host.Runner(copy_of_act, "cpu")


def test_use_peft_without_an_adapter_is_a_whole_policy(copy_of_act):
    # As in LeRobot: a base model that is only going to be trained with one.
    edit(copy_of_act / "config.json", use_peft=True)
    host.Runner(copy_of_act, "cpu").warm_up()


# ---- what goes in ----


def test_an_observation_is_what_lerobot_makes_of_one(act):
    runner = host.Runner(act, "cpu")
    obs = observation(1)
    red = io.BytesIO()
    Image.new("RGB", SIZE, (250, 10, 10)).save(red, "JPEG")
    obs["pictures"][FRONT] = red.getvalue()
    got = []
    process = runner.pre
    runner.pre = lambda batch: got.append(dict(batch)) or process(batch)
    runner.answer(message(obs, task="pick the cube"))
    batch = got[0]
    assert set(batch) == {"observation.state", FRONT, WRIST, "task", "robot_type"}
    assert batch["task"] == "pick the cube"
    assert batch["observation.state"].dtype == torch.float32
    assert batch["observation.state"].tolist() == [pytest.approx(obs["state"])]
    picture = batch[FRONT]
    assert (picture.dtype, tuple(picture.shape)) == (torch.float32, (1, 3, SIZE[1], SIZE[0]))
    np.testing.assert_allclose(picture.mean((0, 2, 3)), np.array([250, 10, 10]) / 255, atol=0.02)
    assert 0 <= batch[WRIST].min() < 0.3 and 0.7 < batch[WRIST].max() <= 1


def test_a_camera_may_have_its_colours_last(copy_of_act):
    """As an old dataset has them: the pictures are given to the policy the same way."""
    want = host.Runner(copy_of_act, "cpu").answer(message(observation(1)))[0]
    config = json.loads((copy_of_act / "config.json").read_text())
    config["input_features"][FRONT]["shape"] = [SIZE[1], SIZE[0], 3]
    edit(copy_of_act / "config.json", input_features=config["input_features"])
    runner = host.Runner(copy_of_act, "cpu")
    assert runner.cameras[FRONT] == SIZE
    np.testing.assert_allclose(runner.answer(message(observation(1)))[0], want)


def test_pictures_go_by_the_policys_keys_whatever_the_training_renamed(copy_of_act):
    want = host.Runner(copy_of_act, "cpu").answer(message(observation(1)))[0]
    file = copy_of_act / "policy_preprocessor.json"
    pipeline = json.loads(file.read_text())
    assert pipeline["steps"][0]["registry_name"] == "rename_observations_processor"
    pipeline["steps"][0]["config"]["rename_map"] = {FRONT: WRIST, WRIST: FRONT}
    file.write_text(json.dumps(pipeline))
    got = host.Runner(copy_of_act, "cpu").answer(message(observation(1)))[0]
    np.testing.assert_allclose(got, want, atol=1e-4)


def test_one_ask_may_fail(act):
    good = observation(1)
    front, wrist = good["pictures"][FRONT], good["pictures"][WRIST]
    with Process(act) as p:
        p.hear()
        first = p.answer(1, good)["actions"]
        for n, (pictures, more, why) in enumerate(
            [
                ({FRONT: front, WRIST: wrist}, {"state": [0.0] * 5}, "a state of 6 numbers, not 5"),
                ({FRONT: front, WRIST: wrist}, {"state": [float("nan")] * 6}, "not finite"),
                ({FRONT: front}, {}, f"also needs the picture {WRIST}"),
                ({FRONT: front, "observation.images.top": wrist}, {}, "no picture observation.images.top"),
                ({FRONT: front, WRIST: b"no picture"}, {}, f"{WRIST} is no JPEG"),
                ({FRONT: front, WRIST: wrist[:-900]}, {}, f"{WRIST} is no JPEG"),
                ({FRONT: front, WRIST: jpeg(1, (64, 48))}, {}, f"{WRIST} is 64x48, not 128x96"),
            ]
        ):
            answer = p.answer(n + 2, {**good, "pictures": pictures}, **more)
            assert (answer["type"], answer["id"]) == ("error", n + 2), answer
            assert why in answer["message"]
        p.send({"type": "reset"})
        assert p.answer(20, good)["actions"] == first


def test_a_number_that_is_not_finite_is_never_sent(copy_of_act):
    file = copy_of_act / "model.safetensors"
    weights = load_file(file)
    weights["model.action_head.bias"][2] = float("nan")
    save_file(weights, file)
    with Process(copy_of_act) as p:
        assert p.hear()["type"] == "ready"
        for n in (1, 2):
            answer = p.answer(n, observation(1))
            assert (answer["type"], answer["id"]) == ("error", n)
            assert "not a finite number" in answer["message"]


# ---- what is not loaded ----


@pytest.mark.parametrize("name", ["pytorch_model.bin", "a.pt", "a.pth", "a.CKPT", "a.pkl", "a.pickle"])
def test_pickles_are_refused_before_anything_is_imported(copy_of_act, tmp_path_factory, name):
    (copy_of_act / name).touch()
    with Process(copy_of_act, tmp=tmp_path_factory.mktemp("log"), options=("-X", "importtime")) as p:
        answer = p.hear()
        assert answer["type"] == "error" and "id" not in answer
        assert name in answer["message"] and "safetensors" in answer["message"]
        assert p.child.wait(10) == 1
        imported = re.findall(r"\| +([\w.]+)$", p.said(), re.MULTILINE)
        assert "argparse" in imported and not {"numpy", "torch", "lerobot"} & set(imported)


@pytest.mark.parametrize(
    "step",
    [
        {"class": "subprocess.Popen", "config": {"args": ["touch", "ran"]}},
        {"class": "lerobot_evil.Step"},
        {"registry_name": None, "class": "subprocess.Popen", "config": {"args": ["touch", "ran"]}},
        {"registry_name": "action_tokenizer_processor", "config": {"trust_remote_code": True}},
    ],
)
def test_a_checkpoint_cannot_bring_its_own_code(copy_of_act, monkeypatch, step):
    monkeypatch.chdir(copy_of_act)
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        file = copy_of_act / name
        before = file.read_text()
        pipeline = json.loads(before)
        pipeline["steps"].append(step)
        file.write_text(json.dumps(pipeline))
        with pytest.raises(host.Refused, match=name):
            host.start(copy_of_act, "cpu")
        file.write_text(before)
    assert not Path("ran").exists()


def test_missing_weights_are_not_left_random(copy_of_act):
    file = copy_of_act / "model.safetensors"
    weights = load_file(file)
    del weights["model.action_head.weight"]
    save_file(weights, file)
    with pytest.raises(host.Refused, match=r"1 parts of the policy \(model.action_head.weight\)"):
        host.Runner(copy_of_act, "cpu")


def test_policies_that_look_back_or_need_more_are_refused(copy_of_act):
    config = PreTrainedConfig.from_pretrained(str(copy_of_act))
    assert host.steps_back(config) == 0
    for name, value in [("n_obs_steps", 2), ("use_visual_memory", True)]:
        other = PreTrainedConfig.from_pretrained(str(copy_of_act))
        setattr(other, name, value)
        with pytest.raises(host.Refused, match="act policy looks back"):
            host.steps_back(other)

    config = json.loads((copy_of_act / "config.json").read_text())
    for key, feature in [
        ("observation.environment_state", {"type": "ENV", "shape": [4]}),
        ("observation.images.depth", {"type": "VISUAL", "shape": [1, 96, 128]}),
    ]:
        edit(copy_of_act / "config.json", input_features={**config["input_features"], key: feature})
        with pytest.raises(host.Refused, match=key):
            host.Runner(copy_of_act, "cpu")


def test_the_state_is_as_wide_as_its_training_numbers(act):
    """A fine-tuned policy's config may still have its base model's width."""
    pre = host.Runner(act, "cpu").pre
    assert host.numbers_read(32, pre) == 6
    assert host.numbers_read(6, pre) == 6
    assert host.numbers_read(4, pre) == 4
    assert host.numbers_read(32, None) == 32


def test_a_newer_config_is_named_as_the_likely_reason(copy_of_act):
    edit(copy_of_act / "config.json", from_the_future=1)
    with pytest.raises(host.Refused, match=r"LeRobot 0\.\d\.\d cannot read .* newer"):
        host.Runner(copy_of_act, "cpu")


def test_nothing_is_downloaded_or_written(act, tmp_path):
    for name in ("home", "tmp", "pycache"):
        (tmp_path / name).mkdir()
    nowhere = dict.fromkeys(["https_proxy", "http_proxy", "HTTPS_PROXY", "HTTP_PROXY"], "http://127.0.0.1:9")
    where = {"HOME": str(tmp_path / "home"), "TMPDIR": str(tmp_path / "tmp")}
    options = ("-X", f"pycache_prefix={tmp_path / 'pycache'}")
    with Process(act, options=options, tmp=tmp_path, **nowhere, **where) as p:
        assert p.hear()["type"] == "ready", p.said()
        assert p.answer(1, observation(1))["type"] == "chunk"
        p.send({"type": "stop"})
        assert p.child.wait(10) == 0
    assert not [f for f in (tmp_path / "home").rglob("*") if f.is_file()]
    # (What Python compiles before the script's first line is out of its hands.)
    # (An environment may itself be called "lerobot".)
    compiled = (str(f).rpartition("site-packages")[2] for f in (tmp_path / "pycache").rglob("*"))
    assert not [f for f in compiled if f.startswith(("/lerobot", "/torch"))]
    # LeRobot's own leftover, which is why the app gives it a directory that goes away.
    assert {f.suffix for f in (tmp_path / "tmp").iterdir()} <= {".json"}


# ---- the wire, and the end ----

NOISY = """
import subprocess
answer = h.Runner.answer
def noisy(self, message):
    print("a print")
    os.write(1, b"C code\\n")
    subprocess.run(["echo", "a program"])
    try:
        input("sure? ")
    except EOFError:
        return answer(self, message)
h.Runner.answer = noisy
"""


def test_only_messages_are_on_stdout(act, tmp_path):
    with Process(act, patch="import os\n" + NOISY, tmp=tmp_path) as p:
        assert p.hear()["type"] == "ready"
        for n in range(3):
            assert p.answer(n, observation(1))["id"] == n
        p.send({"type": "stop"})
        assert p.child.wait(10) == 0
        assert p.hear() is None
        for noise in ("a print", "C code", "a program", "sure? "):
            assert noise in p.said()


SLOW = """
import time
answer, slow = h.Runner.answer, [0, 0]
def later(self, message):
    if slow: slow.pop()
    else: time.sleep(SECONDS)
    return answer(self, message)
h.Runner.answer = later
"""


@pytest.mark.parametrize("when", ["loading", "idle", "answering"])
@pytest.mark.parametrize("how", ["stop", "close"])
def test_it_ends_with_the_app_whatever_it_is_doing(act, when, how):
    with Process(act, patch=SLOW.replace("SECONDS", "60")) as p:
        if when != "loading":
            p.hear()
        if when == "answering":
            p.ask(1, observation(1))
            time.sleep(0.3)
        if how == "stop":
            p.send({"type": "stop"})
        else:
            p.child.stdin.close()
        # (Python itself takes a moment to start.)
        assert p.child.wait(3) == 0


def test_an_ask_that_was_overtaken_is_not_worked_on(act):
    with Process(act, patch=SLOW.replace("SECONDS", "1")) as p:
        p.hear()
        for n in (1, 2, 3):
            p.ask(n, observation(n))
        answers = [p.hear() for _ in range(3)]
        assert [(a["type"], a["id"]) for a in answers] == [("chunk", 1), ("error", 2), ("chunk", 3)]


@pytest.mark.parametrize(
    "line",
    [b"hello\n", b'{"type":"dance"}\n', b'{"type":"ask","id":1}\n', b"x" * (1 << 20)],
    ids=["no-json", "no-such-type", "half-an-ask", "no-end"],
)
def test_what_is_not_understood_is_the_end(act, line):
    with Process(act) as p:
        p.hear()
        p.send(line)
        answer = p.hear()
        assert answer["type"] == "error" and "id" not in answer
        assert "not understood" in answer["message"]
        assert p.child.wait(10) == 1


def test_a_python_without_lerobot_says_so(copy_of_act, monkeypatch):
    monkeypatch.setitem(sys.modules, "lerobot", None)
    with pytest.raises(host.Refused, match="has no LeRobot"):
        host.start(copy_of_act, "cpu")


def test_a_lerobot_that_lacks_something_is_not_a_missing_one(copy_of_act, monkeypatch):
    monkeypatch.setitem(sys.modules, "lerobot", None)
    lacks = ModuleNotFoundError("No module named 'typing_extensions'", name="typing_extensions")
    real = builtins.__import__
    monkeypatch.setattr(
        builtins, "__import__", lambda name, *a, **k: raises(lacks) if name == "lerobot" else real(name, *a, **k)
    )
    with pytest.raises(host.Refused, match="its LeRobot does not start: No module named 'typing_extensions'"):
        host.start(copy_of_act, "cpu")


def raises(e):
    raise e


# ---- the device, and how long it takes ----


def test_auto_takes_the_best_there_is(monkeypatch):
    def there(cuda, mps):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
        return host.pick_device("auto")

    assert (there(True, False), there(False, True), there(False, False)) == ("cuda", "mps", "cpu")
    with pytest.raises(host.Refused, match="no cuda"):
        host.pick_device("cuda")


def test_what_mps_cannot_do_goes_to_the_cpu(act, monkeypatch):
    chunk = host.Runner.chunk

    def not_on_mps(self, batch):
        if self.device == "mps":
            raise NotImplementedError("The operator 'aten::x' is not currently implemented for the MPS device.")
        return chunk(self, batch)

    if not MPS:
        pytest.skip("no mps")
    monkeypatch.setattr(host.Runner, "chunk", not_on_mps)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    runner, ready = host.start(act, "auto")
    assert ready["device"] == runner.device == "cpu"
    with pytest.raises(host.Refused, match="does not run on mps, try cpu: .*aten::x"):
        host.start(act, "mps")


def test_the_warm_up_reports_its_second_ask_and_leaves_nothing(act, monkeypatch):
    runner = host.Runner(act, "cpu")
    times = iter([900.0, 40.0])
    done = []
    monkeypatch.setattr(runner, "answer", lambda message: ([], {"total": next(times)}))
    for name in ("policy", "pre", "post"):
        monkeypatch.setattr(getattr(runner, name), "reset", lambda name=name: done.append(name))
    assert runner.warm_up() == 40.0
    assert done == ["policy", "pre", "post"]


@pytest.mark.skipif("CALIPER_REAL_POLICY" not in os.environ, reason="no CALIPER_REAL_POLICY")
@pytest.mark.parametrize("device", [*DEVICES, CUDA])
def test_a_real_checkpoint(device):
    directory = Path(os.environ["CALIPER_REAL_POLICY"])
    config = json.loads((directory / "config.json").read_text())
    keys = [k for k, f in config["input_features"].items() if f["type"] == "VISUAL"]
    size = tuple(config["input_features"][keys[0]]["shape"][:0:-1])
    observations = [observation(n, size, keys) for n in range(4)]
    steps, back = config["n_action_steps"], config.get("n_obs_steps", 1) - 1
    # (some start each answer from noise: the same on both sides)
    seeded = "a = h.Runner.answer\nh.Runner.answer = lambda self, m: (h.seed(), a(self, m))[1]\n"
    seeded += "h.seed = lambda: __import__('torch').manual_seed(7)"
    began = time.perf_counter()
    with Process(directory, device, patch=seeded) as p:
        ready = p.hear()
        print(f"\n{device}: ready after {time.perf_counter() - began:.1f} s, warmMs {ready['warmMs']}")
        took = []
        for n in range(20):
            now, last = observations[n % 4], observations[n % 4 - 1]
            began = time.perf_counter()
            chunk = p.answer(n, now, before=[last] * back, size=size)
            took.append([*chunk["ms"].values(), (time.perf_counter() - began) * 1000])
            if n < 4:
                # (its second answer, for one that looks back: the first has nothing before it)
                played, first = [last] * steps * bool(back) + [now] * steps, steps * bool(back)
                own = lerobots_own(
                    directory, played, device, before=lambda k: k == first and torch.manual_seed(7)
                )
                np.testing.assert_allclose(chunk["actions"][:steps], own[first:], atol=5e-3)
        for name, column in zip(["pictures", "policy", "total", "there and back"], np.array(took).T, strict=True):
            print(f"{device}: {name}: median {np.median(column):.1f} ms, worst {column.max():.1f} ms")
