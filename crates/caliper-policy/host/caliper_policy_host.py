"""Runs a trained LeRobot policy for Caliper: observations come in on stdin, chunks of actions go out
on stdout.

    python -I -u caliper_policy_host.py DIR [--device auto|cpu|cuda|mps]

It needs only the LeRobot of this Python (0.4.4 to 0.7.1). One JSON object a line; an `ask` is followed
by the bytes of its pictures (JPEG, in the order it names them):

    out {"type":"ready","kind":"act","device":"mps","chunk":100,"steps":100,"lerobot":"0.7.1","warmMs":41}
    in  {"type":"ask","id":1,"state":[...],"task":"pick","images":[{"key":...,"width":...,"height":...,"bytes":...}]}
        A policy that looks back is given the earlier moments too, a step apart, the oldest first:
        "before":[{"state":[...],"images":[...]}], and their pictures' bytes come before the present ones.
    out {"type":"chunk","id":1,"actions":[[...],...],"ms":{"pictures":4,"policy":38,"total":44}}
    in  {"type":"reset"}            no answer
    in  {"type":"stop"}             it exits with 0
    out {"type":"error","id":1,"message":...}    that ask failed, it goes on; without an id: it exits with 1

It is over as soon as stdin closes. It opens no port, and writes no file of its own.
"""

import argparse
import contextlib
import io
import json
import math
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

# Files that are, or can be, pickles: loading one runs whatever code is in it.
PICKLES = {".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle"}
STATE = "observation.state"
MAX_LINE = 1 << 20
MAX_PICTURE = 64 << 20
MAX_MESSAGE = 2000


class Refused(Exception):
    """Said as it is: the message is enough without the exception's name."""


# ---- the wire ----


def take_over_stdio():
    """The real stdin and stdout, for the wire alone. Whatever else prints, C code too, prints to
    stderr; whatever asks a question gets no answer."""
    wire = os.fdopen(os.dup(1), "wb")
    pipe = os.fdopen(os.dup(0), "rb")
    os.dup2(2, 1)
    nothing = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, 0)
    os.close(nothing)
    sys.stdout = sys.stderr
    return wire, pipe


def send(wire, message):
    try:
        wire.write(json.dumps(message, allow_nan=False).encode() + b"\n")
        wire.flush()
    except BrokenPipeError:  # the app is gone
        os._exit(0)


def listen(pipe, inbox):
    """The app's messages, as they come. Once it says stop, or is gone, this process is over at once,
    whatever it is in the middle of."""
    try:
        while line := pipe.readline(MAX_LINE):
            if not line.endswith(b"\n"):
                if len(line) < MAX_LINE:
                    break
                raise ValueError("a line without an end")
            message = json.loads(line)
            kind = message["type"]
            if kind == "stop":
                break
            if kind == "ask":
                message["id"] = int(message["id"])
                for moment in [*message.setdefault("before", []), message]:
                    moment["pictures"] = []
                    for image in moment["images"]:
                        size = int(image["bytes"])
                        if not 0 <= size <= MAX_PICTURE:
                            raise ValueError(f"a picture of {size} bytes")
                        moment["pictures"].append(pipe.read(size))
                        if len(moment["pictures"][-1]) < size:
                            os._exit(0)
            elif kind != "reset":
                raise ValueError(f"a message of type {kind!r}")
            inbox.put(message)
    except Exception as e:
        # Where the next message starts is not known any more.
        inbox.put({"type": "broken", "why": f"{type(e).__name__}: {e}"})
        return
    os._exit(0)


def said(e):
    """An exception in one message for the app; the whole traceback goes to stderr."""
    if isinstance(e, Refused):
        print(e, file=sys.stderr)
        return str(e)
    traceback.print_exception(e)
    return f"{type(e).__name__}: {e}"[:MAX_MESSAGE]


# ---- before anything heavy is imported ----


def refuse_what_runs_code(directory):
    """Weights are read from safetensors only, and the processors are LeRobot's own classes."""
    directory = Path(directory)
    if not directory.is_dir():
        raise Refused(f"there is no directory {directory}")
    pickles = sorted(f.name for f in directory.iterdir() if f.suffix.lower() in PICKLES)
    if pickles:
        raise Refused(
            f"{directory} has {', '.join(pickles)}: files of this kind can run code when they are "
            "loaded. Only safetensors are: save the policy anew with LeRobot's save_pretrained"
        )
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        for step in steps_in(directory / name):
            # LeRobot before 0.7.1 imports any class a checkpoint names, and calls it.
            if not step.get("registry_name") and not str(step.get("class")).startswith("lerobot."):
                raise Refused(f"{name} names {step.get('class')!r}, which is not a part of LeRobot")
            if (step.get("config") or {}).get("trust_remote_code"):
                raise Refused(
                    f"{name}: {step.get('registry_name') or step.get('class')} wants to run code "
                    "from the Hugging Face Hub (trust_remote_code)"
                )


def steps_in(file):
    """The steps of a processor's file; a file that is missing or broken is for LeRobot to explain."""
    try:
        steps = json.loads(file.read_text())["steps"]
        return [step for step in steps if isinstance(step, dict)]
    except (OSError, ValueError, KeyError, TypeError):
        return []


# ---- the policy ----


def pick_device(asked):
    import torch

    there = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if asked == "auto":
        return next(device for device in ("cuda", "mps", "cpu") if there[device])
    if not there[asked]:
        raise Refused(f"this machine, or the torch of this Python ({torch.__version__}), has no {asked}")
    return asked


# These leave a missing picture out, or fill it in and mask it (`prepare_images` and the like, the same
# in LeRobot 0.4.4 and 0.7.1). A fine-tuned one often has inputs that had no camera in training either.
GO_WITHOUT = {"smolvla", "pi0", "pi05", "pi0_fast", "xvla"}

# These may look back: they predict from queues of the last `n_obs_steps` observations.
LOOK_BACK = {"diffusion"}


class Runner:
    """A policy with its processors, asked for whole chunks."""

    def __init__(self, directory, device):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.device = device
        self.config = config = read_config(PreTrainedConfig, directory)
        self.state, self.cameras = self.inputs()
        self.back = steps_back(config)
        self.steps = getattr(config, "n_action_steps", None)
        if config.type in LOOK_BACK:
            # All it predicts from the present on, not only what LeRobot plays of it: the app does not
            # stand still while the next answer is made.
            config.n_action_steps = config.horizon - self.back
        config.device = device
        config.pretrained_path = Path(directory)
        # The backbone's ImageNet weights would be downloaded only to be overwritten by the checkpoint's.
        if getattr(config, "pretrained_backbone_weights", None):
            config.pretrained_backbone_weights = None
        if getattr(config, "compile_model", False):
            config.compile_model = False

        # Before the weights: what is wrong here is found within seconds.
        overrides = {
            "device_processor": {"device": device},
            # The app names the pictures by the policy's own keys already.
            "rename_observations_processor": {"rename_map": {}},
        }
        there = {s.get("registry_name") for s in steps_in(Path(directory) / "policy_preprocessor.json")}
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=str(directory),
            preprocessor_overrides={k: v for k, v in overrides.items() if k in there},
        )
        if self.state is not None:
            self.state = numbers_read(self.state, self.pre)
        self.policy = load_policy(get_policy_class(config.type), config, directory)
        self.policy = self.policy.to(device)
        self.policy.eval()
        self.whole = True
        self.rows = None

    def inputs(self):
        """How many numbers the state has (None: the policy takes none), and the pictures by key."""
        state, cameras = None, {}
        for key, feature in (self.config.input_features or {}).items():
            kind = getattr(feature.type, "value", str(feature.type))
            shape = tuple(feature.shape)
            if key == STATE:
                state = shape[0]
            elif kind == "VISUAL" and len(shape) == 3 and shape[0] == 3:
                cameras[key] = (shape[2], shape[1])
            elif kind == "VISUAL" and len(shape) == 3 and shape[2] == 3:  # from an old dataset
                cameras[key] = (shape[1], shape[0])
            elif kind in ("VISUAL", "STATE", "ENV"):
                raise Refused(f"the policy needs {key} {shape}, which an arm with cameras does not give")
        return state, cameras

    def reset(self):
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    def answer(self, message):
        """The chunk for one ask, as rows of numbers, and what took how long."""
        import torch

        start = time.perf_counter()
        before = message.get("before") or []
        if len(before) != self.back:
            raise Refused(f"the policy looks at {self.back} earlier moments, not {len(before)}")
        batches = [self.observation({**m, "task": message.get("task")}) for m in [*before, message]]
        decoded = time.perf_counter()
        amp = self.device == "cuda" and getattr(self.config, "use_amp", False)
        # As LeRobot's own loop does it (lerobot/inference/sync.py; in 0.4 utils/control_utils.py).
        with torch.inference_mode(), torch.autocast("cuda") if amp else contextlib.nullcontext():
            raw = self.chunk([self.pre(batch) for batch in batches])
            if self.rows is None:
                self.whole = self.takes_whole_chunks(raw)
            actions = self.post(raw) if self.whole else self.row_by_row(raw)
            actions = actions.to("cpu", torch.float32)
        width = self.config.output_features["action"].shape[0]
        if actions.ndim != 3 or actions.shape[0] != 1 or actions.shape[1] < 1 or actions.shape[2] != width:
            raise Refused(f"the policy gave actions of shape {tuple(actions.shape)}, not (1, steps, {width})")
        self.rows = actions.shape[1]
        rows = actions[0].tolist()
        end = time.perf_counter()
        ms = {"pictures": decoded - start, "policy": end - decoded, "total": end - start}
        return rows, {k: round(v * 1000, 2) for k, v in ms.items()}

    def observation(self, message):
        """One observation as LeRobot's processors take it: batched, on the device, pictures 0 to 1."""
        import torch

        state = [float(v) for v in message["state"]]
        if self.state is not None and len(state) != self.state:
            raise Refused(f"the policy takes a state of {self.state} numbers, not {len(state)}")
        if not all(map(math.isfinite, state)):
            raise Refused("the state has a number that is not finite")
        batch = {STATE: torch.tensor([state], dtype=torch.float32, device=self.device)}
        for image, jpeg in zip(message["images"], message["pictures"], strict=True):
            key = image["key"]
            if key not in self.cameras:
                raise Refused(f"the policy has no picture {key}, only {', '.join(self.cameras) or 'none'}")
            pixels = torch.from_numpy(decode(jpeg, image)).to(self.device)
            batch[key] = pixels.permute(2, 0, 1).contiguous().to(torch.float32).div(255).unsqueeze(0)
        # (LeRobot fills an "empty camera" itself.)
        missing = [k for k in self.cameras if k not in batch and "empty_camera" not in k]
        if missing and self.config.type not in GO_WITHOUT:
            raise Refused(f"the policy also needs the picture {', '.join(missing)}")
        if self.cameras and not message["images"]:
            raise Refused(f"the policy needs at least one picture of {', '.join(self.cameras)}")
        batch["task"] = str(message.get("task") or "")
        batch["robot_type"] = ""
        return batch

    def chunk(self, batches):
        import torch

        policy, batch = self.policy, batches[-1]
        if hasattr(policy, "get_base_model"):
            policy = policy.get_base_model()
        queues = getattr(policy, "_queues", None)
        if not isinstance(queues, dict) or set(queues) <= {"action"}:
            out = self.policy.predict_action_chunk(batch)
        else:
            # Diffusion and its like predict from queues of observations that only select_action fills.
            policy.reset()
            for earlier in batches[:-1]:
                # (with an action left to play it only takes the observation in)
                policy._queues["action"].append(torch.zeros(()))
                policy.select_action(earlier)
            predict, chunks = policy.predict_action_chunk, []

            def keep(*args, **kwargs):
                chunks.append(predict(*args, **kwargs))
                return chunks[-1]

            policy.predict_action_chunk = keep
            try:
                policy.select_action(batch)
            finally:
                del policy.predict_action_chunk
            out = chunks[0]
        # From 0.7 on a policy may say more than the actions.
        return out["action"] if isinstance(out, dict) else out

    def row_by_row(self, raw):
        """How LeRobot itself plays a chunk: each action through the postprocessor on its own."""
        import torch

        return torch.stack([self.post(raw[:, i].clone()) for i in range(raw.shape[1])], dim=1)

    def takes_whole_chunks(self, raw):
        """Whether the postprocessor makes the same of a whole chunk as of its rows one by one. Some do
        not: GR00T's keeps only the last row (LeRobot 0.4)."""
        import torch

        rows = self.row_by_row(raw)
        try:
            whole = self.post(raw.clone())
        except Exception as e:
            print(f"the postprocessor takes no whole chunk: {type(e).__name__}: {e}", file=sys.stderr)
            return False
        return whole.shape == rows.shape and torch.allclose(whole, rows, rtol=1e-4, atol=1e-3, equal_nan=True)

    def warm_up(self):
        """Asks twice with a made-up observation, and says how long the second one took, in ms: the
        first is slow, and no measure of the next ones."""
        from PIL import Image

        images, pictures = [], []
        for key, (width, height) in self.cameras.items():
            jpeg = io.BytesIO()
            Image.new("RGB", (width, height), (90, 120, 150)).save(jpeg, "JPEG")
            images.append({"key": key, "width": width, "height": height})
            pictures.append(jpeg.getvalue())
        state = [float(i + 1) for i in range(self.state or 0)]
        moment = {"state": state, "images": images, "pictures": pictures}
        message = {**moment, "task": "warm up", "before": [moment] * self.back}
        for _ in range(2):
            _, ms = self.answer(message)
        self.reset()
        return ms["total"]


def read_config(base, directory):
    try:
        return base.from_pretrained(str(directory))
    except Exception as e:
        # A newer LeRobot's config has fields an older one does not know: its error names only those.
        raise Refused(
            f"LeRobot {lerobot_version()} cannot read this policy's config.json. Was it saved by a newer "
            f"one? {type(e).__name__}: {e}"[:MAX_MESSAGE]
        ) from e


def numbers_read(said, pre):
    """How many numbers of state it takes. A fine-tuned policy's config may still say its base model's
    (32 for pi0, LeRobot #4517); it has training numbers only for those it got."""
    for step in getattr(pre, "steps", []):
        stats = getattr(step, "stats", None) or {}
        for row in (stats.get(STATE) or {}).values():
            shape = getattr(row, "shape", ())
            if len(shape) == 1:
                return min(said, shape[0])
    return said


def steps_back(config):
    """How many earlier observations it wants with the present one, each a step before the next."""
    steps = getattr(config, "n_obs_steps", 1) or 1
    back = [getattr(config, f"{kind}observation_delta_indices", None) for kind in ("", "image_", "state_")]
    memory = [getattr(config, f"use_{kind}_memory", False) for kind in ("visual", "proprioceptive")]
    if config.type in LOOK_BACK and not any(memory):
        if all(indices in (None, list(range(1 - steps, 1))) for indices in back):
            return steps - 1
    if steps > 1 or any(i < 0 for indices in back for i in indices or []) or any(memory):
        raise Refused(
            f"this {config.type} policy looks back at earlier observations (n_obs_steps {steps}), "
            "in a way that is not known here"
        )
    return 0


def load_policy(cls, config, directory):
    from lerobot.policies import pretrained

    missing = []
    log = getattr(pretrained, "log_model_loading_keys", None)
    if log:  # LeRobot only logs a warning when weights are missing

        def watch(missing_keys, unexpected_keys):
            missing.extend(missing_keys)
            log(missing_keys, unexpected_keys)

        pretrained.log_model_loading_keys = watch
    try:
        if getattr(config, "use_peft", False) and (Path(directory) / "adapter_config.json").is_file():
            policy = load_adapter(cls, config, directory)
        else:
            policy = cls.from_pretrained(str(directory), config=config)
    finally:
        if log:
            pretrained.log_model_loading_keys = log
    if missing:
        raise Refused(
            f"the checkpoint has no weights for {len(missing)} parts of the policy ({', '.join(missing[:3])}"
            f"{', …' if len(missing) > 3 else ''}): they would be random"
        )
    return policy


def load_adapter(cls, config, directory):
    """As lerobot/rollout/context.py does it: the base model, then the adapter on top."""
    try:
        from peft import PeftConfig, PeftModel
    except ImportError as e:
        raise Refused("this policy is an adapter (PEFT), and this Python has no peft: pip install peft") from e

    adapter = PeftConfig.from_pretrained(str(directory))
    base = adapter.base_model_name_or_path
    if not base:
        raise Refused("adapter_config.json does not name the model the adapter belongs to")
    if os.path.isdir(base):
        refuse_what_runs_code(base)
    policy = cls.from_pretrained(base, config=config, revision=adapter.revision)
    return PeftModel.from_pretrained(policy, str(directory), config=adapter)


def decode(jpeg, image):
    """RGB pixels, height by width by 3."""
    import numpy as np
    from PIL import Image  # every LeRobot has it, through torchvision

    key, agreed = image["key"], (int(image["width"]), int(image["height"]))
    try:
        picture = Image.open(io.BytesIO(jpeg), formats=["JPEG"])
        size = picture.size
        pixels = np.array(picture.convert("RGB")) if size == agreed else None
    except Exception as e:
        raise Refused(f"the picture {key} is no JPEG that can be read: {e}") from e
    if pixels is None:
        raise Refused(f"the picture {key} is {size[0]}x{size[1]}, not {agreed[0]}x{agreed[1]}")
    return pixels


def lerobot_version():
    import lerobot

    return str(getattr(lerobot, "__version__", "?"))


def start(directory, asked):
    """The policy, ready to be asked, and its `ready` message."""
    refuse_what_runs_code(directory)
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    try:
        import torch  # noqa: F401

        import lerobot  # noqa: F401
    except ImportError as e:
        if e.name in ("torch", "lerobot"):
            raise Refused(f"{sys.executable} has no LeRobot: {e}") from e
        raise Refused(f"{sys.executable}: its LeRobot does not start: {e}") from e

    device = pick_device(asked)
    try:
        runner = Runner(directory, device)
        warm = runner.warm_up()
    except Exception as e:
        # LeRobot and torch say so in different ways, but they all name it.
        if device != "mps" or isinstance(e, Refused) or "mps" not in str(e).lower():
            raise
        if asked != "auto":
            raise Refused(f"this policy does not run on mps, try cpu: {type(e).__name__}: {e}") from e
        print(f"this policy does not run on mps, so it runs on cpu: {type(e).__name__}: {e}", file=sys.stderr)
        runner = Runner(directory, "cpu")
        warm = runner.warm_up()
    steps = runner.steps or runner.rows
    return runner, {
        "type": "ready",
        "kind": runner.config.type,
        "device": runner.device,
        "chunk": runner.rows,
        "steps": min(steps, runner.rows),
        "lerobot": lerobot_version(),
        "warmMs": warm,
    }


def reply(runner, message, inbox):
    with inbox.mutex:  # the other thread may be putting one in
        overtaken = any(m["type"] == "ask" for m in inbox.queue)
    if overtaken:
        # The app gave up on this one while an earlier one was being answered.
        return {"type": "error", "id": message["id"], "message": "a later ask came before this one's turn"}
    try:
        actions, ms = runner.answer(message)
        if not all(math.isfinite(v) for row in actions for v in row):
            raise Refused("the policy gave an action that is not a finite number")
        return {"type": "chunk", "id": message["id"], "actions": actions, "ms": ms}
    except Exception as e:
        return {"type": "error", "id": message["id"], "message": said(e)}


def main():
    wire, pipe = take_over_stdio()
    args = argparse.ArgumentParser(description="Runs a LeRobot policy for Caliper.")
    args.add_argument("dir")
    args.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    args = args.parse_args()
    sys.dont_write_bytecode = True

    inbox = queue.Queue()
    threading.Thread(target=listen, args=(pipe, inbox), daemon=True).start()
    try:
        runner, ready = start(args.dir, args.device)
        send(wire, ready)
        while True:
            message = inbox.get()
            if message["type"] == "reset":
                runner.reset()
            elif message["type"] == "ask":
                send(wire, reply(runner, message, inbox))
            else:
                raise Refused(f"the app sent something that is not understood: {message['why']}")
    except (Exception, SystemExit) as e:
        send(wire, {"type": "error", "message": said(e)})
        # (Not sys.exit: the other thread is still reading.)
        os._exit(1)


if __name__ == "__main__":
    main()
