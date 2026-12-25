# Stands in for caliper_policy_host.py in host.rs: speaks the same wire without LeRobot, and does
# what the directory it is given is called.
import json, os, subprocess, sys, time

mode = os.path.basename(sys.argv[1])
device = sys.argv[sys.argv.index("--device") + 1]
wire, pipe = sys.stdout.buffer, sys.stdin.buffer


def say(message):
    wire.write((message if isinstance(message, str) else json.dumps(message)).encode() + b"\n")
    wire.flush()


ready = {"type": "ready", "kind": mode, "device": device, "chunk": 3, "steps": 2, "lerobot": "0", "warmMs": 1.5}
if mode == "never-ready":
    print("loading", file=sys.stderr)
    time.sleep(60)
if mode == "raises":
    raise KeyError("no such policy")
if mode == "refuses":
    say({"type": "error", "message": "only safetensors"})
    sys.exit(1)
if mode == "no-steps":
    ready["steps"] = 0
if mode == "tells-where":
    ready["lerobot"] = json.dumps([__file__, os.environ["TMPDIR"], [sys.flags.ignore_environment, sys.flags.no_user_site], sys.argv[1]])
if mode == "junk-first":
    say("Loading weights from local directory")
if mode == "talks-without-end":
    while True:
        say(ready)
say(ready)
if mode == "reads-nothing":
    time.sleep(60)
if mode == "leaves-one":
    # Another process keeps stdout and stderr open after this one has ended.
    subprocess.Popen(["sleep", "5"])
    os._exit(3)

resets = 0
while line := pipe.readline():
    message = json.loads(line)
    if message["type"] == "stop":
        if mode == "hangs-on-stop":
            time.sleep(60)
        break
    if message["type"] == "reset":
        resets += 1
        continue
    n, state = message["id"], message["state"]
    before = [(m["state"], [pipe.read(image["bytes"]) for image in m["images"]]) for m in message.get("before", [])]
    pictures = [pipe.read(image["bytes"]) for image in message["images"]]
    rows = [[v + step for v in state] for step in range(3)]
    if mode == "echoes":
        rows[0] = [n, resets, len(pictures), sum(map(sum, pictures)), len(message["task"]), 0]
        if before:
            pixels = [sum(map(sum, pictures)) for _, pictures in before]
            rows[1] = [before[0][0][0], pixels[0], before[1][0][0], pixels[1], 0, 0]
        assert [i["key"] for i in message["images"]] == ["observation.images.a", "observation.images.b"]
        assert [(i["width"], i["height"]) for i in message["images"]] == [(4, 3), (2, 1)]
    if mode == "slow":
        time.sleep(0.6)
    if mode == "dies":
        print("out of memory", file=sys.stderr)
        os.kill(os.getpid(), 9)
    if mode == "raises-later":
        raise ValueError("the tensor is on fire")
    if mode == "gives-up":
        say({"type": "error", "message": "the GPU is gone"})
        sys.exit(1)
    if mode == "fails-once" and n == 1:
        say({"type": "error", "id": n, "message": "no picture front"})
        continue
    if mode == "junk":
        say("{\"type\": \"chunk\", ")
    if mode == "long-line":
        say("x" * (5 << 20))
    if mode == "narrow":
        rows[1].pop()
    if mode == "empty":
        rows = []
    if mode == "from-the-future":
        n += 1
    answer = json.dumps({"type": "chunk", "id": n, "actions": rows, "ms": {"pictures": 1, "policy": 2.5, "total": 4}})
    if mode == "not-finite":
        answer = answer.replace("[[", "[[NaN, ", 1)
    if mode == "too-big":
        answer = answer.replace("[[", "[[1e999, ", 1)
    say(answer)
