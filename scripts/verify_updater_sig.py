#!/usr/bin/env python3
"""Verify Tauri updater (minisign) signatures against the pubkey Studio ships.

The updater plugin checks every downloaded artifact against the pubkey baked
into tauri.conf.json, so a wrong signature in latest.json means installed apps
refuse the update. Run this BEFORE uploading latest.json.

  # one file + its .sig
  python3 scripts/verify_updater_sig.py FILE FILE.sig
  # every platform entry of a manifest, against local copies of the artifacts
  # (matched by the basename of each entry's url)
  python3 scripts/verify_updater_sig.py --manifest latest.json --dir release-X.Y.Z/

Needs the `cryptography` package. Exit 0 only if every signature verifies.
"""
import argparse, base64, hashlib, json, os, sys
from urllib.parse import unquote, urlparse

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

CONF = os.path.join(os.path.dirname(__file__), "..", "apps", "studio", "src-tauri", "tauri.conf.json")


def load_pubkey(conf):
    pub_txt = base64.b64decode(json.load(open(conf))["plugins"]["updater"]["pubkey"]).decode()
    pk = base64.b64decode(pub_txt.strip().splitlines()[1])
    if pk[:2] != b"Ed":
        raise SystemExit(f"unexpected pubkey algorithm {pk[:2]!r}")
    return pk[2:10], Ed25519PublicKey.from_public_bytes(pk[10:42])


def verify(sig_b64, data, key_id, key):
    """Raises on any mismatch; returns the trusted comment."""
    lines = base64.b64decode(sig_b64.strip()).decode().splitlines()
    if len(lines) < 4:
        raise ValueError("malformed signature file (expected 4 lines)")
    sig, trusted, gsig = base64.b64decode(lines[1]), lines[2], base64.b64decode(lines[3])
    if len(sig) != 74 or len(gsig) != 64:
        raise ValueError(f"malformed signature lengths ({len(sig)}, {len(gsig)})")
    alg, sid, s = sig[:2], sig[2:10], sig[10:74]
    if alg not in (b"ED", b"Ed"):  # prehashed (BLAKE2b-512) or legacy; nothing else
        raise ValueError(f"unsupported signature algorithm {alg!r}")
    if sid != key_id:
        raise ValueError("signed with a different key (key id mismatch)")
    msg = hashlib.blake2b(data, digest_size=64).digest() if alg == b"ED" else data
    key.verify(s, msg)  # the artifact bytes
    if not trusted.startswith("trusted comment: "):
        raise ValueError("malformed trusted comment")
    key.verify(gsig, s + trusted[len("trusted comment: "):].encode())  # the comment
    return trusted[len("trusted comment: "):]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?")
    ap.add_argument("sig", nargs="?")
    ap.add_argument("--manifest")
    ap.add_argument("--dir", default=".")
    ap.add_argument("--conf", default=CONF)
    a = ap.parse_args()
    key_id, key = load_pubkey(a.conf)
    if a.manifest:
        m = json.load(open(a.manifest))
        if not m.get("platforms"):
            raise SystemExit("manifest has no platforms: nothing would update")
        ok = True
        for plat, entry in sorted(m["platforms"].items()):
            name = unquote(os.path.basename(urlparse(entry["url"]).path))
            path = os.path.join(a.dir, name)
            try:
                with open(path, "rb") as f:
                    comment = verify(entry["signature"], f.read(), key_id, key)
                print(f"OK    {plat:24s} {name}  ({comment})")
            except Exception as e:  # report every entry, then fail
                ok = False
                print(f"FAIL  {plat:24s} {name}: {type(e).__name__} {e}")
        print(f"version {m.get('version')}: {'all signatures verify' if ok else 'SIGNATURE FAILURE'}")
        sys.exit(0 if ok else 1)
    if not (a.file and a.sig):
        ap.error("give FILE SIG, or --manifest")
    with open(a.file, "rb") as f, open(a.sig) as s:
        print("OK", verify(s.read(), f.read(), key_id, key))


if __name__ == "__main__":
    main()
