# Releasing Caliper

The release unit is a **signed + notarized macOS dmg** (built on this Mac) plus
a **Linux x86_64 AppImage and .deb** (built by CI, signed for the updater on this
Mac), all with auto-update artifacts, published to one GitHub release. Users install once; the app offers later
versions itself (toolbar chip) from the signed `latest.json` on the newest
release.

## Secrets (never in the repo)

| What | Where | Notes |
|---|---|---|
| Developer ID cert | login keychain | `Developer ID Application: Business Lion LLC (2RHJ5N9TTT)` |
| Notary API key | `AuthKey_5D3A7A3552.p8`, kept outside the repo (`~/.appstoreconnect/private_keys/` is where `notarytool` also looks) | Key ID `5D3A7A3552`, issuer `6c69efbc-e664-4159-a39f-4e7f776b3198`; pass DIRECTLY (`--key/--key-id/--issuer`) — keychain profiles are unreadable non-interactively |
| Updater signing key | `caliper-updater.key` (+ `.pub`), kept outside the repo; its path is called `$UPDATER_KEY` below | minisign; pubkey is baked into `tauri.conf.json`. **Losing it means shipped apps can never auto-update again.** Keep 0600. |

## Flow

1. Bump the version in **five places** (they are gated for consistency):
   workspace `Cargo.toml`, `crates/caliper-py/pyproject.toml`,
   `apps/studio/src-tauri/tauri.conf.json`, `apps/studio/src-tauri/Cargo.toml`,
   `apps/studio/package.json`. Cut the `Unreleased` section of `CHANGELOG.md`
   into a dated release section.
2. Full gate sweep green, commit, push.
3. Build signed (codesign must run FOREGROUND — background shells cannot
   reach the keychain key):
   ```sh
   scripts/bundle_mujoco.sh
   cd apps/studio
   MUJOCO_DYNAMIC_LINK_DIR="$PWD/src-tauri/vendor" \
   APPLE_SIGNING_IDENTITY="Developer ID Application: Business Lion LLC (2RHJ5N9TTT)" \
   TAURI_SIGNING_PRIVATE_KEY="$(cat "$UPDATER_KEY")" \
   TAURI_SIGNING_PRIVATE_KEY_PASSWORD="" \
   npm run tauri build -- --features mujoco --config "$PWD/src-tauri/tauri.mujoco.conf.json"
   ```
   Artifacts land in `target/release/bundle/`: the `.dmg`, and (because
   `createUpdaterArtifacts` is on) `macos/Caliper Studio.app.tar.gz` + `.sig`.
   The variable takes the key's CONTENTS (as for 0.2.1); tauri-cli 2.x
   ignores `TAURI_SIGNING_PRIVATE_KEY_PATH`, and the build then ends with "A
   public key has been found, but no private key" after the dmg is made.
   Either way, the archive tauri makes here holds the app BEFORE stapling:
   after step 4, re-tar the stapled app and sign that (0.2.2 first missed this):
   `COPYFILE_DISABLE=1 tar --no-xattrs -czf Caliper.Studio_aarch64.app.tar.gz "Caliper Studio.app"`
   then `npm run tauri signer sign -- -f "$UPDATER_KEY" -p "" Caliper.Studio_aarch64.app.tar.gz`.
4. Notarize the dmg (submit WITHOUT `--wait` if a Tailscale exit node is
   active — long polls drop; poll `notarytool info` instead), then staple the
   app and the dmg, then `spctl --assess` both.
5. Tag: `git tag vX.Y.Z && git push origin vX.Y.Z`. The tag triggers the
   release workflow (below) and **`studio-linux`**, which builds the Linux
   bundles on ubuntu-22.04 (the glibc floor) and smoke-tests the AppImage and
   the .deb in clean ubuntu:22.04 / ubuntu:24.04 / debian:12 containers
   (window painted, frontend mounted, WebGL up, the bundled libmujoco loaded).
6. Linux updater artifacts (CI has no signing key, by design):
   ```sh
   gh run download <studio-linux run id> -n studio-linux-x86_64 -D linux/
   cp "linux/appimage/Caliper Studio_X.Y.Z_amd64.AppImage" Caliper.Studio_X.Y.Z_amd64.AppImage
   cp "linux/deb/Caliper Studio_X.Y.Z_amd64.deb" Caliper.Studio_X.Y.Z_amd64.deb
   npm run tauri signer sign -- -f "$UPDATER_KEY" -p "" Caliper.Studio_X.Y.Z_amd64.AppImage
   npm run tauri signer sign -- -f "$UPDATER_KEY" -p "" Caliper.Studio_X.Y.Z_amd64.deb
   ```
   (Upload under these dotted names: GitHub turns spaces in asset names into
   dots, and the manifest URLs must match the uploaded names exactly.)
7. Write `latest.json` (the auto-update manifest). One entry per installed
   format: the plugin asks for `linux-x86_64-appimage` from an AppImage and
   `linux-x86_64-deb` from the .deb (then plain `linux-x86_64`, which is left
   out on purpose, so neither format can be handed the other's payload):
   ```json
   { "version": "X.Y.Z", "pub_date": "<RFC3339>", "notes": "…",
     "platforms": {
       "darwin-aarch64": { "signature": "<.sig contents>",
         "url": "https://github.com/msannikov03/caliper/releases/download/vX.Y.Z/Caliper.Studio_aarch64.app.tar.gz" },
       "linux-x86_64-appimage": { "signature": "<.sig contents>",
         "url": "https://github.com/msannikov03/caliper/releases/download/vX.Y.Z/Caliper.Studio_X.Y.Z_amd64.AppImage" },
       "linux-x86_64-deb": { "signature": "<.sig contents>",
         "url": "https://github.com/msannikov03/caliper/releases/download/vX.Y.Z/Caliper.Studio_X.Y.Z_amd64.deb" } } }
   ```
   Then check every entry against the shipped pubkey, with the artifacts in
   one folder under their upload names:
   `python3 scripts/verify_updater_sig.py --manifest latest.json --dir <folder>`
   (needs `cryptography`; exit 0 only if all verify).
8. Release. The tag's release workflow (below) creates the GitHub release as
   soon as the wheels are built, so by now it usually exists; add to it:
   ```sh
   gh release upload vX.Y.Z <dmg> <app.tar.gz> <AppImage> <deb>
   gh release edit vX.Y.Z --title "vX.Y.Z — …" --notes-file notes.md --latest
   ```
   (only if it does not exist yet: `gh release create vX.Y.Z <same files> --title … --notes-file …`).
   Attach `latest.json` (`gh release upload vX.Y.Z latest.json`) only after
   each built app has been launched once (samples load, a pose saves): it is
   what pushes the update to every installed Studio. Until then, release the
   bundles without it; a manifest may also carry only the platforms already
   checked. Check the live endpoint afterwards:
   `curl -sL https://github.com/msannikov03/caliper/releases/latest/download/latest.json`.
   The release workflow itself: version-check, wheels + sdist attached to the
   same release, PyPI publish if `PYPI_API_TOKEN` is set, and a BLOCKING
   `cargo publish --dry-run` of the 20 crates; the real crates.io publish there
   needs a `workflow_dispatch` opt-in, so it is normally done from the Mac (step 9).
9. crates.io, from this Mac, once the tagged commit is checked out and clean:
   ```sh
   CRATES=(-p caliper-spatial -p caliper-model -p caliper-kinematics -p caliper-dynamics
     -p caliper-ik -p caliper-calib -p caliper-motion -p caliper-hal -p caliper-collision
     -p caliper-dataset -p caliper-doctor -p caliper-trajopt -p caliper-planning
     -p caliper-camera -p caliper-record -p caliper-policy
     -p caliper-graph -p caliper-sim-mujoco -p caliper-robotics -p caliper-cli)
   cargo publish "${CRATES[@]}"
   ```
   The token lives in `~/.cargo/credentials.toml`. It cannot be pre-checked
   any more: since Dec 2026 crates.io answers `/api/v1/me` with "this action can
   only be performed on the crates.io website" for API tokens. That is safe to
   skip: cargo builds the whole set first and uploads in dependency order, so a
   bad or expired token fails on the first upload with nothing published.
   Verify: `curl -s -A release-check https://crates.io/api/v1/crates/caliper-cli`
   (`crate.max_version`), and PyPI: `https://pypi.org/pypi/caliper-robotics/json`
   (`info.version`).
10. Linux self-update, end to end, once `latest.json` is live: an OLD build
    updates itself through its own toolbar chip, AppImage and .deb, in CI.
    ```sh
    gh workflow run studio-update-e2e.yml -f old_run_id=<studio-linux run of the PREVIOUS tag> \
      -f version=X.Y.Z -f chip_x=<x> -f chip_y=<y>
    ```
    The chip coordinates belong to the OLD build (its 1280x800 window at 0,0 on
    the 1600x1000 display, no window manager):
    | old build | chip_x, chip_y | notes |
    |---|---|---|
    | 0.3.x | 1127, 25 | |
    | 0.4.x | 963, 22 | measured 2026-12-07: the chip spans x 895–1031, y 7.5–35.5 for "Update to v0.4.1" |
    In 0.4.x the chip sits right after the toolbar spacer, just before
    Commands, so only its own label width moves it; the fonts (Inter,
    JetBrains Mono) ship with the app, so CI renders the same widths. If a
    redesign moves it, measure the chip's box in the old build at 1280x800
    before the release. The run uploads `1-offered.png` and `2-after.png`
    per kind to check what was clicked. For a 0.4.0 old build:
    `old_run_id=47724993574` (studio-linux on v0.4.0).
11. Keep **only the newest release public-facing**: older releases are deleted
    (tags stay), once the new version is installed and running on the Mac.
    `releases/latest/download/latest.json` — the endpoint baked into shipped
    apps — always points at the newest release automatically.

## Auto-update facts

- `latest.json` itself is not signed (it is fetched over HTTPS); what the
  plugin verifies, against the pubkey baked into the app, is the downloaded
  artifact (`.app.tar.gz`, AppImage or .deb) before installing it.
  Notarization is preserved (the macOS update artifact is the signed app).
- macOS: in-place `.app` swap + relaunch.
- Linux AppImage: the running AppImage file is overwritten in place (the user
  needs write access to it; nothing else is touched).
- Linux .deb: installed with `pkexec dpkg -i` (a polkit password prompt, as for
  any system package). `dpkg -i` does not fetch NEW dependencies, so keep the
  .deb's `Depends` stable between releases, or tell users to update with
  `sudo apt install ./caliper-studio.deb` instead.
- User data is untouched by every update (Studio keeps state in
  `localStorage` + OS log/config dirs, outside the bundle).
- The check runs once, ~4 s after launch, and degrades to a log line offline.
- A dev build (`tauri dev`, `cargo run`) has no bundle type, so its check
  looks for a plain `linux-x86_64` entry and logs "None of the fallback
  platforms ["linux-x86_64"] were found": expected. Installed AppImages and
  .debs use their `-appimage` / `-deb` entries.
- `CFBundleVersion`-style monotonicity: the updater compares semver — the
  shipped version must strictly increase.
