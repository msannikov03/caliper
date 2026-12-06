fn main() {
    // Linux bundles with contact sim carry libmujoco at
    // <prefix>/lib/caliper-studio/ next to <prefix>/bin/caliper-studio, both in
    // the .deb (/usr) and inside the AppImage (usr/). One relative RUNPATH
    // finds it in both. (macOS gets its @executable_path rpath from
    // tauri-build via bundle.macOS.frameworks.)
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_MUJOCO");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
        && std::env::var_os("CARGO_FEATURE_MUJOCO").is_some()
    {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN/../lib/caliper-studio");
    }
    tauri_build::build()
}
