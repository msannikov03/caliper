fn main() {
    // The Linux .deb with contact sim installs libmujoco at
    // /usr/lib/caliper-studio/ beside /usr/bin/caliper-studio; this relative
    // RUNPATH finds it. (The AppImage carries it in usr/lib/ on its own
    // LD_LIBRARY_PATH; macOS gets its @executable_path rpath from tauri-build
    // via bundle.macOS.frameworks.)
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_MUJOCO");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
        && std::env::var_os("CARGO_FEATURE_MUJOCO").is_some()
    {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,$ORIGIN/../lib/caliper-studio");
    }
    tauri_build::build()
}
