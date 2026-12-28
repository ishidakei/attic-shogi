//! Checks that exactly one network architecture is selected, and emits
//! `cfg(target_cpu_native)` when this crate is compiled with
//! `-C target-cpu=native`.
//!
//! The architecture check runs here rather than as a `compile_error!` in the
//! crate, where the unresolved or duplicate names that a wrong selection also
//! causes would bury its message.
//!
//! The SIMD backend is chosen from compile-time target features, so a test can
//! only expect a host with AVX-512 VNNI to get the SIMD build when the build
//! targets that host. Under a fixed baseline such as `x86-64-v3` the scalar
//! backend is the correct result on any CPU, and the host check has to stay
//! out of the build.

fn main() {
    check_architecture();

    println!("cargo::rustc-check-cfg=cfg(target_cpu_native)");
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");

    let flags = std::env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
    if target_cpu(&flags) == Some("native") {
        println!("cargo::rustc-cfg=target_cpu_native");
    }
}

/// Counts the enabled `sfnn-*` features, each of which selects an architecture.
/// Cargo passes a feature as an upper-case variable with `-` turned into `_`.
fn check_architecture() {
    let mut selected: Vec<String> = std::env::vars_os()
        .filter_map(|(name, _)| name.into_string().ok())
        .filter_map(|name| {
            let feature = name.strip_prefix("CARGO_FEATURE_")?;
            feature
                .starts_with("SFNN_")
                .then(|| feature.to_lowercase().replace('_', "-"))
        })
        .collect();
    selected.sort();

    match selected.as_slice() {
        [_] => {}
        [] => println!(
            "cargo::error=no network architecture is selected: enable exactly one `sfnn-*` \
             feature (`--no-default-features` drops the default one)"
        ),
        several => println!(
            "cargo::error=more than one network architecture is selected ({}): enable exactly \
             one `sfnn-*` feature (`--no-default-features` drops the default one)",
            several.join(", ")
        ),
    }
}

/// The `target-cpu` value rustc ends up with: the last one given, in either the
/// `-C target-cpu=…` or the `-Ctarget-cpu=…` spelling.
fn target_cpu(encoded: &str) -> Option<&str> {
    let mut args = encoded.split('\x1f').filter(|a| !a.is_empty());
    let mut cpu = None;
    while let Some(arg) = args.next() {
        let codegen = match arg {
            "-C" | "--codegen" => args.next(),
            _ => arg
                .strip_prefix("-C")
                .or_else(|| arg.strip_prefix("--codegen=")),
        };
        if let Some(value) = codegen.and_then(|c| c.strip_prefix("target-cpu=")) {
            cpu = Some(value);
        }
    }
    cpu
}
