use std::env;
use std::path::{Path, PathBuf};

fn normalize_dir(path: &Path) -> PathBuf {
    let resolved = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    // Strip Windows extended-length UNC prefix (`\\?\`) so link.exe / lld / ld accept the path.
    if let Some(s) = resolved.to_str() {
        if let Some(stripped) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(stripped);
        }
    }
    resolved
}

fn main() {
    println!("cargo:rerun-if-env-changed=PACA_LIB_DIR");
    println!("cargo:rerun-if-env-changed=PACA_LIB_PATH");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_else(|_| env::consts::OS.to_string());
    let target_family =
        env::var("CARGO_CFG_TARGET_FAMILY").unwrap_or_else(|_| env::consts::FAMILY.to_string());

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir.join("..").join("..");
    let repo_codec_dir = repo_root.join("codec");
    let repo_build_dir = repo_root.join("build");

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(custom_dir) = env::var("PACA_LIB_DIR") {
        candidates.push(PathBuf::from(custom_dir));
    }
    if let Ok(custom_path) = env::var("PACA_LIB_PATH") {
        if let Some(parent) = PathBuf::from(custom_path).parent() {
            candidates.push(parent.to_path_buf());
        }
    }
    candidates.push(repo_codec_dir.clone());
    candidates.push(repo_build_dir.join("Release"));
    candidates.push(repo_build_dir.join("RelWithDebInfo"));
    candidates.push(repo_build_dir.join("MinSizeRel"));
    candidates.push(repo_build_dir.join("Debug"));
    candidates.push(repo_build_dir);

    if target_family == "unix" {
        candidates.push(PathBuf::from("/usr/local/lib"));
        candidates.push(PathBuf::from("/opt/homebrew/lib"));
        candidates.push(PathBuf::from("/usr/lib/aarch64-linux-gnu"));
        candidates.push(PathBuf::from("/usr/lib/x86_64-linux-gnu"));
        candidates.push(PathBuf::from("/usr/lib64"));
        candidates.push(PathBuf::from("/usr/lib"));
    }

    let lib_names: Vec<&str> = match target_os.as_str() {
        "macos" => vec!["libpaca.dylib", "libpaca.3.dylib"],
        "windows" => vec!["paca.lib", "libpaca.dll.a", "paca.dll.a", "paca.dll", "libpaca.dll"],
        _ => vec!["libpaca.so", "libpaca.so.3"],
    };

    let mut found_dir: Option<PathBuf> = None;
    for dir in candidates {
        if !dir.is_dir() {
            continue;
        }
        if lib_names.iter().any(|name| dir.join(name).is_file()) {
            found_dir = Some(normalize_dir(&dir));
            break;
        }
    }

    let lib_dir = found_dir.unwrap_or_else(|| normalize_dir(&repo_codec_dir));

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=paca");

    if target_family == "unix" {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
    }
}
