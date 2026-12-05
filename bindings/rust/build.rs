use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=PACA_LIB_DIR");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_codec_dir = manifest_dir.join("..").join("..").join("codec");

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(custom) = env::var("PACA_LIB_DIR") {
        candidates.push(PathBuf::from(custom));
    }
    candidates.push(repo_codec_dir.clone());
    candidates.push(manifest_dir.join("..").join("..").join("build"));
    candidates.push(PathBuf::from("/usr/local/lib"));
    candidates.push(PathBuf::from("/opt/homebrew/lib"));
    candidates.push(PathBuf::from("/usr/lib/aarch64-linux-gnu"));
    candidates.push(PathBuf::from("/usr/lib/x86_64-linux-gnu"));
    candidates.push(PathBuf::from("/usr/lib64"));
    candidates.push(PathBuf::from("/usr/lib"));

    let lib_names = if cfg!(target_os = "macos") {
        vec!["libpaca.dylib"]
    } else if cfg!(target_os = "windows") {
        vec!["paca.lib", "libpaca.dll.a"]
    } else {
        vec!["libpaca.so", "libpaca.so.3"]
    };

    let mut found_dir: Option<PathBuf> = None;
    for dir in candidates {
        if !dir.is_dir() {
            continue;
        }
        if lib_names.iter().any(|name| dir.join(name).is_file()) {
            found_dir = Some(dir.canonicalize().unwrap_or(dir));
            break;
        }
    }

    let lib_dir = found_dir.unwrap_or_else(|| {
        repo_codec_dir
            .canonicalize()
            .unwrap_or(repo_codec_dir)
    });

    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=paca");

    #[cfg(unix)]
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
}
