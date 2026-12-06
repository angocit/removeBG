use std::path::PathBuf;

fn main() {
    let manifest = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set by Cargo"),
    );
    let resource = manifest.join("assets").join("reMoveBG.res");

    println!("cargo:rerun-if-changed=assets/reMoveBG.res");
    println!("cargo:rerun-if-changed=assets/reMoveBG.ico");
    println!("cargo:rerun-if-changed=assets/reMoveBG.rc");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        if !resource.is_file() {
            panic!(
                "Missing Windows resource file: {} (regenerate reMoveBG.res with windres)",
                resource.display()
            );
        }
        println!("cargo:rustc-link-arg-bins={}", resource.display());
    }
}
