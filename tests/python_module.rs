//! The `python` feature must produce a module that Python can install and
//! import: build the wheel with maturin, install it into a fresh virtual
//! environment and call it.
//!
//! Needs `python3` (or `PYO3_PYTHON`) and network access to install maturin.

#![cfg(feature = "python")]

use std::path::{Path, PathBuf};
use std::process::Command;

fn run(cmd: &mut Command) {
    let output = cmd.output().unwrap_or_else(|e| panic!("{cmd:?}: {e}"));
    assert!(
        output.status.success(),
        "{cmd:?} failed\n--- stdout\n{}\n--- stderr\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

fn venv_bin(venv: &Path, name: &str) -> PathBuf {
    if cfg!(windows) {
        venv.join("Scripts").join(format!("{name}.exe"))
    } else {
        venv.join("bin").join(name)
    }
}

#[test]
fn wheel_installs_and_imports() {
    let tmp = tempfile::tempdir().unwrap();
    let venv = tmp.path().join("venv");
    let wheels = tmp.path().join("wheels");
    let python = std::env::var("PYO3_PYTHON").unwrap_or_else(|_| "python3".into());

    run(Command::new(python).args(["-m", "venv"]).arg(&venv));
    let venv_python = venv_bin(&venv, "python");
    run(Command::new(&venv_python).args(["-m", "pip", "install", "--quiet", "maturin>=1.16,<2"]));

    // A separate target directory: the outer `cargo test` holds the lock on
    // this crate's own.
    run(Command::new(venv_bin(&venv, "maturin"))
        .args(["build", "--quiet", "--out"])
        .arg(&wheels)
        .arg("--interpreter")
        .arg(&venv_python)
        .arg("--manifest-path")
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"))
        .env("CARGO_TARGET_DIR", tmp.path().join("target")));

    run(Command::new(&venv_python)
        .args([
            "-m",
            "pip",
            "install",
            "--quiet",
            "--no-index",
            "--find-links",
        ])
        .arg(&wheels)
        .arg("taguchi"));

    // Run from the temporary directory so `import taguchi` can only find
    // the installed wheel.
    run(Command::new(&venv_python).current_dir(tmp.path()).args([
        "-c",
        "import taguchi\n\
         oa = taguchi.construct(3, 4)\n\
         assert (oa.runs, oa.factors, oa.strength) == (9, 4, 2), oa\n\
         assert len(oa.data()) == 9\n\
         assert taguchi.__file__.startswith(__import__('sys').prefix), taguchi.__file__\n",
    ]));
}
