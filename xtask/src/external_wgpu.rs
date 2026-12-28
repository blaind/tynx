use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};

use serde::Deserialize;

const CUBECL_VERSION: &str = "0.11.4";
const CRATES_IO_SOURCE: &str = "registry+https://github.com/rust-lang/crates.io-index";
/// The CubeCL v0.11.4 fork commit that adds external WGPU buffer registration.
const CUBECL_SOURCE: &str = "git+https://github.com/blaind/cubecl?rev=fcda5e3fae93b460d3b64a7b9d53e064778b4587#fcda5e3fae93b460d3b64a7b9d53e064778b4587";

/// Every crate of the CubeCL workspace in the graph, all patched to the fork commit.
const CUBECL_CRATES: &[&str] = &[
    "cubecl",
    "cubecl-common",
    "cubecl-core",
    "cubecl-cpp",
    "cubecl-cpu",
    "cubecl-cuda",
    "cubecl-environment",
    "cubecl-hip",
    "cubecl-ir",
    "cubecl-llvm",
    "cubecl-macros",
    "cubecl-macros-internal",
    "cubecl-metal",
    "cubecl-monitoring",
    "cubecl-opt",
    "cubecl-runtime",
    "cubecl-server",
    "cubecl-spirv",
    "cubecl-std",
    "cubecl-wgpu",
    "cubecl-zspace",
];

/// Released crates outside the CubeCL workspace that keep their crates.io source.
const CUBECL_EXTERNAL_CRATES: &[&str] = &["cubecl-hip-sys"];

/// Makes executing external-WGPU tests fail rather than skip without a GPU or `SHADER_F16`.
const REQUIRE_ACCELERATED: &str = "TYNX_REQUIRE_ACCELERATED";

const WGPU_CRATES: &[(&str, &str)] = &[
    ("naga", "30.0.1"),
    ("wgpu", "30.0.1"),
    ("wgpu-core", "30.0.1"),
    ("wgpu-core-deps-apple", "30.0.1"),
    ("wgpu-core-deps-emscripten", "30.0.1"),
    ("wgpu-core-deps-windows-linux-android", "30.0.1"),
    ("wgpu-hal", "30.0.1"),
    ("wgpu-naga-bridge", "30.0.1"),
    ("wgpu-types", "30.0.1"),
];

/// Tynx rates the matrix kernels of Burn by the type of their key, which a second version of this
/// crate would not have.
const KERNEL_CRATE: (&str, &str) = ("cubek-matmul", "0.3.1");

#[derive(Deserialize)]
struct Lockfile {
    package: Vec<Package>,
}

#[derive(Debug, Deserialize)]
struct Package {
    name: String,
    version: String,
    source: Option<String>,
}

pub(crate) fn run(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let command = args.next().ok_or_else(usage)?;
    if args.next().is_some() {
        return Err(usage());
    }

    let root = workspace_root();
    match command.as_str() {
        "topology" => verify_topology(&root),
        "check" => {
            verify_topology(&root)?;
            cargo(
                &root,
                &[
                    "check",
                    "-p",
                    "tynx",
                    "--locked",
                    "--no-default-features",
                    "--features",
                    "external-wgpu,flex,training,wgpu",
                ],
            )
        }
        "test" => {
            verify_topology(&root)?;
            // The executing tests skip without a GPU or SHADER_F16, which the harness reports as a
            // pass. Fail instead, unless the caller chose otherwise.
            let strict = env::var_os(REQUIRE_ACCELERATED).is_none();
            let test = |args: &[&str]| {
                let mut command = cargo_command(&root, args);
                if strict {
                    command.env(REQUIRE_ACCELERATED, "1");
                }
                run_cargo(command)
            };
            test(&[
                "test",
                "-p",
                "tynx",
                "--locked",
                "--no-default-features",
                "--features",
                "external-wgpu,flex,training,wgpu",
                "external_wgpu",
                "--",
                "kernels::",
                "--test-threads=1",
            ])?;
            test(&[
                "test",
                "-p",
                "tynx-python",
                "--locked",
                "--no-default-features",
                "--features",
                "embedding-tests",
                "--test",
                "external_embedding",
                "--",
                "--test-threads=1",
            ])
        }
        _ => Err(usage()),
    }
}

fn verify_topology(root: &Path) -> Result<(), String> {
    let lock_path = root.join("Cargo.lock");
    let lock_data = fs::read_to_string(&lock_path)
        .map_err(|error| format!("failed to read {}: {error}", lock_path.display()))?;
    let lockfile: Lockfile = toml::from_str(&lock_data)
        .map_err(|error| format!("failed to parse {}: {error}", lock_path.display()))?;
    verify_lockfile(&lockfile)?;

    println!(
        "external-WGPU topology verified: {} CubeCL {CUBECL_VERSION} packages from the patched fork; {} crates.io WGPU-family packages",
        CUBECL_CRATES.len(),
        WGPU_CRATES.len()
    );
    Ok(())
}

fn verify_lockfile(lockfile: &Lockfile) -> Result<(), String> {
    for name in CUBECL_CRATES {
        let packages = lockfile
            .package
            .iter()
            .filter(|package| package.name == *name)
            .collect::<Vec<_>>();
        if packages.len() != 1 {
            return Err(format!(
                "expected one {name} package identity, found {}: {}",
                packages.len(),
                package_identities(&packages)
            ));
        }
        let package = packages[0];
        if package.version != CUBECL_VERSION || package.source.as_deref() != Some(CUBECL_SOURCE) {
            return Err(format!(
                "{name} resolves as {} from {}, expected {CUBECL_VERSION} from {CUBECL_SOURCE}",
                package.version,
                package.source.as_deref().unwrap_or("<workspace/path>")
            ));
        }
    }

    for package in &lockfile.package {
        if is_cubecl_package(package)
            && !CUBECL_CRATES.contains(&package.name.as_str())
            && !CUBECL_EXTERNAL_CRATES.contains(&package.name.as_str())
        {
            return Err(format!(
                "unexpected CubeCL package {} {}; update the complete topology contract",
                package.name, package.version
            ));
        }
    }

    for (name, version) in WGPU_CRATES.iter().chain([&KERNEL_CRATE]) {
        let packages = lockfile
            .package
            .iter()
            .filter(|package| package.name == *name)
            .collect::<Vec<_>>();
        if packages.len() != 1 {
            return Err(format!(
                "expected one {name} package identity, found {}: {}",
                packages.len(),
                package_identities(&packages)
            ));
        }
        let package = packages[0];
        if package.version != *version || package.source.as_deref() != Some(CRATES_IO_SOURCE) {
            return Err(format!(
                "{name} resolves as {} from {}, expected {version} from crates.io",
                package.version,
                package.source.as_deref().unwrap_or("<workspace/path>")
            ));
        }
    }

    for package in &lockfile.package {
        if package.name.starts_with("wgpu")
            && !WGPU_CRATES
                .iter()
                .any(|(expected, _)| package.name == *expected)
        {
            return Err(format!(
                "unexpected WGPU-family package {} {}; update the complete topology contract",
                package.name, package.version
            ));
        }
    }

    Ok(())
}

fn is_cubecl_package(package: &Package) -> bool {
    package.name == "cubecl" || package.name.starts_with("cubecl-")
}

fn package_identities(packages: &[&Package]) -> String {
    if packages.is_empty() {
        return "<missing>".to_string();
    }
    packages
        .iter()
        .map(|package| {
            format!(
                "{} ({})",
                package.version,
                package.source.as_deref().unwrap_or("<workspace/path>")
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn cargo(root: &Path, args: &[&str]) -> Result<(), String> {
    run_cargo(cargo_command(root, args))
}

fn cargo_command(root: &Path, args: &[&str]) -> Command {
    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut command = Command::new(cargo);
    command.current_dir(root).args(args);
    command
}

fn run_cargo(mut command: Command) -> Result<(), String> {
    let status = command
        .status()
        .map_err(|error| format!("failed to run cargo: {error}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("cargo exited with {status}"))
    }
}

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("xtask must be inside the workspace")
        .to_path_buf()
}

fn usage() -> String {
    "usage: cargo xtask external-wgpu <topology | check | test>\n\n`test` sets \
     TYNX_REQUIRE_ACCELERATED=1, so a test that needs a GPU or SHADER_F16 fails instead of \
     skipping; set TYNX_REQUIRE_ACCELERATED=0 to allow skips."
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_lockfile() -> Lockfile {
        let mut package = CUBECL_CRATES
            .iter()
            .map(|name| Package {
                name: (*name).to_string(),
                version: CUBECL_VERSION.to_string(),
                source: Some(CUBECL_SOURCE.to_string()),
            })
            .collect::<Vec<_>>();
        package.extend(CUBECL_EXTERNAL_CRATES.iter().map(|name| Package {
            name: (*name).to_string(),
            version: "7.14.6085002".to_string(),
            source: Some(CRATES_IO_SOURCE.to_string()),
        }));
        let released = WGPU_CRATES.iter().chain([&KERNEL_CRATE]);
        package.extend(released.map(|(name, version)| Package {
            name: (*name).to_string(),
            version: (*version).to_string(),
            source: Some(CRATES_IO_SOURCE.to_string()),
        }));
        Lockfile { package }
    }

    #[test]
    fn accepts_the_complete_pinned_dependency_family() {
        verify_lockfile(&valid_lockfile()).unwrap();
    }

    #[test]
    fn rejects_an_unpatched_cubecl_package() {
        let mut lockfile = valid_lockfile();
        let package = lockfile
            .package
            .iter_mut()
            .find(|package| package.name == "cubecl-wgpu")
            .unwrap();
        package.source = Some(CRATES_IO_SOURCE.to_string());

        let error = verify_lockfile(&lockfile).unwrap_err();

        assert!(error.contains("expected 0.11.4 from git+https://github.com/blaind/cubecl"));
    }

    #[test]
    fn rejects_an_unexpected_cubecl_package() {
        let mut lockfile = valid_lockfile();
        lockfile.package.push(Package {
            name: "cubecl-new".to_string(),
            version: CUBECL_VERSION.to_string(),
            source: None,
        });

        let error = verify_lockfile(&lockfile).unwrap_err();

        assert!(error.contains("unexpected CubeCL package"));
    }

    #[test]
    fn rejects_duplicate_wgpu_type_identities() {
        let mut lockfile = valid_lockfile();
        lockfile.package.push(Package {
            name: "wgpu".to_string(),
            version: "30.0.2".to_string(),
            source: Some(CRATES_IO_SOURCE.to_string()),
        });

        let error = verify_lockfile(&lockfile).unwrap_err();

        assert!(error.contains("expected one wgpu package identity, found 2"));
    }

    #[test]
    fn rejects_a_second_version_of_the_matrix_kernels() {
        let mut lockfile = valid_lockfile();
        lockfile.package.push(Package {
            name: "cubek-matmul".to_string(),
            version: "0.4.0".to_string(),
            source: Some(CRATES_IO_SOURCE.to_string()),
        });

        let error = verify_lockfile(&lockfile).unwrap_err();

        assert!(error.contains("expected one cubek-matmul package identity, found 2"));
    }

    #[test]
    fn rejects_an_unexpected_wgpu_family_member() {
        let mut lockfile = valid_lockfile();
        lockfile.package.push(Package {
            name: "wgpu-new-platform".to_string(),
            version: "30.0.1".to_string(),
            source: Some(CRATES_IO_SOURCE.to_string()),
        });

        let error = verify_lockfile(&lockfile).unwrap_err();

        assert!(error.contains("unexpected WGPU-family package"));
    }
}
