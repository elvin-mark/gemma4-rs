//! Self-update subcommand (`gemma4 update`) using GitHub Releases (zero-dependency via `curl`).

use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use crate::error::{Error, Result};
use crate::formats::json::JsonValue;

const DEFAULT_REPO: &str = "elvin-mark/gemma4-rs";
const INSTALL_SCRIPT_URL: &str =
    "https://raw.githubusercontent.com/elvin-mark/gemma4-rs/main/install.sh";

fn current_platform() -> Option<(&'static str, &'static str)> {
    let os = match std::env::consts::OS {
        "linux" => "linux",
        "macos" => "darwin",
        _ => return None,
    };
    let arch = match std::env::consts::ARCH {
        "x86_64" => "x86_64",
        "aarch64" => "aarch64",
        _ => return None,
    };
    Some((os, arch))
}

fn parse_version_tuple(s: &str) -> Option<(u64, u64, u64)> {
    let trimmed = s.trim().trim_start_matches('v').trim_start_matches('V');
    let core = trimmed.split('-').next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next().unwrap_or("0").parse().ok()?;
    Some((major, minor, patch))
}

fn is_newer_version(current: &str, candidate: &str) -> bool {
    match (parse_version_tuple(current), parse_version_tuple(candidate)) {
        (Some(cur), Some(cand)) => cand > cur,
        _ => current.trim_start_matches('v') != candidate.trim_start_matches('v'),
    }
}

fn ensure_curl() -> Result<()> {
    let ok = Command::new("curl")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !ok {
        return Err(Error::InvalidArg(
            "'curl' is required for 'gemma4 update'".into(),
        ));
    }
    Ok(())
}

fn fetch_release_json(repo: &str, version: Option<&str>) -> Result<JsonValue> {
    let url = match version {
        Some(tag) => format!("https://api.github.com/repos/{repo}/releases/tags/{tag}"),
        None => format!("https://api.github.com/repos/{repo}/releases/latest"),
    };
    let out = Command::new("curl")
        .args([
            "--proto",
            "=https",
            "--tlsv1.2",
            "-fsSL",
            "-H",
            "Accept: application/vnd.github+json",
            "-H",
            "User-Agent: gemma4-rs",
            &url,
        ])
        .output()?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(Error::Config(format!(
            "failed to query GitHub release ({url}): {}",
            stderr.trim()
        )));
    }
    let body = String::from_utf8(out.stdout)
        .map_err(|e| Error::Config(format!("invalid UTF-8 from GitHub API: {e}")))?;
    JsonValue::parse(&body)
}

fn find_asset_url(release: &JsonValue, name: &str) -> Option<String> {
    let assets = release.get("assets")?.as_array()?;
    for asset in assets {
        if asset.get("name").and_then(|v| v.as_str()) == Some(name) {
            return asset
                .get("browser_download_url")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
        }
    }
    None
}

fn compute_sha256(path: &std::path::Path) -> Option<String> {
    for (cmd, args) in [
        ("sha256sum", vec![path.to_string_lossy().to_string()]),
        (
            "shasum",
            vec![
                "-a".to_string(),
                "256".to_string(),
                path.to_string_lossy().to_string(),
            ],
        ),
    ] {
        if let Ok(out) = Command::new(cmd).args(&args).output() {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout);
                if let Some(hash) = s.split_whitespace().next() {
                    return Some(hash.to_string());
                }
            }
        }
    }
    None
}

fn run_install_script(
    install_dir: &std::path::Path,
    version: Option<&str>,
    from_source: bool,
) -> Result<()> {
    let mut script_args = vec![
        "-s".to_string(),
        "--".to_string(),
        "--install-dir".to_string(),
        install_dir.to_string_lossy().to_string(),
    ];
    if from_source {
        script_args.push("--from-source".to_string());
    }
    if let Some(tag) = version {
        if from_source {
            script_args.push("--ref".to_string());
            script_args.push(tag.to_string());
        } else {
            script_args.push("--version".to_string());
            script_args.push(tag.to_string());
        }
    }

    let curl_out = Command::new("curl")
        .args([
            "--proto",
            "=https",
            "--tlsv1.2",
            "-fsSL",
            INSTALL_SCRIPT_URL,
        ])
        .output()?;
    if !curl_out.status.success() {
        return Err(Error::Config("failed to download install.sh".into()));
    }

    let mut sh = Command::new("sh")
        .args(&script_args)
        .stdin(Stdio::piped())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()?;
    if let Some(mut stdin) = sh.stdin.take() {
        use std::io::Write;
        stdin.write_all(&curl_out.stdout)?;
    }
    let status = sh.wait()?;
    if !status.success() {
        return Err(Error::Config("install.sh failed during update".into()));
    }
    Ok(())
}

pub fn cmd_update(args: &[String]) -> Result<()> {
    let mut check_only = false;
    let mut from_source = false;
    let mut force = false;
    let mut target_version: Option<String> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--check" => check_only = true,
            "--from-source" => from_source = true,
            "--force" => force = true,
            "--version" | "-v" => {
                i += 1;
                target_version = Some(crate::cli::req_arg(args, i, "--version")?.to_string());
            }
            "-h" | "--help" => {
                println!(
                    "USAGE:
  gemma4 update [OPTIONS]

OPTIONS:
      --check              Check if a newer release is available without installing
  -v, --version <TAG>      Update to a specific release tag (e.g. v0.2.0)
      --from-source        Rebuild latest main from source via install.sh
      --force              Reinstall even if already on the latest version"
                );
                return Ok(());
            }
            other => {
                return Err(Error::InvalidArg(format!("unknown update flag '{other}'")));
            }
        }
        i += 1;
    }

    ensure_curl()?;

    let current_exe = std::env::current_exe()?;
    let install_dir = current_exe
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));

    if from_source {
        println!(
            "Updating gemma4 from source into {}...",
            install_dir.display()
        );
        return run_install_script(&install_dir, target_version.as_deref(), true);
    }

    let current_version = env!("CARGO_PKG_VERSION");
    let repo = std::env::var("GEMMA4_REPO")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| DEFAULT_REPO.to_string());

    let release = fetch_release_json(&repo, target_version.as_deref())?;
    let latest_tag = release
        .get("tag_name")
        .and_then(|v| v.as_str())
        .ok_or_else(|| Error::Config("GitHub release JSON missing tag_name".into()))?;

    let newer = is_newer_version(current_version, latest_tag);
    if !newer && !force && target_version.is_none() {
        println!("gemma4 {current_version} is already up to date (latest: {latest_tag}).");
        return Ok(());
    }

    if check_only {
        if newer {
            println!(
                "Update available: {current_version} -> {latest_tag}. Run 'gemma4 update' to install."
            );
        } else {
            println!("gemma4 {current_version} is up to date (latest: {latest_tag}).");
        }
        return Ok(());
    }

    let Some((os, arch)) = current_platform() else {
        return Err(Error::Config(
            "unsupported platform for self-update; use --from-source".into(),
        ));
    };

    let asset_name = format!("gemma4-{os}-{arch}.tar.gz");
    let Some(asset_url) = find_asset_url(&release, &asset_name) else {
        eprintln!(
            "No prebuilt binary ({asset_name}) in {latest_tag}; falling back to source build..."
        );
        return run_install_script(&install_dir, Some(latest_tag), true);
    };

    let tmp_dir = std::env::temp_dir().join(format!("gemma4-update-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir)?;

    let result = (|| -> Result<()> {
        let archive_path = tmp_dir.join(&asset_name);
        println!("Downloading {asset_name} ({latest_tag})...");
        let status = Command::new("curl")
            .args([
                "--proto",
                "=https",
                "--tlsv1.2",
                "-fsSL",
                "-o",
                archive_path
                    .to_str()
                    .ok_or_else(|| Error::InvalidArg("non-UTF-8 temp path".into()))?,
                &asset_url,
            ])
            .status()?;
        if !status.success() {
            return Err(Error::Config(format!("failed to download {asset_url}")));
        }

        if let Some(sha_url) = find_asset_url(&release, &format!("{asset_name}.sha256")) {
            let out = Command::new("curl")
                .args(["--proto", "=https", "--tlsv1.2", "-fsSL", &sha_url])
                .output()?;
            if out.status.success() {
                let sha_text = String::from_utf8_lossy(&out.stdout);
                if let Some(expected) = sha_text.split_whitespace().next() {
                    if let Some(actual) = compute_sha256(&archive_path) {
                        if expected != actual {
                            return Err(Error::Config(format!(
                                "SHA-256 mismatch (expected {expected}, got {actual})"
                            )));
                        }
                        println!("Verified SHA-256 checksum.");
                    }
                }
            }
        }

        let extract_dir = tmp_dir.join("extract");
        fs::create_dir_all(&extract_dir)?;
        let tar_status = Command::new("tar")
            .args([
                "-xzf",
                archive_path.to_str().unwrap_or_default(),
                "-C",
                extract_dir.to_str().unwrap_or_default(),
            ])
            .status()?;
        if !tar_status.success() {
            return Err(Error::Config("failed to extract release archive".into()));
        }

        let extracted_bin = extract_dir.join("gemma4");
        if !extracted_bin.is_file() {
            return Err(Error::Config(
                "release archive did not contain 'gemma4' binary".into(),
            ));
        }

        // Copy into target directory first, chmod 0755, then atomically rename over current exe.
        let staged = install_dir.join(format!(".gemma4.update.{}", std::process::id()));
        fs::copy(&extracted_bin, &staged)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&staged, fs::Permissions::from_mode(0o755))?;
        }
        fs::rename(&staged, &current_exe)?;

        println!(
            "Updated gemma4 to {latest_tag} at {}",
            current_exe.display()
        );
        Ok(())
    })();

    let _ = fs::remove_dir_all(&tmp_dir);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_comparison() {
        assert_eq!(parse_version_tuple("v0.2.0"), Some((0, 2, 0)));
        assert_eq!(parse_version_tuple("1.3.4"), Some((1, 3, 4)));
        assert!(is_newer_version("0.2.0", "v0.2.1"));
        assert!(is_newer_version("0.2.0", "v0.3.0"));
        assert!(!is_newer_version("0.2.0", "v0.2.0"));
        assert!(!is_newer_version("0.2.1", "v0.2.0"));
    }
}
