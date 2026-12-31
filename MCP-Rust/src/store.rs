//! GUID-addressed fingerprint store.
//!
//! Standalone equivalent of `save_fingerprint_to_store` /
//! `load_fingerprint_from_store` in `common.py`. Artifacts live in a
//! `fingerprint_store/` directory resolved at runtime (never at compile time),
//! so the built binary is relocatable and has no build-machine paths baked in.

use std::path::{Path, PathBuf};

/// Default store directory name.
pub const STORE_DIR: &str = "fingerprint_store";

/// Resolve the fingerprint store directory, creating it when missing.
///
/// Resolution order is runtime-only, so no build path is embedded in the
/// binary: an explicit `base` wins, then `./fingerprint_store`, then
/// `<exe-dir>/fingerprint_store`, then the system temp directory.
pub fn store_dir(base: Option<&Path>) -> PathBuf {
    let dir = match base {
        Some(path) => path.to_path_buf(),
        None => {
            let cwd = std::env::current_dir().unwrap_or_default().join(STORE_DIR);
            if std::fs::create_dir_all(&cwd).is_ok() {
                cwd
            } else {
                let beside_exe = std::env::current_exe()
                    .ok()
                    .and_then(|exe| exe.parent().map(|dir| dir.join(STORE_DIR)));
                match beside_exe {
                    Some(path) if std::fs::create_dir_all(&path).is_ok() => path,
                    _ => {
                        let path = std::env::temp_dir().join(STORE_DIR);
                        eprintln!("warning: using temporary fingerprint store {}; stored fingerprints may not survive a reboot", path.display());
                        path
                    }
                }
            }
        }
    };
    if let Err(error) = std::fs::create_dir_all(&dir) {
        eprintln!("warning: cannot create fingerprint store {}: {error}", dir.display());
    }
    dir
}

/// Reject GUIDs that could escape the store directory.
pub fn is_valid_guid(value: &str) -> bool {
    !value.is_empty()
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        && value.len() <= 64
}

/// Path of the fingerprint JSON for `guid`.
///
/// Returns `None` for an unsafe GUID. This is the single choke point for
/// GUID-to-path conversion, so no caller can escape the store directory.
pub fn fingerprint_path(dir: &Path, guid: &str) -> Option<PathBuf> {
    if !is_valid_guid(guid) {
        return None;
    }
    Some(dir.join(format!("{guid}.fingerprint.json")))
}

/// Path of the metadata JSON for `guid`; `None` for an unsafe GUID.
pub fn meta_path(dir: &Path, guid: &str) -> Option<PathBuf> {
    if !is_valid_guid(guid) {
        return None;
    }
    Some(dir.join(format!("{guid}.meta.json")))
}

/// Persist a fingerprint plus metadata; returns the GUID.
pub fn save(
    dir: &Path,
    fingerprint: &serde_json::Value,
    meta: &serde_json::Value,
) -> Result<String, String> {
    // Use one generated identifier for both the fingerprint and its metadata sidecar.
    let guid = uuid::Uuid::new_v4().to_string();
    let fp_path = fingerprint_path(dir, &guid).ok_or("invalid generated GUID")?;
    let meta_path = meta_path(dir, &guid).ok_or("invalid generated GUID")?;
    let pretty = |value: &serde_json::Value| serde_json::to_string_pretty(value).map_err(|e| e.to_string());
    // The fingerprint goes last: once it exists, the entry is complete.
    write_atomically(&meta_path, &pretty(meta)?)?;
    if let Err(error) = pretty(fingerprint).and_then(|body| write_atomically(&fp_path, &body)) {
        let _ = std::fs::remove_file(&meta_path);
        return Err(error);
    }
    Ok(guid)
}

/// Write through a temporary file so readers never see a partial document.
///
/// Errors returned to clients name the store, not its location on this machine.
fn write_atomically(path: &Path, body: &str) -> Result<(), String> {
    let temporary = path.with_extension("tmp");
    std::fs::write(&temporary, body)
        .and_then(|()| std::fs::rename(&temporary, path))
        .map_err(|e| {
            let _ = std::fs::remove_file(&temporary);
            eprintln!("error: cannot write {}: {e}", path.display());
            format!("cannot write to the fingerprint store: {e}")
        })
}

/// Load a stored fingerprint by GUID.
pub fn load(dir: &Path, guid: &str) -> Result<serde_json::Value, String> {
    // Validation happens inside `fingerprint_path`, the single choke point.
    let path = fingerprint_path(dir, guid).ok_or_else(|| "invalid GUID".to_string())?;
    let raw = std::fs::read_to_string(&path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            format!("no stored fingerprint has the GUID {guid}")
        } else {
            eprintln!("error: cannot read {}: {e}", path.display());
            format!("cannot read stored fingerprint {guid}: {e}")
        }
    })?;
    serde_json::from_str(&raw).map_err(|e| format!("invalid fingerprint JSON: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_fingerprints_are_complete_and_errors_hide_paths() {
        let dir = std::env::temp_dir().join(format!("stylometric-store-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let fingerprint = serde_json::json!({"profile_id": "p"});
        let guid = save(&dir, &fingerprint, &serde_json::json!({"m": 1})).unwrap();
        assert_eq!(load(&dir, &guid).unwrap(), fingerprint);
        // The entry and its metadata, with no temporary files left behind.
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
        let missing = load(&dir, "unknown").unwrap_err();
        assert!(missing.contains("unknown") && !missing.contains(dir.to_str().unwrap()));
        std::fs::remove_dir_all(&dir).unwrap();
        let error = save(&dir, &fingerprint, &serde_json::json!({})).unwrap_err();
        assert!(!error.contains(dir.to_str().unwrap()), "{error}");
    }

    #[test]
    fn all_guid_path_helpers_reject_unsafe_values() {
        let dir = Path::new("fingerprint_store");
        for guid in ["", "../outside", "/absolute", "a\\b", "a/b", "..", "a.b", "a\0b"] {
            assert!(fingerprint_path(dir, guid).is_none(), "{guid:?}");
            assert!(meta_path(dir, guid).is_none(), "{guid:?}");
            assert_eq!(load(dir, guid).unwrap_err(), "invalid GUID");
        }
        assert!(fingerprint_path(dir, &"a".repeat(65)).is_none());
        assert_eq!(fingerprint_path(dir, "safe-id_123"), Some(dir.join("safe-id_123.fingerprint.json")));
        assert_eq!(meta_path(dir, "safe-id_123"), Some(dir.join("safe-id_123.meta.json")));
    }
}
