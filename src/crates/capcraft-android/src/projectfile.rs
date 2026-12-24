// SPDX-License-Identifier: AGPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 CapCraft contributors

//! A project as one file, to back it up or take it to another phone.
//!
//! The file is a zip, which the app packs and unpacks, since it holds the
//! streams the system's file picker gives. This module says what goes in,
//! where it is unpacked to, and makes a project of it there: the document
//! names its media by where they were on the phone that packed them.

use std::path::{Component, Path};

use concat_host::projects;
use serde_json::Value;

use crate::library::{KEPT_COPIES, ProjectSummary, fresh_folder, inside_library, repoint, summary};
use crate::{MobileError, context};

/// The files under `folder` that a project file holds, as paths from
/// `root` with `/` between the parts. Of the cache only the copies that
/// clips show go in; the rest is made again on use.
fn gather(root: &Path, folder: &Path, found: &mut Vec<String>) -> std::io::Result<()> {
    for entry in std::fs::read_dir(folder)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            gather(root, &path, found)?;
            continue;
        }
        let Ok(inside) = path.strip_prefix(root) else {
            continue;
        };
        let parts: Vec<_> = inside
            .components()
            .map(|part| part.as_os_str().to_string_lossy().into_owned())
            .collect();
        let name = parts.last().cloned().unwrap_or_default();
        let kept = KEPT_COPIES.iter().any(|prefix| name.starts_with(prefix));
        if !name.contains(".part.") && (parts[0] != "cache" || kept) {
            found.push(parts.join("/"));
        }
    }
    Ok(())
}

/// Whether `name` stays inside the folder it is unpacked into: a file from
/// somebody else may name its parts anything, `../` included.
#[uniffi::export]
pub fn is_safe_part(name: String) -> bool {
    !name.is_empty()
        && !name.contains(['\\', '\0'])
        && Path::new(&name)
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
}

/// What goes into a project's file: paths from the project's folder.
#[uniffi::export]
pub fn project_parts(path: String) -> Result<Vec<String>, MobileError> {
    let folder = inside_library(&path)?;
    let mut found = Vec::new();
    gather(&folder, &folder, &mut found)
        .map_err(|error| format!("could not read the project: {error}"))?;
    found.sort();
    Ok(found)
}

/// An empty folder in the library to unpack a project's file into. It is
/// not a project until [`adopt_project`] has seen it.
#[uniffi::export]
pub fn unpack_folder() -> Result<String, MobileError> {
    let folder = fresh_folder(&context()?.projects)?;
    Ok(folder.to_string_lossy().into_owned())
}

/// Makes a project of what was unpacked into `path`, which was packed from
/// the folder `packed_from`: its media are looked for here from now on.
/// What cannot be a project is deleted again.
#[uniffi::export]
pub fn adopt_project(path: String, packed_from: String) -> Result<ProjectSummary, MobileError> {
    let nothing = || MobileError::Failed("There is no project in that file.".to_owned());
    let adopted = inside_library(&path)
        .map_err(|_| nothing())
        .and_then(|folder| {
            // as the app names it, which is what it looks media up by
            let here = path.trim_end_matches('/').to_owned();
            let mut document = projects::read_document(&here)?.ok_or_else(nothing)?;
            let from = packed_from.trim_end_matches('/');
            if !from.is_empty() {
                repoint(&mut document, &format!("{from}/"), &format!("{here}/"));
            }
            if !document.get("timelines").is_some_and(Value::is_array) {
                return Err(nothing());
            }
            projects::save(&here, &document)?;
            summary(&folder)
        });
    if adopted.is_err() {
        drop_unpacked(path);
    }
    adopted
}

/// Deletes a folder that [`unpack_folder`] made, when unpacking stopped part
/// way. Nothing outside the library is touched.
#[uniffi::export]
pub fn drop_unpacked(path: String) {
    let inside = context().ok().is_some_and(|context| {
        let root = std::fs::canonicalize(&context.projects).ok();
        let folder = std::fs::canonicalize(&path).ok();
        root.is_some() && folder.as_deref().and_then(Path::parent) == root.as_deref()
    });
    if inside && let Err(error) = std::fs::remove_dir_all(&path) {
        log::warn!("could not delete {path}: {error}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_part_may_not_leave_its_folder() {
        for name in ["concat.json", "media/a b.mp4", "cache/reverse-1.mp4"] {
            assert!(is_safe_part(name.to_owned()), "{name}");
        }
        for name in ["", "../x", "media/../../x", "/etc/x", "media\\..\\x", "./x"] {
            assert!(!is_safe_part(name.to_owned()), "{name}");
        }
    }
}
