//! Review sets on disk: `SETS/NAME/items.json` (written by `scripts/review.py`) and the images it names.

use serde::Serialize;
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};

/// A set as the desk's set list shows it.
#[derive(Serialize, Debug, PartialEq)]
pub struct Summary {
    pub name: String,
    pub title: String,
    pub items: usize,
    pub judged: usize,
}

/// Whether a set name is one the desk serves: lower-case letters, digits and dashes, 1 to 64 long.
pub fn valid(name: &str) -> bool {
    let first = name.chars().next().map_or(false, |c| c.is_ascii_lowercase() || c.is_ascii_digit());
    first
        && name.len() <= 64
        && name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

/// A set's directory, if the name is valid and the set has an items.json.
pub fn dir(root: &Path, name: &str) -> Option<PathBuf> {
    let path = root.join(name);
    (valid(name) && path.join("items.json").is_file()).then_some(path)
}

/// A set's items.json.
pub fn items(root: &Path, name: &str) -> Option<Value> {
    let text = fs::read_to_string(dir(root, name)?.join("items.json")).ok()?;
    serde_json::from_str(&text).ok()
}

/// Whether a set has an item with this id.
pub fn has_item(set: &Value, id: &str) -> bool {
    set["items"].as_array().map_or(false, |items| items.iter().any(|i| i["id"] == id))
}

/// Every set under root, by name.
pub fn list(root: &Path) -> Vec<Summary> {
    let mut out: Vec<Summary> = fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| summary(root, &entry.file_name().to_string_lossy()))
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

fn summary(root: &Path, name: &str) -> Option<Summary> {
    let set = items(root, name)?;
    Some(Summary {
        name: name.to_string(),
        title: set["title"].as_str().unwrap_or(name).to_string(),
        items: set["items"].as_array().map_or(0, |i| i.len()),
        judged: crate::notes::load(&root.join(name)).len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(root: &Path, name: &str) {
        fs::create_dir_all(root.join(name)).unwrap();
        let body = r#"{"title": "T", "items": [{"id": "1"}, {"id": "2"}]}"#;
        fs::write(root.join(name).join("items.json"), body).unwrap();
    }

    #[test]
    fn names_that_could_leave_the_sets_are_refused() {
        assert!(valid("eq-40") && valid("2"));
        for bad in ["", "..", "../x", "a/b", "Eq", "-a", &"a".repeat(65)] {
            assert!(!valid(bad), "{bad}");
        }
    }

    #[test]
    fn a_set_is_listed_with_its_counts() {
        let tmp = tempfile::tempdir().unwrap();
        set(tmp.path(), "eq-40");
        fs::create_dir_all(tmp.path().join("empty")).unwrap();
        fs::write(tmp.path().join("eq-40").join("notes.json"), r#"{"2": {"verdict": "right"}}"#).unwrap();
        let want = Summary { name: "eq-40".into(), title: "T".into(), items: 2, judged: 1 };
        assert_eq!(list(tmp.path()), vec![want]);
        let got = items(tmp.path(), "eq-40").unwrap();
        assert!(has_item(&got, "2") && !has_item(&got, "3"));
    }
}
