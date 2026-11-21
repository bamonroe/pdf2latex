//! The owner's notes on a set, `SETS/NAME/notes.json`: `{item id: note}`, a note being whatever the page
//! sends (verdict, tags, note, corrections, at). Saved whole, through a temporary file, on every change.

use serde::Deserialize;
use serde_json::{Map, Value};
use std::fs;
use std::io;
use std::path::Path;

/// One change from the page: the item's note, or none to clear it.
#[derive(Deserialize)]
pub struct Update {
    pub id: String,
    pub note: Option<Map<String, Value>>,
}

/// The notes in a set's directory (none when there is no notes.json yet).
pub fn load(dir: &Path) -> Map<String, Value> {
    fs::read_to_string(dir.join("notes.json"))
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default()
}

/// The notes with one update made.
pub fn apply(mut notes: Map<String, Value>, update: Update) -> Map<String, Value> {
    match update.note {
        Some(note) => notes.insert(update.id, Value::Object(note)),
        None => notes.remove(&update.id),
    };
    notes
}

/// Write the notes to the set's notes.json, replacing it in one step.
pub fn save(dir: &Path, notes: &Map<String, Value>) -> io::Result<()> {
    let tmp = dir.join(".notes.json.tmp");
    fs::write(&tmp, serde_json::to_string_pretty(notes)? + "\n")?;
    fs::rename(tmp, dir.join("notes.json"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn update(id: &str, note: Value) -> Update {
        serde_json::from_value(json!({"id": id, "note": note})).unwrap()
    }

    #[test]
    fn a_note_is_saved_replaced_and_cleared() {
        let tmp = tempfile::tempdir().unwrap();
        let mut notes = apply(load(tmp.path()), update("1", json!({"verdict": "wrong"})));
        notes = apply(notes, update("2", json!({"verdict": "right"})));
        save(tmp.path(), &notes).unwrap();
        notes = apply(load(tmp.path()), update("1", json!({"verdict": "right", "tags": ["bold lost"]})));
        notes = apply(notes, update("2", Value::Null));
        save(tmp.path(), &notes).unwrap();
        assert_eq!(Value::Object(load(tmp.path())), json!({"1": {"verdict": "right", "tags": ["bold lost"]}}));
    }
}
