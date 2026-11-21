//! The review desk: a page for the owner to judge review sets one item after another (static/index.html),
//! the sets' items and images, and the notes the page saves. Environment: REVIEW_SETS (the sets'
//! directory, default /sets), REVIEW_PAGE (the page, default /static/index.html), REVIEW_ADDR (default
//! 0.0.0.0:8575).

mod notes;
mod sets;

use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::Html;
use axum::routing::get;
use axum::{Json, Router};
use serde_json::{Map, Value};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::Mutex;
use tower_http::services::ServeDir;

#[derive(Clone)]
struct App {
    sets: PathBuf,
    page: PathBuf,
    saving: Arc<Mutex<()>>,
}

type Reply<T> = Result<T, StatusCode>;

async fn page(State(app): State<App>) -> Reply<Html<String>> {
    let text = tokio::fs::read_to_string(&app.page).await;
    text.map(Html).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
}

async fn list(State(app): State<App>) -> Json<Vec<sets::Summary>> {
    Json(sets::list(&app.sets))
}

async fn items(State(app): State<App>, Path(name): Path<String>) -> Reply<Json<Value>> {
    sets::items(&app.sets, &name).map(Json).ok_or(StatusCode::NOT_FOUND)
}

async fn read_notes(State(app): State<App>, Path(name): Path<String>) -> Reply<Json<Map<String, Value>>> {
    let dir = sets::dir(&app.sets, &name).ok_or(StatusCode::NOT_FOUND)?;
    Ok(Json(notes::load(&dir)))
}

async fn write_note(
    State(app): State<App>,
    Path(name): Path<String>,
    Json(update): Json<notes::Update>,
) -> Reply<StatusCode> {
    let set = sets::items(&app.sets, &name).ok_or(StatusCode::NOT_FOUND)?;
    if !sets::has_item(&set, &update.id) {
        return Err(StatusCode::UNPROCESSABLE_ENTITY);
    }
    let dir = sets::dir(&app.sets, &name).ok_or(StatusCode::NOT_FOUND)?;
    let _held = app.saving.lock().await;
    let changed = notes::apply(notes::load(&dir), update);
    notes::save(&dir, &changed).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    Ok(StatusCode::NO_CONTENT)
}

fn router(app: App) -> Router {
    Router::new()
        .route("/", get(page))
        .route("/api/sets", get(list))
        .route("/api/sets/:name", get(items))
        .route("/api/sets/:name/notes", get(read_notes).post(write_note))
        .nest_service("/files", ServeDir::new(&app.sets))
        .with_state(app)
}

fn env(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_string())
}

#[tokio::main]
async fn main() {
    let app = App {
        sets: env("REVIEW_SETS", "/sets").into(),
        page: env("REVIEW_PAGE", "/static/index.html").into(),
        saving: Arc::new(Mutex::new(())),
    };
    let addr = env("REVIEW_ADDR", "0.0.0.0:8575");
    let listener = tokio::net::TcpListener::bind(&addr).await.expect("bind REVIEW_ADDR");
    println!("review desk on {addr}, sets in {}", app.sets.display());
    axum::serve(listener, router(app)).await.expect("serve");
}
