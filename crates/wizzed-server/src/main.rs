mod auth;
mod db;

use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::ws::{CloseFrame, Message, Utf8Bytes, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, Request, State};
use axum::http::header::{self, HeaderName};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::{SinkExt, StreamExt};
use wizzed_proto::{
    AccountProfile, ClientMsg, CompactWorldSnapshot, LeaderboardEntry, PlayerId, PlayerInput,
    RelicKind, RobeColor, ServerMsg, SimEvent, WizardHat, PROTOCOL_VERSION,
};
use wizzed_sim::World;
use serde::Deserialize;
use tokio::sync::{mpsc, oneshot, watch};
use tokio::time::Instant;
use tower_http::cors::{AllowOrigin, Any, CorsLayer};
use tower_http::services::{ServeDir, ServeFile};
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::auth::{CloudflareAccessProvider, IdentityProvider, DEV_USER_HEADER};
use crate::db::{AccountStore, DbWorker, SqliteAccountStore};

const SIM_TICK_SECS: f32 = 0.05;
const SIM_TICK_MS: u64 = 50;
const DEFAULT_EMPTY_RESET_SECS: f32 = 60.0;
const WS_PING_INTERVAL: Duration = Duration::from_secs(10);
const WS_IDLE_TIMEOUT: Duration = Duration::from_secs(20);
const EVENT_RING_TICKS: usize = 8;
const MAX_CATCHUP_EVENTS: usize = 24;
const WORLD_CMD_CHANNEL_CAP: usize = 1024;

#[derive(Clone)]
struct AppState {
    identity: Arc<dyn IdentityProvider>,
    db: DbWorker,
    world_tx: mpsc::Sender<WorldCmd>,
    tx_watch: watch::Sender<Option<Arc<TickFrame>>>,
    friendly_fire: Arc<AtomicBool>,
}

/// Latest authoritative tick published over a coalescing `watch` channel.
/// Slow/mobile clients always jump straight to the newest frame and automatically
/// receive `tiles_rle` whenever their `last_sent_tiles_rev != frame.tiles_rev`.
struct TickFrame {
    tick: u64,
    tiles_rev: u32,
    /// Pre-serialized `ServerMsg::SnapshotCompact` WITHOUT `tiles_rle` (O(1) zero-copy clone).
    delta_msg: Utf8Bytes,
    /// Pre-serialized `ServerMsg::SnapshotCompact` WITH `tiles_rle` when `tiles_rev` changed on this tick.
    full_msg: Option<Utf8Bytes>,
    /// Compact snapshot without `tiles_rle` for per-client catch-up serialization when ticks/tiles were skipped.
    compact_base: Arc<CompactWorldSnapshot>,
    /// Cached RLE-encoded tiles for `tiles_rev`.
    tiles_rle: Arc<Vec<(u8, u16)>>,
    /// Small ring of `(tick, events)` so clients skipping 1–2 ticks don't lose sound/VFX events.
    recent_events: Arc<Vec<(u64, Vec<SimEvent>)>>,
}

struct JoinAck {
    player_id: PlayerId,
    initial_full_snap: CompactWorldSnapshot,
    initial_tiles_rev: u32,
    initial_tick: u64,
    friendly_fire: bool,
    kick_rx: oneshot::Receiver<()>,
}

enum WorldCmd {
    Join {
        profile: AccountProfile,
        reply: oneshot::Sender<JoinAck>,
    },
    Leave {
        account_id: String,
        player_id: PlayerId,
    },
    Input {
        player_id: PlayerId,
        input: PlayerInput,
    },
    SyncLoadoutByAccount {
        account_id: String,
        robe: RobeColor,
        hat: WizardHat,
        display_name: Option<String>,
    },
    SyncLoadoutByPlayer {
        player_id: PlayerId,
        robe: RobeColor,
        hat: WizardHat,
        display_name: Option<String>,
    },
    ToggleFriendlyFire(bool),
    SetPaused(bool),
    PickRelic {
        player_id: PlayerId,
        relic: RelicKind,
    },
    ContinueEndless,
    ReturnToHub,
}

#[derive(Debug, Default, Deserialize)]
struct AuthQuery {
    guest: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct LeaderboardQuery {
    limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct UpdateProfileRequest {
    robe: RobeColor,
    hat: WizardHat,
    #[serde(default)]
    display_name: Option<String>,
}

#[tokio::main]
async fn main() {
    let env_filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| "wizzed_server=info,tower_http=warn".into());
    tracing_subscriber::fmt().with_env_filter(env_filter).init();

    // Optional `--data-dir <path>` CLI flag or `WIZZED_DATA_DIR` env var for live data/*.toml overrides
    let mut cli_data_dir: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--data-dir" {
            if let Some(p) = args.next() {
                cli_data_dir = Some(PathBuf::from(p));
            }
        } else if let Some(rest) = arg.strip_prefix("--data-dir=") {
            cli_data_dir = Some(PathBuf::from(rest));
        }
    }
    let data_dir = cli_data_dir.or_else(|| {
        std::env::var("WIZZED_DATA_DIR")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
    });
    if let Some(dir) = data_dir {
        match wizzed_proto::config::init_from_dir(&dir) {
            Ok(()) => info!("Loaded WIZZED data overrides from {}", dir.display()),
            Err(e) => panic!("Failed loading WIZZED data from {}: {e}", dir.display()),
        }
    }

    let bind_addr = std::env::var("WIZZED_BIND")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "0.0.0.0:8080".to_string());

    let static_dir = std::env::var("WIZZED_STATIC_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("./web"));

    let db_path = SqliteAccountStore::default_db_path();
    let store: Arc<dyn AccountStore> = Arc::new(
        SqliteAccountStore::open(&db_path)
            .unwrap_or_else(|e| panic!("Failed to open SQLite account store: {e}")),
    );
    let db = DbWorker::spawn(store);

    let cf_provider = CloudflareAccessProvider::from_env();
    let allow_dev = cf_provider.allows_dev_fallback();
    let identity: Arc<dyn IdentityProvider> = Arc::new(cf_provider);

    let initial_world = World::new_hub();
    let initial_friendly_fire = initial_world.snapshot_readonly().friendly_fire;
    let friendly_fire = Arc::new(AtomicBool::new(initial_friendly_fire));
    let (tx_watch, _) = watch::channel::<Option<Arc<TickFrame>>>(None);
    let (world_tx, world_rx) = mpsc::channel::<WorldCmd>(WORLD_CMD_CHANNEL_CAP);

    let empty_reset_secs = std::env::var("WIZZED_EMPTY_RESET_SECS")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(DEFAULT_EMPTY_RESET_SECS);

    spawn_world_actor(
        initial_world,
        world_rx,
        db.clone(),
        tx_watch.clone(),
        friendly_fire.clone(),
        empty_reset_secs,
    );

    let state = AppState {
        identity,
        db,
        world_tx,
        tx_watch,
        friendly_fire,
    };

    let index_file = static_dir.join("index.html");
    let serve_dir = ServeDir::new(&static_dir).fallback(ServeFile::new(index_file));
    let static_router = Router::new()
        .fallback_service(serve_dir)
        .layer(middleware::from_fn(static_headers_middleware));

    let cors = build_cors_layer(allow_dev);

    let app = Router::new()
        .route("/healthz", get(healthz))
        .route("/api/me", get(api_me))
        .route("/api/profile", post(api_update_profile))
        .route("/api/leaderboard", get(api_leaderboard))
        .route("/ws", get(ws_upgrade))
        .fallback_service(static_router)
        .layer(cors)
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(&bind_addr)
        .await
        .unwrap_or_else(|e| panic!("Failed to bind {bind_addr}: {e}"));

    info!(
        bind = %bind_addr,
        db = %db_path.display(),
        static_dir = %static_dir.display(),
        allow_dev_auth = allow_dev,
        "wizzed-server listening"
    );

    if let Err(e) = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
    {
        warn!(error = %e, "HTTP server exited with error");
    }
}

fn build_cors_layer(allow_dev: bool) -> CorsLayer {
    let base = CorsLayer::new()
        .allow_methods([Method::GET, Method::POST, Method::OPTIONS])
        .allow_headers([
            header::CONTENT_TYPE,
            header::AUTHORIZATION,
            HeaderName::from_static(DEV_USER_HEADER),
        ]);

    if let Ok(origins_raw) = std::env::var("WIZZED_CORS_ORIGINS") {
        let origins: Vec<HeaderValue> = origins_raw
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .filter_map(|s| HeaderValue::from_str(s).ok())
            .collect();
        if !origins.is_empty() {
            return base.allow_origin(AllowOrigin::list(origins));
        }
    }

    if allow_dev {
        base.allow_origin(Any)
    } else {
        // Production runs same-origin behind Caddy; reject arbitrary cross-origin writes.
        base
    }
}

/// Advances the empty-world reset timer when 0 players are connected outside `GamePhase::Hub`.
/// Cancels immediately if any player reconnects OR while the run is explicitly paused (`world.is_paused()`),
/// so players can pause and step away safely without timing out to Camp Hub.
fn maybe_reset_empty_world(
    world: &mut World,
    empty_elapsed_secs: &mut f32,
    dt: f32,
    timeout_secs: f32,
) -> bool {
    if timeout_secs <= 0.0 || world.player_count() > 0 || world.is_hub() || world.is_paused() {
        *empty_elapsed_secs = 0.0;
        return false;
    }
    *empty_elapsed_secs += dt;
    if *empty_elapsed_secs >= timeout_secs {
        world.return_to_hub();
        world.discard_pending_events();
        *empty_elapsed_secs = 0.0;
        return true;
    }
    false
}

/// Single-owner simulation actor: owns `World` and active account sessions exclusively
/// with zero mutex contention, steps at 20Hz, offloads stat persistence asynchronously,
/// and publishes coalescing `TickFrame`s over a `watch` channel.
fn spawn_world_actor(
    mut world: World,
    mut cmd_rx: mpsc::Receiver<WorldCmd>,
    db: DbWorker,
    tx_watch: watch::Sender<Option<Arc<TickFrame>>>,
    friendly_fire: Arc<AtomicBool>,
    empty_reset_secs: f32,
) {
    tokio::spawn(async move {
        let mut ticker = tokio::time::interval(Duration::from_millis(SIM_TICK_MS));
        ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

        let mut sessions: HashMap<String, (PlayerId, oneshot::Sender<()>)> = HashMap::new();
        let mut cached_tiles_rev: u32 = u32::MAX;
        let mut cached_tiles_rle: Arc<Vec<(u8, u16)>> = Arc::new(Vec::new());
        let mut event_ring: VecDeque<(u64, Vec<SimEvent>)> =
            VecDeque::with_capacity(EVENT_RING_TICKS);
        let mut cached_recent_events: Arc<Vec<(u64, Vec<SimEvent>)>> = Arc::new(Vec::new());
        let mut empty_elapsed_secs: f32 = 0.0;

        loop {
            tokio::select! {
                biased;
                cmd = cmd_rx.recv() => {
                    match cmd {
                        Some(c) => {
                            handle_world_cmd(&mut world, &mut sessions, &friendly_fire, c);
                            if world.player_count() > 0 || world.is_hub() {
                                empty_elapsed_secs = 0.0;
                            }
                        }
                        None => break,
                    }
                }
                _ = ticker.tick() => {
                    // Drain any commands that arrived right before this tick.
                    while let Ok(c) = cmd_rx.try_recv() {
                        handle_world_cmd(&mut world, &mut sessions, &friendly_fire, c);
                    }

                    world.step(SIM_TICK_SECS);
                    let deltas = world.drain_stat_deltas();
                    if !deltas.is_empty() {
                        db.enqueue_stat_deltas(deltas);
                    }

                    if maybe_reset_empty_world(
                        &mut world,
                        &mut empty_elapsed_secs,
                        SIM_TICK_SECS,
                        empty_reset_secs,
                    ) {
                        cached_tiles_rev = u32::MAX;
                        cached_tiles_rle = Arc::new(Vec::new());
                        event_ring.clear();
                        cached_recent_events = Arc::new(Vec::new());
                        info!(
                            timeout_secs = empty_reset_secs,
                            "World empty timeout reached — auto-reset to Camp Hub"
                        );
                    }

                    if tx_watch.receiver_count() > 0 {
                        let tiles_rev = world.map_tiles_rev();
                        let tiles_changed = tiles_rev != cached_tiles_rev || cached_tiles_rle.is_empty();
                        if tiles_changed {
                            cached_tiles_rle = Arc::new(world.rle_encode_tiles());
                            cached_tiles_rev = tiles_rev;
                        }

                        // Build compact wire snapshot directly from `&mut World` (zero 21.6 KB tile/overlay clone!)
                        let compact_base = world.snapshot_compact(false);
                        friendly_fire.store(compact_base.friendly_fire, Ordering::Relaxed);

                        let tick = compact_base.tick;
                        if !compact_base.events.is_empty() {
                            if event_ring.len() >= EVENT_RING_TICKS {
                                event_ring.pop_front();
                            }
                            event_ring.push_back((tick, compact_base.events.clone()));
                            cached_recent_events = Arc::new(event_ring.iter().cloned().collect());
                        }

                        let delta_msg = match serde_json::to_string(&ServerMsg::SnapshotCompact(
                            compact_base.clone(),
                        )) {
                            Ok(s) => Utf8Bytes::from(s),
                            Err(err) => {
                                warn!(error = %err, "Failed to serialize delta CompactWorldSnapshot");
                                continue;
                            }
                        };

                        let full_msg = if tiles_changed {
                            let mut with_tiles = compact_base.clone();
                            with_tiles.map.tiles_rle = Some((*cached_tiles_rle).clone());
                            serde_json::to_string(&ServerMsg::SnapshotCompact(with_tiles))
                                .ok()
                                .map(Utf8Bytes::from)
                        } else {
                            None
                        };

                        let frame = Arc::new(TickFrame {
                            tick,
                            tiles_rev,
                            delta_msg,
                            full_msg,
                            compact_base: Arc::new(compact_base),
                            tiles_rle: cached_tiles_rle.clone(),
                            recent_events: cached_recent_events.clone(),
                        });
                        let _ = tx_watch.send(Some(frame));
                    } else {
                        // Nobody is watching; drain queued sim events so they never accumulate
                        // for the next player who connects.
                        world.discard_pending_events();
                    }
                }
            }
        }
    });
}

fn handle_world_cmd(
    world: &mut World,
    sessions: &mut HashMap<String, (PlayerId, oneshot::Sender<()>)>,
    friendly_fire: &AtomicBool,
    cmd: WorldCmd,
) {
    match cmd {
        WorldCmd::Join { profile, reply } => {
            // Enforce 1 live session per account_id: evict any stale/duplicate socket immediately.
            if let Some((old_pid, old_kick_tx)) = sessions.remove(&profile.account_id) {
                world.remove_player(old_pid);
                let _ = old_kick_tx.send(());
                info!(
                    old_player_id = old_pid,
                    account_id = %profile.account_id,
                    "Evicted previous live session for reconnecting account"
                );
            }

            let player_id = world.add_player(
                profile.account_id.clone(),
                profile.display_name.clone(),
                profile.robe,
                profile.hat,
            );
            let (kick_tx, kick_rx) = oneshot::channel();
            sessions.insert(profile.account_id.clone(), (player_id, kick_tx));

            // Non-draining snapshot so joining never steals pending_events from connected players.
            let snap = world.snapshot_readonly();
            let initial_tiles_rev = snap.map.tiles_rev;
            let initial_tick = snap.tick;
            let ff = snap.friendly_fire;
            friendly_fire.store(ff, Ordering::Relaxed);
            let initial_full_snap = CompactWorldSnapshot::from_world(snap, true);

            let _ = reply.send(JoinAck {
                player_id,
                initial_full_snap,
                initial_tiles_rev,
                initial_tick,
                friendly_fire: ff,
                kick_rx,
            });
        }
        WorldCmd::Leave {
            account_id,
            player_id,
        } => {
            // Only clear session entry if this player_id is still the active session for the account.
            if sessions
                .get(&account_id)
                .map(|(pid, _)| *pid == player_id)
                .unwrap_or(false)
            {
                sessions.remove(&account_id);
            }
            world.remove_player(player_id);
        }
        WorldCmd::Input { player_id, input } => {
            world.apply_input(player_id, input);
        }
        WorldCmd::SyncLoadoutByAccount {
            account_id,
            robe,
            hat,
            display_name,
        } => {
            if let Some((pid, _)) = sessions.get(&account_id) {
                world.set_player_loadout(*pid, robe, hat, display_name);
            }
        }
        WorldCmd::SyncLoadoutByPlayer {
            player_id,
            robe,
            hat,
            display_name,
        } => {
            world.set_player_loadout(player_id, robe, hat, display_name);
        }
        WorldCmd::ToggleFriendlyFire(enabled) => {
            friendly_fire.store(enabled, Ordering::Relaxed);
            world.set_friendly_fire(enabled);
        }
        WorldCmd::SetPaused(paused) => {
            world.set_paused(paused);
        }
        WorldCmd::PickRelic { player_id, relic } => {
            world.pick_relic(player_id, relic);
        }
        WorldCmd::ContinueEndless => {
            world.continue_endless();
        }
        WorldCmd::ReturnToHub => {
            world.return_to_hub();
        }
    }
}

async fn healthz() -> &'static str {
    "ok"
}

async fn api_me(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<AuthQuery>,
) -> Result<Json<AccountProfile>, (StatusCode, String)> {
    let user = state
        .identity
        .authenticate_async(&headers, query.guest.as_deref())
        .await
        .map_err(|e| (StatusCode::UNAUTHORIZED, e))?;

    let profile = state
        .db
        .get_or_create_profile(user)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;

    Ok(Json(profile))
}

async fn api_update_profile(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<AuthQuery>,
    Json(body): Json<UpdateProfileRequest>,
) -> Result<Json<AccountProfile>, (StatusCode, String)> {
    let user = state
        .identity
        .authenticate_async(&headers, query.guest.as_deref())
        .await
        .map_err(|e| (StatusCode::UNAUTHORIZED, e))?;

    let profile = state
        .db
        .upsert_and_update_loadout(user, body.robe, body.hat, body.display_name)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;

    let _ = state
        .world_tx
        .send(WorldCmd::SyncLoadoutByAccount {
            account_id: profile.account_id.clone(),
            robe: profile.robe,
            hat: profile.hat,
            display_name: Some(profile.display_name.clone()),
        })
        .await;

    Ok(Json(profile))
}

async fn api_leaderboard(
    State(state): State<AppState>,
    Query(query): Query<LeaderboardQuery>,
) -> Result<Json<Vec<LeaderboardEntry>>, (StatusCode, String)> {
    let limit = query.limit.unwrap_or(25).clamp(1, 100);
    let entries = state
        .db
        .leaderboard(limit)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;
    Ok(Json(entries))
}

async fn ws_upgrade(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<AuthQuery>,
) -> Result<Response, (StatusCode, String)> {
    let user = state
        .identity
        .authenticate_async(&headers, query.guest.as_deref())
        .await
        .map_err(|e| (StatusCode::UNAUTHORIZED, e))?;

    let profile = state
        .db
        .get_or_create_profile(user)
        .await
        .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e))?;

    Ok(ws
        .on_upgrade(move |socket| handle_ws(socket, state, profile))
        .into_response())
}

async fn handle_ws(socket: WebSocket, state: AppState, profile: AccountProfile) {
    let session_id = Uuid::new_v4();
    let account_id = profile.account_id.clone();

    let mut rx_watch = state.tx_watch.subscribe();

    let (reply_tx, reply_rx) = oneshot::channel();
    if state
        .world_tx
        .send(WorldCmd::Join {
            profile: profile.clone(),
            reply: reply_tx,
        })
        .await
        .is_err()
    {
        return;
    }
    let ack = match reply_rx.await {
        Ok(ack) => ack,
        Err(_) => return,
    };

    let player_id = ack.player_id;
    let mut last_sent_tiles_rev = ack.initial_tiles_rev;
    let mut last_sent_tick = ack.initial_tick;
    let mut kick_rx = ack.kick_rx;

    info!(
        %session_id,
        player_id,
        account_id = %account_id,
        name = %profile.display_name,
        "Wizard connected"
    );

    let (mut ws_tx, mut ws_rx) = socket.split();

    let welcome = ServerMsg::Welcome {
        protocol_version: PROTOCOL_VERSION,
        player_id,
        account: profile,
        friendly_fire: ack.friendly_fire,
    };

    let welcome_ok = match serde_json::to_string(&welcome) {
        Ok(json) => {
            if ws_tx.send(Message::Text(json.into())).await.is_ok() {
                match serde_json::to_string(&ServerMsg::SnapshotCompact(ack.initial_full_snap)) {
                    Ok(sjson) => ws_tx.send(Message::Text(sjson.into())).await.is_ok(),
                    Err(_) => true,
                }
            } else {
                false
            }
        }
        Err(err) => {
            warn!(%session_id, error = %err, "Failed to serialize ServerMsg::Welcome");
            false
        }
    };

    if welcome_ok {
        let (tx_direct, mut rx_direct) = mpsc::channel::<Message>(32);

        let mut writer_task = tokio::spawn(async move {
            let mut ping_interval =
                tokio::time::interval_at(Instant::now() + WS_PING_INTERVAL, WS_PING_INTERVAL);
            ping_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

            loop {
                tokio::select! {
                    biased;
                    _ = &mut kick_rx => {
                        if let Ok(json) = serde_json::to_string(&ServerMsg::Error(
                            "Session replaced by a newer connection".to_string(),
                        )) {
                            let _ = ws_tx.send(Message::Text(json.into())).await;
                        }
                        let _ = ws_tx
                            .send(Message::Close(Some(CloseFrame {
                                code: 4001,
                                reason: Utf8Bytes::from_static("session_replaced"),
                            })))
                            .await;
                        break;
                    }
                    direct = rx_direct.recv() => {
                        match direct {
                            Some(msg) => {
                                if ws_tx.send(msg).await.is_err() {
                                    break;
                                }
                            }
                            None => break,
                        }
                    }
                    _ = ping_interval.tick() => {
                        if ws_tx.send(Message::Ping(Bytes::from_static(b"wizzed"))).await.is_err() {
                            break;
                        }
                    }
                    changed = rx_watch.changed() => {
                        if changed.is_err() {
                            break;
                        }
                        let frame = match rx_watch.borrow_and_update().clone() {
                            Some(f) => f,
                            None => continue,
                        };
                        if frame.tick <= last_sent_tick {
                            continue;
                        }

                        let need_tiles = last_sent_tiles_rev != frame.tiles_rev;
                        let skipped_ticks = frame.tick > last_sent_tick.saturating_add(1);

                        let msg_bytes: Utf8Bytes = if !need_tiles && !skipped_ticks {
                            frame.delta_msg.clone()
                        } else if need_tiles && !skipped_ticks {
                            if let Some(full) = &frame.full_msg {
                                full.clone()
                            } else {
                                match build_resync_msg(&frame, true, last_sent_tick) {
                                    Some(b) => b,
                                    None => continue,
                                }
                            }
                        } else {
                            match build_resync_msg(&frame, need_tiles, last_sent_tick) {
                                Some(b) => b,
                                None => continue,
                            }
                        };

                        if ws_tx.send(Message::Text(msg_bytes)).await.is_err() {
                            break;
                        }
                        last_sent_tick = frame.tick;
                        last_sent_tiles_rev = frame.tiles_rev;
                    }
                }
            }
        });

        let reader_fut = async {
            loop {
                match tokio::time::timeout(WS_IDLE_TIMEOUT, ws_rx.next()).await {
                    Ok(Some(Ok(Message::Text(text)))) => {
                        handle_client_text(
                            &state,
                            player_id,
                            &account_id,
                            text.as_str(),
                            &tx_direct,
                        )
                        .await;
                    }
                    Ok(Some(Ok(Message::Ping(payload)))) => {
                        let _ = tx_direct.try_send(Message::Pong(payload));
                    }
                    Ok(Some(Ok(Message::Pong(_)))) | Ok(Some(Ok(Message::Binary(_)))) => {}
                    Ok(Some(Ok(Message::Close(_)))) | Ok(None) => break,
                    Ok(Some(Err(err))) => {
                        debug!(%session_id, player_id, error = %err, "WebSocket receive error");
                        break;
                    }
                    Err(_) => {
                        debug!(%session_id, player_id, "WebSocket idle timeout (20s); closing zombie session");
                        break;
                    }
                }
            }
        };

        tokio::select! {
            _ = reader_fut => {
                writer_task.abort();
            }
            _ = &mut writer_task => {}
        }
    }

    // Always clean up player registration and live world state on disconnect.
    let _ = state
        .world_tx
        .send(WorldCmd::Leave {
            account_id: account_id.clone(),
            player_id,
        })
        .await;

    info!(%session_id, player_id, account_id = %account_id, "Wizard disconnected");
}

fn build_resync_msg(
    frame: &TickFrame,
    include_tiles: bool,
    last_sent_tick: u64,
) -> Option<Utf8Bytes> {
    let mut snap = (*frame.compact_base).clone();
    if include_tiles {
        snap.map.tiles_rle = Some((*frame.tiles_rle).clone());
    }
    if frame.tick > last_sent_tick.saturating_add(1) {
        let mut merged_events = Vec::new();
        for (ev_tick, evs) in frame.recent_events.iter() {
            if *ev_tick > last_sent_tick && *ev_tick < frame.tick {
                for ev in evs {
                    if merged_events.len() >= MAX_CATCHUP_EVENTS {
                        break;
                    }
                    merged_events.push(ev.clone());
                }
            }
        }
        if !merged_events.is_empty() {
            let current = std::mem::take(&mut snap.events);
            merged_events.extend(current);
            snap.events = merged_events;
        }
    }
    serde_json::to_string(&ServerMsg::SnapshotCompact(snap))
        .ok()
        .map(Utf8Bytes::from)
}

async fn handle_client_text(
    state: &AppState,
    player_id: PlayerId,
    account_id: &str,
    raw: &str,
    tx_direct: &mpsc::Sender<Message>,
) {
    let msg: ClientMsg = match serde_json::from_str(raw) {
        Ok(m) => m,
        Err(err) => {
            send_server_msg(
                tx_direct,
                &ServerMsg::Error(format!("Invalid message: {err}")),
            );
            return;
        }
    };

    match msg {
        ClientMsg::Input(input) => {
            let _ = state
                .world_tx
                .try_send(WorldCmd::Input { player_id, input });
        }
        ClientMsg::SetLoadout {
            robe,
            hat,
            display_name,
        } => {
            match state
                .db
                .update_loadout(account_id.to_string(), robe, hat, display_name.clone())
                .await
            {
                Ok(updated) => {
                    let _ = state
                        .world_tx
                        .send(WorldCmd::SyncLoadoutByAccount {
                            account_id: updated.account_id,
                            robe: updated.robe,
                            hat: updated.hat,
                            display_name: Some(updated.display_name),
                        })
                        .await;
                }
                Err(err) => {
                    warn!(account_id, error = %err, "Failed to persist loadout change");
                    let _ = state
                        .world_tx
                        .send(WorldCmd::SyncLoadoutByPlayer {
                            player_id,
                            robe,
                            hat,
                            display_name,
                        })
                        .await;
                    send_server_msg(tx_direct, &ServerMsg::Error(err));
                }
            }
        }
        ClientMsg::ToggleFriendlyFire(enabled) => {
            state.friendly_fire.store(enabled, Ordering::Relaxed);
            let _ = state
                .world_tx
                .send(WorldCmd::ToggleFriendlyFire(enabled))
                .await;
        }
        ClientMsg::SetPaused(paused) => {
            let _ = state.world_tx.send(WorldCmd::SetPaused(paused)).await;
        }
        ClientMsg::PickRelic(relic) => {
            let _ = state
                .world_tx
                .send(WorldCmd::PickRelic { player_id, relic })
                .await;
        }
        ClientMsg::ContinueEndless => {
            let _ = state.world_tx.send(WorldCmd::ContinueEndless).await;
        }
        ClientMsg::ReturnToHub => {
            let _ = state.world_tx.send(WorldCmd::ReturnToHub).await;
        }
        ClientMsg::Ping(ts) => {
            send_server_msg(tx_direct, &ServerMsg::Pong(ts));
        }
    }
}

fn send_server_msg(tx_direct: &mpsc::Sender<Message>, msg: &ServerMsg) {
    if let Ok(json) = serde_json::to_string(msg) {
        let _ = tx_direct.try_send(Message::Text(json.into()));
    }
}

/// Ensures exact MIME types for `.wasm` and `.js` assets and sets
/// `Cache-Control: no-cache, must-revalidate` on `.html` (including `/` and SPA
/// fallback responses), `.css`, `.js`/`.mjs`, and `.wasm` so iOS Safari and
/// CDN caches never mix stale JS/CSS with a newly deployed WASM binary.
async fn static_headers_middleware(req: Request, next: Next) -> Response {
    let path = req.uri().path().to_owned();
    let mut res = next.run(req).await;
    let status = res.status();
    let headers = res.headers_mut();

    let is_html = headers
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(|ct| ct.starts_with("text/html"))
        .unwrap_or(false)
        || path.is_empty()
        || path == "/"
        || path.ends_with(".html");

    let is_wasm = path.ends_with(".wasm");
    let is_js = path.ends_with(".js") || path.ends_with(".mjs");
    let is_css = path.ends_with(".css");

    if !is_html && status.is_success() {
        if is_wasm {
            headers.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/wasm"),
            );
        } else if is_js {
            headers.insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/javascript"),
            );
        }
    }

    if is_html || is_css || is_js || is_wasm {
        headers.insert(
            header::CACHE_CONTROL,
            HeaderValue::from_static("no-cache, must-revalidate"),
        );
    }

    res
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    info!("Shutdown signal received");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_world_resets_to_hub_after_timeout_and_cancels_on_reconnect() {
        let mut world = World::new_run(42, 1);
        let mut empty_elapsed = 0.0f32;
        let timeout = 60.0f32;

        // 40 seconds empty: must still be in ActiveRun so brief disconnects can hot-join
        for _ in 0..800 {
            assert!(!maybe_reset_empty_world(
                &mut world,
                &mut empty_elapsed,
                SIM_TICK_SECS,
                timeout
            ));
        }
        assert!(!world.is_hub());
        assert!(empty_elapsed >= 39.9);

        // Player reconnects in time -> timer cancels immediately and run stays alive!
        let pid = world.add_player(
            "acct-1".into(),
            "Wiz".into(),
            RobeColor::Cobalt,
            WizardHat::PointedHood,
        );
        assert!(!maybe_reset_empty_world(
            &mut world,
            &mut empty_elapsed,
            SIM_TICK_SECS,
            timeout
        ));
        assert_eq!(empty_elapsed, 0.0);
        assert!(!world.is_hub());

        // Player leaves for good -> after full 60s timeout, world auto-resets cleanly to Camp Hub!
        world.remove_player(pid);
        let mut reset_happened = false;
        for _ in 0..1205 {
            if maybe_reset_empty_world(&mut world, &mut empty_elapsed, SIM_TICK_SECS, timeout) {
                reset_happened = true;
                break;
            }
        }
        assert!(reset_happened, "World must auto-reset to Camp Hub after empty timeout");
        assert!(world.is_hub());
        assert_eq!(empty_elapsed, 0.0);
    }

    #[test]
    fn empty_world_reset_disabled_when_timeout_zero() {
        let mut world = World::new_run(99, 1);
        let mut empty_elapsed = 0.0f32;
        for _ in 0..2000 {
            assert!(!maybe_reset_empty_world(
                &mut world,
                &mut empty_elapsed,
                SIM_TICK_SECS,
                0.0
            ));
        }
        assert!(!world.is_hub());
    }

    #[test]
    fn paused_empty_world_never_resets_to_hub() {
        let mut world = World::new_run(123, 1);
        world.set_paused(true);
        assert!(world.is_paused());
        let mut empty_elapsed = 0.0f32;
        // Simulate 30+ minutes with 0 connected players while paused -> must NEVER reset to Hub!
        for _ in 0..40_000 {
            assert!(!maybe_reset_empty_world(
                &mut world,
                &mut empty_elapsed,
                SIM_TICK_SECS,
                60.0
            ));
        }
        assert!(!world.is_hub());
        assert!(world.is_paused());
        assert_eq!(empty_elapsed, 0.0);
    }
}
