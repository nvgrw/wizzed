//! Persistent account profile & leaderboard storage backed by SQLite.
//!
//! All records are keyed strictly by the opaque `account_id` produced by
//! [`crate::auth::IdentityProvider`], keeping persistence completely decoupled
//! from whichever authentication backend is active.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use wizzed_proto::{
    public_id_for_account, AccountProfile, LeaderboardEntry, PlayerStats, RobeColor, WizardHat,
};
use wizzed_sim::StatDelta;
use rusqlite::{params, Connection, OptionalExtension, Row};
use tokio::sync::{mpsc, oneshot};
use tracing::warn;

use crate::auth::{sanitize_display_name, AuthenticatedUser};

/// Storage abstraction for wizard profiles, cosmetics, lifetime stats, and leaderboards.
pub trait AccountStore: Send + Sync {
    fn get_or_create_profile(&self, user: &AuthenticatedUser) -> Result<AccountProfile, String>;

    fn update_loadout(
        &self,
        account_id: &str,
        robe: RobeColor,
        hat: WizardHat,
        display_name: Option<&str>,
    ) -> Result<AccountProfile, String>;

    fn upsert_and_update_loadout(
        &self,
        user: &AuthenticatedUser,
        robe: RobeColor,
        hat: WizardHat,
        display_name: Option<&str>,
    ) -> Result<AccountProfile, String> {
        self.get_or_create_profile(user)?;
        self.update_loadout(&user.account_id, robe, hat, display_name)
    }

    fn apply_stat_delta(&self, delta: &StatDelta) -> Result<(), String>;

    fn apply_stat_deltas_batch(&self, deltas: &[StatDelta]) -> Result<(), String> {
        for delta in deltas {
            self.apply_stat_delta(delta)?;
        }
        Ok(())
    }

    fn leaderboard(&self, limit: usize) -> Result<Vec<LeaderboardEntry>, String>;
}

enum DbCmd {
    GetOrCreateProfile {
        user: AuthenticatedUser,
        reply: oneshot::Sender<Result<AccountProfile, String>>,
    },
    UpdateLoadout {
        account_id: String,
        robe: RobeColor,
        hat: WizardHat,
        display_name: Option<String>,
        reply: oneshot::Sender<Result<AccountProfile, String>>,
    },
    UpsertAndUpdateLoadout {
        user: AuthenticatedUser,
        robe: RobeColor,
        hat: WizardHat,
        display_name: Option<String>,
        reply: oneshot::Sender<Result<AccountProfile, String>>,
    },
    StatDeltas(Vec<StatDelta>),
    Leaderboard {
        limit: usize,
        reply: oneshot::Sender<Result<Vec<LeaderboardEntry>, String>>,
    },
}

/// Non-blocking async facade over [`AccountStore`] backed by a dedicated OS thread.
/// Ensures synchronous SQLite I/O never blocks Tokio worker threads or the 20Hz sim loop.
#[derive(Clone)]
pub struct DbWorker {
    tx: mpsc::Sender<DbCmd>,
}

impl DbWorker {
    pub fn spawn(store: Arc<dyn AccountStore>) -> Self {
        let (tx, mut rx) = mpsc::channel::<DbCmd>(512);
        std::thread::Builder::new()
            .name("wizzed-db".to_string())
            .spawn(move || {
                while let Some(cmd) = rx.blocking_recv() {
                    match cmd {
                        DbCmd::GetOrCreateProfile { user, reply } => {
                            let _ = reply.send(store.get_or_create_profile(&user));
                        }
                        DbCmd::UpdateLoadout {
                            account_id,
                            robe,
                            hat,
                            display_name,
                            reply,
                        } => {
                            let _ = reply.send(store.update_loadout(
                                &account_id,
                                robe,
                                hat,
                                display_name.as_deref(),
                            ));
                        }
                        DbCmd::UpsertAndUpdateLoadout {
                            user,
                            robe,
                            hat,
                            display_name,
                            reply,
                        } => {
                            let _ = reply.send(store.upsert_and_update_loadout(
                                &user,
                                robe,
                                hat,
                                display_name.as_deref(),
                            ));
                        }
                        DbCmd::StatDeltas(mut deltas) => {
                            // Coalesce any immediately-queued StatDelta batches into one transaction.
                            while deltas.len() < 128 {
                                match rx.try_recv() {
                                    Ok(DbCmd::StatDeltas(more)) => deltas.extend(more),
                                    Ok(other) => {
                                        // Flush current batch first, then handle non-delta command.
                                        if let Err(err) = store.apply_stat_deltas_batch(&deltas) {
                                            warn!(error = %err, count = deltas.len(), "Failed to persist stat delta batch");
                                        }
                                        deltas.clear();
                                        Self::handle_non_delta(&store, other);
                                        break;
                                    }
                                    Err(_) => break,
                                }
                            }
                            if !deltas.is_empty() {
                                if let Err(err) = store.apply_stat_deltas_batch(&deltas) {
                                    warn!(error = %err, count = deltas.len(), "Failed to persist stat delta batch");
                                }
                            }
                        }
                        DbCmd::Leaderboard { limit, reply } => {
                            let _ = reply.send(store.leaderboard(limit));
                        }
                    }
                }
            })
            .expect("Failed to spawn dedicated wizzed-db thread");

        Self { tx }
    }

    fn handle_non_delta(store: &Arc<dyn AccountStore>, cmd: DbCmd) {
        match cmd {
            DbCmd::GetOrCreateProfile { user, reply } => {
                let _ = reply.send(store.get_or_create_profile(&user));
            }
            DbCmd::UpdateLoadout {
                account_id,
                robe,
                hat,
                display_name,
                reply,
            } => {
                let _ = reply.send(store.update_loadout(
                    &account_id,
                    robe,
                    hat,
                    display_name.as_deref(),
                ));
            }
            DbCmd::UpsertAndUpdateLoadout {
                user,
                robe,
                hat,
                display_name,
                reply,
            } => {
                let _ = reply.send(store.upsert_and_update_loadout(
                    &user,
                    robe,
                    hat,
                    display_name.as_deref(),
                ));
            }
            DbCmd::Leaderboard { limit, reply } => {
                let _ = reply.send(store.leaderboard(limit));
            }
            DbCmd::StatDeltas(deltas) => {
                if let Err(err) = store.apply_stat_deltas_batch(&deltas) {
                    warn!(error = %err, count = deltas.len(), "Failed to persist stat delta batch");
                }
            }
        }
    }

    /// Fire-and-forget enqueue for the 20Hz simulation loop; never awaits disk I/O.
    pub fn enqueue_stat_deltas(&self, deltas: Vec<StatDelta>) {
        if deltas.is_empty() {
            return;
        }
        if let Err(err) = self.tx.try_send(DbCmd::StatDeltas(deltas)) {
            warn!(error = %err, "DB worker queue full; dropping stat delta batch");
        }
    }

    pub async fn get_or_create_profile(
        &self,
        user: AuthenticatedUser,
    ) -> Result<AccountProfile, String> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(DbCmd::GetOrCreateProfile { user, reply })
            .await
            .map_err(|_| "DB worker channel closed".to_string())?;
        rx.await
            .map_err(|_| "DB worker dropped response".to_string())?
    }

    pub async fn update_loadout(
        &self,
        account_id: String,
        robe: RobeColor,
        hat: WizardHat,
        display_name: Option<String>,
    ) -> Result<AccountProfile, String> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(DbCmd::UpdateLoadout {
                account_id,
                robe,
                hat,
                display_name,
                reply,
            })
            .await
            .map_err(|_| "DB worker channel closed".to_string())?;
        rx.await
            .map_err(|_| "DB worker dropped response".to_string())?
    }

    pub async fn upsert_and_update_loadout(
        &self,
        user: AuthenticatedUser,
        robe: RobeColor,
        hat: WizardHat,
        display_name: Option<String>,
    ) -> Result<AccountProfile, String> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(DbCmd::UpsertAndUpdateLoadout {
                user,
                robe,
                hat,
                display_name,
                reply,
            })
            .await
            .map_err(|_| "DB worker channel closed".to_string())?;
        rx.await
            .map_err(|_| "DB worker dropped response".to_string())?
    }

    pub async fn leaderboard(&self, limit: usize) -> Result<Vec<LeaderboardEntry>, String> {
        let (reply, rx) = oneshot::channel();
        self.tx
            .send(DbCmd::Leaderboard { limit, reply })
            .await
            .map_err(|_| "DB worker channel closed".to_string())?;
        rx.await
            .map_err(|_| "DB worker dropped response".to_string())?
    }
}

/// Embedded SQLite implementation of [`AccountStore`] using WAL journaling.
pub struct SqliteAccountStore {
    conn: Mutex<Connection>,
}

impl SqliteAccountStore {
    /// Resolves the default database path from `WIZZED_DB_PATH`, falling back to
    /// `/data/wizzed.db` when `/data` exists (container volume) or `./data/wizzed.db`.
    pub fn default_db_path() -> PathBuf {
        if let Ok(path) = std::env::var("WIZZED_DB_PATH") {
            let trimmed = path.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed);
            }
        }
        if Path::new("/data").is_dir() {
            PathBuf::from("/data/wizzed.db")
        } else {
            PathBuf::from("./data/wizzed.db")
        }
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed to create DB directory {}: {e}", parent.display()))?;
            }
        }

        let conn = Connection::open(path)
            .map_err(|e| format!("Failed to open SQLite DB at {}: {e}", path.display()))?;
        Self::init_connection(conn)
    }

    #[cfg(test)]
    pub fn open_in_memory() -> Result<Self, String> {
        let conn = Connection::open_in_memory()
            .map_err(|e| format!("Failed to open in-memory SQLite DB: {e}"))?;
        Self::init_connection(conn)
    }

    fn init_connection(conn: Connection) -> Result<Self, String> {
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;
            PRAGMA busy_timeout = 5000;
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS accounts (
                account_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                email TEXT,
                robe INTEGER NOT NULL DEFAULT 0,
                hat INTEGER NOT NULL DEFAULT 0,
                best_floor INTEGER NOT NULL DEFAULT 0,
                fastest_lich_secs REAL,
                total_kills INTEGER NOT NULL DEFAULT 0,
                friendly_fire_kills INTEGER NOT NULL DEFAULT 0,
                runs_played INTEGER NOT NULL DEFAULT 0,
                runs_won INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE INDEX IF NOT EXISTS idx_accounts_leaderboard
                ON accounts (best_floor DESC, runs_won DESC, fastest_lich_secs ASC, total_kills DESC);
            ",
        )
        .map_err(|e| format!("Failed to initialize SQLite schema: {e}"))?;

        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    fn fetch_profile(conn: &Connection, account_id: &str) -> Result<Option<AccountProfile>, String> {
        conn.query_row(
            "
            SELECT account_id, display_name, robe, hat,
                   best_floor, fastest_lich_secs, total_kills,
                   friendly_fire_kills, runs_played, runs_won
            FROM accounts
            WHERE account_id = ?1
            ",
            params![account_id],
            row_to_profile,
        )
        .optional()
        .map_err(|e| format!("Failed to query account profile: {e}"))
    }
}

impl AccountStore for SqliteAccountStore {
    fn get_or_create_profile(&self, user: &AuthenticatedUser) -> Result<AccountProfile, String> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| "AccountStore mutex poisoned".to_string())?;

        if let Some(existing) = Self::fetch_profile(&conn, &user.account_id)? {
            if let Some(email) = user.email.as_deref() {
                let _ = conn.execute(
                    "UPDATE accounts SET email = COALESCE(email, ?2) WHERE account_id = ?1",
                    params![&user.account_id, email],
                );
            }
            return Ok(existing);
        }

        let default_robe = default_robe_for_account(&user.account_id);
        let default_hat = WizardHat::PointedHood;
        let display_name = sanitize_display_name(&user.display_name);

        conn.execute(
            "
            INSERT OR IGNORE INTO accounts (account_id, display_name, email, robe, hat)
            VALUES (?1, ?2, ?3, ?4, ?5)
            ",
            params![
                &user.account_id,
                &display_name,
                user.email.as_deref(),
                default_robe as u8 as i64,
                default_hat as u8 as i64,
            ],
        )
        .map_err(|e| format!("Failed to insert account profile: {e}"))?;

        Self::fetch_profile(&conn, &user.account_id)?
            .ok_or_else(|| format!("Profile missing after insert for {}", user.account_id))
    }

    fn update_loadout(
        &self,
        account_id: &str,
        robe: RobeColor,
        hat: WizardHat,
        display_name: Option<&str>,
    ) -> Result<AccountProfile, String> {
        let conn = self
            .conn
            .lock()
            .map_err(|_| "AccountStore mutex poisoned".to_string())?;

        let cleaned_name = display_name
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(sanitize_display_name);

        let affected = if let Some(name) = cleaned_name {
            conn.execute(
                "
                UPDATE accounts
                SET robe = ?2,
                    hat = ?3,
                    display_name = ?4,
                    updated_at = datetime('now')
                WHERE account_id = ?1
                ",
                params![account_id, robe as u8 as i64, hat as u8 as i64, name],
            )
        } else {
            conn.execute(
                "
                UPDATE accounts
                SET robe = ?2,
                    hat = ?3,
                    updated_at = datetime('now')
                WHERE account_id = ?1
                ",
                params![account_id, robe as u8 as i64, hat as u8 as i64],
            )
        }
        .map_err(|e| format!("Failed to update loadout for {account_id}: {e}"))?;

        if affected == 0 {
            return Err(format!("Account not found: {account_id}"));
        }

        Self::fetch_profile(&conn, account_id)?
            .ok_or_else(|| format!("Account missing after update: {account_id}"))
    }

    fn apply_stat_delta(&self, delta: &StatDelta) -> Result<(), String> {
        let valid_lich_secs = delta
            .lich_clear_secs
            .filter(|s| s.is_finite() && *s > 0.0)
            .map(|s| s as f64);

        if delta.kills == 0
            && delta.friendly_fire_kills == 0
            && delta.best_floor == 0
            && valid_lich_secs.is_none()
            && !delta.run_started
            && !delta.run_won
        {
            return Ok(());
        }

        let conn = self
            .conn
            .lock()
            .map_err(|_| "AccountStore mutex poisoned".to_string())?;

        conn.execute(
            "
            UPDATE accounts
            SET
                total_kills = total_kills + ?2,
                friendly_fire_kills = friendly_fire_kills + ?3,
                best_floor = MAX(best_floor, ?4),
                fastest_lich_secs = CASE
                    WHEN ?5 IS NULL THEN fastest_lich_secs
                    WHEN fastest_lich_secs IS NULL THEN ?5
                    WHEN ?5 < fastest_lich_secs THEN ?5
                    ELSE fastest_lich_secs
                END,
                runs_played = runs_played + ?6,
                runs_won = runs_won + ?7,
                updated_at = datetime('now')
            WHERE account_id = ?1
            ",
            params![
                &delta.account_id,
                delta.kills as i64,
                delta.friendly_fire_kills as i64,
                delta.best_floor as i64,
                valid_lich_secs,
                if delta.run_started { 1i64 } else { 0i64 },
                if delta.run_won { 1i64 } else { 0i64 },
            ],
        )
        .map_err(|e| format!("Failed to apply stat delta for {}: {e}", delta.account_id))?;

        Ok(())
    }

    fn apply_stat_deltas_batch(&self, deltas: &[StatDelta]) -> Result<(), String> {
        let has_any = deltas.iter().any(|delta| {
            let valid_lich = delta
                .lich_clear_secs
                .filter(|s| s.is_finite() && *s > 0.0)
                .is_some();
            delta.kills != 0
                || delta.friendly_fire_kills != 0
                || delta.best_floor != 0
                || valid_lich
                || delta.run_started
                || delta.run_won
        });
        if !has_any {
            return Ok(());
        }

        let mut conn = self
            .conn
            .lock()
            .map_err(|_| "AccountStore mutex poisoned".to_string())?;

        let tx = conn
            .transaction()
            .map_err(|e| format!("Failed to begin stat delta transaction: {e}"))?;

        {
            let mut stmt = tx
                .prepare_cached(
                    "
                    UPDATE accounts
                    SET
                        total_kills = total_kills + ?2,
                        friendly_fire_kills = friendly_fire_kills + ?3,
                        best_floor = MAX(best_floor, ?4),
                        fastest_lich_secs = CASE
                            WHEN ?5 IS NULL THEN fastest_lich_secs
                            WHEN fastest_lich_secs IS NULL THEN ?5
                            WHEN ?5 < fastest_lich_secs THEN ?5
                            ELSE fastest_lich_secs
                        END,
                        runs_played = runs_played + ?6,
                        runs_won = runs_won + ?7,
                        updated_at = datetime('now')
                    WHERE account_id = ?1
                    ",
                )
                .map_err(|e| format!("Failed to prepare stat delta update: {e}"))?;

            for delta in deltas {
                let valid_lich_secs = delta
                    .lich_clear_secs
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .map(|s| s as f64);

                if delta.kills == 0
                    && delta.friendly_fire_kills == 0
                    && delta.best_floor == 0
                    && valid_lich_secs.is_none()
                    && !delta.run_started
                    && !delta.run_won
                {
                    continue;
                }

                stmt.execute(params![
                    &delta.account_id,
                    delta.kills as i64,
                    delta.friendly_fire_kills as i64,
                    delta.best_floor as i64,
                    valid_lich_secs,
                    if delta.run_started { 1i64 } else { 0i64 },
                    if delta.run_won { 1i64 } else { 0i64 },
                ])
                .map_err(|e| format!("Failed to apply stat delta for {}: {e}", delta.account_id))?;
            }
        }

        tx.commit()
            .map_err(|e| format!("Failed to commit stat delta transaction: {e}"))?;
        Ok(())
    }

    fn leaderboard(&self, limit: usize) -> Result<Vec<LeaderboardEntry>, String> {
        let clamped_limit = limit.clamp(1, 200) as i64;
        let conn = self
            .conn
            .lock()
            .map_err(|_| "AccountStore mutex poisoned".to_string())?;

        let mut stmt = conn
            .prepare(
                "
                SELECT account_id, display_name, robe, hat,
                       best_floor, fastest_lich_secs, total_kills,
                       friendly_fire_kills, runs_played, runs_won
                FROM accounts
                ORDER BY best_floor DESC,
                         runs_won DESC,
                         fastest_lich_secs ASC NULLS LAST,
                         total_kills DESC,
                         updated_at DESC
                LIMIT ?1
                ",
            )
            .map_err(|e| format!("Failed to prepare leaderboard query: {e}"))?;

        let rows = stmt
            .query_map(params![clamped_limit], |row| {
                let profile = row_to_profile(row)?;
                Ok(LeaderboardEntry {
                    public_id: public_id_for_account(&profile.account_id),
                    display_name: profile.display_name,
                    robe: profile.robe,
                    hat: profile.hat,
                    stats: profile.stats,
                })
            })
            .map_err(|e| format!("Failed to execute leaderboard query: {e}"))?;

        let mut entries = Vec::new();
        for row in rows {
            entries.push(row.map_err(|e| format!("Failed to decode leaderboard row: {e}"))?);
        }
        Ok(entries)
    }
}

fn row_to_profile(row: &Row<'_>) -> rusqlite::Result<AccountProfile> {
    let robe_u8 = row.get::<_, i64>(2)?.clamp(0, u8::MAX as i64) as u8;
    let hat_u8 = row.get::<_, i64>(3)?.clamp(0, u8::MAX as i64) as u8;
    let fastest_lich_secs = row.get::<_, Option<f64>>(5)?.map(|v| v as f32);

    Ok(AccountProfile {
        account_id: row.get(0)?,
        display_name: row.get(1)?,
        robe: RobeColor::from_u8(robe_u8),
        hat: WizardHat::from_u8(hat_u8),
        stats: PlayerStats {
            best_floor: row.get::<_, i64>(4)?.max(0) as u32,
            fastest_lich_secs,
            total_kills: row.get::<_, i64>(6)?.max(0) as u32,
            friendly_fire_kills: row.get::<_, i64>(7)?.max(0) as u32,
            runs_played: row.get::<_, i64>(8)?.max(0) as u32,
            runs_won: row.get::<_, i64>(9)?.max(0) as u32,
        },
    })
}

/// Picks a deterministic initial robe color from `account_id` so co-op wizards
/// stand out immediately on first join (and remains customizable anytime).
fn default_robe_for_account(account_id: &str) -> RobeColor {
    let mut hash: u32 = 2166136261;
    for byte in account_id.as_bytes() {
        hash ^= *byte as u32;
        hash = hash.wrapping_mul(16777619);
    }
    RobeColor::from_u8((hash as usize % RobeColor::ALL.len()) as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_user(id: &str, name: &str) -> AuthenticatedUser {
        AuthenticatedUser {
            account_id: id.to_string(),
            display_name: name.to_string(),
            email: None,
        }
    }

    #[test]
    fn profile_lifecycle_stats_and_leaderboard_order() {
        let store = SqliteAccountStore::open_in_memory().unwrap();

        let p1 = store
            .get_or_create_profile(&test_user("dev:alice", "Alice"))
            .unwrap();
        let p2 = store
            .get_or_create_profile(&test_user("dev:bob", "Bob"))
            .unwrap();
        assert_eq!(p1.display_name, "Alice");
        assert_eq!(p2.display_name, "Bob");

        let updated = store
            .update_loadout("dev:alice", RobeColor::Amethyst, WizardHat::SparkCrown, Some("Archmage Alice"))
            .unwrap();
        assert_eq!(updated.robe, RobeColor::Amethyst);
        assert_eq!(updated.hat, WizardHat::SparkCrown);
        assert_eq!(updated.display_name, "Archmage Alice");

        store
            .apply_stat_delta(&StatDelta {
                account_id: "dev:alice".to_string(),
                kills: 42,
                friendly_fire_kills: 2,
                best_floor: 3,
                lich_clear_secs: Some(185.5),
                run_started: true,
                run_won: true,
            })
            .unwrap();

        store
            .apply_stat_delta(&StatDelta {
                account_id: "dev:bob".to_string(),
                kills: 60,
                friendly_fire_kills: 0,
                best_floor: 3,
                lich_clear_secs: Some(142.0),
                run_started: true,
                run_won: true,
            })
            .unwrap();

        // Faster lich clear should win the tiebreaker on equal best_floor and runs_won.
        let lb = store.leaderboard(10).unwrap();
        assert_eq!(lb.len(), 2);
        assert_eq!(lb[0].public_id, public_id_for_account("dev:bob"));
        assert_eq!(lb[1].public_id, public_id_for_account("dev:alice"));
        assert!(!lb[0].public_id.contains("bob"));
        assert!(!lb[1].public_id.contains("alice"));
        assert_eq!(lb[1].stats.friendly_fire_kills, 2);

        // Batch delta persistence updates multiple accounts atomically.
        store
            .apply_stat_deltas_batch(&[
                StatDelta {
                    account_id: "dev:alice".to_string(),
                    kills: 8,
                    friendly_fire_kills: 1,
                    best_floor: 4,
                    lich_clear_secs: Some(120.0),
                    run_started: true,
                    run_won: true,
                },
                StatDelta {
                    account_id: "dev:bob".to_string(),
                    kills: 5,
                    friendly_fire_kills: 0,
                    best_floor: 2,
                    lich_clear_secs: None,
                    run_started: false,
                    run_won: false,
                },
            ])
            .unwrap();
        let lb2 = store.leaderboard(10).unwrap();
        assert_eq!(lb2[0].public_id, public_id_for_account("dev:alice"));
        assert_eq!(lb2[0].stats.best_floor, 4);
        assert_eq!(lb2[0].stats.total_kills, 50);
    }
}
