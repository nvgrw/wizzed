// Thin web shell for WIZZED: mounts pure-Rust WASM (wgpu 3/4 top-down renderer +
// procedural audio), bridges WebSocket inputs/snapshots, and provides Colemak-safe
// scan-code keyboard controls + Brawl-Stars-style mobile multi-touch ergonomics.

import init, { WizzedWebClient } from "./pkg/wizzed_web.js?v=__WIZZED_BUILD_VER__";

const ASSET_VER = "__WIZZED_BUILD_VER__";

// Fallback metadata (replaced dynamically from WizzedWebClient.metadata_json() on boot)
let ROBES = [
  { id: "Crimson", hex: "#c62c3e" },
  { id: "Teal", hex: "#2eaeb2" },
  { id: "Amethyst", hex: "#984cd6" },
  { id: "Ochre", hex: "#da9830" },
  { id: "Emerald", hex: "#38b86c" },
  { id: "Cobalt", hex: "#4476e2" },
  { id: "Rose", hex: "#e0609c" },
  { id: "Bone", hex: "#dad4c6" },
];

let HATS = [
  { id: "PointedHood", label: "Hood" },
  { id: "TinBucket", label: "Tin Bucket" },
  { id: "SparkCrown", label: "Spark Crown" },
  { id: "PlagueBeak", label: "Plague Beak" },
  { id: "JesterCowl", label: "Jester Cowl" },
];

let ELEMENTS = ["Fire", "Ice", "Shock", "Shield"];

let RELIC_INFO = {
  SteamDetonator: {
    icon: "💨",
    name: "Kettle",
    short: "Kettle",
    desc: "Melting Ice with Fire triggers a violent Steam explosion.",
  },
  BoneSpark: {
    icon: "💀",
    name: "Cinder",
    short: "Cinder",
    desc: "Cremating bones summons a friendly flaming skull.",
  },
  PrismSplit: {
    icon: "💎",
    name: "Tri-Lens",
    short: "Tri-Lens",
    desc: "Prisms split beams into 3-way fans instead of 2.",
  },
  FrostSkates: {
    icon: "⛸️",
    name: "Skates",
    short: "Skates",
    desc: "Faster Ice sliding & +50% Self-Freeze Bowling impact.",
  },
  MoltenResonance: {
    icon: "🔔",
    name: "Bellwax",
    short: "Bellwax",
    desc: "Molten Bells pull foes inward and explode wider.",
  },
  StaticChain: {
    icon: "⚡",
    name: "Braid",
    short: "Braid",
    desc: "Shock arcs jump +2 extra Wet/Steam targets.",
  },
  HeavyShove: {
    icon: "🥊",
    name: "Knuckle",
    short: "Knuckle",
    desc: "Shield shove blasts boulders, casks & foes 60% harder.",
  },
  CursedOvercharge: {
    icon: "👑",
    name: "Halo",
    short: "Halo",
    desc: "3-element spells deal +45% dmg; you take +20% dmg.",
  },
};

function getRelicInfo(entry) {
  if (entry && typeof entry === "object") {
    const id = entry.id || entry.kind || "";
    const base = RELIC_INFO[id] || {};
    return {
      id,
      icon: entry.icon || base.icon || "✦",
      name: entry.name || base.name || id || "Relic",
      short: entry.short || base.short || entry.name || base.name || id,
      desc: entry.desc || entry.description || base.desc || "",
    };
  }
  const id = String(entry || "");
  const base = RELIC_INFO[id];
  if (base) {
    return { id, ...base };
  }
  return { id, icon: "✦", name: id, short: id, desc: "" };
}

const KEYMAP_PRESETS = {
  QWERTY: { fire: "1/Q", ice: "2/E", shock: "3/R", shield: "4/F", clear: "C", interact: "G" },
  COLEMAK: { fire: "1/Q", ice: "2/F", shock: "3/P", shield: "4/T", clear: "C", interact: "D" },
};

let canvas = document.getElementById("wizzed-canvas");
const connToast = document.getElementById("conn-toast");
const bootLoader = document.getElementById("boot-loader");
const bootStatus = document.getElementById("boot-status");
const bootBarFill = document.getElementById("boot-bar-fill");

const isCoarsePointer = () =>
  window.matchMedia("(pointer: coarse)").matches || "ontouchstart" in window;

let client = null;
let ws = null;
let seq = 0;
const RECONNECT_BACKOFF_MS = [1500, 3000, 6000, 10000];
let reconnectTimer = null;
let reconnectAttempt = 0;
let sessionReplaced = false;
let livenessTimer = null;
let lastWsMsgMs = 0;
let firstSnapshotReceived = false;
let resetTouchSticksFn = null;

// Audio state
let audioCtx = null;
let audioWorkletNode = null;
let audioWorkletWasmReady = false;
let audioWasInterrupted = false;
let audioInitPending = false;
let audioReady = false;
let muted = false;
let bgmEnabled = false;
let lastBiomeCmd = null;
let lastBgmCmd = null;
let lastBeamCmd = null;
let reloadTriggered = false;
let manualRefreshPending = false;
let localHealCd = 0;
let localHealMaxCd = 4.5;
let localHp = 100;
let localAlive = true;
let ownedRelicIds = new Set();
let hasSeenInitialRelics = false;

let myProfile = { display_name: "Wizard", robe: "Crimson", hat: "PointedHood" };
let myPlayerId = null;
let backendLabel = "";
let toastHideTimer = null;

// Performance / display preferences (auto-upgraded to native Hi-DPI + MAX ProMotion on WebGPU!)
let dprCap = 1;
let fpsCap60 = true;
let dofEnabled = true;

// Diff cache for HUD DOM updates (prevents Safari style/layout churn on 20Hz snapshots)
const hudCache = {
  roomLabel: null,
  friendlyFire: null,
  hpWidth: null,
  hpTier: null,
  hpWardWidth: null,
  hpText: null,
  healText: null,
  healOnCd: null,
  healLowPulse: null,
  relicsKey: "",
  chipsHtml: "",
  partyHtml: "",
  bossVisible: null,
  bossWidth: null,
  bossWard: null,
  summonVisible: null,
  summonText: null,
  summonWidth: null,
  draftKey: "",
  relicVisible: null,
  relicTimer: null,
  endKey: "",
};

// Physical scan-code state (Colemak / QWERTY / Dvorak layout-agnostic!)
const keysDown = new Set();
let keymapMode = "QWERTY";
let lastInputMode = "mouse"; // "mouse" | "touch"

// World-space aim vectors (orthogonal 3/4 top-down)
let mouseAimWorld = { x: 1.0, y: 0.0 };
let mouseLeftDown = false;
let mousePointerId = null;
let pointerLocked = false;
let lockedAimX = 65.0;
let lockedAimY = 0.0;
let shownPointerLockHint = false;
const LOCKED_AIM_RADIUS = 110.0;

// Touch state (left stick moves & steers aim; right CAST button is tap/hold)
let touchMoveId = null;
let touchMoveOrigin = { x: 0, y: 0 };
let touchMoveScreen = { x: 0, y: 0 };
let castStickId = null;
let castStickDown = false;
let castStickAimWorld = { x: 1.0, y: 0.0 };

// Ordered discrete actions queue (preserves rapid multi-taps & push/clear/cast ordering)
const pendingActions = [];
let lastInputSendMs = 0;
let lastSentState = { mx: 0, my: 0, ax: 0, ay: 0, down: false };

// Orthogonal 3/4 top-down: screen direction maps 1:1 to world direction (normalized).
function screenToWorldDir(sx, sy) {
  const len = Math.hypot(sx, sy);
  if (len < 1e-5) return null;
  return { x: sx / len, y: sy / len };
}

function setBootProgress(pct, text, isError = false) {
  if (!bootLoader) return;
  if (bootBarFill) bootBarFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
  if (bootStatus) {
    bootStatus.textContent = text;
    bootStatus.classList.toggle("error", isError);
  }
}

function hideBootLoader() {
  if (!firstSnapshotReceived) {
    firstSnapshotReceived = true;
    if (bootLoader) bootLoader.classList.add("hidden");
  }
}

function showToast(msg, autoHideMs = 0, extraClass = "") {
  if (toastHideTimer !== null) {
    clearTimeout(toastHideTimer);
    toastHideTimer = null;
  }
  connToast.classList.remove("relic-toast");
  if (!msg) {
    connToast.classList.add("hidden");
  } else {
    connToast.textContent = msg;
    if (extraClass) connToast.classList.add(extraClass);
    connToast.classList.remove("hidden");
    if (autoHideMs > 0) {
      toastHideTimer = setTimeout(() => {
        toastHideTimer = null;
        connToast.classList.remove("relic-toast");
        connToast.classList.add("hidden");
      }, autoHideMs);
    }
  }
}

function sendMsg(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(obj));
    return true;
  }
  return false;
}

function loadMetadataFromWasm() {
  try {
    let raw = null;
    if (client && typeof client.metadata_json === "function") {
      raw = client.metadata_json();
    } else if (typeof WizzedWebClient.metadata_json === "function") {
      raw = WizzedWebClient.metadata_json();
    }
    if (!raw) return;
    const meta = JSON.parse(raw);
    if (Array.isArray(meta.robes) && meta.robes.length) {
      ROBES = meta.robes.map((r) => ({ id: r.id, hex: r.hex, name: r.name || r.id }));
    }
    if (Array.isArray(meta.hats) && meta.hats.length) {
      HATS = meta.hats.map((h) => ({ id: h.id, label: h.label || h.id }));
    }
    if (Array.isArray(meta.elements) && meta.elements.length) {
      ELEMENTS = meta.elements.map((e) => e.id);
    }
    if (Array.isArray(meta.relics) && meta.relics.length) {
      for (const r of meta.relics) {
        const existing = RELIC_INFO[r.id] || {};
        RELIC_INFO[r.id] = {
          icon: existing.icon || "✦",
          name: r.name || existing.name || r.id,
          short: existing.short || r.name || r.id,
          desc: r.description || existing.desc || "",
        };
      }
    }
  } catch (err) {
    console.warn("Metadata load fallback:", err);
  }
}

function configureIosAudioSession() {
  if ("audioSession" in navigator) {
    try {
      navigator.audioSession.type = "playback";
    } catch (_) {}
  }
}

function sendAudioGains() {
  const bgmOn = bgmEnabled ? 1 : 0;
  const sfxOn = muted ? 0 : 1;
  if (audioWorkletNode && audioWorkletWasmReady) {
    audioWorkletNode.port.postMessage({ type: "gains", bgmOn, sfxOn });
  }
  if (client) {
    if (typeof client.set_bgm_enabled === "function") client.set_bgm_enabled(bgmEnabled);
    if (typeof client.set_sfx_enabled === "function") {
      client.set_sfx_enabled(!muted);
    } else if (typeof client.set_muted === "function") {
      client.set_muted(muted);
    }
  }
}

function replayCachedAudioState(node) {
  if (!node) return;
  const cached = [];
  if (lastBiomeCmd) cached.push(lastBiomeCmd);
  if (lastBgmCmd) cached.push(lastBgmCmd);
  if (lastBeamCmd) cached.push(lastBeamCmd);
  if (cached.length === 0) return;
  const merged = new Int32Array(cached.length * 5);
  for (let i = 0; i < cached.length; i++) {
    merged.set(cached[i], i * 5);
  }
  node.port.postMessage({ type: "cmds", cmds: merged }, [merged.buffer]);
}

function recoverResumedAudio() {
  audioWasInterrupted = false;
  if (audioWorkletNode && audioWorkletWasmReady) {
    audioWorkletNode.port.postMessage({ type: "reset" });
    replayCachedAudioState(audioWorkletNode);
  }
  if (client && typeof client.on_audio_reset === "function") {
    try {
      client.on_audio_reset();
    } catch {}
  }
  pumpAudioCommands();
}

function pumpAudioCommands() {
  if (!client || typeof client.drain_audio_commands !== "function") return;
  if (typeof client.has_audio_commands === "function" && !client.has_audio_commands()) return;
  const cmds = client.drain_audio_commands();
  if (!cmds || cmds.length === 0) return;

  // Cache latest biome, BGM, and beam states so unlock/interruption resume replays exact audio immediately
  for (let i = 0; i + 4 < cmds.length; i += 5) {
    const kind = cmds[i];
    if (kind === 4) {
      lastBiomeCmd = new Int32Array([4, cmds[i + 1], cmds[i + 2], 0, 0]);
    } else if (kind === 2) {
      lastBgmCmd = new Int32Array([2, cmds[i + 1], cmds[i + 2], 0, 0]);
    } else if (kind === 3) {
      lastBeamCmd = new Int32Array([3, cmds[i + 1], cmds[i + 2], cmds[i + 3], 0]);
    }
  }

  if (audioWorkletNode && audioWorkletWasmReady) {
    audioWorkletNode.port.postMessage({ type: "cmds", cmds }, [cmds.buffer]);
  }
}

function renderFallbackAudio(out) {
  if (!client || document.hidden) {
    out.fill(0);
    return;
  }
  if (typeof client.render_audio_samples === "function") {
    client.render_audio_samples(out);
  } else if (typeof client.render_audio === "function") {
    client.render_audio(out);
  } else {
    out.fill(0);
  }
}

function attachFallbackScriptProcessor() {
  if (!audioCtx || audioReady) return;
  const node = audioCtx.createScriptProcessor(2048, 0, 1);
  node.onaudioprocess = (ev) => {
    const out = ev.outputBuffer.getChannelData(0);
    renderFallbackAudio(out);
  };
  node.connect(audioCtx.destination);
  audioReady = true;
}

async function setupAudioGraph() {
  if (!audioCtx || audioReady || audioInitPending) return;
  audioInitPending = true;
  try {
    configureIosAudioSession();
    if (audioCtx.sampleRate && client && typeof client.set_sample_rate === "function") {
      client.set_sample_rate(audioCtx.sampleRate);
    }

    audioCtx.onstatechange = () => {
      if (!audioCtx) return;
      if (audioCtx.state === "interrupted" || audioCtx.state === "suspended") {
        audioWasInterrupted = true;
      } else if (audioCtx.state === "running" && audioWasInterrupted) {
        recoverResumedAudio();
      }
    };

    if (audioCtx.audioWorklet && window.isSecureContext) {
      try {
        const wasmUrl = new URL(`./pkg/wizzed_audio_worklet.wasm?v=${ASSET_VER}`, import.meta.url);
        const [wasmRes] = await Promise.all([
          fetch(wasmUrl),
          audioCtx.audioWorklet.addModule(`./audio-worklet.js?v=${ASSET_VER}`),
        ]);
        if (!wasmRes.ok) {
          throw new Error(`HTTP ${wasmRes.status} fetching wizzed_audio_worklet.wasm`);
        }
        const wasmBytes = await wasmRes.arrayBuffer();
        const wasmModule = await WebAssembly.compile(wasmBytes);

        const workletNode = new AudioWorkletNode(audioCtx, "wizzed-audio-processor", {
          numberOfInputs: 0,
          numberOfOutputs: 1,
          outputChannelCount: [2],
        });

        const fallbackFromBrokenWorklet = (reason) => {
          console.warn("WASM AudioWorklet error, activating ScriptProcessor fallback:", reason);
          audioWorkletWasmReady = false;
          try {
            workletNode.disconnect();
          } catch {}
          if (audioWorkletNode === workletNode) audioWorkletNode = null;
          audioReady = false;
          attachFallbackScriptProcessor();
        };

        workletNode.port.onmessage = (ev) => {
          const msg = ev.data;
          if (msg && msg.type === "error") {
            fallbackFromBrokenWorklet(msg.error);
          }
        };
        workletNode.onprocessorerror = (ev) => {
          fallbackFromBrokenWorklet(ev && ev.message ? ev.message : "processorerror");
        };

        // Post init BEFORE connecting or marking ready so DataCloneError cleanly falls back
        workletNode.port.postMessage({
          type: "init",
          module: wasmModule,
          sampleRate: audioCtx.sampleRate || 48000,
          bgmOn: bgmEnabled ? 1 : 0,
          sfxOn: muted ? 0 : 1,
        });

        workletNode.connect(audioCtx.destination);
        audioWorkletNode = workletNode;
        audioWorkletWasmReady = true;

        replayCachedAudioState(workletNode);
        if (client && typeof client.on_audio_reset === "function") {
          try {
            client.on_audio_reset();
          } catch {}
        }
        pumpAudioCommands();
        audioReady = true;
        return;
      } catch (workletErr) {
        console.warn("Stereo WASM AudioWorklet unavailable, using fallback:", workletErr);
      }
    }

    // Fallback for non-HTTPS local LAN testing or failed worklet WASM fetch
    attachFallbackScriptProcessor();
  } catch (e) {
    console.warn("Audio init skipped:", e);
  } finally {
    audioInitPending = false;
  }
}

function unlockAudio() {
  if (!client) return;
  try {
    configureIosAudioSession();
    const AC = window.AudioContext || window.webkitAudioContext;
    if (!AC) return;
    if (!audioCtx) {
      audioCtx = new AC();
      setupAudioGraph();
    }
    if (audioCtx.state !== "running") {
      const wasInt = audioWasInterrupted || audioCtx.state === "interrupted";
      audioCtx
        .resume()
        .then(() => {
          if (wasInt) recoverResumedAudio();
        })
        .catch(() => {});
    }
  } catch (e) {
    console.warn("Audio resume skipped:", e);
  }
}

function applyKeycapPreset(mode) {
  keymapMode = mode === "COLEMAK" ? "COLEMAK" : "QWERTY";
  const p = KEYMAP_PRESETS[keymapMode];
  document.getElementById("key-fire").textContent = p.fire;
  document.getElementById("key-ice").textContent = p.ice;
  document.getElementById("key-shock").textContent = p.shock;
  document.getElementById("key-shield").textContent = p.shield;
  document.getElementById("key-clear").textContent = p.clear;
  const interactEl = document.getElementById("key-interact");
  if (interactEl) interactEl.textContent = p.interact;
  const btn = document.getElementById("btn-keymap");
  if (btn) btn.textContent = keymapMode;
}

async function initKeyboardLayoutLabels() {
  try {
    const saved = localStorage.getItem("wizzed_keymap");
    if (saved === "COLEMAK" || saved === "QWERTY") {
      applyKeycapPreset(saved);
      return;
    }
  } catch {}

  try {
    if (!navigator.keyboard || !navigator.keyboard.getLayoutMap) return;
    const map = await navigator.keyboard.getLayoutMap();
    const k = (code, fallback) => (map.get(code) || fallback).toUpperCase();
    const kE = k("KeyE", "E");
    const kR = k("KeyR", "R");
    if (kE === "F" && kR === "P") {
      applyKeycapPreset("COLEMAK");
      return;
    }
    document.getElementById("key-fire").textContent = `1/${k("KeyQ", "Q")}`;
    document.getElementById("key-ice").textContent = `2/${kE}`;
    document.getElementById("key-shock").textContent = `3/${kR}`;
    document.getElementById("key-shield").textContent = `4/${k("KeyF", "F")}`;
    document.getElementById("key-clear").textContent = k("KeyC", "C");
    const interactEl = document.getElementById("key-interact");
    if (interactEl) interactEl.textContent = k("KeyG", "G");
  } catch {
    // Fallback static labels stay as-is
  }
}

function isTypingInInput() {
  const el = document.activeElement;
  return !!el && (el.tagName === "INPUT" || el.tagName === "TEXTAREA");
}

function isAnyModalOpen() {
  return !!document.querySelector(".modal:not(.hidden)");
}

function releasePointerLock() {
  if (document.pointerLockElement && typeof document.exitPointerLock === "function") {
    try {
      document.exitPointerLock();
    } catch {}
  }
}

function requestCanvasPointerLock() {
  if (isCoarsePointer() || isAnyModalOpen() || isTypingInInput()) return;
  if (!canvas || typeof canvas.requestPointerLock !== "function") return;
  if (document.pointerLockElement === canvas) return;
  try {
    const res = canvas.requestPointerLock();
    if (res && typeof res.catch === "function") {
      res.catch(() => {});
    }
  } catch {}
}

function clearHeldDesktopInputs() {
  keysDown.clear();
  releasePointerLock();
  if (mouseLeftDown) {
    mouseLeftDown = false;
    mousePointerId = null;
    flushInput(true);
  }
}

function pushAction(action) {
  if (pendingActions.length >= 8) {
    pendingActions.shift();
  }
  pendingActions.push(action);
  flushInput(true);
}

function triggerHeal() {
  unlockAudio();
  if (client && typeof client.cast_heal === "function") {
    try {
      client.cast_heal();
    } catch {}
  }
  pushAction("CastHeal");
}

function updateHealButtonUi() {
  const onCd = localHealCd > 0.05;
  const label = onCd ? `${localHealCd.toFixed(1)}s` : "HEAL";
  const lowPulse = !onCd && localAlive && localHp > 0 && localHp < 45;

  if (hudCache.healText !== label) {
    hudCache.healText = label;
    const mobLbl = document.getElementById("btn-heal-lbl");
    if (mobLbl) mobLbl.textContent = label;
    const deskLbl = document.getElementById("heal-desk-lbl");
    if (deskLbl) deskLbl.textContent = label;
  }
  if (hudCache.healOnCd !== onCd) {
    hudCache.healOnCd = onCd;
    const mobBtn = document.getElementById("btn-heal");
    if (mobBtn) mobBtn.classList.toggle("on-cd", onCd);
    const deskBtn = document.getElementById("btn-heal-desk");
    if (deskBtn) deskBtn.classList.toggle("on-cd", onCd);
  }
  if (hudCache.healLowPulse !== lowPulse) {
    hudCache.healLowPulse = lowPulse;
    const mobBtn = document.getElementById("btn-heal");
    if (mobBtn) mobBtn.classList.toggle("low-hp-pulse", lowPulse);
    const deskBtn = document.getElementById("btn-heal-desk");
    if (deskBtn) deskBtn.classList.toggle("low-hp-pulse", lowPulse);
  }
}

function computeCurrentInput() {
  // 1. Movement (orthogonal 3/4 top-down 1:1 world space)
  let mx = 0;
  let my = 0;
  let sx = 0;
  let sy = 0;
  if (keysDown.has("KeyW") || keysDown.has("ArrowUp")) sy -= 1;
  if (keysDown.has("KeyS") || keysDown.has("ArrowDown")) sy += 1;
  if (keysDown.has("KeyA") || keysDown.has("ArrowLeft")) sx -= 1;
  if (keysDown.has("KeyD") || keysDown.has("ArrowRight")) sx += 1;

  if (sx !== 0 || sy !== 0) {
    const w = screenToWorldDir(sx, sy);
    if (w) {
      mx = w.x;
      my = w.y;
    }
  } else {
    const tMag = Math.hypot(touchMoveScreen.x, touchMoveScreen.y);
    if (tMag > 0.08) {
      const w = screenToWorldDir(touchMoveScreen.x, touchMoveScreen.y);
      if (w) {
        const clampedMag = Math.min(1.0, tMag);
        mx = w.x * clampedMag;
        my = w.y * clampedMag;
      }
    }
  }

  // 2. Aim (touch walk-to-aim runs smart cone aim-assist on puzzle props & enemies!)
  const useTouchAim = lastInputMode === "touch" || castStickId !== null;
  let aim = useTouchAim ? castStickAimWorld : mouseAimWorld;
  if (useTouchAim && client && typeof client.compute_aim_assist === "function") {
    const snapped = client.compute_aim_assist(aim.x, aim.y);
    if (snapped && snapped.length >= 2) {
      aim = { x: snapped[0], y: snapped[1] };
    }
  }
  const down = mouseLeftDown || castStickDown;

  return { mx, my, ax: aim.x, ay: aim.y, down };
}

function syncLocalMotion() {
  if (!client) return;
  const { mx, my, ax, ay } = computeCurrentInput();
  client.set_local_motion(mx, my, ax, ay);
}

function flushInput(forceImmediate = false) {
  if (document.hidden && !forceImmediate) return;
  if (!ws || ws.readyState !== WebSocket.OPEN) {
    // Discard stale queued edge actions if disconnected
    if (pendingActions.length > 0 && (!ws || ws.readyState !== WebSocket.CONNECTING)) {
      pendingActions.length = 0;
    }
    return;
  }

  const now = performance.now();
  const cur = computeCurrentInput();
  if (client) {
    client.set_local_motion(cur.mx, cur.my, cur.ax, cur.ay);
  }

  const hasActions = pendingActions.length > 0;
  const moving = Math.abs(cur.mx) > 0.01 || Math.abs(cur.my) > 0.01;
  const wasMoving =
    Math.abs(lastSentState.mx) > 0.01 || Math.abs(lastSentState.my) > 0.01;
  const startedMoving = moving && !wasMoving;
  const stoppedMoving = !moving && wasMoving;
  const moveDirChanged =
    moving &&
    wasMoving &&
    Math.hypot(cur.mx - lastSentState.mx, cur.my - lastSentState.my) > 0.35 &&
    now - lastInputSendMs >= 20;
  const downChanged = cur.down !== lastSentState.down;
  const aimChanged =
    Math.hypot(cur.ax - lastSentState.ax, cur.ay - lastSentState.ay) > 0.015;
  const active = moving || cur.down || stoppedMoving || downChanged || aimChanged;

  // Use 45ms (not 50ms) so 60Hz rAF (3 * 16.67ms = 50ms +/- jitter) hits every 20Hz server tick
  const minInterval = active ? 45 : 250;
  if (
    !forceImmediate &&
    !hasActions &&
    !startedMoving &&
    !stoppedMoving &&
    !moveDirChanged &&
    !downChanged &&
    now - lastInputSendMs < minInterval
  ) {
    return;
  }

  const actions = pendingActions.splice(0, pendingActions.length);
  seq = (seq + 1) >>> 0;
  lastInputSendMs = now;
  lastSentState = cur;

  if (client && typeof client.record_sent_input === "function") {
    client.record_sent_input(seq, cur.mx, cur.my);
  }

  sendMsg({
    Input: {
      seq,
      move_x: cur.mx,
      move_y: cur.my,
      aim_x: cur.ax,
      aim_y: cur.ay,
      cast_forward_down: cur.down,
      actions,
    },
  });
}

function bindDesktopControls() {
  const keymapBtn = document.getElementById("btn-keymap");
  if (keymapBtn) {
    keymapBtn.addEventListener("click", (e) => {
      e.currentTarget.blur();
      const next = keymapMode === "QWERTY" ? "COLEMAK" : "QWERTY";
      applyKeycapPreset(next);
      try {
        localStorage.setItem("wizzed_keymap", next);
      } catch {}
    });
  }

  window.addEventListener("keydown", (e) => {
    unlockAudio();

    // Always allow Escape to close modals & relic popover, even while focused inside a text input
    if (e.code === "Escape") {
      if (isTypingInInput()) document.activeElement.blur();
      document.querySelectorAll(".modal").forEach((m) => m.classList.add("hidden"));
      const pop = document.getElementById("relic-popover");
      if (pop) pop.classList.add("hidden");
      return;
    }

    if (isTypingInInput()) return;

    // Never hijack browser shortcuts (Cmd+R, Ctrl+C, Cmd+W, Alt+Tab, etc.)
    if (e.ctrlKey || e.metaKey || e.altKey) return;

    if (e.code === "Tab") {
      e.preventDefault();
      document.getElementById("cheatsheet-modal").classList.toggle("hidden");
      if (isAnyModalOpen()) clearHeldDesktopInputs();
      return;
    }

    // Block gameplay keys while any modal overlay is open
    if (isAnyModalOpen()) return;

    lastInputMode = "mouse";
    const wasDown = keysDown.has(e.code);
    keysDown.add(e.code);
    if (!wasDown) {
      syncLocalMotion();
      flushInput(false);
    }

    if (e.repeat) return;

    // Physical scan codes: identical finger positions on Colemak, QWERTY, Dvorak, etc.
    if (e.code === "Digit1" || e.code === "KeyQ") pushAction({ Push: "Fire" });
    else if (e.code === "Digit2" || e.code === "KeyE") pushAction({ Push: "Ice" });
    else if (e.code === "Digit3" || e.code === "KeyR") pushAction({ Push: "Shock" });
    else if (e.code === "Digit4" || e.code === "KeyF") pushAction({ Push: "Shield" });
    else if (e.code === "KeyC") pushAction("Clear");
    else if (e.code === "ShiftLeft" || e.code === "ShiftRight") pushAction({ Cast: "SelfCast" });
    else if (e.code === "Space") {
      e.preventDefault();
      pushAction({ Cast: "AoE" });
    } else if (e.code === "KeyH") {
      triggerHeal();
    } else if (e.code === "KeyG") pushAction("Interact");
  });

  window.addEventListener("keyup", (e) => {
    if (keysDown.delete(e.code)) {
      syncLocalMotion();
      flushInput(false);
    }
  });

  window.addEventListener("blur", () => {
    clearHeldDesktopInputs();
  });

  const updateMouseAim = (clientX, clientY) => {
    const rect = canvas.getBoundingClientRect();
    const dx = clientX - (rect.left + rect.width * 0.5);
    const dy = clientY - (rect.top + rect.height * 0.5);
    if (Math.hypot(dx, dy) > 4) {
      const w = screenToWorldDir(dx, dy);
      if (w) {
        mouseAimWorld = w;
        syncLocalMotion();
      }
    }
  };

  document.addEventListener("pointerlockchange", () => {
    pointerLocked = document.pointerLockElement === canvas;
    document.body.classList.toggle("pointer-locked", pointerLocked);
    if (pointerLocked) {
      // Seed virtual aim vector from current aim so locking never causes an aim jump
      const len = Math.hypot(mouseAimWorld.x, mouseAimWorld.y) || 1.0;
      lockedAimX = (mouseAimWorld.x / len) * 65.0;
      lockedAimY = (mouseAimWorld.y / len) * 65.0;
      if (!shownPointerLockHint) {
        shownPointerLockHint = true;
        showToast("Cursor captured — press ESC to release", 2400);
      }
    } else if (mouseLeftDown) {
      mouseLeftDown = false;
      mousePointerId = null;
      flushInput(true);
    }
  });

  // Use window pointermove filtered to mouse so holding LMB over HUD never freezes beam aim
  window.addEventListener("pointermove", (e) => {
    if (e.pointerType !== "mouse") return;
    lastInputMode = "mouse";
    if (document.pointerLockElement === canvas) {
      const mx = e.movementX || 0;
      const my = e.movementY || 0;
      if (mx === 0 && my === 0) return;
      lockedAimX += mx;
      lockedAimY += my;
      const dist = Math.hypot(lockedAimX, lockedAimY);
      if (dist > LOCKED_AIM_RADIUS) {
        const s = LOCKED_AIM_RADIUS / dist;
        lockedAimX *= s;
        lockedAimY *= s;
      }
      if (dist > 4) {
        const w = screenToWorldDir(lockedAimX, lockedAimY);
        if (w) {
          mouseAimWorld = w;
          syncLocalMotion();
        }
      }
    } else {
      updateMouseAim(e.clientX, e.clientY);
    }
  });

  // Filter canvas pointerdown strictly to mouse so iOS Safari taps never synthesize casts
  canvas.addEventListener("pointerdown", (e) => {
    if (e.pointerType !== "mouse") return;
    if (isAnyModalOpen()) return;
    unlockAudio();
    lastInputMode = "mouse";
    if (document.pointerLockElement !== canvas) {
      updateMouseAim(e.clientX, e.clientY);
      requestCanvasPointerLock();
    }

    if (e.button === 0) {
      mouseLeftDown = true;
      mousePointerId = e.pointerId;
      if (document.pointerLockElement !== canvas) {
        try {
          canvas.setPointerCapture(e.pointerId);
        } catch {}
      }
      pushAction({ Cast: "Forward" });
    } else if (e.button === 1) {
      e.preventDefault();
      pushAction({ Cast: "SelfCast" });
    } else if (e.button === 2) {
      e.preventDefault();
      pushAction({ Cast: "AoE" });
    }
  });

  const endMouseLeft = (e) => {
    if (e.pointerType !== "mouse") return;
    if (mouseLeftDown && (mousePointerId === null || e.pointerId === mousePointerId)) {
      mouseLeftDown = false;
      mousePointerId = null;
      flushInput(true);
    }
  };
  window.addEventListener("pointerup", endMouseLeft);
  window.addEventListener("pointercancel", endMouseLeft);
  canvas.addEventListener("lostpointercapture", endMouseLeft);

  canvas.addEventListener("contextmenu", (e) => e.preventDefault());

  // Clickable desktop element bar slots & desktop Heal button
  document.querySelectorAll(".elem-slot").forEach((slot) => {
    slot.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      unlockAudio();
      const el = ELEMENTS[Number(slot.dataset.el)];
      if (el) pushAction({ Push: el });
    });
  });

  const deskHealBtn = document.getElementById("btn-heal-desk");
  if (deskHealBtn) {
    deskHealBtn.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      e.currentTarget.blur();
      triggerHeal();
    });
  }
}

function bindTouchControls() {
  const touchLayer = document.getElementById("touch-layer");
  const toggleBtn = document.getElementById("btn-touch-toggle");
  const isCoarse = isCoarsePointer();
  if (isCoarse) {
    touchLayer.classList.remove("hidden");
    toggleBtn.classList.add("active");
    lastInputMode = "touch";
  }

  const resetAllTouchSticks = () => {
    touchMoveId = null;
    touchMoveScreen = { x: 0, y: 0 };
    document.getElementById("move-stick-base").classList.add("hidden");

    castStickId = null;
    if (castStickDown) {
      castStickDown = false;
      flushInput(true);
    }
    const castBtn = document.getElementById("cast-stick");
    if (castBtn) castBtn.classList.remove("active");
  };
  resetTouchSticksFn = resetAllTouchSticks;

  toggleBtn.addEventListener("click", (e) => {
    e.currentTarget.blur();
    const hidden = touchLayer.classList.toggle("hidden");
    toggleBtn.classList.toggle("active", !hidden);
    if (hidden) resetAllTouchSticks();
  });

  // Left floating virtual stick
  const moveZone = document.getElementById("move-zone");
  const stickBase = document.getElementById("move-stick-base");
  const stickKnob = document.getElementById("move-stick-knob");
  const MAX_R = 44;

  moveZone.addEventListener("pointerdown", (e) => {
    if (isAnyModalOpen()) return;
    unlockAudio();
    lastInputMode = "touch";
    e.preventDefault();
    // Always allow a fresh left-thumb touch to reclaim control if an earlier iOS pointer was swallowed
    try {
      moveZone.setPointerCapture(e.pointerId);
    } catch {}
    touchMoveId = e.pointerId;
    touchMoveOrigin = { x: e.clientX, y: e.clientY };
    touchMoveScreen.x = 0;
    touchMoveScreen.y = 0;
    const rect = moveZone.getBoundingClientRect();
    stickBase.style.left = `${e.clientX - rect.left}px`;
    stickBase.style.top = `${e.clientY - rect.top}px`;
    stickBase.classList.remove("hidden");
    stickKnob.style.transform = "translate(0px, 0px)";
    syncLocalMotion();
  });

  moveZone.addEventListener("pointermove", (e) => {
    if (e.pointerId !== touchMoveId) return;
    const dx = e.clientX - touchMoveOrigin.x;
    const dy = e.clientY - touchMoveOrigin.y;
    const dist = Math.hypot(dx, dy);
    const clamped = Math.min(dist, MAX_R);
    const nx = dist > 4 ? dx / dist : 0;
    const ny = dist > 4 ? dy / dist : 0;
    touchMoveScreen.x = nx * (clamped / MAX_R);
    touchMoveScreen.y = ny * (clamped / MAX_R);
    // Walk-to-aim on touch: movement stick always steers aim & active beams smoothly!
    if (dist > 5) {
      const w = screenToWorldDir(nx, ny);
      if (w) castStickAimWorld = w;
    }
    stickKnob.style.transform = `translate(${nx * clamped}px, ${ny * clamped}px)`;
    syncLocalMotion();
    flushInput(false);
  });

  const endMove = (e) => {
    if (e.pointerId !== touchMoveId) return;
    touchMoveId = null;
    touchMoveScreen.x = 0;
    touchMoveScreen.y = 0;
    stickBase.classList.add("hidden");
    syncLocalMotion();
    flushInput(true);
  };
  moveZone.addEventListener("pointerup", endMove);
  moveZone.addEventListener("pointercancel", endMove);
  moveZone.addEventListener("lostpointercapture", endMove);

  // Window-level & zero-finger safety nets so iOS edge/Dynamic-Island gestures can NEVER lock a stick!
  window.addEventListener("pointerup", endMove);
  window.addEventListener("pointercancel", endMove);
  window.addEventListener("blur", resetAllTouchSticks);
  window.addEventListener("pagehide", resetAllTouchSticks);
  document.addEventListener(
    "touchend",
    (e) => {
      if (e.touches && e.touches.length === 0 && (touchMoveId !== null || castStickId !== null)) {
        resetAllTouchSticks();
      }
    },
    { passive: true },
  );
  document.addEventListener(
    "touchcancel",
    (e) => {
      if (!e.touches || e.touches.length === 0) {
        resetAllTouchSticks();
      }
    },
    { passive: true },
  );

  // Curved arc 4 element buttons (immediate ordered push!)
  document.querySelectorAll(".touch-el").forEach((btn) => {
    btn.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      unlockAudio();
      lastInputMode = "touch";
      btn.classList.add("pressed");
      const el = ELEMENTS[Number(btn.dataset.el)];
      if (el) pushAction({ Push: el });
    });
    const clearPress = () => btn.classList.remove("pressed");
    btn.addEventListener("pointerup", clearPress);
    btn.addEventListener("pointercancel", clearPress);
    btn.addEventListener("pointerleave", clearPress);
  });

  const bindAuxBtn = (id, action) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      unlockAudio();
      lastInputMode = "touch";
      el.classList.add("pressed");
      pushAction(action);
    });
    const clearPress = () => el.classList.remove("pressed");
    el.addEventListener("pointerup", clearPress);
    el.addEventListener("pointercancel", clearPress);
    el.addEventListener("pointerleave", clearPress);
  };

  bindAuxBtn("t-self", { Cast: "SelfCast" });
  bindAuxBtn("t-nova", { Cast: "AoE" });
  bindAuxBtn("t-use", "Interact");
  bindAuxBtn("t-clear", "Clear");

  const mobHealBtn = document.getElementById("btn-heal");
  if (mobHealBtn) {
    mobHealBtn.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      lastInputMode = "touch";
      mobHealBtn.classList.add("pressed");
      triggerHeal();
    });
    const clearHealPress = () => mobHealBtn.classList.remove("pressed");
    mobHealBtn.addEventListener("pointerup", clearHealPress);
    mobHealBtn.addEventListener("pointercancel", clearHealPress);
    mobHealBtn.addEventListener("pointerleave", clearHealPress);
  }

  // Right-bottom Tap/Hold CAST button (aims along walk direction — no separate aim stick!):
  // - Press & hold: immediately channels beams / flamethrower while left stick steers aim live
  // - Tap (release): fires instant forward spells (safe no-op if a channeled beam already emptied queue)
  // - Always reclaimable on fresh pointerdown so a dropped iOS pointer can never wedge casting!
  const castBtn = document.getElementById("cast-stick");

  const resetCastVisual = () => {
    castBtn.classList.remove("active");
  };

  castBtn.addEventListener("pointerdown", (e) => {
    if (isAnyModalOpen()) return;
    unlockAudio();
    lastInputMode = "touch";
    e.preventDefault();
    try {
      castBtn.setPointerCapture(e.pointerId);
    } catch {}
    castStickId = e.pointerId;
    // Sync aim to current movement direction immediately if moving
    const moveLen = Math.hypot(touchMoveScreen.x, touchMoveScreen.y);
    if (moveLen > 0.12) {
      const w = screenToWorldDir(touchMoveScreen.x, touchMoveScreen.y);
      if (w) castStickAimWorld = w;
    }
    castStickDown = true;
    castBtn.classList.add("active");
    syncLocalMotion();
    flushInput(true);
  });

  const finishCastUp = (e) => {
    if (e.pointerId !== castStickId) return;
    castStickId = null;
    castStickDown = false;
    resetCastVisual();

    const moveLen = Math.hypot(touchMoveScreen.x, touchMoveScreen.y);
    if (moveLen > 0.12) {
      const w = screenToWorldDir(touchMoveScreen.x, touchMoveScreen.y);
      if (w) castStickAimWorld = w;
    }

    // Release aimed instant spell (safe no-op if a channeled beam already emptied the queue)
    syncLocalMotion();
    pushAction({ Cast: "Forward" });
  };

  const abortCast = (e) => {
    if (e.pointerId !== castStickId) return;
    castStickId = null;
    castStickDown = false;
    resetCastVisual();
    flushInput(true);
  };

  castBtn.addEventListener("pointerup", finishCastUp);
  castBtn.addEventListener("pointercancel", abortCast);
  castBtn.addEventListener("lostpointercapture", abortCast);
  window.addEventListener("pointerup", finishCastUp);
  window.addEventListener("pointercancel", abortCast);
}

function buildHubUI() {
  const robePicker = document.getElementById("robe-picker");
  robePicker.innerHTML = "";
  ROBES.forEach((r) => {
    const b = document.createElement("button");
    b.className = "swatch";
    b.style.background = r.hex;
    b.title = r.name || r.id;
    b.dataset.robe = r.id;
    b.onclick = () => {
      myProfile.robe = r.id;
      syncHubSelections();
    };
    robePicker.appendChild(b);
  });

  const hatPicker = document.getElementById("hat-picker");
  hatPicker.innerHTML = "";
  HATS.forEach((h) => {
    const b = document.createElement("button");
    b.className = "pill";
    b.textContent = h.label;
    b.dataset.hat = h.id;
    b.onclick = () => {
      myProfile.hat = h.id;
      syncHubSelections();
    };
    hatPicker.appendChild(b);
  });

  // Mobile collapsible menu toggle
  const toolbar = document.getElementById("hud-toolbar");
  const menuBtn = document.getElementById("btn-menu-toggle");
  menuBtn.onclick = (e) => {
    e.currentTarget.blur();
    const isOpen = toolbar.classList.toggle("open");
    menuBtn.setAttribute("aria-expanded", String(isOpen));
    menuBtn.textContent = isOpen ? "✕ MENU" : "☰ MENU";
  };

  const closeMobileMenu = () => {
    toolbar.classList.remove("open");
    menuBtn.setAttribute("aria-expanded", "false");
    menuBtn.textContent = "☰ MENU";
  };

  document.getElementById("btn-save-loadout").onclick = async (e) => {
    e.currentTarget.blur();
    const name = document.getElementById("input-name").value.trim() || myProfile.display_name;
    myProfile.display_name = name;
    const sentViaWs = sendMsg({
      SetLoadout: {
        robe: myProfile.robe,
        hat: myProfile.hat,
        display_name: name,
      },
    });
    // Avoid duplicate DB writes when WS is open; only POST as fallback if WS is disconnected
    if (!sentViaWs) {
      try {
        await fetch("./api/profile", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ robe: myProfile.robe, hat: myProfile.hat, display_name: name }),
        });
      } catch {}
    }
    document.getElementById("hub-modal").classList.add("hidden");
  };

  document.getElementById("toggle-ff").onchange = (e) => {
    sendMsg({ ToggleFriendlyFire: e.target.checked });
  };

  document.getElementById("btn-return-hub").onclick = (e) => {
    e.currentTarget.blur();
    sendMsg("ReturnToHub");
    document.getElementById("hub-modal").classList.add("hidden");
  };

  document.getElementById("btn-endless").onclick = (e) => {
    e.currentTarget.blur();
    sendMsg("ContinueEndless");
    document.getElementById("end-modal").classList.add("hidden");
  };
  document.getElementById("btn-end-hub").onclick = (e) => {
    e.currentTarget.blur();
    sendMsg("ReturnToHub");
    document.getElementById("end-modal").classList.add("hidden");
  };

  document.getElementById("btn-cheatsheet").onclick = (e) => {
    e.currentTarget.blur();
    closeMobileMenu();
    document.getElementById("cheatsheet-modal").classList.toggle("hidden");
    if (isAnyModalOpen()) clearHeldDesktopInputs();
  };
  document.getElementById("btn-hub").onclick = (e) => {
    e.currentTarget.blur();
    closeMobileMenu();
    const modal = document.getElementById("hub-modal");
    modal.classList.toggle("hidden");
    if (!modal.classList.contains("hidden")) {
      clearHeldDesktopInputs();
      syncHubSelections();
      refreshLeaderboard();
    }
  };

  document.getElementById("btn-mute").onclick = (e) => {
    e.currentTarget.blur();
    unlockAudio();
    muted = !muted;
    sendAudioGains();
    e.currentTarget.textContent = muted ? "SFX OFF" : "SFX ON";
  };

  document.getElementById("btn-bgm").onclick = (e) => {
    e.currentTarget.blur();
    unlockAudio();
    bgmEnabled = !bgmEnabled;
    sendAudioGains();
    e.currentTarget.textContent = bgmEnabled ? "BGM ON" : "BGM OFF";
  };

  const dprBtn = document.getElementById("btn-dpr");
  const fpsBtn = document.getElementById("btn-fps");
  const dofBtn = document.getElementById("btn-dof");
  const syncPerfButtons = () => {
    if (dprBtn) {
      const nativeIntDpr = Math.min(Math.max(1, Math.round(window.devicePixelRatio || 1)), 3);
      const activeDpr = Math.min(nativeIntDpr, dprCap);
      dprBtn.textContent = dprCap >= 2 ? `${activeDpr}× DPR` : "1× DPR";
      dprBtn.classList.toggle("active", dprCap >= 2);
    }
    if (fpsBtn) {
      fpsBtn.textContent = fpsCap60 ? "60 FPS" : "MAX FPS";
      fpsBtn.classList.toggle("active", !fpsCap60);
    }
    if (dofBtn) {
      dofBtn.textContent = dofEnabled ? "DOF ON" : "DOF OFF";
      dofBtn.classList.toggle("active", dofEnabled);
    }
  };
  syncPerfButtons();

  if (dprBtn) {
    dprBtn.onclick = (e) => {
      e.currentTarget.blur();
      dprCap = dprCap >= 2 ? 1 : 3;
      try {
        localStorage.setItem("wizzed_dpr_cap", String(dprCap));
      } catch {}
      syncPerfButtons();
      applyResizeNow();
    };
  }

  if (fpsBtn) {
    fpsBtn.onclick = (e) => {
      e.currentTarget.blur();
      fpsCap60 = !fpsCap60;
      try {
        localStorage.setItem("wizzed_fps_cap60", fpsCap60 ? "1" : "0");
      } catch {}
      syncPerfButtons();
    };
  }

  if (dofBtn) {
    dofBtn.onclick = (e) => {
      e.currentTarget.blur();
      dofEnabled = !dofEnabled;
      try {
        localStorage.setItem("wizzed_dof", dofEnabled ? "1" : "0");
      } catch {}
      if (client && typeof client.set_dof_enabled === "function") {
        client.set_dof_enabled(dofEnabled);
      }
      syncPerfButtons();
      showToast(dofEnabled ? "Tilt-Shift DOF ON" : "Tilt-Shift DOF OFF", 2000);
    };
  }

  const fullBtn = document.getElementById("btn-fullscreen");
  if (fullBtn) {
    const syncFullBtn = () => {
      const isFs =
        !!document.fullscreenElement ||
        window.navigator.standalone === true ||
        window.matchMedia("(display-mode: standalone)").matches;
      fullBtn.classList.toggle("active", isFs);
      fullBtn.textContent = isFs ? "FULL ON" : "FULL";
    };
    syncFullBtn();
    document.addEventListener("fullscreenchange", syncFullBtn);
    fullBtn.onclick = (e) => {
      e.currentTarget.blur();
      closeMobileMenu();
      const isStandalone =
        window.navigator.standalone === true ||
        window.matchMedia("(display-mode: standalone)").matches;
      if (document.fullscreenElement) {
        document.exitFullscreen().catch(() => {});
      } else if (document.documentElement.requestFullscreen) {
        document.documentElement.requestFullscreen().catch(() => {
          showToast("iPhone fullscreen: tap Share → Add to Home Screen, then launch Wizzed!", 5500);
        });
      } else if (isStandalone) {
        showToast("Already running in fullscreen mode!", 2800);
      } else {
        showToast("iPhone fullscreen: tap Share → Add to Home Screen, then launch Wizzed!", 5500);
      }
    };
  }

  document.querySelectorAll(".close-btn").forEach((btn) => {
    btn.onclick = (e) => {
      e.currentTarget.blur();
      document.getElementById(btn.dataset.close).classList.add("hidden");
    };
  });

  // Active Relics inspector popover toggle & outside-tap auto-dismiss
  const relicBadgesEl = document.getElementById("relic-badges");
  const relicPopEl = document.getElementById("relic-popover");
  const closeRelicPopBtn = document.getElementById("btn-close-relics");
  if (relicBadgesEl && relicPopEl) {
    relicBadgesEl.addEventListener("click", (e) => {
      const pill = e.target && e.target.closest ? e.target.closest(".relic-pill") : null;
      if (!pill) return;
      e.stopPropagation();
      pill.blur();
      relicPopEl.classList.toggle("hidden");
    });
    if (closeRelicPopBtn) {
      closeRelicPopBtn.onclick = (e) => {
        e.stopPropagation();
        e.currentTarget.blur();
        relicPopEl.classList.add("hidden");
      };
    }
    document.addEventListener("pointerdown", (e) => {
      if (relicPopEl.classList.contains("hidden")) return;
      const t = e.target;
      if (relicPopEl.contains(t) || relicBadgesEl.contains(t)) return;
      relicPopEl.classList.add("hidden");
    });
  }

  const nameInputEl = document.getElementById("input-name");
  if (nameInputEl) {
    nameInputEl.addEventListener("input", () => updateWizardPreview());
  }
  updateWizardPreview();
}

function buildWizardPreviewSvg(robeHex, hatId, compact = false) {
  const robe = robeHex || "#9a4dff";
  const hatSvg = (() => {
    switch (hatId) {
      case "TinBucket":
        return `
          <rect x="24" y="13" width="24" height="22" rx="2" fill="#9ca8b8" stroke="#2c3340" stroke-width="2"/>
          <rect x="22" y="31" width="28" height="5" rx="1" fill="#7c8899" stroke="#2c3340" stroke-width="1.6"/>
          <rect x="28" y="21" width="16" height="4" rx="1" fill="#171b26"/>
          <circle cx="32" cy="23" r="1.4" fill="#ffe680"/>
          <circle cx="40" cy="23" r="1.4" fill="#ffe680"/>`;
      case "SparkCrown":
        return `
          <circle cx="36" cy="30" r="10" fill="#231c38" stroke="#140f24" stroke-width="1.5"/>
          <circle cx="32" cy="31" r="1.7" fill="#ffe680"/>
          <circle cx="40" cy="31" r="1.7" fill="#ffe680"/>
          <polygon points="24,27 25,13 31,21 36,9 41,21 47,13 48,27" fill="#f5c954" stroke="#61420d" stroke-width="1.8" stroke-linejoin="round"/>
          <polygon points="36,15 38.5,20 36,24 33.5,20" fill="#58e0ff"/>`;
      case "JesterCowl":
        return `
          <path d="M26,34 C14,26 11,16 17,12 C23,11 29,18 35,24 Z" fill="${robe}" stroke="#18102b" stroke-width="1.8"/>
          <path d="M46,34 C58,26 61,16 55,12 C49,11 43,18 37,24 Z" fill="#f3c46b" stroke="#18102b" stroke-width="1.8"/>
          <circle cx="15" cy="14" r="3" fill="#ffe84a" stroke="#61420d" stroke-width="1.2"/>
          <circle cx="57" cy="14" r="3" fill="#ffe84a" stroke="#61420d" stroke-width="1.2"/>
          <ellipse cx="36" cy="31" rx="10" ry="8" fill="#201836"/>
          <circle cx="32" cy="31" r="1.6" fill="#ffe680"/>
          <circle cx="40" cy="31" r="1.6" fill="#ffe680"/>`;
      case "WitchBrim":
        return `
          <ellipse cx="36" cy="32" rx="23" ry="6" fill="${robe}" stroke="#160f28" stroke-width="1.8"/>
          <polygon points="23,31 36,6 49,31" fill="${robe}" stroke="#160f28" stroke-width="1.8" stroke-linejoin="round"/>
          <rect x="27" y="25" width="18" height="4" fill="#f3c46b"/>
          <rect x="33.5" y="24.2" width="5" height="5.6" fill="#201836" stroke="#f3c46b" stroke-width="1.2"/>`;
      case "PointedHood":
      default:
        return `
          <ellipse cx="36" cy="33" rx="18" ry="5" fill="${robe}" stroke="#160f28" stroke-width="1.8"/>
          <path d="M23,32 L38,7 L48,32 Z" fill="${robe}" stroke="#160f28" stroke-width="1.8" stroke-linejoin="round"/>
          <path d="M26,27 Q36,30 46,27" fill="none" stroke="#f3c46b" stroke-width="3"/>`;
    }
  })();

  const shadowFace =
    hatId === "TinBucket" || hatId === "SparkCrown" || hatId === "JesterCowl"
      ? ""
      : `<ellipse cx="36" cy="37" rx="9" ry="5.5" fill="#18122b"/>
         <circle cx="32.5" cy="37" r="1.6" fill="#ffe680"/>
         <circle cx="39.5" cy="37" r="1.6" fill="#ffe680"/>`;

  const pedestal = compact
    ? ""
    : `<ellipse cx="36" cy="72" rx="22" ry="6" fill="rgba(110, 92, 180, 0.28)" stroke="rgba(243, 196, 107, 0.45)" stroke-width="1.2"/>`;

  const staff = compact
    ? ""
    : `<line x1="56" y1="26" x2="52" y2="69" stroke="#8a5a32" stroke-width="3.2" stroke-linecap="round"/>
       <circle cx="56.5" cy="23.5" r="5" fill="#58e0ff" opacity="0.35"/>
       <circle cx="56.5" cy="23.5" r="3.2" fill="#b8f4ff" stroke="#58e0ff" stroke-width="1.2"/>`;

  return `<svg viewBox="${compact ? "12 6 48 64" : "0 2 72 78"}" xmlns="http://www.w3.org/2000/svg">
    ${pedestal}
    ${staff}
    <ellipse cx="30" cy="67" rx="4.5" ry="3" fill="#2c223c"/>
    <ellipse cx="42" cy="67" rx="4.5" ry="3" fill="#2c223c"/>
    <path d="M22,42 L50,42 L54,66 Q36,71 18,66 Z" fill="${robe}" stroke="#160f28" stroke-width="2" stroke-linejoin="round"/>
    <path d="M36,42 L50,42 L54,66 Q45,69 36,68.5 Z" fill="rgba(0,0,0,0.22)"/>
    <path d="M22,52 Q36,56 50,52" fill="none" stroke="#f3c46b" stroke-width="4"/>
    <rect x="33.5" y="51" width="5" height="5" fill="#ffe89e" stroke="#61420d" stroke-width="1"/>
    ${shadowFace}
    ${hatSvg}
  </svg>`;
}

function updateWizardPreview() {
  const robeObj = ROBES.find((r) => r.id === myProfile.robe) || ROBES[0] || { id: "Amethyst", hex: "#9a4dff", name: "Amethyst" };
  const hatObj = HATS.find((h) => h.id === myProfile.hat) || HATS[0] || { id: "PointedHood", label: "Pointed Hood" };

  const artEl = document.getElementById("wizard-preview-art");
  if (artEl) artEl.innerHTML = buildWizardPreviewSvg(robeObj.hex, hatObj.id, false);

  const btnAvatar = document.getElementById("hub-btn-avatar");
  if (btnAvatar) btnAvatar.innerHTML = buildWizardPreviewSvg(robeObj.hex, hatObj.id, true);

  const nameEl = document.getElementById("wizard-preview-name");
  const inputEl = document.getElementById("input-name");
  const liveName = (inputEl && inputEl.value.trim()) || myProfile.display_name || "Wizard";
  if (nameEl) nameEl.textContent = liveName;

  const metaEl = document.getElementById("wizard-preview-meta");
  if (metaEl) metaEl.textContent = `${robeObj.name || robeObj.id} • ${hatObj.label}`;
}

function syncHubSelections() {
  document.getElementById("input-name").value = myProfile.display_name || "Wizard";
  document.querySelectorAll(".swatch").forEach((el) => {
    el.classList.toggle("selected", el.dataset.robe === myProfile.robe);
  });
  document.querySelectorAll(".pill").forEach((el) => {
    el.classList.toggle("selected", el.dataset.hat === myProfile.hat);
  });
  updateWizardPreview();
}

async function refreshLeaderboard() {
  const box = document.getElementById("leaderboard-table");
  try {
    const res = await fetch("./api/leaderboard");
    const rows = await res.json();
    if (!rows.length) {
      box.innerHTML = `<div class="lb-row">No runs recorded yet. Step on the Summon Circle!</div>`;
      return;
    }
    box.innerHTML =
      `<div class="lb-row head"><span>WIZARD</span><span>FLR</span><span>LICH</span><span>FF</span></div>` +
      rows
        .map((r) => {
          const lich = r.stats.fastest_lich_secs != null ? `${r.stats.fastest_lich_secs.toFixed(1)}s` : "—";
          return `<div class="lb-row">
            <span>${escapeHtml(r.display_name)}</span>
            <span>F${r.stats.best_floor}</span>
            <span>${lich}</span>
            <span title="Friendly-Fire Kills">${r.stats.friendly_fire_kills}</span>
          </div>`;
        })
        .join("");
  } catch {
    box.textContent = "Leaderboard unavailable.";
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function updateHud(data) {
  if (data.kind === "welcome") {
    myPlayerId = data.player_id;
    myProfile = {
      display_name: data.account.display_name,
      robe: data.account.robe,
      hat: data.account.hat,
    };
    const ff = !!data.friendly_fire;
    if (hudCache.friendlyFire !== ff) {
      hudCache.friendlyFire = ff;
      document.getElementById("toggle-ff").checked = ff;
    }
    syncHubSelections();
    return;
  }

  if (data.kind !== "hud") return;

  hideBootLoader();

  if (hudCache.roomLabel !== data.room_label) {
    hudCache.roomLabel = data.room_label;
    document.getElementById("room-label").textContent = data.room_label;
  }

  const ff = !!data.friendly_fire;
  if (hudCache.friendlyFire !== ff) {
    hudCache.friendlyFire = ff;
    document.getElementById("toggle-ff").checked = ff;
  }

  if (data.local) {
    const maxHp = Math.max(1, data.local.max_hp);
    const ratio = Math.max(0, Math.min(1, data.local.hp / maxHp));
    const pct = ratio * 100;
    const widthStr = `${pct.toFixed(1)}%`;
    if (hudCache.hpWidth !== widthStr) {
      hudCache.hpWidth = widthStr;
      document.getElementById("hp-bar-fill").style.width = widthStr;
      document.getElementById("hp-bar-trail").style.width = widthStr;
    }

    const hpTier = ratio > 0.6 ? "hp-high" : ratio > 0.3 ? "hp-mid" : "hp-low";
    if (hudCache.hpTier !== hpTier) {
      hudCache.hpTier = hpTier;
      const fillEl = document.getElementById("hp-bar-fill");
      fillEl.classList.remove("hp-high", "hp-mid", "hp-low");
      fillEl.classList.add(hpTier);
    }

    const wardHp = Number(data.local.ward_hp) || 0;
    const wardPct = wardHp > 0.5 ? Math.max(12, Math.min(100, (wardHp / maxHp) * 100)) : 0;
    const wardWidthStr = `${wardPct.toFixed(1)}%`;
    if (hudCache.hpWardWidth !== wardWidthStr) {
      hudCache.hpWardWidth = wardWidthStr;
      document.getElementById("hp-bar-ward").style.width = wardWidthStr;
    }

    const hpText = data.local.alive
      ? `${Math.ceil(data.local.hp)} / ${Math.ceil(maxHp)}`
      : "DOWN • REVIVE";
    if (hudCache.hpText !== hpText) {
      hudCache.hpText = hpText;
      document.getElementById("hp-bar-text").textContent = hpText;
    }

    const chips = [];
    if (data.local.ward_element && data.local.ward_hp > 0) chips.push(`WARD: ${data.local.ward_element}`);
    if (data.local.self_frozen > 0) chips.push("BOWLING ICE!");
    if (data.local.status_wet > 0) chips.push("WET");
    if (data.local.status_burn > 0) chips.push("BURNING");
    if (data.local.second_wind_ready && data.player_count === 1) chips.push("REVIVE READY");
    const chipsHtml = chips.map((c) => `<span class="chip">${c}</span>`).join("");
    if (chipsHtml !== hudCache.chipsHtml) {
      hudCache.chipsHtml = chipsHtml;
      document.getElementById("status-chips").innerHTML = chipsHtml;
    }

    // Sync 1-tap HEAL cooldown & low-HP pulse state
    localHp = Number(data.local.hp) || 0;
    localAlive = !!data.local.alive;
    const rawHealCd =
      data.local.heal_cd !== undefined
        ? data.local.heal_cd
        : data.heal_cd !== undefined
          ? data.heal_cd
          : 0;
    const rawHealMaxCd =
      data.local.heal_max_cd !== undefined
        ? data.local.heal_max_cd
        : data.heal_max_cd !== undefined
          ? data.heal_max_cd
          : 4.5;
    localHealCd = Math.max(0, Number(rawHealCd) || 0);
    localHealMaxCd = Math.max(0.5, Number(rawHealMaxCd) || 4.5);
    updateHealButtonUi();

    // Active Relic pills + inspector popover + new relic toast
    const rawRelics = Array.isArray(data.local.relics)
      ? data.local.relics
      : Array.isArray(data.relics)
        ? data.relics
        : [];
    const relicsList = rawRelics.map(getRelicInfo);
    const relicsKey = relicsList.map((r) => r.id).join(",");

    if (relicsList.length === 0) {
      ownedRelicIds.clear();
      hasSeenInitialRelics = true;
    } else {
      if (hasSeenInitialRelics) {
        for (const r of relicsList) {
          if (!ownedRelicIds.has(r.id)) {
            showToast(`✨ RELIC: ${r.name} — ${r.desc}`, 3200, "relic-toast");
          }
        }
      }
      ownedRelicIds = new Set(relicsList.map((r) => r.id));
      hasSeenInitialRelics = true;
    }

    if (relicsKey !== hudCache.relicsKey) {
      hudCache.relicsKey = relicsKey;
      const badgesEl = document.getElementById("relic-badges");
      const popEl = document.getElementById("relic-popover");
      const popListEl = document.getElementById("relic-popover-list");
      if (badgesEl) {
        if (relicsList.length === 0) {
          badgesEl.innerHTML = "";
          badgesEl.classList.add("hidden");
          if (popEl) popEl.classList.add("hidden");
        } else {
          badgesEl.classList.remove("hidden");
          badgesEl.innerHTML = relicsList
            .map(
              (r) =>
                `<button type="button" class="relic-pill" data-relic="${escapeHtml(r.id)}" title="${escapeHtml(r.name)}: ${escapeHtml(r.desc)}"><span class="relic-ico">${r.icon}</span><span>${escapeHtml(r.short)}</span></button>`,
            )
            .join("");
          if (popListEl) {
            popListEl.innerHTML = relicsList
              .map(
                (r) =>
                  `<div class="relic-pop-row"><span class="relic-pop-ico">${r.icon}</span><div class="relic-pop-body"><div class="relic-pop-name">${escapeHtml(r.name)}</div><div class="relic-pop-desc">${escapeHtml(r.desc)}</div></div></div>`,
              )
              .join("");
          }
        }
      }
    }
  }

  // Party list (diffed)
  const partyHtml = (data.players || [])
    .map((p) => {
      const tag = p.alive ? `${Math.ceil(p.hp)}HP` : "DOWN";
      return `<div class="party-row"><span>${escapeHtml(p.name)}${p.id === myPlayerId ? " (you)" : ""}</span><span>${tag}</span></div>`;
    })
    .join("");
  if (partyHtml !== hudCache.partyHtml) {
    hudCache.partyHtml = partyHtml;
    document.getElementById("party-list").innerHTML = partyHtml;
  }

  // Boss banner (diffed)
  const bossEl = document.getElementById("boss-banner");
  const showBoss = !!(data.boss && data.boss.hp > 0);
  if (hudCache.bossVisible !== showBoss) {
    hudCache.bossVisible = showBoss;
    bossEl.classList.toggle("hidden", !showBoss);
  }
  if (showBoss) {
    const bw = `${((data.boss.hp / Math.max(1, data.boss.max_hp)) * 100).toFixed(1)}%`;
    if (hudCache.bossWidth !== bw) {
      hudCache.bossWidth = bw;
      document.getElementById("boss-bar-fill").style.width = bw;
    }
    const wardText = data.boss.ward_active
      ? `PHASE ${data.boss.phase} • WARDED`
      : `PHASE ${data.boss.phase} • EXPOSED!`;
    if (hudCache.bossWard !== wardText) {
      hudCache.bossWard = wardText;
      document.getElementById("boss-ward-tag").textContent = wardText;
    }
  }

  // Hub summon banner (diffed)
  const summonEl = document.getElementById("summon-banner");
  const showSummon = data.phase === "Hub";
  if (hudCache.summonVisible !== showSummon) {
    hudCache.summonVisible = showSummon;
    summonEl.classList.toggle("hidden", !showSummon);
  }
  if (showSummon) {
    const sText =
      data.players_on_summon > 0
        ? `SUMMONING RUN... (${data.players_on_summon}/${Math.max(1, data.player_count)})`
        : "STEP ON THE CENTER SUMMON CIRCLE TO START A RUN";
    if (hudCache.summonText !== sText) {
      hudCache.summonText = sText;
      document.getElementById("summon-text").textContent = sText;
    }
    const sw = `${Math.min(100, data.summon_progress * 100).toFixed(1)}%`;
    if (hudCache.summonWidth !== sw) {
      hudCache.summonWidth = sw;
      document.getElementById("summon-bar-fill").style.width = sw;
    }
  }

  // Relic draft modal (diffed)
  const relicModal = document.getElementById("relic-modal");
  const hasDraft = !!(data.phase && data.phase.RelicDraft);
  if (hasDraft) {
    const rd = data.phase.RelicDraft;
    const alreadyPicked = (rd.picked_by || []).includes(myPlayerId);
    const showRelic = !alreadyPicked;
    if (hudCache.relicVisible !== showRelic) {
      hudCache.relicVisible = showRelic;
      relicModal.classList.toggle("hidden", !showRelic);
      if (showRelic) clearHeldDesktopInputs();
    }
    if (showRelic) {
      const timerStr = `${Math.ceil(rd.time_left)}s`;
      if (hudCache.relicTimer !== timerStr) {
        hudCache.relicTimer = timerStr;
        document.getElementById("relic-timer").textContent = timerStr;
      }
      const key = rd.choices.join(",");
      if (key !== hudCache.draftKey) {
        hudCache.draftKey = key;
        const wrap = document.getElementById("relic-choices");
        wrap.innerHTML = "";
        rd.choices.forEach((rk) => {
          const info = getRelicInfo(rk);
          const card = document.createElement("button");
          card.className = "relic-card";
          card.innerHTML = `<h4><span class="relic-draft-ico">${info.icon}</span><span>${escapeHtml(info.name)}</span></h4><div class="relic-draft-tag">${escapeHtml(info.short)}</div><p>${escapeHtml(info.desc)}</p>`;
          card.onclick = () => {
            sendMsg({ PickRelic: info.id });
            hudCache.relicVisible = false;
            relicModal.classList.add("hidden");
          };
          wrap.appendChild(card);
        });
      }
    }
  } else {
    if (hudCache.relicVisible !== false) {
      hudCache.relicVisible = false;
      relicModal.classList.add("hidden");
    }
    hudCache.draftKey = "";
  }

  // Victory / GameOver modal (diffed)
  const endModal = document.getElementById("end-modal");
  if (data.phase && data.phase.Victory) {
    const v = data.phase.Victory;
    const key = `V:${v.floor}:${v.seed}`;
    if (hudCache.endKey !== key) {
      hudCache.endKey = key;
      clearHeldDesktopInputs();
      endModal.classList.remove("hidden");
      document.getElementById("end-title").textContent = `FLOOR ${v.floor} CLEARED!`;
      document.getElementById("end-subtitle").textContent = `The Reliquary Lich fell in ${v.clear_secs.toFixed(1)}s (Seed ${v.seed}).`;
      document.getElementById("btn-endless").classList.remove("hidden");
    }
  } else if (data.phase && data.phase.GameOver) {
    const g = data.phase.GameOver;
    const key = `G:${g.floor}:${g.rooms_cleared}:${g.seed}`;
    if (hudCache.endKey !== key) {
      hudCache.endKey = key;
      clearHeldDesktopInputs();
      endModal.classList.remove("hidden");
      document.getElementById("end-title").textContent = "PARTY WIPED";
      document.getElementById("end-subtitle").textContent = `Reached Floor ${g.floor}, cleared ${g.rooms_cleared} chambers (Seed ${g.seed}).`;
      document.getElementById("btn-endless").classList.add("hidden");
    }
  } else if (hudCache.endKey !== "") {
    hudCache.endKey = "";
    endModal.classList.add("hidden");
  }
}

function connectWebSocket() {
  if (reconnectTimer !== null) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }

  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const basePath = location.pathname.endsWith("/") ? location.pathname : `${location.pathname}/`;
  const params = new URLSearchParams(location.search);
  const guest = params.get("guest");
  const wsUrl = `${proto}//${location.host}${basePath}ws${guest ? `?guest=${encodeURIComponent(guest)}` : ""}`;

  if (!firstSnapshotReceived) {
    setBootProgress(82, "Connecting to Wizzed...");
  } else {
    showToast("Connecting to Wizzed...");
  }

  if (ws) {
    // Detach stale handlers so an old closing socket can never clobber the new socket's timer/reconnect
    ws.onopen = null;
    ws.onmessage = null;
    ws.onclose = null;
    ws.onerror = null;
    try {
      ws.close();
    } catch {}
  }

  const sock = new WebSocket(wsUrl);
  ws = sock;

  sock.onopen = () => {
    if (ws !== sock) return;
    lastWsMsgMs = performance.now();
    reconnectAttempt = 0;
    sessionReplaced = false;
    connToast.classList.remove("clickable");
    showToast(null);
    if (!firstSnapshotReceived) {
      setBootProgress(94, "Entering Wizzed...");
    }
    flushInput(true);
    if (livenessTimer !== null) clearInterval(livenessTimer);
    livenessTimer = setInterval(() => {
      if (document.hidden || !ws || ws.readyState !== WebSocket.OPEN) return;
      const silentMs = performance.now() - lastWsMsgMs;
      if (silentMs > 16000) {
        try {
          ws.close();
        } catch {}
      } else if (silentMs > 8000) {
        sendMsg({ Ping: Date.now() });
      }
    }, 4000);
  };

  sock.onmessage = (ev) => {
    if (ws !== sock) return;
    lastWsMsgMs = performance.now();
    if (!client) return;
    try {
      const hudJson = client.on_server_message(ev.data);
      if (!reloadTriggered && typeof client.needs_reload === "function" && client.needs_reload()) {
        reloadTriggered = true;
        if (reconnectTimer !== null) {
          clearTimeout(reconnectTimer);
          reconnectTimer = null;
        }
        let allowAutoReload = true;
        try {
          const prev = Number(sessionStorage.getItem("wizzed_last_reload_ts") || "0");
          if (prev > 0 && Date.now() - prev <= 20000) {
            allowAutoReload = false;
          } else {
            sessionStorage.setItem("wizzed_last_reload_ts", String(Date.now()));
          }
        } catch {}

        try {
          if (ws) ws.close(1000, "client_reload");
        } catch {}

        if (allowAutoReload) {
          showToast("New version deployed — reloading…");
          if (!firstSnapshotReceived && bootLoader) {
            setBootProgress(100, "New version deployed — reloading…");
          }
          setTimeout(() => location.reload(), 600);
        } else {
          manualRefreshPending = true;
          connToast.classList.add("clickable");
          showToast("Update ready — please refresh");
          if (!firstSnapshotReceived && bootLoader) {
            setBootProgress(100, "Update ready — please refresh");
          }
        }
        return;
      }
      pumpAudioCommands();
      if (hudJson) updateHud(JSON.parse(hudJson));
    } catch (err) {
      console.error("Message error:", err);
    }
  };

  sock.onclose = (ev) => {
    if (ws !== sock) return;
    if (livenessTimer !== null) {
      clearInterval(livenessTimer);
      livenessTimer = null;
    }
    if (reloadTriggered) return;
    if (ev && (ev.code === 4001 || ev.reason === "session_replaced")) {
      sessionReplaced = true;
      connToast.classList.add("clickable");
      if (!firstSnapshotReceived && bootLoader) {
        setBootProgress(100, "Opened in another tab — tap the banner below to reconnect.");
      }
      showToast("Opened in another tab — tap here to reconnect");
      return;
    }

    const delay = RECONNECT_BACKOFF_MS[Math.min(reconnectAttempt, RECONNECT_BACKOFF_MS.length - 1)];
    reconnectAttempt += 1;
    const secs = delay % 1000 === 0 ? `${delay / 1000}s` : `${(delay / 1000).toFixed(1)}s`;
    connToast.classList.remove("clickable");
    if (firstSnapshotReceived) {
      showToast(`Disconnected — reconnecting in ${secs}...`);
    } else {
      setBootProgress(80, `Reconnecting to Wizzed (${secs})...`);
    }
    reconnectTimer = setTimeout(connectWebSocket, delay);
  };
}

connToast.addEventListener("click", () => {
  if (manualRefreshPending) {
    try {
      sessionStorage.setItem("wizzed_last_reload_ts", String(Date.now()));
    } catch {}
    location.reload();
    return;
  }
  if (!sessionReplaced) return;
  sessionReplaced = false;
  reconnectAttempt = 0;
  connToast.classList.remove("clickable");
  connectWebSocket();
});

let resizeRafId = null;
let lastCanvasW = 0;
let lastCanvasH = 0;

function formatErr(err) {
  if (err == null) return "unknown error";
  if (typeof err === "string") return err;
  if (err instanceof Error) return err.message || String(err);
  return String(err);
}

function replaceCanvasElement() {
  const fresh = document.createElement("canvas");
  fresh.id = "wizzed-canvas";
  fresh.width = Math.max(1, lastCanvasW || canvas.width || 1);
  fresh.height = Math.max(1, lastCanvasH || canvas.height || 1);
  canvas.replaceWith(fresh);
  canvas = fresh;
  return fresh;
}

async function createClientWithFallback(sampleRate) {
  const w = Math.max(1, canvas.width);
  const h = Math.max(1, canvas.height);
  const hasCreateWithBackend = typeof WizzedWebClient.create_with_backend === "function";

  if (!hasCreateWithBackend) {
    return await WizzedWebClient.create(canvas, w, h, sampleRate);
  }

  let webgpuErr = null;
  if (typeof navigator !== "undefined" && "gpu" in navigator && navigator.gpu) {
    try {
      setBootProgress(58, "Booting WebGPU...");
      return await WizzedWebClient.create_with_backend(canvas, w, h, sampleRate, true);
    } catch (err) {
      webgpuErr = err;
      console.warn("WebGPU init failed, swapping fresh <canvas> for WebGL2:", err);
      // Replace <canvas> so browser/Safari context lock from WebGPU never blocks WebGL2
      replaceCanvasElement();
    }
  }

  try {
    setBootProgress(66, "Booting WebGL2...");
    return await WizzedWebClient.create_with_backend(
      canvas,
      Math.max(1, canvas.width),
      Math.max(1, canvas.height),
      sampleRate,
      false,
    );
  } catch (webglErr) {
    const detail = webgpuErr
      ? `WebGPU failed (${formatErr(webgpuErr)}); WebGL2 fallback failed (${formatErr(webglErr)})`
      : `WebGL2 failed (${formatErr(webglErr)})`;
    throw new Error(detail);
  }
}

function initPerformanceDefaults() {
  const isWebGpu = backendLabel === "WebGPU";
  const coarse = isCoarsePointer();

  // Default: Native integer Hi-DPI (up to 3x on iPhone Pro Max) + ProMotion MAX on WebGPU & desktop;
  // Battery-friendly 1x + 60Hz on coarse WebGL2 fallback. User overrides persist in localStorage.
  dprCap = isWebGpu || !coarse ? 3 : 1;
  fpsCap60 = coarse && !isWebGpu;
  dofEnabled = true;

  try {
    const savedDpr = localStorage.getItem("wizzed_dpr_cap");
    if (savedDpr === "1") dprCap = 1;
    else if (savedDpr === "2" || savedDpr === "3") dprCap = 3;
    const savedFps = localStorage.getItem("wizzed_fps_cap60");
    if (savedFps === "0" || savedFps === "1") fpsCap60 = savedFps === "1";
    dofEnabled = localStorage.getItem("wizzed_dof") !== "0";
  } catch {}
}

function syncSafeInsets() {
  if (!client || typeof client.set_safe_insets !== "function") return;
  const probe = document.getElementById("safe-probe");
  if (!probe) return;
  const cs = getComputedStyle(probe);
  const cssTop = parseFloat(cs.paddingTop) || 0;
  const cssRight = parseFloat(cs.paddingRight) || 0;
  const cssBottom = parseFloat(cs.paddingBottom) || 0;
  const cssLeft = parseFloat(cs.paddingLeft) || 0;
  const vw = (window.visualViewport && window.visualViewport.width) || window.innerWidth || 1;
  const vh = (window.visualViewport && window.visualViewport.height) || window.innerHeight || 1;
  const scaleX = canvas.width / Math.max(1, vw);
  const scaleY = canvas.height / Math.max(1, vh);
  client.set_safe_insets(
    cssTop * scaleY,
    cssRight * scaleX,
    cssBottom * scaleY,
    cssLeft * scaleX,
  );
}

function applyResizeNow() {
  resizeRafId = null;
  // Native integer DPR up to 3x (avoiding blurry 2-on-3 upscale on iPhone Pro Max).
  const nativeIntDpr = Math.min(Math.max(1, Math.round(window.devicePixelRatio || 1)), 3);
  const dpr = dprCap >= 2 ? nativeIntDpr : 1;
  const vw = (window.visualViewport && window.visualViewport.width) || window.innerWidth || 320;
  const vh = (window.visualViewport && window.visualViewport.height) || window.innerHeight || 240;
  const w = Math.max(1, Math.floor(vw * dpr));
  const h = Math.max(1, Math.floor(vh * dpr));
  if (w !== lastCanvasW || h !== lastCanvasH || canvas.width !== w || canvas.height !== h) {
    lastCanvasW = w;
    lastCanvasH = h;
    canvas.width = w;
    canvas.height = h;
    if (client) client.resize(w, h);
  }
  syncSafeInsets();
}

function scheduleResize() {
  if (resizeRafId !== null) return;
  resizeRafId = requestAnimationFrame(applyResizeNow);
}

function bindIosZoomGuards() {
  // Block iOS Safari pinch/double-tap zoom (Safari ignores user-scalable=no in viewport meta).
  const preventGesture = (e) => e.preventDefault();
  document.addEventListener("gesturestart", preventGesture, { passive: false });
  document.addEventListener("gesturechange", preventGesture, { passive: false });
  document.addEventListener("gestureend", preventGesture, { passive: false });

  document.addEventListener(
    "dblclick",
    (e) => {
      const target = e.target;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA")) return;
      e.preventDefault();
    },
    { passive: false },
  );

  // Rapid sequential double-tap guard on touchend without interfering with single taps or multi-touch sticks.
  let lastTouchEndMs = 0;
  let lastTouchEndX = 0;
  let lastTouchEndY = 0;
  document.addEventListener(
    "touchend",
    (e) => {
      const target = e.target;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA")) return;
      if (e.changedTouches.length !== 1) return;

      const t = e.changedTouches[0];
      const now = performance.now();
      const dt = now - lastTouchEndMs;
      const dist = Math.hypot(t.clientX - lastTouchEndX, t.clientY - lastTouchEndY);
      lastTouchEndMs = now;
      lastTouchEndX = t.clientX;
      lastTouchEndY = t.clientY;

      if (dt > 0 && dt < 350 && dist < 48) {
        e.preventDefault();
        // Keep rapid double-taps working on click-based HUD/modal buttons without triggering Safari zoom.
        const btn = target && target.closest ? target.closest("button") : null;
        if (btn && !btn.classList.contains("touch-el") && !btn.classList.contains("touch-aux")) {
          btn.click();
        }
      }
    },
    { passive: false },
  );
}

async function main() {
  bindIosZoomGuards();
  setBootProgress(20, "Downloading Wizzed...");
  await init({
    module_or_path: new URL(`./pkg/wizzed_web_bg.wasm?v=${ASSET_VER}`, import.meta.url),
  });

  setBootProgress(55, "Booting GPU...");
  applyResizeNow();

  const sampleRate = 44100;
  client = await createClientWithFallback(sampleRate);
  loadMetadataFromWasm();

  backendLabel = client.backend_name();
  const badgeEl = document.getElementById("backend-badge");
  badgeEl.textContent = backendLabel;

  // Upgrade to native Hi-DPI & ProMotion refresh immediately when WebGPU is active
  initPerformanceDefaults();
  if (client && typeof client.set_dof_enabled === "function") {
    client.set_dof_enabled(dofEnabled);
  }
  applyResizeNow();
  syncSafeInsets();

  window.addEventListener("resize", scheduleResize);
  window.addEventListener("orientationchange", scheduleResize);
  if (window.visualViewport) {
    window.visualViewport.addEventListener("resize", scheduleResize);
  }

  initKeyboardLayoutLabels();
  bindDesktopControls();
  bindTouchControls();
  buildHubUI();
  connectWebSocket();

  // Pause rendering, input heartbeat & audio cleanly when tab/app is backgrounded on iOS
  let rafId = null;
  let lastDrawTs = 0;
  let fpsFrames = 0;
  let fpsStart = performance.now();
  // When 60Hz cap is active, 11.5ms skips odd 8.33ms ticks on 120Hz ProMotion (-> locked 60Hz)
  // while NEVER skipping 16.67ms ticks on 60Hz iPhones (eliminates 16ms/33ms judder!).
  const MIN_CAP60_FRAME_MS = 11.5;

  function loop(now) {
    rafId = null;
    if (document.hidden) return;
    rafId = requestAnimationFrame(loop);

    if (fpsCap60 && lastDrawTs > 0 && now - lastDrawTs < MIN_CAP60_FRAME_MS) {
      return;
    }

    const dt = lastDrawTs > 0 ? Math.min(0.05, Math.max(0.001, (now - lastDrawTs) / 1000)) : 1 / 60;
    lastDrawTs = now;

    // Coalesced per-frame input sync (flushInput already updates client.set_local_motion!)
    if (ws && ws.readyState === WebSocket.OPEN) {
      flushInput(false);
    } else {
      syncLocalMotion();
    }
    if (client) client.frame(dt);
    pumpAudioCommands();
    if (localHealCd > 0) {
      localHealCd = Math.max(0, localHealCd - dt);
      updateHealButtonUi();
    }

    fpsFrames += 1;
    if (now - fpsStart >= 1000) {
      const fps = Math.round((fpsFrames * 1000) / (now - fpsStart));
      const text = `${backendLabel} ${fps}fps`;
      if (badgeEl.textContent !== text) badgeEl.textContent = text;
      fpsFrames = 0;
      fpsStart = now;
    }
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      clearHeldDesktopInputs();
      if (resetTouchSticksFn) resetTouchSticksFn();
      if (audioCtx) {
        audioWasInterrupted = true;
        if (audioWorkletNode && audioWorkletWasmReady) {
          audioWorkletNode.port.postMessage({ type: "reset" });
        }
        if (audioCtx.state === "running") {
          audioCtx.suspend().catch(() => {});
        }
      }
    } else {
      lastWsMsgMs = performance.now();
      lastDrawTs = 0;
      fpsFrames = 0;
      fpsStart = performance.now();
      scheduleResize();
      if (audioCtx && audioCtx.state !== "running") {
        audioCtx
          .resume()
          .then(() => {
            recoverResumedAudio();
          })
          .catch(() => {});
      }
      if (rafId === null) {
        rafId = requestAnimationFrame(loop);
      }
    }
  });

  rafId = requestAnimationFrame(loop);
}

main().catch((err) => {
  const msg = `Renderer boot error: ${formatErr(err)}`;
  console.error("Failed to boot Wizzed:", err);
  if (bootLoader) bootLoader.classList.remove("hidden");
  setBootProgress(100, msg, true);
  showToast(msg);
});
