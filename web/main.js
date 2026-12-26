// Minimal browser platform host for Wizzed:
// All game simulation, 3D rendering, HUD, modals, 3D Wizard Preview, and multi-touch
// controls run in pure Rust (`wizzed-render` + `wizzed-web` + `wizzed-audio`).
// This shell ONLY handles browser APIs: Canvas/WebGPU-WebGL2 boot, WebSocket,
// AudioWorklet, Pointer Lock, Fullscreen, localStorage, safe-area insets, and mobile IME.

import init, { WizzedWebClient } from "./pkg/wizzed_web.js?v=__WIZZED_BUILD_VER__";

const ASSET_VER = "__WIZZED_BUILD_VER__";
const RECONNECT_BACKOFF_MS = [600, 1200, 2500, 5000];
const LOCKED_AIM_RADIUS = 110.0;

let canvas = document.getElementById("wizzed-canvas");
const bootLoader = document.getElementById("boot-loader");
const bootBarFill = document.getElementById("boot-bar-fill");
const bootStatus = document.getElementById("boot-status");
const imeProxy = document.getElementById("ime-proxy");

let client = null;
let ws = null;
let seq = 0;
let firstSnapshotReceived = false;
let sessionReplaced = false;
let reloadTriggered = false;
let manualRefreshPending = false;
let reconnectTimer = null;
let livenessTimer = null;
let reconnectAttempt = 0;
let lastWsMsgMs = 0;

// AudioWorklet state
let audioCtx = null;
let audioWorkletNode = null;
let audioWorkletWasmReady = false;
let audioReady = false;
let audioInitPending = false;
let audioWasInterrupted = false;
let lastBiomeCmd = null;
let lastBgmCmd = null;
let lastBeamCmd = null;

// Host preferences synced with Rust `HostPrefs`
const isCoarsePointer = () =>
  window.matchMedia("(pointer: coarse)").matches ||
  "ontouchstart" in window ||
  navigator.maxTouchPoints > 0;

let backendLabel = "WebGPU";
let dprCap = 3;
let fpsCap60 = false;
let dofEnabled = true;
let bgmEnabled = false;
let sfxEnabled = true;
let touchEnabled = false;
let isColemak = false;

// Desktop input & Pointer Lock state
const keysDown = new Set();
let lastInputMode = "mouse";
let mouseAimWorld = { x: 1.0, y: 0.0 };
let mouseLeftDown = false;
let mousePointerId = null;
let pointerLocked = false;
let lockedAimX = 65.0;
let lockedAimY = 0.0;
let shownPointerLockHint = false;
const activeTouchUiPointers = new Set();

// Ordered gameplay action queue
const pendingActions = [];
let lastInputSendMs = 0;
let lastSentState = { mx: 0, my: 0, ax: 0, ay: 0, down: false };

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

function isFullscreenNow() {
  return (
    !!document.fullscreenElement ||
    window.navigator.standalone === true ||
    window.matchMedia("(display-mode: standalone)").matches
  );
}

function syncPrefsToRust() {
  if (!client || typeof client.set_host_prefs !== "function") return;
  client.set_host_prefs(
    bgmEnabled,
    sfxEnabled,
    dofEnabled,
    dprCap >= 2,
    fpsCap60,
    isFullscreenNow(),
    touchEnabled,
    isCoarsePointer(),
    isColemak,
  );
}

function sendMsg(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(obj));
    return true;
  }
  return false;
}

function pushAction(action) {
  if (pendingActions.length >= 8) pendingActions.shift();
  pendingActions.push(action);
  flushInput(true);
}

function triggerHeal() {
  unlockAudio();
  if (client && typeof client.cast_heal === "function") {
    try { client.cast_heal(); } catch {}
  }
  pushAction("CastHeal");
}

function releasePointerLock() {
  if (document.pointerLockElement && typeof document.exitPointerLock === "function") {
    try { document.exitPointerLock(); } catch {}
  }
}

function requestCanvasPointerLock() {
  if (isCoarsePointer() || !client || client.ui_is_modal_open() || client.ui_wants_pointer()) return;
  if (!canvas || typeof canvas.requestPointerLock !== "function") return;
  if (document.pointerLockElement === canvas) return;
  try {
    const res = canvas.requestPointerLock();
    if (res && typeof res.catch === "function") res.catch(() => {});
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

// ---------------------------------------------------------------------------
// Stereo WASM AudioWorklet + iOS interruption recovery
// ---------------------------------------------------------------------------
function configureIosAudioSession() {
  if ("audioSession" in navigator) {
    try { navigator.audioSession.type = "playback"; } catch {}
  }
}

function sendAudioGains() {
  const bgmOn = bgmEnabled ? 1 : 0;
  const sfxOn = sfxEnabled ? 1 : 0;
  if (audioWorkletNode && audioWorkletWasmReady) {
    audioWorkletNode.port.postMessage({ type: "gains", bgmOn, sfxOn });
  }
  if (client) {
    if (typeof client.set_bgm_enabled === "function") client.set_bgm_enabled(bgmEnabled);
    if (typeof client.set_sfx_enabled === "function") client.set_sfx_enabled(sfxEnabled);
  }
}

function replayCachedAudioState(node) {
  if (!node) return;
  const cached = [];
  if (lastBiomeCmd) cached.push(lastBiomeCmd);
  if (lastBgmCmd) cached.push(lastBgmCmd);
  if (lastBeamCmd) cached.push(lastBeamCmd);
  if (!cached.length) return;
  const merged = new Int32Array(cached.length * 5);
  for (let i = 0; i < cached.length; i++) merged.set(cached[i], i * 5);
  node.port.postMessage({ type: "cmds", cmds: merged }, [merged.buffer]);
}

function recoverResumedAudio() {
  audioWasInterrupted = false;
  if (audioWorkletNode && audioWorkletWasmReady) {
    audioWorkletNode.port.postMessage({ type: "reset" });
    replayCachedAudioState(audioWorkletNode);
  }
  if (client && typeof client.on_audio_reset === "function") {
    try { client.on_audio_reset(); } catch {}
  }
  pumpAudioCommands();
}

function pumpAudioCommands() {
  if (!client || typeof client.drain_audio_commands !== "function") return;
  if (typeof client.has_audio_commands === "function" && !client.has_audio_commands()) return;
  const cmds = client.drain_audio_commands();
  if (!cmds || cmds.length === 0) return;

  for (let i = 0; i + 4 < cmds.length; i += 5) {
    const kind = cmds[i];
    if (kind === 4) lastBiomeCmd = new Int32Array([4, cmds[i + 1], cmds[i + 2], 0, 0]);
    else if (kind === 2) lastBgmCmd = new Int32Array([2, cmds[i + 1], cmds[i + 2], 0, 0]);
    else if (kind === 3) lastBeamCmd = new Int32Array([3, cmds[i + 1], cmds[i + 2], cmds[i + 3], 0]);
  }
  if (audioWorkletNode && audioWorkletWasmReady) {
    audioWorkletNode.port.postMessage({ type: "cmds", cmds }, [cmds.buffer]);
  }
}

function attachFallbackScriptProcessor() {
  if (!audioCtx || audioReady) return;
  const node = audioCtx.createScriptProcessor(2048, 0, 1);
  node.onaudioprocess = (ev) => {
    const out = ev.outputBuffer.getChannelData(0);
    if (!client || document.hidden) { out.fill(0); return; }
    if (typeof client.render_audio_samples === "function") client.render_audio_samples(out);
    else out.fill(0);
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
        if (!wasmRes.ok) throw new Error(`HTTP ${wasmRes.status}`);
        const wasmModule = await WebAssembly.compile(await wasmRes.arrayBuffer());
        const workletNode = new AudioWorkletNode(audioCtx, "wizzed-audio-processor", {
          numberOfInputs: 0,
          numberOfOutputs: 1,
          outputChannelCount: [2],
        });
        const fallback = () => {
          audioWorkletWasmReady = false;
          try { workletNode.disconnect(); } catch {}
          if (audioWorkletNode === workletNode) audioWorkletNode = null;
          audioReady = false;
          attachFallbackScriptProcessor();
        };
        workletNode.port.onmessage = (ev) => { if (ev.data && ev.data.type === "error") fallback(); };
        workletNode.onprocessorerror = fallback;
        workletNode.port.postMessage({
          type: "init",
          module: wasmModule,
          sampleRate: audioCtx.sampleRate || 48000,
          bgmOn: bgmEnabled ? 1 : 0,
          sfxOn: sfxEnabled ? 1 : 0,
        });
        workletNode.connect(audioCtx.destination);
        audioWorkletNode = workletNode;
        audioWorkletWasmReady = true;
        replayCachedAudioState(workletNode);
        if (client && typeof client.on_audio_reset === "function") {
          try { client.on_audio_reset(); } catch {}
        }
        pumpAudioCommands();
        audioReady = true;
        return;
      } catch (e) {
        console.warn("Stereo WASM AudioWorklet unavailable, using fallback:", e);
      }
    }
    attachFallbackScriptProcessor();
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
      audioCtx.resume().then(() => { if (wasInt) recoverResumedAudio(); }).catch(() => {});
    }
  } catch {}
}

// ---------------------------------------------------------------------------
// Input fusion (Desktop WASD+Mouse + Pure-Rust TouchOverlay)
// ---------------------------------------------------------------------------
function screenToWorldDir(sx, sy) {
  const len = Math.hypot(sx, sy);
  return len < 1e-5 ? null : { x: sx / len, y: sy / len };
}

function computeCurrentInput() {
  let mx = 0, my = 0, sx = 0, sy = 0;
  if (keysDown.has("KeyW") || keysDown.has("ArrowUp")) sy -= 1;
  if (keysDown.has("KeyS") || keysDown.has("ArrowDown")) sy += 1;
  if (keysDown.has("KeyA") || keysDown.has("ArrowLeft")) sx -= 1;
  if (keysDown.has("KeyD") || keysDown.has("ArrowRight")) sx += 1;

  const ts = client && typeof client.touch_state === "function" ? client.touch_state() : null;
  const touchActive = ts && ts[5] > 0.5;

  if (sx !== 0 || sy !== 0) {
    const w = screenToWorldDir(sx, sy);
    if (w) { mx = w.x; my = w.y; }
  } else if (ts && Math.hypot(ts[0], ts[1]) > 0.08) {
    mx = ts[0];
    my = ts[1];
  }

  const useTouchAim = lastInputMode === "touch" || touchActive;
  let aim = useTouchAim && ts ? { x: ts[2], y: ts[3] } : mouseAimWorld;
  if (useTouchAim && client && typeof client.compute_aim_assist === "function") {
    const snapped = client.compute_aim_assist(aim.x, aim.y);
    if (snapped && snapped.length >= 2) aim = { x: snapped[0], y: snapped[1] };
  }
  const down = mouseLeftDown || (ts ? ts[4] > 0.5 : false);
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
    if (pendingActions.length > 0 && (!ws || ws.readyState !== WebSocket.CONNECTING)) {
      pendingActions.length = 0;
    }
    return;
  }
  const now = performance.now();
  const cur = computeCurrentInput();
  if (client) client.set_local_motion(cur.mx, cur.my, cur.ax, cur.ay);

  const hasActions = pendingActions.length > 0;
  const moving = Math.abs(cur.mx) > 0.01 || Math.abs(cur.my) > 0.01;
  const wasMoving = Math.abs(lastSentState.mx) > 0.01 || Math.abs(lastSentState.my) > 0.01;
  const startedMoving = moving && !wasMoving;
  const stoppedMoving = !moving && wasMoving;
  const moveDirChanged =
    moving && wasMoving && Math.hypot(cur.mx - lastSentState.mx, cur.my - lastSentState.my) > 0.35 &&
    now - lastInputSendMs >= 20;
  const downChanged = cur.down !== lastSentState.down;
  const aimChanged = Math.hypot(cur.ax - lastSentState.ax, cur.ay - lastSentState.ay) > 0.015;
  const active = moving || cur.down || stoppedMoving || downChanged || aimChanged;
  const minInterval = active ? 45 : 250;

  if (!forceImmediate && !hasActions && !startedMoving && !stoppedMoving && !moveDirChanged && !downChanged && now - lastInputSendMs < minInterval) {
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

// ---------------------------------------------------------------------------
// Execute outgoing pure-Rust `UiCommand`s
// ---------------------------------------------------------------------------
async function fetchLeaderboardIntoRust() {
  try {
    const res = await fetch("./api/leaderboard");
    const text = await res.text();
    if (client) client.set_leaderboard_json(text);
  } catch {}
}

function handleUiCommands() {
  if (!client || typeof client.drain_ui_commands_json !== "function") return;
  const raw = client.drain_ui_commands_json();
  if (!raw) return;
  let cmds;
  try { cmds = JSON.parse(raw); } catch { return; }

  for (const cmd of cmds) {
    if (cmd === "RefreshLeaderboard") {
      fetchLeaderboardIntoRust();
    } else if (cmd === "ToggleDpr") {
      dprCap = dprCap >= 2 ? 1 : 3;
      try { localStorage.setItem("wizzed_dpr_cap", String(dprCap)); } catch {}
      syncPrefsToRust();
      applyResizeNow();
    } else if (cmd === "ToggleFpsCap") {
      fpsCap60 = !fpsCap60;
      try { localStorage.setItem("wizzed_fps_cap60", fpsCap60 ? "1" : "0"); } catch {}
      syncPrefsToRust();
    } else if (cmd === "RequestFullscreen") {
      if (document.fullscreenElement) {
        document.exitFullscreen().catch(() => {});
      } else if (document.documentElement.requestFullscreen) {
        document.documentElement.requestFullscreen().catch(() => {
          client.show_ui_toast("iPhone fullscreen: Share -> Add to Home Screen!", 5.0);
        });
      } else if (isFullscreenNow()) {
        client.show_ui_toast("Already running in fullscreen mode!", 2.5);
      } else {
        client.show_ui_toast("iPhone fullscreen: Share -> Add to Home Screen!", 5.0);
      }
    } else if (cmd === "TriggerHeal") {
      triggerHeal();
    } else if (cmd === "ClickToast") {
      if (manualRefreshPending) {
        try { sessionStorage.setItem("wizzed_last_reload_ts", String(Date.now())); } catch {}
        location.reload();
      } else if (sessionReplaced) {
        sessionReplaced = false;
        reconnectAttempt = 0;
        connectWebSocket();
      }
    } else if (cmd && typeof cmd === "object") {
      if ("SendClientMsg" in cmd) {
        sendMsg(cmd.SendClientMsg);
      } else if ("SaveLoadout" in cmd) {
        const { display_name, robe, hat } = cmd.SaveLoadout;
        const sent = sendMsg({ SetLoadout: { robe, hat, display_name } });
        if (!sent) {
          fetch("./api/profile", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ robe, hat, display_name }),
          }).catch(() => {});
        }
      } else if ("SetBgm" in cmd) {
        unlockAudio();
        bgmEnabled = !!cmd.SetBgm;
        sendAudioGains();
        syncPrefsToRust();
      } else if ("SetSfx" in cmd) {
        unlockAudio();
        sfxEnabled = !!cmd.SetSfx;
        sendAudioGains();
        syncPrefsToRust();
      } else if ("SetDof" in cmd) {
        dofEnabled = !!cmd.SetDof;
        try { localStorage.setItem("wizzed_dof", dofEnabled ? "1" : "0"); } catch {}
        if (client.set_dof_enabled) client.set_dof_enabled(dofEnabled);
        syncPrefsToRust();
        client.show_ui_toast(dofEnabled ? "Tilt-Shift DOF ON" : "Tilt-Shift DOF OFF", 2.0);
      } else if ("SetTouchOverlay" in cmd) {
        touchEnabled = !!cmd.SetTouchOverlay;
        if (!touchEnabled) client.touch_reset();
        syncPrefsToRust();
      } else if ("SetKeymap" in cmd) {
        isColemak = cmd.SetKeymap === "Colemak";
        try { localStorage.setItem("wizzed_keymap", isColemak ? "COLEMAK" : "QWERTY"); } catch {}
        syncPrefsToRust();
      } else if ("PushAction" in cmd) {
        unlockAudio();
        pushAction(cmd.PushAction);
      } else if ("FocusSoftKeyboard" in cmd && imeProxy && isCoarsePointer()) {
        const { focused, text } = cmd.FocusSoftKeyboard;
        if (focused) {
          imeProxy.value = text || "";
          imeProxy.focus({ preventScroll: true });
        } else if (document.activeElement === imeProxy) {
          imeProxy.blur();
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Platform Event Binding -> Pure-Rust UI & Gameplay
// ---------------------------------------------------------------------------
function bindPlatformInput() {
  if (imeProxy) {
    imeProxy.addEventListener("input", () => {
      if (client) client.ui_set_ime_text(imeProxy.value);
    });
  }

  document.addEventListener("fullscreenchange", syncPrefsToRust);

  document.addEventListener("pointerlockchange", () => {
    pointerLocked = document.pointerLockElement === canvas;
    document.body.classList.toggle("pointer-locked", pointerLocked);
    if (pointerLocked) {
      const len = Math.hypot(mouseAimWorld.x, mouseAimWorld.y) || 1.0;
      lockedAimX = (mouseAimWorld.x / len) * 65.0;
      lockedAimY = (mouseAimWorld.y / len) * 65.0;
      if (client) client.ui_pointer_gone();
      if (!shownPointerLockHint && client) {
        shownPointerLockHint = true;
        client.show_ui_toast("Cursor captured — press ESC to release", 2.4);
      }
    } else if (mouseLeftDown) {
      mouseLeftDown = false;
      mousePointerId = null;
      flushInput(true);
    }
  });

  window.addEventListener("keydown", (e) => {
    unlockAudio();
    if (!client) return;

    if (e.code === "Escape") {
      if (document.activeElement === imeProxy) imeProxy.blur();
      client.ui_close_modals();
      return;
    }

    if (e.ctrlKey || e.metaKey || e.altKey) {
      if (client.ui_wants_keyboard()) {
        client.ui_key(e.code, e.key, true, e.ctrlKey, e.altKey, e.metaKey, e.shiftKey);
      }
      return;
    }

    if (e.code === "Tab") {
      e.preventDefault();
      client.ui_toggle_guide();
      if (client.ui_is_modal_open()) clearHeldDesktopInputs();
      return;
    }

    if (e.code === "KeyP" && !e.repeat && !client.ui_wants_keyboard() && document.activeElement !== imeProxy) {
      e.preventDefault();
      if (typeof client.ui_toggle_pause === "function") {
        client.ui_toggle_pause();
        clearHeldDesktopInputs();
      }
      return;
    }

    if (client.ui_wants_keyboard() || client.ui_is_modal_open()) {
      if (document.activeElement !== imeProxy) {
        client.ui_key(e.code, e.key, true, e.ctrlKey, e.altKey, e.metaKey, e.shiftKey);
      }
      if (e.code === "Space" && !client.ui_wants_keyboard()) e.preventDefault();
      return;
    }

    lastInputMode = "mouse";
    const wasDown = keysDown.has(e.code);
    keysDown.add(e.code);
    if (!wasDown) { syncLocalMotion(); flushInput(false); }
    if (e.repeat) return;

    if (e.code === "Digit1" || e.code === "KeyQ") pushAction({ Push: "Fire" });
    else if (e.code === "Digit2" || e.code === "KeyE") pushAction({ Push: "Ice" });
    else if (e.code === "Digit3" || e.code === "KeyR") pushAction({ Push: "Shock" });
    else if (e.code === "Digit4" || e.code === "KeyF") pushAction({ Push: "Shield" });
    else if (e.code === "KeyC") pushAction("Clear");
    else if (e.code === "ShiftLeft" || e.code === "ShiftRight") pushAction({ Cast: "SelfCast" });
    else if (e.code === "Space") { e.preventDefault(); pushAction({ Cast: "AoE" }); }
    else if (e.code === "KeyH") triggerHeal();
    else if (e.code === "KeyG") pushAction("Interact");
  });

  window.addEventListener("keyup", (e) => {
    if (client && (client.ui_wants_keyboard() || client.ui_is_modal_open())) {
      client.ui_key(e.code, e.key, false, e.ctrlKey, e.altKey, e.metaKey, e.shiftKey);
    }
    if (keysDown.delete(e.code)) { syncLocalMotion(); flushInput(false); }
  });

  window.addEventListener("blur", () => {
    clearHeldDesktopInputs();
    if (client) client.touch_reset();
  });

  const updateMouseAim = (clientX, clientY) => {
    const rect = canvas.getBoundingClientRect();
    const dx = clientX - (rect.left + rect.width * 0.5);
    const dy = clientY - (rect.top + rect.height * 0.5);
    if (Math.hypot(dx, dy) > 4) {
      const w = screenToWorldDir(dx, dy);
      if (w) { mouseAimWorld = w; syncLocalMotion(); }
    }
  };

  window.addEventListener("pointermove", (e) => {
    if (!client) return;
    if (e.pointerType === "mouse") {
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
          if (w) { mouseAimWorld = w; syncLocalMotion(); }
        }
      } else {
        const rect = canvas.getBoundingClientRect();
        client.ui_pointer_move(e.clientX - rect.left, e.clientY - rect.top);
        updateMouseAim(e.clientX, e.clientY);
      }
      return;
    }

    // Touch move -> pure-Rust TouchOverlay or egui UI scroll/drag
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    if (client.touch_pointer_move(e.pointerId, x, y)) {
      syncLocalMotion();
      flushInput(false);
    } else if (activeTouchUiPointers.has(e.pointerId)) {
      client.ui_pointer_move(x, y);
    }
  });

  canvas.addEventListener("pointerdown", (e) => {
    if (!client) return;
    unlockAudio();
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    if (e.pointerType === "mouse") {
      lastInputMode = "mouse";
      if (document.pointerLockElement !== canvas) {
        client.ui_pointer_button(x, y, e.button, true);
        if (client.ui_wants_pointer() || client.ui_is_modal_open()) {
          return;
        }
        updateMouseAim(e.clientX, e.clientY);
        requestCanvasPointerLock();
      }
      if (e.button === 0) {
        mouseLeftDown = true;
        mousePointerId = e.pointerId;
        if (document.pointerLockElement !== canvas) {
          try { canvas.setPointerCapture(e.pointerId); } catch {}
        }
        pushAction({ Cast: "Forward" });
      } else if (e.button === 1) {
        e.preventDefault();
        pushAction({ Cast: "SelfCast" });
      } else if (e.button === 2) {
        e.preventDefault();
        pushAction({ Cast: "AoE" });
      }
      return;
    }

    // Touch down
    lastInputMode = "touch";
    e.preventDefault();
    const resRaw = client.touch_pointer_down(e.pointerId, x, y);
    if (resRaw) {
      try { canvas.setPointerCapture(e.pointerId); } catch {}
      try {
        const res = JSON.parse(resRaw);
        if (res.is_heal) triggerHeal();
        else if (res.action) pushAction(res.action);
      } catch {}
      syncLocalMotion();
      flushInput(true);
    } else {
      activeTouchUiPointers.add(e.pointerId);
      client.ui_pointer_button(x, y, 0, true);
    }
  });

  const handlePointerEnd = (e, cancelled) => {
    if (!client) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;

    if (e.pointerType === "mouse") {
      if (document.pointerLockElement !== canvas) {
        client.ui_pointer_button(x, y, e.button, false);
      }
      if (mouseLeftDown && (mousePointerId === null || e.pointerId === mousePointerId)) {
        mouseLeftDown = false;
        mousePointerId = null;
        flushInput(true);
      }
      return;
    }

    const resRaw = client.touch_pointer_up(e.pointerId, cancelled);
    if (resRaw) {
      try {
        const res = JSON.parse(resRaw);
        if (res.action) pushAction(res.action);
      } catch {}
      syncLocalMotion();
      flushInput(true);
    }
    if (activeTouchUiPointers.delete(e.pointerId)) {
      client.ui_pointer_button(x, y, 0, false);
      // Defer PointerGone until AFTER the next frame processes the click (prevents egui swallowing fast iOS taps!)
      requestAnimationFrame(() => {
        if (client && activeTouchUiPointers.size === 0) client.ui_pointer_gone();
      });
    }
  };

  window.addEventListener("pointerup", (e) => handlePointerEnd(e, false));
  window.addEventListener("pointercancel", (e) => handlePointerEnd(e, true));
  canvas.addEventListener("lostpointercapture", (e) => handlePointerEnd(e, true));
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("wheel", (e) => {
    if (client && document.pointerLockElement !== canvas) {
      client.ui_wheel(e.deltaX, e.deltaY);
    }
  }, { passive: true });

  // iOS zero-finger safety net + pinch/double-tap zoom guards.
  // IMPORTANT: On iOS Safari, `touchend` fires BEFORE `pointerup`! Never wipe
  // `activeTouchUiPointers` or call `touch_reset()` synchronously inside `touchend`,
  // otherwise `pointerup` loses the button release and taps on MENU / modals never click!
  const preventGesture = (e) => e.preventDefault();
  document.addEventListener("gesturestart", preventGesture, { passive: false });
  document.addEventListener("gesturechange", preventGesture, { passive: false });
  document.addEventListener("gestureend", preventGesture, { passive: false });
  document.addEventListener("dblclick", (e) => e.preventDefault(), { passive: false });

  let liveTouchCount = 0;
  let zeroFingerResetTimer = null;
  const scheduleZeroFingerSafetyReset = () => {
    if (zeroFingerResetTimer !== null) clearTimeout(zeroFingerResetTimer);
    zeroFingerResetTimer = setTimeout(() => {
      zeroFingerResetTimer = null;
      if (liveTouchCount === 0 && client) {
        client.touch_reset();
        if (activeTouchUiPointers.size > 0) {
          activeTouchUiPointers.clear();
          client.ui_pointer_gone();
        }
      }
    }, 80);
  };
  document.addEventListener("touchstart", (e) => {
    liveTouchCount = e.touches ? e.touches.length : 1;
    if (zeroFingerResetTimer !== null) {
      clearTimeout(zeroFingerResetTimer);
      zeroFingerResetTimer = null;
    }
  }, { passive: true });
  document.addEventListener("touchend", (e) => {
    liveTouchCount = e.touches ? e.touches.length : 0;
    if (liveTouchCount === 0) scheduleZeroFingerSafetyReset();
  }, { passive: true });
  document.addEventListener("touchcancel", (e) => {
    liveTouchCount = e.touches ? e.touches.length : 0;
    if (liveTouchCount === 0) scheduleZeroFingerSafetyReset();
  }, { passive: true });
}

// ---------------------------------------------------------------------------
// WebSocket Transport
// ---------------------------------------------------------------------------
function connectWebSocket() {
  if (reconnectTimer !== null) { clearTimeout(reconnectTimer); reconnectTimer = null; }
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const basePath = location.pathname.endsWith("/") ? location.pathname : `${location.pathname}/`;
  const guest = new URLSearchParams(location.search).get("guest");
  const wsUrl = `${proto}//${location.host}${basePath}ws${guest ? `?guest=${encodeURIComponent(guest)}` : ""}`;

  if (!firstSnapshotReceived) setBootProgress(82, "Connecting to Wizzed...");
  else if (client) client.set_connection_toast("Connecting to Wizzed...", false);

  if (ws) {
    ws.onopen = ws.onmessage = ws.onclose = ws.onerror = null;
    try { ws.close(); } catch {}
  }

  const sock = new WebSocket(wsUrl);
  ws = sock;

  sock.onopen = () => {
    if (ws !== sock) return;
    lastWsMsgMs = performance.now();
    reconnectAttempt = 0;
    sessionReplaced = false;
    if (client) client.set_connection_toast("", false);
    if (!firstSnapshotReceived) setBootProgress(94, "Entering Wizzed...");
    flushInput(true);
    if (livenessTimer !== null) clearInterval(livenessTimer);
    livenessTimer = setInterval(() => {
      if (document.hidden || !ws || ws.readyState !== WebSocket.OPEN) return;
      const silentMs = performance.now() - lastWsMsgMs;
      if (silentMs > 16000) { try { ws.close(); } catch {} }
      else if (silentMs > 8000) sendMsg({ Ping: Date.now() });
    }, 4000);
  };

  sock.onmessage = (ev) => {
    if (ws !== sock || !client) return;
    lastWsMsgMs = performance.now();
    try {
      const hudJson = client.on_server_message(ev.data);
      if (!reloadTriggered && typeof client.needs_reload === "function" && client.needs_reload()) {
        reloadTriggered = true;
        if (reconnectTimer !== null) { clearTimeout(reconnectTimer); reconnectTimer = null; }
        let allowAutoReload = true;
        try {
          const prev = Number(sessionStorage.getItem("wizzed_last_reload_ts") || "0");
          if (prev > 0 && Date.now() - prev <= 20000) allowAutoReload = false;
          else sessionStorage.setItem("wizzed_last_reload_ts", String(Date.now()));
        } catch {}
        try { ws.close(1000, "client_reload"); } catch {}
        if (allowAutoReload) {
          client.set_connection_toast("New version deployed — reloading...", false);
          if (!firstSnapshotReceived) setBootProgress(100, "New version deployed — reloading...");
          setTimeout(() => location.reload(), 600);
        } else {
          manualRefreshPending = true;
          client.set_connection_toast("Update ready — tap here to refresh", true);
          if (!firstSnapshotReceived) setBootProgress(100, "Update ready — please refresh");
        }
        return;
      }
      pumpAudioCommands();
      if (hudJson) {
        const parsed = JSON.parse(hudJson);
        if (parsed && parsed.kind === "hud") hideBootLoader();
      }
    } catch (err) {
      console.error("Message error:", err);
    }
  };

  sock.onclose = (ev) => {
    if (ws !== sock) return;
    if (livenessTimer !== null) { clearInterval(livenessTimer); livenessTimer = null; }
    if (reloadTriggered) return;
    if (ev && (ev.code === 4001 || ev.reason === "session_replaced")) {
      sessionReplaced = true;
      if (!firstSnapshotReceived) setBootProgress(100, "Opened in another tab — refresh to reconnect.");
      if (client) client.set_connection_toast("Opened in another tab — tap here to reconnect", true);
      return;
    }
    const delay = RECONNECT_BACKOFF_MS[Math.min(reconnectAttempt, RECONNECT_BACKOFF_MS.length - 1)];
    reconnectAttempt += 1;
    const secs = delay % 1000 === 0 ? `${delay / 1000}s` : `${(delay / 1000).toFixed(1)}s`;
    if (firstSnapshotReceived && client) {
      client.set_connection_toast(`Disconnected — reconnecting in ${secs}...`, false);
    } else {
      setBootProgress(80, `Reconnecting to Wizzed (${secs})...`);
    }
    reconnectTimer = setTimeout(connectWebSocket, delay);
  };
}

// ---------------------------------------------------------------------------
// Canvas Sizing, Safe Insets, and Boot
// ---------------------------------------------------------------------------
let resizeRafId = null;
let lastCanvasW = 0;
let lastCanvasH = 0;

function formatErr(err) {
  if (err == null) return "unknown error";
  if (typeof err === "string") return err;
  return err instanceof Error ? (err.message || String(err)) : String(err);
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
  let webgpuErr = null;
  if (typeof navigator !== "undefined" && "gpu" in navigator && navigator.gpu) {
    try {
      setBootProgress(58, "Booting WebGPU...");
      return await WizzedWebClient.create_with_backend(canvas, w, h, sampleRate, true);
    } catch (err) {
      webgpuErr = err;
      console.warn("WebGPU init failed, swapping fresh <canvas> for WebGL2:", err);
      replaceCanvasElement();
    }
  }
  try {
    setBootProgress(66, "Booting WebGL2...");
    return await WizzedWebClient.create_with_backend(canvas, Math.max(1, canvas.width), Math.max(1, canvas.height), sampleRate, false);
  } catch (webglErr) {
    throw new Error(webgpuErr ? `WebGPU (${formatErr(webgpuErr)}); WebGL2 (${formatErr(webglErr)})` : `WebGL2 (${formatErr(webglErr)})`);
  }
}

function applyResizeNow() {
  resizeRafId = null;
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
  if (client && typeof client.set_viewport_metrics === "function") {
    const probe = document.getElementById("safe-probe");
    const cs = probe ? getComputedStyle(probe) : null;
    client.set_viewport_metrics(
      vw,
      vh,
      cs ? parseFloat(cs.paddingTop) || 0 : 0,
      cs ? parseFloat(cs.paddingRight) || 0 : 0,
      cs ? parseFloat(cs.paddingBottom) || 0 : 0,
      cs ? parseFloat(cs.paddingLeft) || 0 : 0,
    );
  }
}

function scheduleResize() {
  if (resizeRafId !== null) return;
  resizeRafId = requestAnimationFrame(applyResizeNow);
}

async function initPrefs() {
  const isWebGpu = backendLabel === "WebGPU";
  const coarse = isCoarsePointer();
  dprCap = isWebGpu || !coarse ? 3 : 1;
  fpsCap60 = coarse && !isWebGpu;
  dofEnabled = true;
  touchEnabled = coarse;
  lastInputMode = coarse ? "touch" : "mouse";
  try {
    const savedDpr = localStorage.getItem("wizzed_dpr_cap");
    if (savedDpr === "1") dprCap = 1;
    else if (savedDpr === "2" || savedDpr === "3") dprCap = 3;
    const savedFps = localStorage.getItem("wizzed_fps_cap60");
    if (savedFps === "0" || savedFps === "1") fpsCap60 = savedFps === "1";
    dofEnabled = localStorage.getItem("wizzed_dof") !== "0";
    const savedKm = localStorage.getItem("wizzed_keymap");
    if (savedKm === "COLEMAK" || savedKm === "QWERTY") {
      isColemak = savedKm === "COLEMAK";
    } else if (navigator.keyboard && navigator.keyboard.getLayoutMap) {
      const map = await navigator.keyboard.getLayoutMap();
      if ((map.get("KeyE") || "").toUpperCase() === "F" && (map.get("KeyR") || "").toUpperCase() === "P") {
        isColemak = true;
      }
    }
  } catch {}
  if (client && typeof client.set_dof_enabled === "function") client.set_dof_enabled(dofEnabled);
  syncPrefsToRust();
}

async function main() {
  setBootProgress(20, "Downloading Wizzed...");
  await init({ module_or_path: new URL(`./pkg/wizzed_web_bg.wasm?v=${ASSET_VER}`, import.meta.url) });

  setBootProgress(55, "Booting GPU...");
  applyResizeNow();

  client = await createClientWithFallback(44100);
  backendLabel = client.backend_name();
  await initPrefs();
  applyResizeNow();

  window.addEventListener("resize", scheduleResize);
  window.addEventListener("orientationchange", scheduleResize);
  if (window.visualViewport) window.visualViewport.addEventListener("resize", scheduleResize);

  bindPlatformInput();
  connectWebSocket();

  let rafId = null;
  let lastDrawTs = 0;
  let fpsFrames = 0;
  let fpsStart = performance.now();
  let wasModalOpen = false;
  const MIN_CAP60_FRAME_MS = 11.5;

  function loop(now) {
    rafId = null;
    if (document.hidden) return;
    rafId = requestAnimationFrame(loop);

    if (fpsCap60 && lastDrawTs > 0 && now - lastDrawTs < MIN_CAP60_FRAME_MS) return;
    const dt = lastDrawTs > 0 ? Math.min(0.05, Math.max(0.001, (now - lastDrawTs) / 1000)) : 1 / 60;
    lastDrawTs = now;

    if (ws && ws.readyState === WebSocket.OPEN) flushInput(false);
    else syncLocalMotion();

    if (client) {
      client.frame(dt);
      handleUiCommands();
      const modalNow = client.ui_is_modal_open();
      if (modalNow && !wasModalOpen) clearHeldDesktopInputs();
      wasModalOpen = modalNow;
    }
    pumpAudioCommands();

    fpsFrames += 1;
    if (now - fpsStart >= 1000) {
      const fps = Math.round((fpsFrames * 1000) / (now - fpsStart));
      if (client) client.set_fps_badge(`${backendLabel} ${fps}fps`);
      fpsFrames = 0;
      fpsStart = now;
    }
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      if (rafId !== null) { cancelAnimationFrame(rafId); rafId = null; }
      clearHeldDesktopInputs();
      if (client) client.touch_reset();
      if (audioCtx) {
        audioWasInterrupted = true;
        if (audioWorkletNode && audioWorkletWasmReady) audioWorkletNode.port.postMessage({ type: "reset" });
        if (audioCtx.state === "running") audioCtx.suspend().catch(() => {});
      }
    } else {
      lastWsMsgMs = performance.now();
      lastDrawTs = 0;
      fpsFrames = 0;
      fpsStart = performance.now();
      scheduleResize();
      // If Safari suspended the tab (e.g., locked iPhone while paused), reconnect immediately on return!
      if (!sessionReplaced && (!ws || ws.readyState === WebSocket.CLOSED || ws.readyState === WebSocket.CLOSING)) {
        reconnectAttempt = 0;
        connectWebSocket();
      }
      if (audioCtx && audioCtx.state !== "running") {
        audioCtx.resume().then(() => recoverResumedAudio()).catch(() => {});
      }
      if (rafId === null) rafId = requestAnimationFrame(loop);
    }
  });

  rafId = requestAnimationFrame(loop);
}

main().catch((err) => {
  const msg = `Renderer boot error: ${formatErr(err)}`;
  console.error("Failed to boot Wizzed:", err);
  if (bootLoader) bootLoader.classList.remove("hidden");
  setBootProgress(100, msg, true);
});
