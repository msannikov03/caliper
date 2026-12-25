import { useEffect, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { PMREMGenerator } from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { Grid, OrbitControls, GizmoHelper, GizmoViewport } from "@react-three/drei";
import { invoke } from "@tauri-apps/api/core";
import { RobotView } from "./three/RobotView";
import { PropsLayer } from "./three/PropsLayer";
import { ZonesLayer } from "./three/ZonesLayer";
import { IkGizmo } from "./three/IkGizmo";
import { Toolbar, openUrdf } from "./ui/Toolbar";
import { Palette } from "./ui/Palette";
import { TourOverlay } from "./ui/Tour";
import { MODE_TABS, modeNeedsRobot } from "./commands";
import { isJogKey, JOG_UP_KEYS, liveKeyAction, stepJoint } from "./sim/input";

const isJogUp = (k: string) => JOG_UP_KEYS.includes(k);
import { Hud } from "./ui/Hud";
import { SingularityHud } from "./ui/SingularityHud";
import { Transport } from "./ui/Transport";
import { SimSessionCard, SimSideCard } from "./ui/SimulatePanel";
import { HwCard, HwMotorsCard } from "./ui/HwCard";
import { RecordCard } from "./ui/RecordCard";
import { PolicyCard } from "./ui/PolicyCard";
import { TrialsCard } from "./ui/TrialsCard";
import { Rail } from "./ui/Rail";
import { Deck, nudgeJoint } from "./ui/Deck";
import { usePalette, useTheme } from "./theme";
import { GraphEditor } from "./graph/GraphEditor";
import { DataMode } from "./data/DataMode";
import { useStore } from "./store";
import { hwOwnsPose } from "./hw/hwSlice";
import { checkForUpdate, type UpdateOffer } from "./update";
import { WebGLRenderer } from "three";
import { probeWebgl } from "./webgl";
import { CanvasBoundary, WebglNotice } from "./ui/WebglNotice";
import { info as logInfo, error as logError } from "@tauri-apps/plugin-log";
import "./App.css";

/** Soft image-based light from three's procedural room (no remote HDRI, so
 *  the strict CSP holds): metal and plastic read as materials, not flat
 *  shading. Built once per renderer; only its strength follows the theme. */
function SceneEnvironment({ intensity }: { intensity: number }) {
  const gl = useThree((s) => s.gl);
  const scene = useThree((s) => s.scene);
  useEffect(() => {
    const pmrem = new PMREMGenerator(gl);
    const room = new RoomEnvironment();
    // fromScene returns a render target: disposing only its texture would
    // leave the framebuffer allocated
    const rt = pmrem.fromScene(room, 0.04);
    scene.environment = rt.texture;
    return () => {
      scene.environment = null;
      rt.dispose();
      room.dispose();
      pmrem.dispose();
    };
  }, [gl, scene]);
  useEffect(() => {
    scene.environmentIntensity = intensity;
  }, [scene, intensity]);
  return null;
}

function SceneChrome() {
  const p = usePalette();
  const theme = useTheme();
  return (
    <>
      <color attach="background" args={[p.view]} />
      <SceneEnvironment intensity={theme === "light" ? 0.55 : 0.4} />
      {/* neutral studio light: a key, a soft fill, a rim (no tinted fills) */}
      <ambientLight intensity={p.ambient * 0.5} />
      <directionalLight position={[5, 8, 5]} intensity={p.key} />
      <directionalLight position={[-6, 3, -4]} intensity={p.fill} />
      <directionalLight position={[3, -2, -6]} intensity={0.25} />
      {/* 1 mm below z = 0, so a robot base resting on the floor never shares
          a plane with the grid (coplanar faces z-fight as the camera moves) */}
      <Grid
        position={[0, -0.001, 0]}
        args={[24, 24]}
        cellSize={0.25}
        cellThickness={0.6}
        cellColor={p.grid.cell}
        sectionSize={1}
        sectionThickness={1}
        sectionColor={p.grid.section}
        fadeDistance={20}
        fadeStrength={1.2}
        infiniteGrid
      />
      {/* never orbit under the floor: from below, the grid and the robot's
          base caps are seen edge-on and back-face first */}
      <OrbitControls
        makeDefault
        enableDamping
        dampingFactor={0.1}
        maxPolarAngle={Math.PI / 2 - 0.02}
      />
      <GizmoHelper alignment="bottom-right" margin={[64, 64]}>
        <GizmoViewport
          axisColors={p.axes}
          labelColor={theme === "light" ? "#ffffff" : "#111214"}
          axisHeadScale={0.9}
        />
      </GizmoHelper>
    </>
  );
}

/** Logs once a frame has really been drawn: R3F's onCreated ("renderer
 *  ready") fires before the first frame, so a scene that throws while
 *  rendering would still pass a gate built on it. three.js counts finished
 *  render() calls in info.render.frame; seeing it above zero in a later
 *  frame's callback means one went through. */
function FirstFrameLog() {
  const done = useRef(false);
  useFrame((state) => {
    if (!done.current && state.gl.info.render.frame > 0) {
      done.current = true;
      void logInfo(`first frame drawn (${state.gl.info.render.calls} draw calls)`).catch(() => {});
    }
  });
  return null;
}

export default function App() {
  const [version, setVersion] = useState("…");
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [update, setUpdate] = useState<UpdateOffer | null>(null);
  const mode = useStore((s) => s.mode);
  useEffect(() => {
    invoke<string>("engine_version")
      .then(setVersion)
      .catch(() => setVersion("offline"));
    // One silent update check, shortly after launch so it never competes
    // with first paint; the chip only appears when there is something real.
    const t = setTimeout(() => void checkForUpdate().then(setUpdate), 4000);
    return () => clearTimeout(t);
  }, []);

  // Global keymap (ONE window listener): ⌘K palette · ⌘O open URDF · ⌘1…⌘5
  // modes (ModeTabs order) · Esc closes the palette. macOS-first (metaKey),
  // ctrlKey accepted. Shortcuts are ignored while typing in a field — except
  // inside the palette, which stopPropagation()s the keys it consumes itself
  // and deliberately lets these chords fall through.
  //
  // A RUNNING live session claims the unmodified drive keys on top: Space
  // freezes, G opens/closes the gripper, `[`/`]` pick the jogged joint,
  // `-`/`=`/↑/↓ jog it (held, so the store's per-frame drive step integrates
  // them). preventDefault on Space
  // matters twice — it stops the page scrolling AND stops a focused transport
  // button from re-firing its own click.
  useEffect(() => {
    function onKey(e: KeyboardEvent) {
      const t = e.target instanceof HTMLElement ? e.target : null;
      const typing = !!t?.closest("input, textarea, select, [contenteditable]");
      if (typing && !t?.closest(".cmdk")) return;
      const mod = e.metaKey || e.ctrlKey;
      const st = useStore.getState();
      if (!mod && st.live && st.mode === "simulate") {
        const act = liveKeyAction(e.key);
        if (act) {
          e.preventDefault();
          if (act === "freeze") {
            if (!e.repeat) void st.pauseLive(!st.live.paused);
          } else if (act === "gripper") {
            // one press is one toggle: auto-repeat would flap the jaw open
            // and shut for as long as the key is down
            if (!e.repeat) void st.toggleGripper();
          } else if (act === "jog") {
            st.liveJogKey(e.key, true);
          } else {
            const step = act === "next-joint" ? 1 : -1;
            st.selectLiveJoint(stepJoint(st.liveJoint, step, st.robot?.ndof ?? 0));
          }
          return;
        }
      }

      // Jog mode: the same keys move the deck's selected joint by the
      // deck's step (held keys repeat at the OS rate). Not while a clip plays.
      if (!mod && !e.altKey && st.mode === "jog" && st.robot && !st.playing && !hwOwnsPose(st)) {
        const act = liveKeyAction(e.key);
        if (act === "prev-joint" || act === "next-joint") {
          e.preventDefault();
          st.selectLiveJoint(stepJoint(st.liveJoint, act === "next-joint" ? 1 : -1, st.robot.ndof));
          return;
        }
        if (act === "jog") {
          e.preventDefault();
          nudgeJoint(st.liveJoint, isJogUp(e.key) ? 1 : -1);
          return;
        }
      }

      if (mod && (e.key === "k" || e.key === "K")) {
        e.preventDefault();
        setPaletteOpen((o) => !o);
      } else if (mod && (e.key === "o" || e.key === "O")) {
        e.preventDefault();
        setPaletteOpen(false);
        void openUrdf();
      } else if (mod && e.key >= "1" && e.key <= String(MODE_TABS.length)) {
        // single-digit string compare holds while MODE_TABS.length <= 9 (now 5)
        const tab = MODE_TABS[Number(e.key) - 1];
        // mirror the ModeTabs gating: robot-bound tabs need a robot (Data does
        // not); simulate additionally needs inertia
        const okRobot = !modeNeedsRobot(tab.id) || !!st.robot;
        if (okRobot && !(tab.id === "simulate" && !st.robot?.hasInertia)) {
          e.preventDefault();
          st.setMode(tab.id);
        }
      } else if (e.key === "Escape") {
        setPaletteOpen(false);
      }
    }
    // held-key release, unconditional: a session that ends (or a mode switch)
    // mid-hold must not leave a joint jogging on the next one
    function onKeyUp(e: KeyboardEvent) {
      if (isJogKey(e.key)) useStore.getState().liveJogKey(e.key, false);
    }
    function onBlur() {
      useStore.getState().clearLiveJog(); // no keyup arrives once focus is gone
    }
    window.addEventListener("keydown", onKey);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, []);

  const isGraph = mode === "graph";
  const isData = mode === "data";
  const docked = isGraph || isData; // canvas docks right; jog/motion overlays hide
  // Once per launch: without WebGL the canvas would just stay empty, silently.
  const [webgl] = useState(() => probeWebgl());
  // R3F builds the renderer inside a promise nobody awaits: if that throws, no
  // error boundary sees it and the canvas stays dead. Building it here turns
  // the failure into state, and the WebGL notice replaces the canvas.
  const [rendererFailed, setRendererFailed] = useState(false);
  useEffect(() => {
    if (webgl.ok) void logInfo(`webgl ok: ${webgl.renderer}`).catch(() => {});
    else void logError(`webgl unavailable: ${webgl.reason}`).catch(() => {});
  }, [webgl]);

  return (
    <div className={`app mode-${mode}`}>
      <Rail version={version} />
      <Toolbar update={update} onPalette={() => setPaletteOpen(true)} />
      {/*
        Single persistent <Canvas>: in Graph/Data mode it docks to the right (the
        live preview / a passive robot view); otherwise it fills the viewport above
        the deck. The GL canvas is NEVER unmounted on a mode switch — only resized.
      */}
      <main className={`viewport${isGraph ? " graph-mode" : ""}${isData ? " data-mode" : ""}`}>
        {isGraph && (
          <div className="graph-pane" key="graphpane">
            <GraphEditor />
          </div>
        )}
        {isData && (
          <div className="data-pane" key="datapane">
            <DataMode />
          </div>
        )}
        {/* keyed so inserting a side pane never reconciles/remounts the GL Canvas */}
        <div className="gl-stage" key="glstage">
          {webgl.ok && !rendererFailed ? (
            <CanvasBoundary>
              <Canvas
                camera={{ position: [0.7, 0.7, 0.7], fov: 50 }}
                // logged once three.js has a working renderer (the CI smoke
                // test waits for it: a passing probe alone does not prove that)
                onCreated={() => void logInfo("renderer ready").catch(() => {})}
                gl={(defaults) => {
                  try {
                    return new WebGLRenderer(defaults);
                  } catch (e) {
                    void logError(
                      `webgl unavailable: renderer creation failed: ${String(e)}`,
                    ).catch(() => {});
                    setRendererFailed(true);
                    throw e;
                  }
                }}
              >
                <SceneChrome />
                <FirstFrameLog />
                <RobotView />
                {/* contact-sim free props follow the same playback clock */}
                <PropsLayer />
                {/* target zones of the loaded task — static, non-physical */}
                <ZonesLayer />
                {!docked && <IkGizmo />}
              </Canvas>
            </CanvasBoundary>
          ) : (
            <WebglNotice />
          )}
          {/* cards over the view: two columns that never overlap. Data mode
              owns its own error banner and its own compact replay transport;
              the robot cards would only mislead over a passive preview. */}
          <div className="hud-layer">
            <div className="hud-col left">
              {!isData && <Hud />}
              {!docked && <SimSessionCard />}
              <HwCard />
            </div>
            <div className="hud-col right">
              {/* first: a card above it that grows would move its Run from under the pointer */}
              <PolicyCard />
              <RecordCard />
              <TrialsCard />
              {!isData && <SingularityHud />}
              {!docked && <SimSideCard />}
              <HwMotorsCard />
            </div>
          </div>
          {!isData && <Transport />}
        </div>
        {!docked && <Deck />}
      </main>
      {/* overlay only — mounting/unmounting it never touches the GL Canvas */}
      {paletteOpen && <Palette onClose={() => setPaletteOpen(false)} />}
      {/* first-run tour: another pure overlay (auto-opens once; ⌘K → "Show
          tour" replays). It never blocks input and never touches the store,
          so session resume proceeds underneath it untouched. */}
      <TourOverlay />
    </div>
  );
}
