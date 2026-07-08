'use client';

import React, { useEffect, useMemo, useRef, useState } from 'react';
import createREGL, { Regl, Texture2D } from 'regl';

/**
 * page.tsx (DROP-IN) — WS Waterfall client for /ws/waterfall_db (dB streaming).
 *
 * Server WS endpoint:
 *   ws://<host>:8080/ws/waterfall_db
 *
 * Binary frame format (little endian):
 *   u32 sweep_id
 *   u64 t_epoch_us
 *   u16 cols
 *   u16 rows (always 1)
 *   f32 f_start_mhz
 *   f32 f_step_mhz        (expected 0.005)
 *   f32 db_scale          (expected 0.1)
 *   i16 db_x10[cols]      (dB * 10)
 *
 * This client:
 *  - Uses a compact 2-band grid: [130..174] and [400..480] only
 *  - Uses exact 5 kHz bin alignment (0.005 MHz)
 *  - Bins/averages into BUCKET_MS time buckets (one drawn row per bucket)
 *  - Tooltip shows dB for the hovered frequency based on the last flushed bucket row
 *  - Detects active frequencies at full 5 kHz resolution: each bucket, a per-band
 *    noise floor (median dB) is estimated, and any bin ≥ NOISE_MARGIN_DB above it
 *    is "active". Consecutive active bins are clustered into one detection at the
 *    peak bin, so a pill lands on the actual channel, not a downsampled column.
 *  - Pills stay fresh while the carrier is sustained and fade out ACTIVE_TTL_MS
 *    after it stops; re-keying the same channel increments the pill's counter
 *  - Zoom: the display can be zoomed to any frequency sub-range (drag-select an
 *    area, range inputs, mouse wheel at the cursor, double-click to reset).
 *    History is kept at full 5 kHz resolution and re-rendered when the view
 *    changes. Detection always runs on the full bands regardless of the view.
 *  - Minimap: while zoomed, a strip at the bottom of the page shows the full
 *    spectrum with the current viewport marked; clicking it returns to the
 *    full view.
 *  - Constant-broadcaster σ-filter: each pill carries a duty cycle (share of
 *    the last DUTY_WINDOW_ROWS rows with its frequency active). A toggle
 *    filters OUT frequencies whose duty is at least mean + K·σ of the current
 *    population (K adjustable) — hiding the continuous broadcasters from the
 *    pill list and the waterfall highlight so intermittent traffic stands out.
 *  - Active-frequency highlight: waterfall cells where an active pill's
 *    frequency was actually transmitting are color-inverted (via a graded mask
 *    texture in the fragment shader). The inversion is full strength while the
 *    carrier is live, "bounces": it fades out gradually once the frequency
 *    goes quiet, and snaps back to full if it becomes active again. On
 *    activation the whole column additionally flash-inverts; active cells
 *    inside those pulses invert the inversion, reading opposite to the column
 *    around them. The column flash tapers off over FLASH_SETTLE_MS. Re-keys
 *    restart the flash and refresh the inversion.
 */

// -------------------- URL --------------------
const BASE_HTTP = process.env.NEXT_PUBLIC_SCANNER_BASE_URL || ''; // e.g. http://pi:8080
const WS_URL = (BASE_HTTP ? BASE_HTTP.replace(/^http/i, 'ws') : '') + '/ws/waterfall_db';

// -------------------- Waterfall controls --------------------
const BUCKET_MS = 2000;

const MAX_ROWS = 768;
const MAX_COLS = 1024;

// -------------------- Band constraints --------------------
const STEP_MHZ = 0.005;

const VHF_MIN = 130.0;
const VHF_MAX = 174.0;

const UHF_MIN = 400.0;
const UHF_MAX = 480.0;

// Build a compact grid that only contains VHF + UHF bands.
// We map these sequentially into [0..MAX_COLS-1] by resampling if needed.
const VHF_BINS = Math.round((VHF_MAX - VHF_MIN) / STEP_MHZ) + 1; // inclusive
const UHF_BINS = Math.round((UHF_MAX - UHF_MIN) / STEP_MHZ) + 1; // inclusive
const TOTAL_BINS = VHF_BINS + UHF_BINS;


// -------------------- Active frequency detection --------------------
const NOISE_MARGIN_DB = 10.0; // bin is "active" when this far above its band's noise floor
const ACTIVE_TTL_MS = 30_000; // how long a pill stays in "Active Frequencies" after the carrier stops
const ACTIVE_TICK_MS = 250; // UI refresh for fade/age
const CONTINUITY_MS = BUCKET_MS * 2.5; // inactive gap longer than this counts as a new activation
const PILL_MATCH_BINS = 3; // ±bins (±15 kHz) to match a detection to an existing pill as the peak drifts

// -------------------- Active-frequency highlight (invert + flash) --------------------
const FLASH_PERIOD_MS = 600; // invert-flash cycle length for a newly active frequency
const FLASH_SETTLE_MS = 6000; // flashing tapers off over this long, then stays steadily inverted
const BITS_PER_ROW = Math.ceil(TOTAL_BINS / 8); // bytes per row in the active-bin bitset ring
const FADE_GRACE_MS = BUCKET_MS * 1.5; // inversion holds full strength this long after the last active bucket
const FADE_LEVELS = 64; // quantization of the fade for redraw scheduling

// -------------------- "Very active" σ-filter --------------------
// Duty cycle = fraction of recent rows where a pill's frequency was active.
// The filter keeps pills whose duty exceeds mean + K·σ of the population.
const DUTY_WINDOW_ROWS = 150; // rows considered for duty (~5 min at 2 s buckets)
const DEFAULT_SIGMA_K = 1.0; // default σ multiplier
const MAX_SIGMA_K = 5.0;

// -------------------- Zoom / view --------------------
const MIN_VIEW_BINS = 128; // narrowest zoom: 128 bins = 640 kHz across the display
const ZOOM_FACTOR = 1.25; // zoom per wheel tick
const DB_SENTINEL = -32768; // "no data" marker in the dB history ring (i16, dB*10)
const MIN_SELECT_PX = 8; // drags narrower than this are clicks, not zoom selections
const MINI_ROWS = 64; // minimap height: the newest N history rows at full spectrum

function clamp(n: number, a: number, b: number) {
  return Math.max(a, Math.min(b, n));
}

function inBands(fMHz: number) {
  return (fMHz >= VHF_MIN && fMHz <= VHF_MAX) || (fMHz >= UHF_MIN && fMHz <= UHF_MAX);
}

function fmtFreq(f: number) {
  return Number.isFinite(f) ? f.toFixed(4) : '—';
}

function fmtDb(db: number) {
  return Number.isFinite(db) ? db.toFixed(1) : '—';
}

function fmtDelta(db: number) {
  if (!Number.isFinite(db)) return '—';
  const s = db >= 0 ? '+' : '';
  return `${s}${db.toFixed(1)} dB`;
}

/**
 * Map frequency to an absolute bin index in the compact (VHF+UHF) bin space:
 *   0..VHF_BINS-1 are VHF
 *   VHF_BINS..VHF_BINS+UHF_BINS-1 are UHF
 */
function freqToCompactBin(fMHz: number): number {
  // Snap to nearest 5 kHz to eliminate floating error
  const snapped = Math.round(fMHz / STEP_MHZ) * STEP_MHZ;

  if (snapped >= VHF_MIN && snapped <= VHF_MAX) {
    return Math.round((snapped - VHF_MIN) / STEP_MHZ);
  }
  if (snapped >= UHF_MIN && snapped <= UHF_MAX) {
    return VHF_BINS + Math.round((snapped - UHF_MIN) / STEP_MHZ);
  }
  return -1;
}

/**
 * Compact bin -> exact frequency (5 kHz grid).
 */
function binToFreq(bin: number): number {
  if (bin < VHF_BINS) {
    return VHF_MIN + bin * STEP_MHZ;
  }
  return UHF_MIN + (bin - VHF_BINS) * STEP_MHZ;
}

/**
 * Frequency -> compact bin for view-range inputs, clamped into the covered
 * bands. Frequencies inside the 174–400 MHz gap snap to the nearer band edge:
 * to the end of VHF when used as a range max, to the start of UHF as a min.
 */
function freqToClampedBin(fMHz: number, isMax: boolean): number {
  const snapped = Math.round(fMHz / STEP_MHZ) * STEP_MHZ;
  if (snapped <= VHF_MAX) {
    return clamp(Math.round((Math.max(snapped, VHF_MIN) - VHF_MIN) / STEP_MHZ), 0, VHF_BINS - 1);
  }
  if (snapped < UHF_MIN) {
    return isMax ? VHF_BINS - 1 : VHF_BINS;
  }
  return clamp(VHF_BINS + Math.round((snapped - UHF_MIN) / STEP_MHZ), 0, TOTAL_BINS - 1);
}

/**
 * Median of the finite values in vals[start..end). Used as the per-band noise
 * floor estimate — active carriers are sparse, so the median tracks the floor.
 */
function medianOfFinite(vals: Float32Array, start: number, end: number): number {
  const tmp: number[] = [];
  for (let i = start; i < end; i++) {
    if (Number.isFinite(vals[i])) tmp.push(vals[i]);
  }
  if (tmp.length === 0) return NaN;
  tmp.sort((a, b) => a - b);
  return tmp[Math.floor(tmp.length / 2)];
}

// -------------------- Color LUT (maps normalized 0..255 to RGBA) --------------------
function buildLut(): Uint8Array {
  const lut = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let r = 0;
    let g = 0;
    let b = 0;

    if (t < 0.15) {
      r = 12;
      g = 12;
      b = 12 + Math.round((80 - 12) * (t / 0.15));
    } else if (t < 0.35) {
      const u = (t - 0.15) / 0.2;
      r = 0;
      g = Math.round(40 * u);
      b = 120 + Math.round((255 - 120) * u);
    } else if (t < 0.55) {
      const u = (t - 0.35) / 0.2;
      r = 0;
      g = 190 + Math.round((255 - 190) * u);
      b = 255 - Math.round(115 * u);
    } else if (t < 0.72) {
      const u = (t - 0.55) / 0.17;
      r = Math.round(60 + (255 - 60) * u);
      g = 255;
      b = Math.round(140 - 70 * u);
    } else if (t < 0.86) {
      const u = (t - 0.72) / 0.14;
      r = 255;
      g = Math.round(235 - 95 * u);
      b = Math.round(70 - 30 * u);
    } else {
      const u = (t - 0.86) / 0.14;
      r = 255;
      g = Math.round(140 + (255 - 140) * u);
      b = Math.round(40 + (255 - 40) * u);
    }

    const o = i * 4;
    lut[o] = clamp(r, 0, 255);
    lut[o + 1] = clamp(g, 0, 255);
    lut[o + 2] = clamp(b, 0, 255);
    lut[o + 3] = 255;
  }
  return lut;
}

const LUT = buildLut();

// -------------------- Bucket aggregations --------------------
type Bucket = {
  t0: number;
  // Accumulated at full 5 kHz resolution so detection sees exact channels;
  // display columns are derived from these at flush time.
  sumDb: Float32Array; // per compact-bin sum of dB
  countDb: Uint16Array; // per compact-bin dB sample count
  lastTsUs: bigint;
};

function newBucket(tMs: number): Bucket {
  return {
    t0: tMs,
    sumDb: new Float32Array(TOTAL_BINS),
    countDb: new Uint16Array(TOTAL_BINS),
    lastTsUs: 0n,
  };
}

// -------------------- dB -> display intensity normalization --------------------
function robustNormalizeDbToU8(dbVals: Float32Array, validMask: Uint8Array): Uint8Array {
  const tmp: number[] = [];
  for (let i = 0; i < dbVals.length; i++) {
    if (validMask[i]) tmp.push(dbVals[i]);
  }
  if (tmp.length === 0) return new Uint8Array(dbVals.length);

  tmp.sort((a, b) => a - b);
  const q = (p: number) => {
    const idx = Math.floor(p * (tmp.length - 1));
    return tmp[clamp(idx, 0, tmp.length - 1)];
  };

  const lo = q(0.1);
  const hi = q(0.995);
  const span = Math.max(1e-6, hi - lo);

  const out = new Uint8Array(dbVals.length);
  for (let i = 0; i < dbVals.length; i++) {
    if (!validMask[i]) {
      out[i] = 0;
      continue;
    }
    const x = (dbVals[i] - lo) / span;
    out[i] = Math.round(clamp(x, 0, 1) * 255);
  }
  return out;
}

// -------------------- Active pill model --------------------
type ActiveFreq = {
  key: number; // compact bin index of the detection peak (5 kHz resolution)
  freqMHz: number; // exact frequency of the peak bin
  db: number; // latest averaged dB at the peak
  deltaDb: number; // dB above the band's noise floor
  count: number; // number of separate activations (re-keys)
  firstSeenMs: number;
  lastChangedMs: number; // refreshed every bucket while the carrier is sustained
  flashStartMs: number; // local clock (Date.now); restarts the invert-flash on each re-key
  lastActiveLocalMs: number; // local clock; drives the inversion fade while the carrier is quiet
  duty: number; // 0..1 — fraction of the recent DUTY_WINDOW_ROWS rows with this frequency active
};

// -------------------- View model --------------------
type ViewRange = {
  start: number; // first compact bin shown (inclusive)
  end: number; // last compact bin shown (exclusive)
};

// -------------------- Component --------------------
export default function Page() {
  const [error, setError] = useState<string | null>(null);
  const [wsState, setWsState] = useState<'disconnected' | 'connecting' | 'connected'>('disconnected');

  // Ring buffer of rows in CPU memory as RGBA bytes
  const rgbaRingRef = useRef<Uint8Array | null>(null);
  const rowHeadRef = useRef<number>(0);
  const rowsFilledRef = useRef<number>(0);

  // Full-resolution dB history (i16, dB*10, DB_SENTINEL = no data), one row per
  // flushed bucket, same ring indexing as the RGBA ring. Lets zoom re-render
  // past rows at native 5 kHz resolution. ~38 MB at 768 rows.
  const binDbHistRef = useRef<Int16Array | null>(null);

  // Which bins were detection-active in each flushed row (bitset ring, same
  // indexing) — the invert highlight only covers these cells, not whole columns.
  const activeBitsRef = useRef<Uint8Array | null>(null);

  // Store last flushed dB row for tooltip (aligned to display cols)
  const lastDbRowRef = useRef<Float32Array | null>(null);
  const lastDbTimeRef = useRef<number>(0);

  // Latest per-band noise floor estimates (dB), for the status readout
  const floorsRef = useRef<{ vhf: number; uhf: number } | null>(null);

  // Current bucket aggregator
  const bucketRef = useRef<Bucket | null>(null);

  const lastFrameRef = useRef<{
    sweepId: number;
    tUs: bigint;
    cols: number;
    fStart: number;
    fStep: number;
    dbScale: number;
    bytes: number;
  } | null>(null);

  const [uiTick, setUiTick] = useState<number>(0);

  const [hover, setHover] = useState<{
    x: number;
    y: number;
    freqMHz: number;
    db: number;
    tLabel: string;
  } | null>(null);

  // Active frequency pills
  const activeMapRef = useRef<Map<number, ActiveFreq>>(new Map());
  const [activeList, setActiveList] = useState<ActiveFreq[]>([]);
  const [activeTick, setActiveTick] = useState(0);
  const [activeOpen, setActiveOpen] = useState(true); // accordion state for the pill section

  // "Very active" σ-filter: show only pills with duty ≥ mean + K·σ
  const [filterOn, setFilterOn] = useState(false);
  const [sigmaInput, setSigmaInput] = useState(String(DEFAULT_SIGMA_K));
  const dutyStatsRef = useRef<{ mean: number; sd: number } | null>(null);
  const filterRef = useRef({ on: false, k: DEFAULT_SIGMA_K }); // mirror for the mask renderer

  // View / zoom: the compact-bin range currently mapped across the display
  const [view, setView] = useState<ViewRange>({ start: 0, end: TOTAL_BINS });
  const viewRef = useRef<ViewRange>({ start: 0, end: TOTAL_BINS });
  const [viewMinInput, setViewMinInput] = useState('');
  const [viewMaxInput, setViewMaxInput] = useState('');
  const [viewError, setViewError] = useState<string | null>(null);

  // Drag-select zoom: rubber-band overlay while dragging on the waterfall
  const selRef = useRef<{ startClientX: number; lastClientX: number } | null>(null);
  const [selection, setSelection] = useState<{ left: number; width: number } | null>(null);

  // Minimap (shown while zoomed)
  const miniCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // regl / texture
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const reglRef = useRef<Regl | null>(null);
  const texRef = useRef<Texture2D | null>(null);
  const maskTexRef = useRef<Texture2D | null>(null); // 1×MAX_COLS invert mask for active columns
  const maskScratchRef = useRef<Uint8Array | null>(null);
  const rafRef = useRef<number>(0);
  const drawRef = useRef<null | ((props: { tex: Texture2D; mask: Texture2D }) => void)>(null);

  useEffect(() => {
    rgbaRingRef.current = new Uint8Array(MAX_COLS * MAX_ROWS * 4);
    rgbaRingRef.current.fill(12);
    for (let i = 3; i < rgbaRingRef.current.length; i += 4) rgbaRingRef.current[i] = 255;

    lastDbRowRef.current = new Float32Array(MAX_COLS);
    lastDbRowRef.current.fill(NaN);

    binDbHistRef.current = new Int16Array(MAX_ROWS * TOTAL_BINS);
    binDbHistRef.current.fill(DB_SENTINEL);

    activeBitsRef.current = new Uint8Array(MAX_ROWS * BITS_PER_ROW);
  }, []);

  useEffect(() => {
    const id = window.setInterval(() => setActiveTick((t) => t + 1), ACTIVE_TICK_MS);
    return () => window.clearInterval(id);
  }, []);

  // Re-render the waterfall history whenever the view (zoom/pan) changes.
  useEffect(() => {
    viewRef.current = view;
    rebuildFromHistory();
    if (view.start !== 0 || view.end !== TOTAL_BINS) drawMinimap();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [view]);

  // Keep the mask renderer in sync with the σ-filter and re-mask immediately.
  const parsedSigma = Number.parseFloat(sigmaInput);
  const sigmaK = Number.isFinite(parsedSigma) ? clamp(parsedSigma, 0, MAX_SIGMA_K) : DEFAULT_SIGMA_K;
  useEffect(() => {
    filterRef.current = { on: filterOn, k: sigmaK };
    drawScene();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [filterOn, sigmaK]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const regl = createREGL({
      canvas,
      attributes: {
        alpha: false,
        antialias: false,
        depth: false,
        stencil: false,
        preserveDrawingBuffer: false,
      },
    });

    reglRef.current = regl;

    const draw = regl({
      vert: `
        precision mediump float;
        attribute vec2 position;
        varying vec2 vUv;
        void main() {
          vUv = 0.5 * (position + 1.0);
          gl_Position = vec4(position, 0.0, 1.0);
        }
      `,
      frag: `
        precision mediump float;
        varying vec2 vUv;
        uniform sampler2D tex;
        uniform sampler2D mask;
        void main() {
          vec4 c = texture2D(tex, vUv);
          float m = texture2D(mask, vUv).r;
          gl_FragColor = vec4(mix(c.rgb, 1.0 - c.rgb, m), 1.0);
        }
      `,
      attributes: {
        position: [-1, -1, 3, -1, -1, 3],
      },
      uniforms: {
        tex: regl.prop<{ tex: Texture2D; mask: Texture2D }, 'tex'>('tex'),
        mask: regl.prop<{ tex: Texture2D; mask: Texture2D }, 'mask'>('mask'),
      },
      count: 3,
      primitive: 'triangles',
    });

    drawRef.current = (props) => draw(props);

    maskTexRef.current = regl.texture({
      width: MAX_COLS,
      height: MAX_ROWS,
      data: new Uint8Array(MAX_COLS * MAX_ROWS),
      format: 'luminance',
      type: 'uint8',
      min: 'nearest',
      mag: 'nearest',
      wrapS: 'clamp',
      wrapT: 'clamp',
    });

    // Animate the highlight: redraw when a pill's flash phase flips or its
    // fade crosses a quantization step. Data redraws happen via drawScene()
    // on flush/zoom regardless.
    let lastSig = '';
    const animate = () => {
      const now = Date.now();
      let sig = '';
      for (const p of activeMapRef.current.values()) {
        const level = Math.round(inversionStrength(p, now) * FADE_LEVELS);
        sig += (columnFlashOn(p, now) ? 'P' : 'p') + level + ',';
      }
      if (sig !== lastSig) {
        lastSig = sig;
        drawScene();
      }
      rafRef.current = requestAnimationFrame(animate);
    };
    rafRef.current = requestAnimationFrame(animate);

    const resize = () => {
      const wrap = wrapRef.current;
      if (!wrap) return;
      const rect = wrap.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;

      const cssW = Math.max(300, Math.floor(rect.width));
      const cssH = Math.max(240, Math.floor(rect.height));

      canvas.style.width = `${cssW}px`;
      canvas.style.height = `${cssH}px`;
      canvas.width = Math.floor(cssW * dpr);
      canvas.height = Math.floor(cssH * dpr);

      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      (regl as any)._gl.viewport(0, 0, canvas.width, canvas.height);
    };

    resize();
    const ro = new ResizeObserver(resize);
    if (wrapRef.current) ro.observe(wrapRef.current);

    return () => {
      ro.disconnect();
      cancelAnimationFrame(rafRef.current);
      try {
        regl.destroy();
      } catch {
        // ignore
      }
      reglRef.current = null;
      texRef.current = null;
      maskTexRef.current = null;
      drawRef.current = null;
    };
    // drawScene reads only refs; this effect intentionally runs once.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  function uploadAndDrawFull() {
    const regl = reglRef.current;
    const draw = drawRef.current;
    const rgba = rgbaRingRef.current;
    if (!regl || !draw || !rgba) return;

    const disp = new Uint8Array(rgba.length);

    const head = rowHeadRef.current;
    const filled = rowsFilledRef.current;

    if (filled < MAX_ROWS) {
      const emptyRows = MAX_ROWS - filled;
      disp.fill(12);
      for (let i = 3; i < disp.length; i += 4) disp[i] = 255;

      for (let r = 0; r < filled; r++) {
        const srcOff = r * MAX_COLS * 4;
        const dstOff = (emptyRows + r) * MAX_COLS * 4;
        disp.set(rgba.subarray(srcOff, srcOff + MAX_COLS * 4), dstOff);
      }
    } else {
      let dstRow = 0;
      for (let r = head; r < MAX_ROWS; r++, dstRow++) {
        const srcOff = r * MAX_COLS * 4;
        const dstOff = dstRow * MAX_COLS * 4;
        disp.set(rgba.subarray(srcOff, srcOff + MAX_COLS * 4), dstOff);
      }
      for (let r = 0; r < head; r++, dstRow++) {
        const srcOff = r * MAX_COLS * 4;
        const dstOff = dstRow * MAX_COLS * 4;
        disp.set(rgba.subarray(srcOff, srcOff + MAX_COLS * 4), dstOff);
      }
    }

    let tex = texRef.current;
    if (!tex) {
      tex = regl.texture({
        width: MAX_COLS,
        height: MAX_ROWS,
        data: disp,
        format: 'rgba',
        type: 'uint8',
        min: 'nearest',
        mag: 'nearest',
        wrapS: 'clamp',
        wrapT: 'clamp',
      });
      texRef.current = tex;
    } else {
      tex({
        width: MAX_COLS,
        height: MAX_ROWS,
        data: disp,
        format: 'rgba',
        type: 'uint8',
      });
    }

    drawScene();
  }

  /**
   * Is the pill's column-wide flash pulse currently on? The on-share of each
   * cycle starts at 50% and shrinks to zero over FLASH_SETTLE_MS, so the
   * column flash gradually fades out; the active cells stay inverted on their
   * own regardless.
   */
  function columnFlashOn(p: ActiveFreq, now: number): boolean {
    const t = Math.max(0, now - p.flashStartMs);
    const onFrac = 0.5 * Math.max(0, 1 - t / FLASH_SETTLE_MS);
    const phase = (t % FLASH_PERIOD_MS) / FLASH_PERIOD_MS;
    return phase < onFrac;
  }

  /**
   * How strongly the pill's active cells are inverted right now (0..1). Full
   * strength while the carrier is live (with a grace period spanning bucket
   * flushes), then a smooth fade to zero across the pill's remaining TTL —
   * and it bounces back to full the moment the frequency is active again.
   */
  function inversionStrength(p: ActiveFreq, now: number): number {
    const age = Math.max(0, now - p.lastActiveLocalMs - FADE_GRACE_MS);
    const t = clamp(1 - age / (ACTIVE_TTL_MS - FADE_GRACE_MS), 0, 1);
    return t * t * (3 - 2 * t); // smoothstep: eases out of full strength, eases into zero
  }

  /**
   * Invert mask for active frequencies, one cell per display col × row.
   * Cells where the pill's frequency was detection-active are always
   * inverted. While the pill's column flash pulses on, the whole column
   * inverts too — and the active cells, inverting the inversion, flip back to
   * normal — an XOR of the two layers, so active cells always read opposite
   * to the rest of their column. Rows are laid out exactly like the
   * de-rotated display texture.
   */
  function computeMask(): Uint8Array {
    let mask = maskScratchRef.current;
    if (!mask) {
      mask = new Uint8Array(MAX_COLS * MAX_ROWS);
      maskScratchRef.current = mask;
    }
    mask.fill(0);

    const bits = activeBitsRef.current;
    if (!bits) return mask;

    const v = viewRef.current;
    const span = (v.end - v.start) / MAX_COLS;
    const now = Date.now();
    const filled = rowsFilledRef.current;
    const head = rowHeadRef.current;
    const rows = Math.min(filled, MAX_ROWS);
    const activeAtDst = new Uint8Array(MAX_ROWS);
    const filt = filterRef.current;
    const stats = dutyStatsRef.current;

    for (const p of activeMapRef.current.values()) {
      const bin = p.key;
      if (bin < v.start || bin >= v.end) continue;
      // σ-filter: hide constantly-broadcasting frequencies when enabled
      if (filt.on && stats && p.duty >= stats.mean + filt.k * stats.sd) continue;

      const c0 = clamp(Math.floor((bin - v.start) / span), 0, MAX_COLS - 1);
      const c1 = clamp(Math.ceil((bin + 1 - v.start) / span), c0 + 1, MAX_COLS);

      // The detection peak drifts a little between rows; accept activity within
      // the pill-match window, clamped to the pill's own band.
      const isVhf = bin < VHF_BINS;
      const b0 = Math.max(isVhf ? 0 : VHF_BINS, bin - PILL_MATCH_BINS);
      const b1 = Math.min(isVhf ? VHF_BINS - 1 : TOTAL_BINS - 1, bin + PILL_MATCH_BINS);

      // Which display rows had this frequency active (same ring -> display-row
      // mapping as uploadAndDrawFull)
      activeAtDst.fill(0);
      for (let r = 0; r < rows; r++) {
        const rowOff = r * BITS_PER_ROW;
        let on = false;
        for (let b = b0; b <= b1 && !on; b++) {
          if (bits[rowOff + (b >> 3)] & (1 << (b & 7))) on = true;
        }
        if (!on) continue;
        activeAtDst[filled < MAX_ROWS ? MAX_ROWS - filled + r : (r - head + MAX_ROWS) % MAX_ROWS] = 1;
      }

      // Inversion strength bounces: full while the carrier is live, fading
      // while it is quiet, refreshed on the next activity.
      const s = Math.round(inversionStrength(p, now) * 255);

      if (columnFlashOn(p, now)) {
        // Whole column inverted; active cells invert the inversion
        for (let dst = 0; dst < MAX_ROWS; dst++) {
          const val = activeAtDst[dst] ? 255 - s : 255;
          const o = dst * MAX_COLS;
          for (let c = c0; c < c1; c++) mask[o + c] = val;
        }
      } else if (s > 0) {
        // Column normal; just the active cells inverted at the current strength
        for (let dst = 0; dst < MAX_ROWS; dst++) {
          if (!activeAtDst[dst]) continue;
          const o = dst * MAX_COLS;
          for (let c = c0; c < c1; c++) mask[o + c] = s;
        }
      }
    }
    return mask;
  }

  /** Draw the waterfall texture with the current invert mask applied. */
  function drawScene() {
    const regl = reglRef.current;
    const draw = drawRef.current;
    const tex = texRef.current;
    const maskTex = maskTexRef.current;
    if (!regl || !draw || !tex || !maskTex) return;

    maskTex({
      width: MAX_COLS,
      height: MAX_ROWS,
      data: computeMask(),
      format: 'luminance',
      type: 'uint8',
    });

    regl.clear({ color: [0.07, 0.07, 0.07, 1] });
    draw({ tex, mask: maskTex });
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    (regl as any)._gl.flush();
  }

  /**
   * Average a full-resolution history row into display columns for the given
   * view. Each column covers width/MAX_COLS bins; zoomed in past native
   * resolution, adjacent columns repeat the same bin.
   */
  function computeColAvg(histRowOff: number, v: ViewRange) {
    const hist = binDbHistRef.current;
    const avg = new Float32Array(MAX_COLS);
    const valid = new Uint8Array(MAX_COLS);
    if (!hist) {
      avg.fill(NaN);
      return { avg, valid };
    }

    const span = (v.end - v.start) / MAX_COLS;
    for (let c = 0; c < MAX_COLS; c++) {
      const b0 = v.start + Math.floor(c * span);
      const b1 = Math.min(v.end, Math.max(b0 + 1, v.start + Math.floor((c + 1) * span)));
      let sum = 0;
      let n = 0;
      for (let i = b0; i < b1; i++) {
        const raw = hist[histRowOff + i];
        if (raw !== DB_SENTINEL) {
          sum += raw;
          n += 1;
        }
      }
      if (n) {
        avg[c] = sum / n / 10; // stored as dB*10
        valid[c] = 1;
      } else {
        avg[c] = NaN;
      }
    }
    return { avg, valid };
  }

  function colAvgToRowRGBA(avg: Float32Array, valid: Uint8Array): Uint8Array {
    const u8 = robustNormalizeDbToU8(avg, valid);
    const rowRGBA = new Uint8Array(MAX_COLS * 4);
    for (let c = 0; c < MAX_COLS; c++) {
      const o = c * 4;
      const lo = u8[c] * 4;
      rowRGBA[o] = LUT[lo];
      rowRGBA[o + 1] = LUT[lo + 1];
      rowRGBA[o + 2] = LUT[lo + 2];
      rowRGBA[o + 3] = 255;
    }
    return rowRGBA;
  }

  /** Re-render every stored row under the current view (called on zoom/pan). */
  function rebuildFromHistory() {
    const rgba = rgbaRingRef.current;
    const lastDbRow = lastDbRowRef.current;
    if (!rgba || !lastDbRow) return;

    const v = viewRef.current;
    const filled = rowsFilledRef.current;
    if (!filled) return;

    for (let r = 0; r < filled; r++) {
      const { avg, valid } = computeColAvg(r * TOTAL_BINS, v);
      rgba.set(colAvgToRowRGBA(avg, valid), r * MAX_COLS * 4);
    }

    const newest = (rowHeadRef.current - 1 + MAX_ROWS) % MAX_ROWS;
    lastDbRow.set(computeColAvg(newest * TOTAL_BINS, v).avg);

    uploadAndDrawFull();
    setUiTick((t) => t + 1);
  }

  /** Render the minimap: the newest MINI_ROWS history rows at full spectrum. */
  function drawMinimap() {
    const canvas = miniCanvasRef.current;
    const hist = binDbHistRef.current;
    if (!canvas || !hist) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const filled = rowsFilledRef.current;
    const head = rowHeadRef.current;
    const rows = Math.min(filled, MINI_ROWS);
    const fullV: ViewRange = { start: 0, end: TOTAL_BINS };

    const img = ctx.createImageData(MAX_COLS, MINI_ROWS);
    for (let i = 0; i < img.data.length; i += 4) {
      img.data[i] = 12;
      img.data[i + 1] = 12;
      img.data[i + 2] = 12;
      img.data[i + 3] = 255;
    }
    for (let i = 0; i < rows; i++) {
      const ringIdx = (head - 1 - i + MAX_ROWS) % MAX_ROWS; // i-th newest row
      const { avg, valid } = computeColAvg(ringIdx * TOTAL_BINS, fullV);
      img.data.set(colAvgToRowRGBA(avg, valid), (MINI_ROWS - 1 - i) * MAX_COLS * 4);
    }
    ctx.putImageData(img, 0, 0);
  }

  /** Display col -> frequency under the current view (tooltip). */
  function viewColToFreq(col: number): number {
    const v = viewRef.current;
    const span = (v.end - v.start) / MAX_COLS;
    const bin = clamp(Math.floor(v.start + (col + 0.5) * span), 0, TOTAL_BINS - 1);
    return binToFreq(bin);
  }

  function flushBucket(b: Bucket) {
    const rgba = rgbaRingRef.current;
    const lastDbRow = lastDbRowRef.current;
    if (!rgba || !lastDbRow) return;

    // Compute average dB per 5 kHz bin
    const binDb = new Float32Array(TOTAL_BINS);
    for (let i = 0; i < TOTAL_BINS; i++) {
      binDb[i] = b.countDb[i] ? b.sumDb[i] / b.countDb[i] : NaN;
    }

    // --------- Per-band noise floor ----------
    const vhfFloor = medianOfFinite(binDb, 0, VHF_BINS);
    const uhfFloor = medianOfFinite(binDb, VHF_BINS, TOTAL_BINS);
    floorsRef.current = { vhf: vhfFloor, uhf: uhfFloor };

    // --------- Detect sustained carriers above the noise floor ----------
    // Consecutive active bins are one signal; the detection lands on the peak
    // bin so pills carry the exact 5 kHz channel frequency.
    const nowMs = b.t0;
    const activeMap = activeMapRef.current;

    let clusterPeakBin = -1;
    let clusterPeakDb = -Infinity;
    let clusterFloor = NaN;

    const closeCluster = () => {
      if (clusterPeakBin < 0) return;

      // Match an existing pill near the peak — it can drift a bin or two
      // between buckets without becoming a "new" frequency. Adjacent bin
      // indices can straddle the VHF/UHF gap, so only match within the band.
      const peakIsVhf = clusterPeakBin < VHF_BINS;
      let pill: ActiveFreq | undefined;
      for (let k = clusterPeakBin - PILL_MATCH_BINS; k <= clusterPeakBin + PILL_MATCH_BINS; k++) {
        if (k < VHF_BINS !== peakIsVhf) continue;
        const p = activeMap.get(k);
        if (p && (!pill || p.lastChangedMs > pill.lastChangedMs)) pill = p;
      }

      if (pill) {
        // If the carrier lapsed longer than the continuity window, this is a
        // re-key: bump the count and restart the invert-flash.
        if (nowMs - pill.lastChangedMs > CONTINUITY_MS) {
          pill.count += 1;
          pill.flashStartMs = Date.now();
        }
        pill.db = clusterPeakDb;
        pill.deltaDb = clusterPeakDb - clusterFloor;
        pill.lastChangedMs = nowMs;
        pill.lastActiveLocalMs = Date.now(); // refresh the inversion fade
      } else {
        activeMap.set(clusterPeakBin, {
          key: clusterPeakBin,
          freqMHz: binToFreq(clusterPeakBin),
          db: clusterPeakDb,
          deltaDb: clusterPeakDb - clusterFloor,
          count: 1,
          firstSeenMs: nowMs,
          lastChangedMs: nowMs,
          flashStartMs: Date.now(),
          lastActiveLocalMs: Date.now(),
          duty: 0,
        });
      }

      clusterPeakBin = -1;
      clusterPeakDb = -Infinity;
      clusterFloor = NaN;
    };

    // Record which bins are active in this row — the invert highlight covers
    // only these cells, so quiet periods in a column keep their normal color.
    const bits = activeBitsRef.current;
    const bitsOff = rowHeadRef.current * BITS_PER_ROW;
    if (bits) bits.fill(0, bitsOff, bitsOff + BITS_PER_ROW);

    for (let i = 0; i < TOTAL_BINS; i++) {
      if (i === VHF_BINS) closeCluster(); // never merge across the band gap

      const floor = i < VHF_BINS ? vhfFloor : uhfFloor;
      const v = binDb[i];
      const isActive = Number.isFinite(v) && Number.isFinite(floor) && v >= floor + NOISE_MARGIN_DB;

      if (isActive) {
        if (bits) bits[bitsOff + (i >> 3)] |= 1 << (i & 7);
        if (clusterPeakBin < 0 || v > clusterPeakDb) {
          clusterPeakBin = i;
          clusterPeakDb = v;
          clusterFloor = floor;
        }
      } else {
        closeCluster();
      }
    }
    closeCluster();

    // Prune pills whose carrier has been gone longer than the TTL
    for (const [k, v] of activeMap.entries()) {
      if (nowMs - v.lastChangedMs > ACTIVE_TTL_MS) activeMap.delete(k);
    }

    // --------- Duty cycle + population stats for the σ-filter ----------
    // Duty = fraction of the most recent DUTY_WINDOW_ROWS rows (including the
    // one just recorded at head) where the pill's frequency was active.
    if (bits) {
      const head = rowHeadRef.current;
      const windowRows = Math.min(rowsFilledRef.current + 1, DUTY_WINDOW_ROWS, MAX_ROWS);
      const duties: number[] = [];

      for (const p of activeMap.values()) {
        const isVhf = p.key < VHF_BINS;
        const b0 = Math.max(isVhf ? 0 : VHF_BINS, p.key - PILL_MATCH_BINS);
        const b1 = Math.min(isVhf ? VHF_BINS - 1 : TOTAL_BINS - 1, p.key + PILL_MATCH_BINS);

        let activeRows = 0;
        for (let i = 0; i < windowRows; i++) {
          const rowOff = ((head - i + MAX_ROWS) % MAX_ROWS) * BITS_PER_ROW;
          for (let b = b0; b <= b1; b++) {
            if (bits[rowOff + (b >> 3)] & (1 << (b & 7))) {
              activeRows += 1;
              break;
            }
          }
        }
        p.duty = windowRows > 0 ? activeRows / windowRows : 0;
        duties.push(p.duty);
      }

      if (duties.length > 0) {
        const mean = duties.reduce((a, d) => a + d, 0) / duties.length;
        const sd = Math.sqrt(duties.reduce((a, d) => a + (d - mean) * (d - mean), 0) / duties.length);
        dutyStatsRef.current = { mean, sd };
      } else {
        dutyStatsRef.current = null;
      }
    }

    // Update list for render (sort by most recent)
    const nextList = Array.from(activeMap.values()).sort((a, b2) => b2.lastChangedMs - a.lastChangedMs);
    setActiveList(nextList);

    // --------- Store the row at full resolution, then render the view ----------
    const hist = binDbHistRef.current;
    if (!hist) return;

    const head = rowHeadRef.current;
    const histOff = head * TOTAL_BINS;
    for (let i = 0; i < TOTAL_BINS; i++) {
      const v = binDb[i];
      hist[histOff + i] = Number.isFinite(v) ? Math.round(clamp(v * 10, -32767, 32767)) : DB_SENTINEL;
    }

    const { avg, valid } = computeColAvg(histOff, viewRef.current);
    rgba.set(colAvgToRowRGBA(avg, valid), head * MAX_COLS * 4);

    rowHeadRef.current = (head + 1) % MAX_ROWS;
    rowsFilledRef.current = Math.min(MAX_ROWS, rowsFilledRef.current + 1);

    // Update tooltip dB source
    lastDbRow.set(avg);
    lastDbTimeRef.current = b.t0;

    uploadAndDrawFull();
    const vw = viewRef.current;
    if (vw.start !== 0 || vw.end !== TOTAL_BINS) drawMinimap();
    setUiTick((t) => t + 1);
  }

  // -------------------- WebSocket --------------------
  useEffect(() => {
    if (!WS_URL || !WS_URL.startsWith('ws')) {
      setError(
        `Bad WS URL. Set NEXT_PUBLIC_SCANNER_BASE_URL (http://host:8080). Got: "${BASE_HTTP || '(empty)'}"`
      );
      return;
    }

    setWsState('connecting');
    setError(null);

    const ws = new WebSocket(WS_URL);
    ws.binaryType = 'arraybuffer';

    ws.onopen = () => {
      setWsState('connected');
      setError(null);
    };

    ws.onerror = () => {
      setError('WebSocket error (see server logs and browser console).');
    };

    ws.onclose = () => {
      setWsState('disconnected');
    };

    ws.onmessage = (ev) => {
      try {
        const buf = ev.data as ArrayBuffer;
        const dv = new DataView(buf);

        // Header size: u32 + u64 + u16 + u16 + f32*3 = 4+8+2+2+12 = 28 bytes
        if (buf.byteLength < 28) return;

        let off = 0;
        const sweepId = dv.getUint32(off, true);
        off += 4;
        const tUs = dv.getBigUint64(off, true);
        off += 8;
        const cols = dv.getUint16(off, true);
        off += 2;
        off += 2; // rows

        const fStart = dv.getFloat32(off, true);
        off += 4;
        const fStep = dv.getFloat32(off, true);
        off += 4;
        const dbScale = dv.getFloat32(off, true);
        off += 4;

        const expectBytes = off + cols * 2; // int16
        if (expectBytes > buf.byteLength) return;

        // Reject: if frame step isn't roughly 0.005, this frontend assumes misaligned server
        if (Math.abs(fStep - STEP_MHZ) > 1e-3) return;

        const i16 = new Int16Array(buf, off, cols);

        lastFrameRef.current = {
          sweepId,
          tUs,
          cols,
          fStart,
          fStep,
          dbScale,
          bytes: buf.byteLength,
        };

        const tMs = Math.floor(Number(tUs) / 1000);

        let bucket = bucketRef.current;
        if (!bucket) {
          bucket = newBucket(tMs);
          bucketRef.current = bucket;
        }

        // rollover bucket
        if (tMs - bucket.t0 >= BUCKET_MS) {
          flushBucket(bucket);
          bucket = newBucket(tMs);
          bucketRef.current = bucket;
        }

        bucket.lastTsUs = tUs;

        // Map each bin onto compact 2-band grid; omit anything outside [130-174] and [400-480].
        // Accumulate at full 5 kHz resolution — display downsampling happens at flush.
        const step = fStep;
        for (let i = 0; i < cols; i++) {
          const f = fStart + i * step;

          if (!inBands(f)) continue;

          const compactBin = freqToCompactBin(f);
          if (compactBin < 0) continue;

          const db = i16[i] * dbScale;

          bucket.sumDb[compactBin] += db;
          if (bucket.countDb[compactBin] !== 0xffff) bucket.countDb[compactBin] += 1;
        }
      } catch (e) {
        setError(e instanceof Error ? e.message : 'WS parse error');
      }
    };

    return () => {
      try {
        ws.close();
      } catch {
        // ignore
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [WS_URL]);

  // -------------------- Hover tooltip (uses last flushed dB row) --------------------
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const onMove = (e: MouseEvent) => {
      const rect = canvas.getBoundingClientRect();

      // Drag = rubber-band selection; zooms to the selected range on release
      const sel = selRef.current;
      if (sel) {
        sel.lastClientX = e.clientX;
        const left = clamp(Math.min(sel.startClientX, e.clientX) - rect.left, 0, rect.width);
        const right = clamp(Math.max(sel.startClientX, e.clientX) - rect.left, 0, rect.width);
        setHover(null);
        setSelection({ left, width: right - left });
        return;
      }

      const x = e.clientX - rect.left;
      const col = clamp(Math.floor((x / rect.width) * MAX_COLS), 0, MAX_COLS - 1);
      const f = viewColToFreq(col);

      const lastDbRow = lastDbRowRef.current;
      const db = lastDbRow ? lastDbRow[col] : NaN;

      const tLabel = lastDbTimeRef.current ? new Date(lastDbTimeRef.current).toLocaleTimeString() : '(no data)';

      setHover({
        x: e.clientX,
        y: e.clientY,
        freqMHz: f,
        db,
        tLabel,
      });
    };

    const onLeave = () => setHover(null);

    // Wheel = zoom around the cursor frequency
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const frac = clamp((e.clientX - rect.left) / rect.width, 0, 1);
      setView((prev) => {
        const width = prev.end - prev.start;
        const factor = e.deltaY > 0 ? ZOOM_FACTOR : 1 / ZOOM_FACTOR;
        const newWidth = clamp(Math.round(width * factor), MIN_VIEW_BINS, TOTAL_BINS);
        if (newWidth === width) return prev;
        const anchor = prev.start + frac * width;
        const start = clamp(Math.round(anchor - frac * newWidth), 0, TOTAL_BINS - newWidth);
        return { start, end: start + newWidth };
      });
    };

    const onDown = (e: MouseEvent) => {
      if (e.button !== 0) return;
      e.preventDefault(); // no text selection while rubber-banding
      selRef.current = { startClientX: e.clientX, lastClientX: e.clientX };
    };
    const onUp = () => {
      const sel = selRef.current;
      if (!sel) return;
      selRef.current = null;
      setSelection(null);

      const rect = canvas.getBoundingClientRect();
      const x0 = clamp(Math.min(sel.startClientX, sel.lastClientX) - rect.left, 0, rect.width);
      const x1 = clamp(Math.max(sel.startClientX, sel.lastClientX) - rect.left, 0, rect.width);
      if (x1 - x0 < MIN_SELECT_PX) return; // a click, not a selection

      const v = viewRef.current;
      const width = v.end - v.start;
      let start = Math.floor(v.start + (x0 / rect.width) * width);
      let end = Math.ceil(v.start + (x1 / rect.width) * width);
      if (end - start < MIN_VIEW_BINS) {
        const center = (start + end) / 2;
        start = clamp(Math.round(center - MIN_VIEW_BINS / 2), 0, TOTAL_BINS - MIN_VIEW_BINS);
        end = start + MIN_VIEW_BINS;
      }
      setView({ start, end });
    };

    const onDblClick = () => setView({ start: 0, end: TOTAL_BINS });

    canvas.addEventListener('mousemove', onMove);
    canvas.addEventListener('mouseleave', onLeave);
    canvas.addEventListener('wheel', onWheel, { passive: false });
    canvas.addEventListener('mousedown', onDown);
    canvas.addEventListener('dblclick', onDblClick);
    window.addEventListener('mouseup', onUp);
    return () => {
      canvas.removeEventListener('mousemove', onMove);
      canvas.removeEventListener('mouseleave', onLeave);
      canvas.removeEventListener('wheel', onWheel);
      canvas.removeEventListener('mousedown', onDown);
      canvas.removeEventListener('dblclick', onDblClick);
      window.removeEventListener('mouseup', onUp);
    };
  }, [uiTick]);

  const viewLabel = useMemo(() => {
    if (view.start === 0 && view.end === TOTAL_BINS) {
      return 'full bands (130–174 + 400–480 MHz)';
    }
    const from = binToFreq(view.start);
    const to = binToFreq(view.end - 1);
    const crossesGap = view.start < VHF_BINS && view.end > VHF_BINS;
    return `${fmtFreq(from)}–${fmtFreq(to)} MHz${crossesGap ? ' (174–400 gap collapsed)' : ''}`;
  }, [view]);

  const statusLine = useMemo(() => {
    const lf = lastFrameRef.current;
    const filled = rowsFilledRef.current;

    const viewBins = view.end - view.start;
    const gridInfo =
      viewBins <= MAX_COLS
        ? `view: ${viewBins} of ${TOTAL_BINS} bins (native res)`
        : `view: ${viewBins} of ${TOTAL_BINS} bins → ${MAX_COLS} cols`;

    const base = `WS: ${wsState} • ${gridInfo} • rows: ${filled}/${MAX_ROWS} • bucket: ${(BUCKET_MS / 1000).toFixed(0)}s`;

    if (!lf) return base;

    return (
      base +
      ` • last: sweep ${lf.sweepId} • cols ${lf.cols} • fStart ${lf.fStart.toFixed(4)} MHz • fStep ${lf.fStep.toFixed(
        3
      )} • scale ${lf.dbScale.toFixed(2)} • bytes ${lf.bytes}`
    );
  }, [wsState, uiTick, view]);

  const nowForFade = lastDbTimeRef.current || Date.now();
  // activeTick is only used to re-render smoothly for fading; do not remove
  void activeTick;

  const isZoomed = view.start !== 0 || view.end !== TOTAL_BINS;

  const dutyStats = dutyStatsRef.current;
  const dutyThreshold = dutyStats ? dutyStats.mean + sigmaK * dutyStats.sd : null;
  const shownList = filterOn && dutyThreshold !== null ? activeList.filter((p) => p.duty < dutyThreshold) : activeList;

  function applyViewRange(e: React.FormEvent) {
    e.preventDefault();

    const fMin = Number.parseFloat(viewMinInput);
    const fMax = Number.parseFloat(viewMaxInput);
    if (!Number.isFinite(fMin) || !Number.isFinite(fMax) || fMin >= fMax) {
      setViewError('Enter a valid range: min < max, in MHz.');
      return;
    }

    let start = freqToClampedBin(fMin, false);
    let end = freqToClampedBin(fMax, true) + 1; // end is exclusive

    // Enforce the minimum zoom width by expanding around the range center
    if (end - start < MIN_VIEW_BINS) {
      const center = (start + end) / 2;
      start = clamp(Math.round(center - MIN_VIEW_BINS / 2), 0, TOTAL_BINS - MIN_VIEW_BINS);
      end = start + MIN_VIEW_BINS;
    }

    setViewError(null);
    setView({ start, end });
  }

  function resetView() {
    setViewError(null);
    setViewMinInput('');
    setViewMaxInput('');
    setView({ start: 0, end: TOTAL_BINS });
  }

  function pillStyle(item: ActiveFreq): React.CSSProperties {
    const age = Math.max(0, nowForFade - item.lastChangedMs);
    const t = clamp(1 - age / ACTIVE_TTL_MS, 0, 1); // 1 -> fresh (carrier live), 0 -> expired

    // Live carriers are green; the pill fades toward grey once transmission stops.
    const bg = `rgba(0, 150, 0, ${0.1 + 0.35 * t})`;

    return {
      display: 'inline-flex',
      alignItems: 'center',
      gap: 8,
      padding: '6px 10px',
      borderRadius: 999,
      border: '1px solid rgba(0,0,0,0.12)',
      background: bg,
      opacity: 0.35 + 0.65 * t,
      filter: `saturate(${0.25 + 0.75 * t})`,
      transition: 'opacity 200ms ease, background-color 200ms ease, filter 200ms ease',
      fontSize: 12,
      whiteSpace: 'nowrap',
    };
  }

  return (
    <div style={styles.page}>
      <header style={styles.header}>
        <div style={styles.headerRow}>
          <h1 style={styles.h1}>RF Waterfall (WS dB, 2-band)</h1>
          <div style={styles.meta}>{error ? <span style={{ color: 'crimson' }}>{error}</span> : statusLine}</div>
        </div>

        <div style={styles.note}>
          Display bands: <b>130.000–174.000 MHz</b> and <b>400.000–480.000 MHz</b> only. Other frequencies are ignored.
        </div>
        <div style={styles.note}>
          Tooltip shows <b>dB</b> averaged over the last flushed bucket row. Detection runs at full{' '}
          <b>5 kHz</b> resolution against each band&apos;s median noise floor.
        </div>
        <div style={styles.note}>
          WS URL: <code style={styles.code}>{WS_URL || '(unset)'}</code>
        </div>

        <div style={styles.activeBox} aria-label="Active Frequencies">
          <div
            style={styles.accordionHeader}
            onClick={() => setActiveOpen((o) => !o)}
            role="button"
            aria-expanded={activeOpen}
            title={activeOpen ? 'Collapse' : 'Expand'}
          >
            <div style={styles.activeTitle}>
              <span style={styles.accordionChevron}>{activeOpen ? '▾' : '▸'}</span> Active Frequencies
            </div>
            <div style={styles.activeMeta}>
              active: ≥{NOISE_MARGIN_DB.toFixed(0)} dB above floor • floor:{' '}
              {floorsRef.current
                ? `VHF ${fmtDb(floorsRef.current.vhf)} / UHF ${fmtDb(floorsRef.current.uhf)} dB`
                : '—'}{' '}
              • ttl: {(ACTIVE_TTL_MS / 1000).toFixed(0)}s • showing: {shownList.length}
              {filterOn ? ` / ${activeList.length}` : ''}
            </div>
          </div>

          {activeOpen && (
          <>
          <div style={styles.filterRow}>
            <button
              type="button"
              onClick={() => setFilterOn((o) => !o)}
              style={{ ...styles.rangeButton, ...(filterOn ? styles.filterButtonOn : null) }}
              aria-pressed={filterOn}
              title="Hide frequencies broadcasting continuously or near-continuously"
            >
              Hide constant signals
            </button>
            <label style={styles.filterLabel}>
              σ ×
              <input
                value={sigmaInput}
                onChange={(e) => setSigmaInput(e.target.value)}
                inputMode="decimal"
                style={{ ...styles.rangeInput, width: 56 }}
                aria-label="Standard deviation multiplier"
              />
            </label>
            <span style={styles.filterStats}>
              {dutyStats
                ? `duty over last ${Math.round((DUTY_WINDOW_ROWS * BUCKET_MS) / 60000)} min: μ ${(
                    dutyStats.mean * 100
                  ).toFixed(0)}% • σ ${(dutyStats.sd * 100).toFixed(0)}%${
                    filterOn && dutyThreshold !== null
                      ? ` • hiding duty ≥ ${(clamp(dutyThreshold, 0, 1) * 100).toFixed(0)}%`
                      : ''
                  }`
                : 'no duty stats yet'}
            </span>
          </div>

          <div style={styles.pillWrap}>
            {shownList.length === 0 ? (
              <div style={styles.activeEmpty}>
                {filterOn && activeList.length > 0
                  ? 'Only constant broadcasters right now — all hidden by the σ filter.'
                  : 'No recent power changes.'}
              </div>
            ) : (
              shownList.map((a) => (
                <div
                  key={a.key}
                  style={pillStyle(a)}
                  title={`count=${a.count} • last change: ${new Date(a.lastChangedMs).toLocaleTimeString()}`}
                >
                  <span style={styles.pillCount} aria-label="Activation count">
                    {a.count}
                  </span>
                  <span style={{ fontWeight: 700 }}>{fmtFreq(a.freqMHz)} MHz</span>
                  <span style={{ opacity: 0.9 }}>dB {fmtDb(a.db)}</span>
                  <span style={{ opacity: 0.9 }}>{fmtDelta(a.deltaDb)} over floor</span>
                  <span style={{ opacity: 0.9 }}>duty {(a.duty * 100).toFixed(0)}%</span>
                </div>
              ))
            )}
          </div>
          </>
          )}
        </div>

        <div style={styles.activeBox} aria-label="View and zoom">
          <div style={styles.activeBoxHeader}>
            <div style={styles.activeTitle}>View / Zoom</div>
            <div style={styles.activeMeta}>
              showing: {viewLabel} • drag to select a zoom area • scroll to zoom at cursor • double-click or click the
              minimap to reset
            </div>
          </div>

          <form onSubmit={applyViewRange} style={styles.rangeForm}>
            <input
              value={viewMinInput}
              onChange={(e) => setViewMinInput(e.target.value)}
              placeholder="From (MHz)"
              inputMode="decimal"
              style={styles.rangeInput}
              aria-label="View range start in MHz"
            />
            <input
              value={viewMaxInput}
              onChange={(e) => setViewMaxInput(e.target.value)}
              placeholder="To (MHz)"
              inputMode="decimal"
              style={styles.rangeInput}
              aria-label="View range end in MHz"
            />
            <button type="submit" style={styles.rangeButton}>
              Apply
            </button>
            <button type="button" onClick={resetView} style={styles.rangeButton}>
              Reset
            </button>
            {viewError && <span style={styles.rangeError}>{viewError}</span>}
          </form>
        </div>
      </header>

      <div ref={wrapRef} style={styles.canvasWrap}>
        <canvas ref={canvasRef} style={styles.canvas} />

        {selection && selection.width > 0 && (
          <div style={{ ...styles.selectionOverlay, left: selection.left, width: selection.width }} />
        )}
      </div>

      {isZoomed && (
        <div
          style={styles.minimapWrap}
          onClick={resetView}
          role="button"
          aria-label="Full spectrum minimap — click to return to full view"
          title="Full spectrum — click to return"
        >
          <canvas ref={miniCanvasRef} width={MAX_COLS} height={MINI_ROWS} style={styles.minimapCanvas} />
          <div
            style={{
              ...styles.minimapViewport,
              left: `${(view.start / TOTAL_BINS) * 100}%`,
              width: `${((view.end - view.start) / TOTAL_BINS) * 100}%`,
            }}
          />
          <div style={styles.minimapLabel}>full spectrum — click to return</div>
        </div>
      )}

      {hover && (
        <div style={{ ...styles.hoverCard, left: hover.x + 12, top: hover.y + 12 }}>
          <div style={{ fontWeight: 700, marginBottom: 6 }}>{fmtFreq(hover.freqMHz)} MHz</div>
          <div>bucket: {hover.tLabel}</div>
          <div>dB: {fmtDb(hover.db)}</div>
        </div>
      )}
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  page: {
    height: '100vh',
    display: 'flex',
    flexDirection: 'column',
    background: '#fff',
    color: '#000',
  },
  header: {
    padding: '10px 14px',
    borderBottom: '1px solid #ddd',
    background: '#fff',
  },
  headerRow: {
    display: 'flex',
    gap: 12,
    alignItems: 'baseline',
    flexWrap: 'wrap',
    marginBottom: 6,
  },
  h1: {
    margin: 0,
    fontSize: 18,
    color: '#000',
    fontWeight: 600,
  },
  meta: {
    fontSize: 12,
    color: '#333',
  },
  note: {
    fontSize: 12,
    color: '#444',
    marginTop: 4,
  },
  code: {
    padding: '1px 6px',
    border: '1px solid #ddd',
    borderRadius: 6,
    background: '#fafafa',
  },
  activeBox: {
    marginTop: 10,
    padding: '10px 12px',
    border: '1px solid #ddd',
    borderRadius: 12,
    background: '#fff',
  },
  activeBoxHeader: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'baseline',
    gap: 12,
    flexWrap: 'wrap',
    marginBottom: 8,
  },
  accordionHeader: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'baseline',
    gap: 12,
    flexWrap: 'wrap',
    cursor: 'pointer',
    userSelect: 'none',
  },
  accordionChevron: {
    display: 'inline-block',
    width: 14,
    color: '#555',
    fontSize: 11,
  },
  activeTitle: {
    fontSize: 13,
    fontWeight: 700,
    color: '#111',
  },
  activeMeta: {
    fontSize: 12,
    color: '#555',
  },
  pillWrap: {
    display: 'flex',
    flexWrap: 'wrap',
    gap: 8,
    maxHeight: 110,
    overflow: 'auto',
    paddingBottom: 2,
    marginTop: 8,
  },
  activeEmpty: {
    fontSize: 12,
    color: '#666',
    padding: '4px 2px',
  },
  rangeForm: {
    display: 'flex',
    alignItems: 'center',
    gap: 8,
    flexWrap: 'wrap',
  },
  rangeInput: {
    width: 120,
    padding: '5px 8px',
    border: '1px solid #ccc',
    borderRadius: 8,
    fontSize: 12,
    background: '#fff',
    color: '#000',
  },
  rangeButton: {
    padding: '5px 14px',
    border: '1px solid #2850c8',
    borderRadius: 8,
    background: 'rgba(40, 80, 200, 0.08)',
    color: '#2850c8',
    fontSize: 12,
    fontWeight: 700,
    cursor: 'pointer',
  },
  rangeError: {
    fontSize: 12,
    color: 'crimson',
  },
  filterRow: {
    display: 'flex',
    alignItems: 'center',
    gap: 10,
    flexWrap: 'wrap',
    marginTop: 8,
  },
  filterButtonOn: {
    background: '#2850c8',
    color: '#fff',
  },
  filterLabel: {
    display: 'inline-flex',
    alignItems: 'center',
    gap: 6,
    fontSize: 12,
    color: '#333',
  },
  filterStats: {
    fontSize: 12,
    color: '#555',
  },
  pillCount: {
    minWidth: 22,
    height: 18,
    padding: '0 6px',
    display: 'inline-flex',
    alignItems: 'center',
    justifyContent: 'center',
    borderRadius: 999,
    background: 'rgba(0,0,0,0.12)',
    color: '#111',
    fontWeight: 700,
    fontSize: 11,
    lineHeight: '18px',
  },
  canvasWrap: {
    flex: 1,
    minHeight: 0,
    background: '#111',
    position: 'relative',
  },
  canvas: {
    width: '100%',
    height: '100%',
    display: 'block',
    cursor: 'crosshair',
  },
  selectionOverlay: {
    position: 'absolute',
    top: 0,
    bottom: 0,
    background: 'rgba(40, 80, 200, 0.25)',
    border: '1px solid rgba(120, 160, 255, 0.9)',
    pointerEvents: 'none',
  },
  minimapWrap: {
    position: 'relative',
    flex: '0 0 auto',
    height: 72,
    borderTop: '1px solid #333',
    overflow: 'hidden',
    cursor: 'pointer',
    background: '#0c0c0c',
  },
  minimapCanvas: {
    position: 'absolute',
    inset: 0,
    width: '100%',
    height: '100%',
  },
  minimapViewport: {
    position: 'absolute',
    top: 0,
    bottom: 0,
    border: '2px solid rgba(120, 160, 255, 0.95)',
    background: 'rgba(120, 160, 255, 0.12)',
    pointerEvents: 'none',
  },
  minimapLabel: {
    position: 'absolute',
    right: 6,
    bottom: 4,
    fontSize: 10,
    color: 'rgba(255,255,255,0.75)',
    textShadow: '0 1px 2px rgba(0,0,0,0.8)',
    pointerEvents: 'none',
  },
  hoverCard: {
    position: 'fixed',
    zIndex: 9999,
    background: 'rgba(255,255,255,0.96)',
    border: '1px solid #ccc',
    borderRadius: 8,
    padding: '10px 12px',
    fontSize: 12,
    color: '#000',
    pointerEvents: 'none',
    boxShadow: '0 8px 20px rgba(0,0,0,0.12)',
    maxWidth: 360,
  },
};
