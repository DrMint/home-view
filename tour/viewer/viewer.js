// Minimal equirectangular 360 viewer.
//
// - WebGL2, one full-screen triangle; every pixel is ray-cast into the
//   equirectangular image, so there is no sphere mesh and no seam.
// - General Panini projection whose strength rises with the field of view,
//   to remove the "tunnel" stretching of rectilinear views when zoomed out.
// - The zoom is defined on the vertical axis (vfov), so a phone in portrait and
//   a wide monitor show the same "zoom"; limits are recomputed per aspect ratio.
// - Street View-like navigation: double-click / double-tap anywhere and the
//   viewer moves to the linked panorama whose yaw is closest to that direction.
//
// Conventions (same as Pannellum, so yaws carry over): yaw 0 is the centre of
// the image, yaw grows to the right, pitch grows upwards, all in degrees.

const DEG = Math.PI / 180;
const MIN_HIT_PX = 26;   // smallest radius (CSS px) of a link circle's hit area
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const lerp = (a, b, t) => a + (b - a) * t;
const smoothstep = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
const wrapDeg = a => ((((a + 180) % 360) + 360) % 360) - 180;
const easeInOut = t => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);

const DEFAULTS = {
  view: { yaw: 0, pitch: 0, vfov: 75 },
  limits: {
    minVfov: 40,        // most zoomed in (vertical degrees)
    maxVfov: 100,       // most zoomed out (vertical degrees)
    maxHfov: 160,       // the horizontal field of view never exceeds this
    minPitch: -90,
    maxPitch: 90,
  },
  projection: {
    // Projection strength d (0 = rectilinear, 1 = full Panini / stereographic)
    // ramps from 0 to `strength` while the would-be rectilinear horizontal FOV
    // goes from `fovStart` to `fovEnd` degrees.
    fovStart: 90,
    fovEnd: 140,
    strength: 1,
    // Shape s: Panini (cylinder, keeps verticals straight) at the horizon,
    // stereographic (sphere, rotationally symmetric) when looking straight up
    // or down. s ramps 0 -> 1 while |pitch| goes from stereoStart to stereoEnd.
    stereoStart: 0,
    stereoEnd: 90,
  },
  compass: {
    show: true,
    // Compass bearing (degrees clockwise from north) of the centre of the
    // first scene's panorama, as Pannellum's northOffset. Other scenes are
    // corrected by their camera heading relative to the first scene.
    northOffset: 0,
    width: 240,         // CSS px at overlay scale 1
  },
  overlay: {
    scale: 1,           // size multiplier for compass, zoom gauge and button
    zoom: true,         // camcorder-style zoom gauge, top right
    fullscreen: true,   // fullscreen toggle, far top right (if supported)
    motion: true,       // look around by turning the device, top left (if supported)
  },
  vignette: {
    // Darkening by angle away from the view direction, so it only shows when
    // zoomed out far enough for those angles to be on screen.
    strength: 0.55,     // 0 = off, 1 = black at `end`
    start: 45,          // degrees off-axis where darkening begins
    end: 100,           // degrees off-axis where it reaches full strength
    // Bright areas are spared: the darkening is reduced by up to
    // highlightProtect as the blurred brightness (0-1) goes from
    // highlightStart to highlightEnd.
    highlightProtect: 0.85,
    highlightStart: 0.5,
    highlightEnd: 0.9,
    highlightBlur: 32,  // size of the brightness blur (32 ~ 5 mip levels)
  },
  navigation: {
    tolerance: 35,       // max yaw distance (deg) between a click and a link
    sameDirection: 10,   // links this close in yaw (deg) count as lined up;
                         // a double-click picks the nearest of them
    duration: 800,       // transition length (ms)
    zoom: 1.6,           // how much the view "flies" forward during a transition,
                         // for a link at referenceDistance (or with no distance)
    referenceDistance: 2, // link distance (scene units, e.g. metres) that gets `zoom`
    maxZoom: 4,          // cap for very distant links
    markers: true,       // draw a circle on the floor where each link leads
    markerPitch: -35,    // marker pitch (deg) for links without position data
    floorHeight: 0,      // floor z under cameras with no `floor` of their own
    zoomSmoothing: 90,   // wheel zoom easing time constant (ms); 0 = instant
  },
};

// ---------------------------------------------------------------------------
// Projection math (mirrors the shader)

// One family covers every projection used here. Rays from the panorama centre
// hit a surface, which is then seen by an eye placed `d` behind the centre
// (eye at z = -d, image plane scaled so the centre has unit magnification):
//
//   surface   s ln|v| + (1 - s) ln sqrt(x² + z²) = 0
//     s = 0 : the vertical cylinder x² + z² = 1  -> general Panini
//     s = 1 : the unit sphere                    -> general perspective
//                                                   (d = 1: stereographic)
//   d = 0 gives the rectilinear projection whatever s is.
//
// Every member keeps lines through the view centre straight, has scale 1 at
// the centre and shows the same horizontal FOV (the horizon row lies on both
// the cylinder and the sphere), so s can change with pitch without the zoom
// or the horizontal limits moving.

// Image plane (x, y) -> camera-space point on the surface (x right, y up, z fwd).
function projInverse(x, y, d, s) {
  // Points on the eye ray: v(t) = (t x, t y, t (d + 1) - d).
  const e = d + 1, B = -2 * d * e, C = d * d - 1;
  const root = A => (-B + Math.sqrt(B * B - 4 * A * C)) / (2 * A);
  const tS = root(x * x + y * y + e * e);   // hits the sphere
  const tC = root(x * x + e * e);           // hits the cylinder
  let t;
  if (s >= 1) t = tS;
  else if (s <= 0) t = tC;
  else {
    // The blended surface lies between the two: g(tS) <= 0 <= g(tC).
    let lo = tS, hi = tC;
    for (let i = 0; i < 30; i++) {
      t = (lo + hi) / 2;
      const z = t * e - d;
      const g = s * Math.log(t * t * (x * x + y * y) + z * z) +
        (1 - s) * Math.log(Math.max(1e-12, t * t * x * x + z * z));
      if (g < 0) lo = t; else hi = t;
    }
  }
  return [t * x, t * y, t * e - d];
}

// Camera-space ray -> image plane, or null when it cannot be shown.
function projForward(X, Y, Z, d, s) {
  const len = Math.hypot(X, Y, Z);
  const r = Math.hypot(X, Z) / len;
  if (s < 1 && r < 1e-6) return null;
  const k = Math.pow(r, s - 1) / len;       // scale the unit ray onto the surface
  const z = Z * k;
  if (d + z < 1e-4) return null;
  const m = (d + 1) / (d + z);
  return [m * X * k, m * Y * k];
}

// Rotation camera -> world for a given yaw / pitch (radians). Column-major.
function rotationMatrix(yaw, pitch) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  // R = Ry(yaw) * Rx(pitch)
  return [
    cy, 0, -sy,                       // column 0: camera right
    -sy * sp, cp, -cy * sp,           // column 1: camera up
    sy * cp, sp, cy * cp,             // column 2: camera forward
  ];
}
const mulMat = (m, v) => [
  m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
  m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
  m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
];
const mulMatT = (m, v) => [
  m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
  m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
  m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
];
const dirFromYawPitch = (yaw, pitch) => [
  Math.cos(pitch) * Math.sin(yaw),
  Math.sin(pitch),
  Math.cos(pitch) * Math.cos(yaw),
];

/**
 * The view the device's camera has, from a deviceorientation event.
 *
 * alpha/beta/gamma follow the W3C spec (intrinsic Z-X'-Y'' rotation of the
 * device frame: x right, y up the screen, z out of the screen, relative to
 * east-north-up). The camera looks out of the back, along -z, and the top
 * of the picture is whichever device edge is the screen's top
 * (`screenAngle`, from screen.orientation.angle).
 *
 * Returns heading (degrees clockwise, relative to whatever alpha 0 is),
 * pitch, and roll (degrees the screen is turned counter-clockwise from
 * level, which the picture must undo). Straight up or down, heading and roll
 * describe the same motion; there the heading comes from the screen's top
 * edge (roll then comes out near 0), so neither jitters.
 */
export function deviceView(alpha, beta, gamma, screenAngle = 0) {
  const a = alpha * DEG, b = beta * DEG, g = gamma * DEG;
  const ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b);
  const cg = Math.cos(g), sg = Math.sin(g);
  // Rotation device -> world (rows).
  const R = [
    [ca * cg - sa * sb * sg, -cb * sa, ca * sg + cg * sa * sb],
    [cg * sa + ca * sb * sg, ca * cb, sa * sg - ca * cg * sb],
    [-cb * sg, sb, cb * cg],
  ];
  const apply = v => R.map(r => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
  const t = screenAngle * DEG;
  const f = apply([0, 0, -1]);                          // view direction
  const up = apply([Math.sin(t), Math.cos(t), 0]);      // top of the picture
  const right = apply([Math.cos(t), -Math.sin(t), 0]);  // right of the picture

  const pitch = Math.asin(clamp(f[2], -1, 1)) / DEG;
  // Near vertical, hand heading over to the screen's top edge (pointing
  // ahead when looking down, behind when looking up) and drop roll.
  const w = smoothstep(70, 88, Math.abs(pitch));
  const sign = f[2] < 0 ? 1 : -1;
  const headF = Math.atan2(f[0], f[1]) / DEG;
  const headU = Math.atan2(sign * up[0], sign * up[1]) / DEG;
  const heading = headF + w * wrapDeg(headU - headF);

  // Roll: the picture's right edge against the unrolled right and up of
  // the view (heading, pitch). Measuring it against the blended heading
  // makes roll absorb the blend, and it reaches 0 by itself at the poles.
  const h = heading * DEG, p = pitch * DEG;
  const r0 = [Math.cos(h), -Math.sin(h), 0];
  const u0 = [-Math.sin(p) * Math.sin(h), -Math.sin(p) * Math.cos(h), Math.cos(p)];
  const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  const roll = Math.atan2(dot(right, u0), dot(right, r0)) / DEG;
  return { heading, pitch, roll };
}

// ---------------------------------------------------------------------------
// Image formats

// A scene's panorama is a URL or a list of URLs in order of preference
// (e.g. ["x.jxl", "x.jpg"]). Formats not every browser decodes are probed
// once with a tiny embedded sample, so an unsupported file is never
// downloaded; anything else is assumed to work, with a fallback on error.
const FORMAT_PROBES = {
  jxl: 'data:image/jxl;base64,/woAEBAJCAABACgASxiLFcJJQU5/AA==',
  avif: 'data:image/avif;base64,AAAAIGZ0eXBhdmlmAAAAAGF2aWZtaWYxbWlhZk1BMUEAAADrbWV0YQAAAAAAAAAhaGRscgAAAAAAAAAAcGljdAAAAAAAAAAAAAAAAAAAAAAOcGl0bQAAAAAAAQAAAB5pbG9jAAAAAEQAAAEAAQAAAAEAAAETAAAAJgAAAChpaW5mAAAAAAABAAAAGmluZmUCAAAAAAEAAGF2MDFDb2xvcgAAAABqaXBycAAAAEtpcGNvAAAAFGlzcGUAAAAAAAAAAQAAAAEAAAAQcGl4aQAAAAADCAgIAAAADGF2MUOBIAAAAAAAE2NvbHJuY2x4AAEADQAGgAAAABdpcG1hAAAAAAAAAAEAAQQBAoMEAAAALm1kYXQSAAoHOAAGkBDQaTIZGUJjBMPPPPNAAACQQMkcYUuNGtYQVLH7IA==',
  webp: 'data:image/webp;base64,UklGRiIAAABXRUJQVlA4IBYAAAAwAQCdASoBAAEADsD+JaQAA3AAAAAA',
};
const formatSupport = new Map();

function formatSupported(url) {
  const ext = /\.([a-z0-9]+)(?:[?#]|$)/i.exec(url)?.[1]?.toLowerCase();
  const probe = FORMAT_PROBES[ext];
  if (!probe) return Promise.resolve(true);
  if (!formatSupport.has(ext)) {
    formatSupport.set(ext, new Promise(resolve => {
      const img = new Image();
      img.onload = () => resolve(img.naturalWidth > 0);
      img.onerror = () => resolve(false);
      img.src = probe;
    }));
  }
  return formatSupport.get(ext);
}

const panoramaSources = scene => [].concat(scene.panorama ?? []);

// ---------------------------------------------------------------------------
// Shaders

const VERT = `#version 300 es
in vec2 aPos;
out vec2 vNdc;
void main() { vNdc = aPos; gl_Position = vec4(aPos, 0.0, 1.0); }`;

const FRAG = `#version 300 es
precision highp float;
in vec2 vNdc;
out vec4 outColor;
uniform sampler2D uTexA;
uniform sampler2D uTexB;
uniform float uMix;     // 0: only A, 1: only B
uniform vec2 uHalf;     // half extent of the Panini plane (x, y)
uniform float uD;       // projection strength (0 = rectilinear)
uniform float uS;       // projection shape (0 = Panini, 1 = stereographic)
uniform mat3 uRot;      // camera -> world, image A
uniform mat3 uRotB;     // camera -> world, image B
uniform vec2 uAnchor;   // transition zoom centre, in NDC
uniform vec2 uZoom;     // transition zoom factor for A and B
uniform vec2 uRoll;     // cos, sin of the screen's roll (picture turned back by it)
uniform vec3 uVignette; // strength, start angle, end angle (radians off-axis)
uniform vec4 uVigLight; // highlight protection, start, end luminance, blur
const float PI = 3.141592653589793;

// See projInverse() in viewer.js for the maths.
vec3 rayDir(float zoom) {
  vec2 q = (uAnchor + (vNdc - uAnchor) / zoom) * uHalf;
  // Screen -> level image plane: the screen is turned by the roll.
  vec2 p = vec2(uRoll.x * q.x - uRoll.y * q.y, uRoll.y * q.x + uRoll.x * q.y);
  float d = uD, s = uS, e = d + 1.0;
  float B = -2.0 * d * e, C = d * d - 1.0;
  float aS = dot(p, p) + e * e, aC = p.x * p.x + e * e;
  float tS = (-B + sqrt(B * B - 4.0 * aS * C)) / (2.0 * aS);
  float tC = (-B + sqrt(B * B - 4.0 * aC * C)) / (2.0 * aC);
  float t = s >= 1.0 ? tS : tC;
  if (s > 0.0 && s < 1.0) {
    float lo = tS, hi = tC;
    for (int i = 0; i < 16; i++) {
      t = 0.5 * (lo + hi);
      float z = t * e - d;
      float g = s * log(t * t * dot(p, p) + z * z) +
        (1.0 - s) * log(max(1e-12, t * t * p.x * p.x + z * z));
      if (g < 0.0) lo = t; else hi = t;
    }
    t = 0.5 * (lo + hi);
  }
  return normalize(vec3(t * p, t * e - d));   // camera space
}

// blur > 1 samples a smaller mip level (blur 32 ~ 5 levels down): a soft,
// local average of the image around that direction.
vec3 samplePano(sampler2D tex, vec3 dir, float blur) {
  float u = atan(dir.x, dir.z) / (2.0 * PI) + 0.5;
  float v = 0.5 - asin(clamp(dir.y, -1.0, 1.0)) / PI;
  // u jumps from 1 to 0 at the back seam; take derivatives from a copy that
  // is continuous there, otherwise the mip selection draws a visible line.
  float u2 = fract(u + 0.5);
  vec2 dA = vec2(dFdx(u), dFdy(u));
  vec2 dB = vec2(dFdx(u2), dFdy(u2));
  vec2 du = dot(dA, dA) <= dot(dB, dB) ? dA : dB;
  return textureGrad(tex, vec2(u, v),
    blur * vec2(du.x, dFdx(v)), blur * vec2(du.y, dFdy(v))).rgb;
}

void main() {
  vec3 rayA = rayDir(uZoom.x);
  vec3 dirA = uRot * rayA;
  vec3 col = samplePano(uTexA, dirA, 1.0);
  vec3 soft = samplePano(uTexA, dirA, uVigLight.w);
  if (uMix > 0.0) {
    vec3 dirB = uRotB * rayDir(uZoom.y);
    col = mix(col, samplePano(uTexB, dirB, 1.0), uMix);
    soft = mix(soft, samplePano(uTexB, dirB, uVigLight.w), uMix);
  }
  // Vignette by angle away from the view axis: invisible when zoomed in,
  // stronger as wider angles come on screen. Measured on the un-zoomed ray
  // so the transition's fly-in does not shrink it.
  vec3 rayV = uZoom.x == 1.0 ? rayA : rayDir(1.0);
  float off = acos(clamp(rayV.z, -1.0, 1.0));
  float vig = uVignette.x * smoothstep(uVignette.y, uVignette.z, off);
  // Bright areas (judged on the blurred image, so a lamp spares its whole
  // surroundings rather than single pixels) are barely darkened, as on a
  // camera where highlights stay clipped while the rest falls off.
  float lum = dot(soft, vec3(0.2126, 0.7152, 0.0722));
  vig *= 1.0 - uVigLight.x * smoothstep(uVigLight.y, uVigLight.z, lum);
  col *= 1.0 - vig;
  outColor = vec4(col, 1.0);
}`;

// ---------------------------------------------------------------------------

/**
 * Fetch a tour config, and the camera file it names in `cameras` (written by
 * render_tour.py). Values set on a scene in the tour file win. Links are the
 * camera file's line-of-sight links, plus the tour file's `links`, minus its
 * `noLinks`.
 */
export async function loadTour(url) {
  const fetchJson = async u => {
    const r = await fetch(u);
    if (!r.ok) throw new Error(`Could not load ${u} (${r.status})`);
    return r.json();
  };
  const tourUrl = new URL(url, location.href);
  const cfg = await fetchJson(tourUrl);
  if (typeof cfg.cameras === 'string') {
    const camFile = await fetchJson(new URL(cfg.cameras, tourUrl));
    for (const [id, scene] of Object.entries(cfg.scenes || {})) {
      if (camFile.scenes?.[id]) cfg.scenes[id] = { ...camFile.scenes[id], ...scene };
    }
    const key = e => [...(Array.isArray(e) ? e : e.between)].sort().join('\u0000');
    const removed = new Set((cfg.noLinks || []).map(key));
    const merged = new Map();
    // Manual entries come last so their extra settings (tolerance) win.
    for (const e of [...(camFile.links || []), ...(cfg.links || [])]) {
      if (!removed.has(key(e))) merged.set(key(e), e);
    }
    cfg.links = [...merged.values()];
  }
  return cfg;
}

/**
 * Turn the undirected `links` list into per-scene directed links.
 *
 * Positions are [x, y, z] in metres with z up; heading is the direction of a
 * panorama's centre in degrees counter-clockwise from +x. Yaw grows to the
 * right (clockwise from above), hence heading minus bearing.
 */
function buildLinks(scenes, links) {
  for (const s of Object.values(scenes)) s.links = [];
  for (const entry of links || []) {
    const { between, ...extra } = Array.isArray(entry) ? { between: entry } : entry;
    const [a, b] = between || [];
    const A = scenes[a], B = scenes[b];
    if (!A || !B) { console.warn(`Link ${a} <-> ${b}: unknown scene`); continue; }
    if (!A.position || !B.position) { console.warn(`Link ${a} <-> ${b}: missing position`); continue; }
    const dx = B.position[0] - A.position[0], dy = B.position[1] - A.position[1];
    const bearing = Math.atan2(dy, dx) / DEG;
    const distance = Math.hypot(dx, dy);
    A.links.push({ ...extra, scene: b, distance, yaw: wrapDeg((A.heading ?? 0) - bearing) });
    B.links.push({ ...extra, scene: a, distance, yaw: wrapDeg((B.heading ?? 0) - bearing - 180) });
  }
}

function mergeConfig(cfg) {
  const out = {};
  for (const key of Object.keys(DEFAULTS)) out[key] = { ...DEFAULTS[key], ...(cfg[key] || {}) };
  out.scenes = structuredClone(cfg.scenes || {});
  buildLinks(out.scenes, cfg.links);
  out.firstScene = cfg.firstScene || Object.keys(out.scenes)[0];
  return out;
}

export class PanoViewer {
  constructor(container, config, { debug = false } = {}) {
    this.container = container;
    this.cfg = mergeConfig(config);
    this.debug = debug;

    this.yaw = this.cfg.view.yaw;
    this.pitch = this.cfg.view.pitch;
    this.vfov = this.cfg.view.vfov;

    this.sceneId = null;
    this.texA = null;
    this.texB = null;
    this.transition = null;       // { start, link, anchor, sceneId }
    this.images = new Map();      // url -> Promise<HTMLImageElement>
    this.dirty = true;
    this.velocity = { yaw: 0, pitch: 0 };

    // Effects that the debug panel can switch off.
    this.effects = { vignette: true, projection: true };
    this.roll = 0;   // degrees the screen is turned; only motion control sets it

    this._buildDom();
    this._initGl();
    this._bindInput();
    this._resize();
    new ResizeObserver(() => this._resize()).observe(container);

    this.goTo(this.cfg.firstScene, { animate: false });
    this._loop = this._loop.bind(this);
    requestAnimationFrame(this._loop);
  }

  // ---- public API -------------------------------------------------------

  get scene() { return this.cfg.scenes[this.sceneId]; }

  /** Horizontal FOV actually displayed, in degrees. */
  get hfov() { return this._hfovFor(this.vfov, this.aspect); }

  setView({ yaw = this.yaw, pitch = this.pitch, vfov = this.vfov } = {}) {
    // A non-finite value would stick (every later step builds on it) and
    // break the whole picture, so it is ignored instead.
    if (Number.isFinite(yaw)) this.yaw = wrapDeg(yaw);
    if (Number.isFinite(pitch)) this.pitch = pitch;
    if (Number.isFinite(vfov)) this.vfov = vfov;
    this._clampView();
    this.dirty = true;
  }

  /** Move to a scene. The view direction and zoom are kept. */
  async goTo(sceneId, { animate = true, link = null } = {}) {
    const scene = this.cfg.scenes[sceneId];
    if (!scene) throw new Error(`Unknown scene "${sceneId}"`);
    if (this.transition || this.loadingScene) return;
    this.loadingScene = sceneId;
    let img;
    try {
      img = await this._loadPanorama(scene);
    } catch (e) {
      this.loadingScene = null;
      this._setStatus(`Could not load ${panoramaSources(scene).join(' or ')}`);
      throw e;
    }
    this.loadingScene = null;
    const tex = this._createTexture(img);

    if (!animate || !this.texA) {
      if (this.texA) this.gl.deleteTexture(this.texA);
      this.texA = tex;
      this._enterScene(sceneId);
      this._setStatus(null);
      return;
    }
    const yaw = link ? link.yaw : this.yaw;
    this.texB = tex;
    this.transition = {
      start: performance.now(),
      sceneId,
      anchor: this._anchorFor(yaw),
      zoom: this._transitionZoom(link),
      // Keep the same world direction if the two panoramas face differently.
      yawShift: (scene.heading ?? 0) - (this.scene.heading ?? 0),
    };
    this.markerLayer.classList.add('pv-hidden');
  }

  /** Navigate towards the direction under the given client coordinates. */
  navigateAt(clientX, clientY) {
    const dir = this._screenToYawPitch(clientX, clientY);
    if (!dir) return false;
    const link = this._linkForYaw(dir.yaw);
    if (!link) return false;
    this.goTo(link.scene, { link });
    return true;
  }

  // ---- DOM ---------------------------------------------------------------

  _buildDom() {
    const c = this.container;
    c.classList.add('pv-container');
    c.tabIndex = 0;
    this.canvas = document.createElement('canvas');
    this.canvas.className = 'pv-canvas';
    this.markerLayer = document.createElement('div');
    this.markerLayer.className = 'pv-markers';
    this.status = document.createElement('div');
    this.status.className = 'pv-status';
    this.status.textContent = 'Loading…';
    this.compass = document.createElement('canvas');
    this.compass.className = 'pv-compass';
    this.compass.hidden = !this.cfg.compass.show;

    // Top-right group: zoom gauge, then the fullscreen toggle.
    this.topRight = document.createElement('div');
    this.topRight.className = 'pv-topright';
    this.zoomGauge = document.createElement('canvas');
    this.zoomGauge.className = 'pv-zoom';
    this.zoomGauge.hidden = !this.cfg.overlay.zoom;
    this.topRight.append(this.zoomGauge);
    const fsTarget = this.container;
    const canFullscreen = !!(document.fullscreenEnabled || document.webkitFullscreenEnabled);
    if (this.cfg.overlay.fullscreen && canFullscreen) {
      const btn = document.createElement('button');
      btn.className = 'pv-fullscreen';
      btn.type = 'button';
      const icon = enter => `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${enter
        ? 'M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5'
        : 'M9 4v5H4M20 9h-5V4M15 20v-5h5M4 15h5v5'}" /></svg>`;
      const fsElement = () => document.fullscreenElement || document.webkitFullscreenElement;
      const update = () => {
        const on = fsElement() === fsTarget;
        btn.innerHTML = icon(!on);
        btn.title = btn.ariaLabel = on ? 'Exit fullscreen' : 'Fullscreen';
      };
      // Keep the button's clicks away from the viewer's drag / tap handling.
      for (const t of ['pointerdown', 'pointerup', 'dblclick']) {
        btn.addEventListener(t, e => e.stopPropagation());
      }
      btn.addEventListener('click', () => {
        btn.blur(); // so a later Space press walks instead of re-toggling
        if (fsElement()) (document.exitFullscreen || document.webkitExitFullscreen).call(document);
        else (fsTarget.requestFullscreen || fsTarget.webkitRequestFullscreen).call(fsTarget);
      });
      document.addEventListener('fullscreenchange', update);
      document.addEventListener('webkitfullscreenchange', update);
      update();
      this.topRight.append(btn);
    }
    // Top-left group: motion control, mirroring the fullscreen toggle.
    this.topLeft = document.createElement('div');
    this.topLeft.className = 'pv-topleft';
    if (this.cfg.overlay.motion) this._setupMotion();
    c.append(this.canvas, this.markerLayer, this.compass, this.topRight, this.topLeft, this.status);
    if (this.debug) {
      // Bottom-left panel: live view values, then effect toggles.
      const panel = document.createElement('div');
      panel.className = 'pv-debug';
      this.debugBox = document.createElement('pre');
      const toggles = document.createElement('div');
      toggles.className = 'pv-debug-toggles';
      const toggle = (key, label) => {
        const row = document.createElement('label');
        const box = document.createElement('input');
        box.type = 'checkbox';
        box.checked = this.effects[key];
        box.addEventListener('change', () => {
          this.effects[key] = box.checked;
          this._clampView();   // projection changes the zoom limits
          this.dirty = true;
        });
        row.append(box, ` ${label}`);
        toggles.append(row);
      };
      toggle('vignette', 'Vignette');
      toggle('projection', 'Dynamic projection');
      // Using the panel must not drag the view or count as a tap.
      for (const t of ['pointerdown', 'pointerup', 'dblclick', 'wheel']) {
        panel.addEventListener(t, e => e.stopPropagation());
      }
      panel.append(this.debugBox, toggles);
      c.append(panel);
    }
  }

  _setStatus(text) {
    this.status.textContent = text || '';
    this.status.classList.toggle('pv-hidden', !text);
  }

  _buildMarkers() {
    this.markerLayer.replaceChildren();
    this.markers = [];
    if (!this.cfg.navigation.markers) return;
    for (const link of this.scene.links || []) {
      const el = document.createElement('div');
      el.className = 'pv-marker';
      // The visible ring, plus an invisible, larger ellipse that takes the
      // pointer (resized in _placeMarkers so small circles stay easy to hit).
      el.innerHTML = '<svg viewBox="-24 -24 48 48">' +
        '<ellipse class="pv-hit" rx="22" ry="22" /><circle class="pv-ring" r="18" /></svg>';
      el._hit = el.querySelector('.pv-hit');
      el.title = this.cfg.scenes[link.scene]?.title || link.scene;
      el._link = link;
      // Nearer circles sit lower on screen and in front of farther ones.
      el.style.zIndex = String(Math.round(10000 - (link.distance ?? 0) * 100));
      this.markerLayer.append(el);
      this.markers.push(el);
    }
  }

  /**
   * Motion control: shows a toggle only where orientation data really
   * arrives (or, on iOS, where it can be asked for). While on, turning the
   * device turns the view; the view's current yaw is kept as the start.
   */
  _setupMotion() {
    if (!('DeviceOrientationEvent' in window) || !window.isSecureContext) return;
    const needsPermission = typeof DeviceOrientationEvent.requestPermission === 'function';
    const m = this.motion = { on: false, offset: 0, view: null, button: null };

    const onOrientation = e => {
      if (e.alpha == null || e.beta == null || e.gamma == null) return;
      const angle = screen.orientation?.angle ?? window.orientation ?? 0;
      const view = deviceView(e.alpha, e.beta, e.gamma, angle);
      if (m.on && !m.view) m.offset = this.yaw - view.heading;   // keep current yaw
      // The screen just turned to another edge: roll (and, looking down,
      // heading) jump with it. Take the new values at once rather than
      // easing, or the picture would visibly spin during the switch.
      if (m.angle != null && angle !== m.angle) m.snap = true;
      m.angle = angle;
      m.view = view;
    };

    const btn = document.createElement('button');
    btn.className = 'pv-motion';
    btn.type = 'button';
    btn.title = btn.ariaLabel = 'Look around by moving your device';
    // A phone with turning arrows on both sides.
    btn.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true">' +
      '<rect x="8.5" y="5" width="7" height="14" rx="1.5" />' +
      '<path d="M4.5 8.5a8 8 0 0 0 0 7M3 14l1.5 1.8L6.3 14" />' +
      '<path d="M19.5 15.5a8 8 0 0 0 0-7M21 10l-1.5-1.8L17.7 10" /></svg>';
    for (const t of ['pointerdown', 'pointerup', 'dblclick']) {
      btn.addEventListener(t, e => e.stopPropagation());
    }
    // Where the browser allows it (Android, in fullscreen), hold the screen
    // in its current orientation while motion control is on, so turning the
    // device never flips the layout.
    const lockOrientation = () => {
      const o = screen.orientation;
      if (!o?.lock) return;
      const fs = document.fullscreenElement || document.webkitFullscreenElement;
      if (m.on && fs) o.lock(o.type).catch(() => {});
      else if (o.unlock) try { o.unlock(); } catch { /* not locked */ }
    };
    document.addEventListener('fullscreenchange', lockOrientation);
    document.addEventListener('webkitfullscreenchange', lockOrientation);

    const setOn = on => {
      m.on = on;
      m.view = null;
      m.angle = null;
      lockOrientation();
      this.velocity.yaw = this.velocity.pitch = 0;
      btn.classList.toggle('pv-on', on);
      btn.ariaPressed = String(on);
      if (on) window.addEventListener('deviceorientation', onOrientation);
      else window.removeEventListener('deviceorientation', onOrientation);
    };
    btn.addEventListener('click', async () => {
      btn.blur();
      if (m.on) return setOn(false);
      if (needsPermission) {
        try {
          if (await DeviceOrientationEvent.requestPermission() !== 'granted') return;
        } catch { return; }
      }
      setOn(true);
    });
    m.button = btn;

    if (needsPermission) {
      this.topLeft.append(btn);   // iOS: only knowable after asking
      return;
    }
    // Elsewhere, desktops often expose the API without a sensor: show the
    // button only once a real reading has come in.
    const probe = e => {
      if (e.alpha == null && e.beta == null) return;
      window.removeEventListener('deviceorientation', probe);
      this.topLeft.append(btn);
    };
    window.addEventListener('deviceorientation', probe);
  }

  // ---- WebGL -------------------------------------------------------------

  _initGl() {
    const gl = this.canvas.getContext('webgl2', { antialias: false, alpha: false });
    if (!gl) {
      this._setStatus('WebGL 2 is not available in this browser.');
      throw new Error('WebGL2 not supported');
    }
    this.gl = gl;
    const compile = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const prog = gl.createProgram();
    gl.attachShader(prog, compile(gl.VERTEX_SHADER, VERT));
    gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FRAG));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    gl.useProgram(prog);
    this.u = {};
    for (const n of ['uTexA', 'uTexB', 'uMix', 'uHalf', 'uD', 'uS', 'uRot', 'uRotB', 'uAnchor', 'uZoom', 'uVignette', 'uVigLight', 'uRoll']) {
      this.u[n] = gl.getUniformLocation(prog, n);
    }
    gl.uniform1i(this.u.uTexA, 0);
    gl.uniform1i(this.u.uTexB, 1);

    // One triangle covering the screen.
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, 'aPos');
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    this.maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    this.aniso = gl.getExtension('EXT_texture_filter_anisotropic');
  }

  _createTexture(img) {
    const gl = this.gl;
    let src = img;
    if (img.naturalWidth > this.maxTex) {
      // Downscale for GPUs that cannot hold the full image.
      const w = this.maxTex, h = Math.round((img.naturalHeight * w) / img.naturalWidth);
      src = document.createElement('canvas');
      src.width = w;
      src.height = h;
      src.getContext('2d').drawImage(img, 0, 0, w, h);
    }
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, src);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    if (this.aniso) {
      const max = gl.getParameter(this.aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT);
      gl.texParameterf(gl.TEXTURE_2D, this.aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(8, max));
    }
    return tex;
  }

  /** The first of the scene's panorama sources this browser can show. */
  async _loadPanorama(scene) {
    let error = new Error('No panorama');
    for (const url of panoramaSources(scene)) {
      if (!(await formatSupported(url))) continue;
      try {
        return await this._loadImage(url);
      } catch (e) {
        error = e;
      }
    }
    throw error;
  }

  _loadImage(url) {
    if (!this.images.has(url)) {
      const p = new Promise((resolve, reject) => {
        const img = new Image();
        img.crossOrigin = 'anonymous';
        img.onload = () => img.decode().then(() => resolve(img), () => resolve(img));
        img.onerror = () => reject(new Error(`Failed to load ${url}`));
        img.src = url;
      });
      p.catch(() => this.images.delete(url));
      this.images.set(url, p);
    }
    return this.images.get(url);
  }

  _enterScene(sceneId) {
    this.sceneId = sceneId;
    this._buildMarkers();
    this.markerLayer.classList.remove('pv-hidden');
    this.dirty = true;
    // Keep only the current scene and its neighbours in the image cache, and
    // start fetching the neighbours so the next move is instant.
    const scenes = [this.scene];
    for (const l of this.scene.links || []) {
      const s = this.cfg.scenes[l.scene];
      if (s) scenes.push(s);
    }
    const keep = new Set(scenes.flatMap(panoramaSources));
    for (const url of this.images.keys()) if (!keep.has(url)) this.images.delete(url);
    for (const s of scenes) this._loadPanorama(s).catch(() => {});
    this.container.dispatchEvent(new CustomEvent('scenechange', { detail: { sceneId } }));
  }

  // ---- view geometry ------------------------------------------------------

  get aspect() { return this.width / this.height || 1; }

  _projD(vfov, aspect) {
    if (!this.effects.projection) return 0;   // plain rectilinear
    const p = this.cfg.projection;
    const rectHfov = 2 * Math.atan(Math.tan((vfov * DEG) / 2) * aspect) / DEG;
    return p.strength * smoothstep(p.fovStart, p.fovEnd, rectHfov);
  }

  _projS(pitch) {
    const p = this.cfg.projection;
    return smoothstep(p.stereoStart, p.stereoEnd, Math.abs(pitch));
  }

  _hfovFor(vfov, aspect) {
    const x = Math.tan((vfov * DEG) / 2) * aspect;
    // The horizon row is the same for every shape s, so s = 0 is exact.
    const [X, , Z] = projInverse(x, 0, this._projD(vfov, aspect), 0);
    return (2 * Math.atan2(X, Z)) / DEG;
  }

  /** vfov limits for the current viewport shape. */
  _vfovBounds() {
    const L = this.cfg.limits, a = this.aspect;
    let hi = L.maxVfov;
    if (this._hfovFor(hi, a) > L.maxHfov) {
      // hfov grows monotonically with vfov: bisect for hfov == maxHfov.
      let lo = 1;
      for (let i = 0; i < 40; i++) {
        const mid = (lo + hi) / 2;
        if (this._hfovFor(mid, a) > L.maxHfov) hi = mid; else lo = mid;
      }
      hi = lo;
    }
    return [Math.min(L.minVfov, hi), hi];
  }

  _clampView() {
    const [lo, hi] = this._vfovBounds();
    this.vfov = clamp(this.vfov, lo, hi);
    this.pitch = clamp(this.pitch, this.cfg.limits.minPitch, this.cfg.limits.maxPitch);
    this.yaw = wrapDeg(this.yaw);
  }

  _frame() {
    const ymax = Math.tan((this.vfov * DEG) / 2);
    return {
      half: [ymax * this.aspect, ymax],
      d: this._projD(this.vfov, this.aspect),
      s: this._projS(this.pitch),
      rot: rotationMatrix(this.yaw * DEG, this.pitch * DEG),
      roll: [Math.cos(this.roll * DEG), Math.sin(this.roll * DEG)],
    };
  }

  /** World yaw/pitch (deg) -> NDC, or null if not displayable. */
  _project(yaw, pitch, f = this._frame()) {
    const cam = mulMatT(f.rot, dirFromYawPitch(yaw * DEG, pitch * DEG));
    const p = projForward(cam[0], cam[1], cam[2], f.d, f.s);
    if (!p) return null;
    const [c, s] = f.roll;   // level image plane -> screen
    return [(c * p[0] + s * p[1]) / f.half[0], (-s * p[0] + c * p[1]) / f.half[1]];
  }

  _screenToYawPitch(clientX, clientY) {
    const r = this.container.getBoundingClientRect();
    const nx = ((clientX - r.left) / r.width) * 2 - 1;
    const ny = 1 - ((clientY - r.top) / r.height) * 2;
    const f = this._frame();
    const qx = nx * f.half[0], qy = ny * f.half[1], [c, s] = f.roll;
    const cam = projInverse(c * qx - s * qy, s * qx + c * qy, f.d, f.s);
    const [x, y, z] = mulMat(f.rot, cam);
    const len = Math.hypot(x, y, z);
    return { yaw: Math.atan2(x, z) / DEG, pitch: Math.asin(y / len) / DEG };
  }

  /**
   * The link a double-click towards `yaw` goes to. First the link whose yaw
   * is closest to the click (within its tolerance); then, if other links lie
   * in the same direction as that one (within `sameDirection` degrees of it),
   * the nearest of them wins, so you move one step at a time.
   */
  _linkForYaw(yaw) {
    const n = this.cfg.navigation;
    const links = this.scene?.links || [];
    let aimed = null, aimedDiff = Infinity;
    for (const link of links) {
      const diff = Math.abs(wrapDeg(link.yaw - yaw));
      if (diff <= (link.tolerance ?? n.tolerance) && diff < aimedDiff) {
        aimed = link;
        aimedDiff = diff;
      }
    }
    if (!aimed) return null;
    let best = aimed;
    for (const link of links) {
      if (Math.abs(wrapDeg(link.yaw - aimed.yaw)) > n.sameDirection) continue;
      if ((link.distance ?? Infinity) < (best.distance ?? Infinity)) best = link;
    }
    return best;
  }

  /**
   * How far the view flies in during a transition. Zoom compounds with
   * distance: twice the reference distance gives zoom², half gives √zoom.
   */
  _transitionZoom(link) {
    const n = this.cfg.navigation;
    if (!link || !(link.distance >= 0)) return n.zoom;
    return clamp(Math.pow(n.zoom, link.distance / n.referenceDistance), 1, n.maxZoom);
  }

  /** Where the "fly forward" zoom is centred: the horizon in that direction. */
  _anchorFor(yaw) {
    const p = this._project(yaw, 0);
    if (!p) return [0, 0];
    return [clamp(p[0], -0.9, 0.9), clamp(p[1], -0.9, 0.9)];
  }

  _resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const oldW = this.width, oldH = this.height;
    this.width = this.container.clientWidth;
    this.height = this.container.clientHeight;
    // A device turning between portrait and landscape keeps its zoom: the
    // scene keeps the same size on screen (degrees per pixel) instead of the
    // same vertical FOV, which would visibly zoom in or out. Window resizes
    // on desktop still keep the vertical FOV.
    const near = (a, b) => Math.abs(a - b) < 0.2 * b;
    if (oldW && oldH && (oldW > oldH) !== (this.width > this.height) &&
        near(this.width, oldH) && near(this.height, oldW)) {
      const tan = Math.tan((this.vfov * DEG) / 2) * (this.height / oldH);
      this.vfov = (2 * Math.atan(tan)) / DEG;
      this.zoomTarget = null;
    }
    this.canvas.width = Math.max(1, Math.round(this.width * dpr));
    this.canvas.height = Math.max(1, Math.round(this.height * dpr));
    // Overlays are drawn in scale-1 units; overlayPx maps them to device px.
    const k = this.cfg.overlay.scale;
    this.overlayPx = dpr * k;
    const size = (cv, w, h) => {
      cv.style.width = `${w}px`;
      cv.style.height = `${h}px`;
      cv.width = Math.round(w * dpr);
      cv.height = Math.round(h * dpr);
    };
    // Everything stays on one row. The fullscreen button always keeps its
    // place beside the (centred) compass, which narrows if it must; the zoom
    // gauge is only shown when there is room for it too.
    const margin = 16, spacing = 12;   // screen edge / gap to the compass
    const hasButton = this.topRight.querySelector('.pv-fullscreen') || this.motion;
    const buttonW = hasButton ? 34 * k : 0;
    const gaugeW = 130 * k + (buttonW ? 10 * k : 0);
    const compassShown = this.cfg.compass.show;
    let cw = Math.min(this.cfg.compass.width * k, this.width - 24);
    if (buttonW) cw = Math.min(cw, this.width - 2 * (margin + buttonW + spacing));
    cw = Math.max(cw, 0);
    const ch = 34 * k;
    size(this.compass, cw, ch);
    size(this.zoomGauge, 130 * k, ch);
    this.container.style.setProperty('--pv-scale', k);
    const side = compassShown ? (this.width - cw) / 2 : this.width;
    this.zoomGauge.hidden =
      !this.cfg.overlay.zoom || side < margin + buttonW + gaugeW + spacing;
    // The vfov (perceived zoom) is kept; only the limits move with the shape.
    this._clampView();
    this.dirty = true;
  }

  // ---- render loop --------------------------------------------------------

  _loop(now) {
    requestAnimationFrame(this._loop);
    const dt = Math.min(64, now - (this._last || now));
    this._last = now;

    if (this.motion?.on && this.motion.view) {
      // Ease towards the device's view: smooths sensor jitter without lag.
      const m = this.motion, e = m.snap ? 1 : 1 - Math.exp(-dt / 45);
      m.snap = false;
      if (!Number.isFinite(m.offset)) m.offset = this.yaw - m.view.heading;
      const yaw = m.view.heading + m.offset;
      this.setView({
        yaw: this.yaw + wrapDeg(yaw - this.yaw) * e,
        pitch: this.pitch + (m.view.pitch - this.pitch) * e,
      });
      this.roll += wrapDeg(m.view.roll - this.roll) * e;
    } else if (this.roll) {
      // Motion off: ease the picture back square to the screen.
      this.roll *= Math.exp(-dt / 90);
      if (Math.abs(this.roll) < 0.05) this.roll = 0;
      this.dirty = true;
    }
    if (!this.dragging && (this.velocity.yaw || this.velocity.pitch)) {
      this.yaw += this.velocity.yaw * dt;
      this.pitch += this.velocity.pitch * dt;
      const decay = Math.exp(-dt / 180);
      this.velocity.yaw *= decay;
      this.velocity.pitch *= decay;
      if (Math.abs(this.velocity.yaw) + Math.abs(this.velocity.pitch) < 0.0005) {
        this.velocity.yaw = this.velocity.pitch = 0;
      }
      this._clampView();
      this.dirty = true;
    }
    if (this.keys?.size) this._applyKeys(dt);
    if (this.zoomTarget != null) this._stepZoom(dt);

    let t = null;
    if (this.transition) {
      t = clamp((now - this.transition.start) / this.cfg.navigation.duration, 0, 1);
      this.dirty = true;
    }
    if (!this.dirty || !this.texA) return;
    this.dirty = false;
    this._render(t);

    if (t === 1) {
      this.gl.deleteTexture(this.texA);
      this.texA = this.texB;
      this.texB = null;
      const id = this.transition.sceneId;
      this.yaw = wrapDeg(this.yaw + this.transition.yawShift);
      if (this.motion) this.motion.offset += this.transition.yawShift;
      this.transition = null;
      this._enterScene(id);
      this._render(null);
    }
  }

  _render(t) {
    const gl = this.gl;
    const f = this._frame();
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.uniform2f(this.u.uHalf, f.half[0], f.half[1]);
    gl.uniform1f(this.u.uD, f.d);
    gl.uniform1f(this.u.uS, f.s);
    gl.uniform2f(this.u.uRoll, f.roll[0], f.roll[1]);
    const vg = this.cfg.vignette;
    gl.uniform3f(this.u.uVignette, this.effects.vignette ? vg.strength : 0,
      vg.start * DEG, vg.end * DEG);
    gl.uniform4f(this.u.uVigLight, vg.highlightProtect, vg.highlightStart,
      vg.highlightEnd, vg.highlightBlur);
    gl.uniformMatrix3fv(this.u.uRot, false, f.rot);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.texA);
    if (t !== null) {
      const e = easeInOut(t);
      const k = this.transition.zoom;
      const shift = this.transition.yawShift;
      gl.uniformMatrix3fv(this.u.uRotB, false,
        rotationMatrix((this.yaw + shift) * DEG, this.pitch * DEG));
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.texB);
      gl.uniform2f(this.u.uAnchor, ...this.transition.anchor);
      // Old image flies in towards the anchor while the new one settles from
      // a wider view, crossfading in the middle of the move.
      gl.uniform2f(this.u.uZoom, lerp(1, k, e), lerp(1 / k, 1, e));
      gl.uniform1f(this.u.uMix, smoothstep(0.15, 0.85, t));
    } else {
      gl.uniform2f(this.u.uAnchor, 0, 0);
      gl.uniform2f(this.u.uZoom, 1, 1);
      gl.uniform1f(this.u.uMix, 0);
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    if (t === null) this._placeMarkers(f);
    if (this.cfg.compass.show) this._drawCompass();
    if (!this.zoomGauge.hidden) this._drawZoomGauge();
    if (this.debugBox) this._updateDebug(f);
  }

  _placeMarkers(f) {
    if (!this.markers?.length) return;
    const n = this.cfg.navigation;
    // Each marker is a circle lying on the floor where the linked camera
    // stands: a near link sits low, large and round; a far one sits near the
    // horizon, smaller and flatter. Sizes are relative to a link at
    // referenceDistance. Markers stay on the floor even when off-screen.
    const pos = this.scene.position;
    const h = pos ? pos[2] - (this.scene.floor ?? n.floorHeight) : NaN;
    const refSlant = Math.hypot(n.referenceDistance, h);
    for (const el of this.markers) {
      const { yaw, distance } = el._link;
      let pitch = n.markerPitch, size = 1, flatten = 0.6;
      if (h > 0 && distance > 0) {
        pitch = -Math.atan2(h, distance) / DEG;
        size = clamp(refSlant / Math.hypot(distance, h), 0.55, 1.6);
        flatten = clamp(Math.sin(-pitch * DEG), 0.2, 1);
      }
      const p = this._project(yaw, pitch, f);
      const q = this._project(yaw, pitch + 3, f);
      if (!p || !q || Math.abs(p[0]) > 1.2 || Math.abs(p[1]) > 1.2) {
        el.style.display = 'none';
        continue;
      }
      const x = ((p[0] + 1) / 2) * this.width;
      const y = ((1 - p[1]) / 2) * this.height;
      // Squash along the direction pointing away from the viewer on screen.
      const dx = (q[0] - p[0]) * this.width, dy = -(q[1] - p[1]) * this.height;
      const angle = Math.atan2(dy, dx) / DEG + 90;
      el.style.display = '';
      el.style.transform =
        `translate(${x}px, ${y}px) rotate(${angle}deg) scale(${size}, ${size * flatten})`;
      // Hit area: a little beyond the ring, and never under MIN_HIT_PX in
      // radius on screen however small or flattened the circle is drawn.
      const unitPx = 56 / 48, minUnits = MIN_HIT_PX / unitPx;
      el._hit.setAttribute('rx', Math.max(22, minUnits / size).toFixed(1));
      el._hit.setAttribute('ry', Math.max(22, minUnits / (size * flatten)).toFixed(1));
    }
  }

  /** Compass bearing of the view direction, degrees clockwise from north. */
  get bearing() {
    const first = this.cfg.scenes[this.cfg.firstScene];
    const turn = (this.scene?.heading ?? 0) - (first?.heading ?? 0);
    return wrapDeg(this.cfg.compass.northOffset - turn + this.yaw);
  }

  /**
   * A drum seen from the side: graduations every 10 degrees on its front
   * half, spaced by sin() and fading towards the edges, labels for the
   * cardinal and intercardinal directions, and a mark at the centre.
   */
  _drawCompass() {
    const cv = this.compass, ctx = cv.getContext('2d');
    const px = this.overlayPx, w = cv.width / px, h = cv.height / px;
    ctx.setTransform(px, 0, 0, px, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const r = w / 2 - 6, cx = w / 2, base = h - 4;
    const bearing = this.bearing;
    ctx.lineCap = 'round';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'alphabetic';
    ctx.shadowColor = 'rgba(0, 0, 0, 0.6)';
    ctx.shadowBlur = 3;
    const names = { 0: 'N', 45: 'NE', 90: 'E', 135: 'SE', 180: 'S', 225: 'SW', 270: 'W', 315: 'NW' };
    for (let a = 0; a < 360; a += 5) {
      const rel = wrapDeg(a - bearing) * DEG;
      if (Math.abs(rel) >= Math.PI / 2) continue;
      const x = cx + r * Math.sin(rel);
      const depth = Math.cos(rel);                // 1 facing us, 0 at the edges
      const alpha = Math.pow(depth, 1.5);
      const cardinal = a % 90 === 0, label = names[a];
      if (a % 10 === 0) {
        const len = cardinal ? 9 : a % 30 === 0 ? 7 : 4;
        ctx.strokeStyle = `rgba(255, 255, 255, ${0.85 * alpha})`;
        ctx.lineWidth = cardinal ? 2 : 1.2;
        ctx.beginPath();
        ctx.moveTo(x, base);
        ctx.lineTo(x, base - len * (0.6 + 0.4 * depth));
        ctx.stroke();
      }
      if (label) {
        ctx.fillStyle = `rgba(255, 255, 255, ${alpha})`;
        ctx.font = `${cardinal ? 600 : 500} ${cardinal ? 12 : 10}px system-ui, sans-serif`;
        // Narrower letters towards the edges, as on a turning drum.
        ctx.save();
        ctx.translate(x, base - 12);
        ctx.scale(0.4 + 0.6 * depth, 1);
        ctx.fillText(label, 0, 0);
        ctx.restore();
      }
    }
    // Centre mark.
    ctx.fillStyle = 'rgba(255, 255, 255, 0.95)';
    ctx.beginPath();
    ctx.moveTo(cx - 4, 0);
    ctx.lineTo(cx + 4, 0);
    ctx.lineTo(cx, 5);
    ctx.closePath();
    ctx.fill();
  }

  /**
   * Camcorder-style zoom gauge in the compass's style: W ... T with
   * graduations, a bar filled up to the current zoom, a pointer on top and
   * the zoom factor under it. 1x is fully zoomed out for this window shape;
   * the scale is logarithmic, like the zoom itself.
   */
  _drawZoomGauge() {
    const cv = this.zoomGauge, ctx = cv.getContext('2d');
    const px = this.overlayPx, w = cv.width / px, h = cv.height / px;
    ctx.setTransform(px, 0, 0, px, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const [lo, hi] = this._vfovBounds();
    const tan = v => Math.tan((v * DEG) / 2);
    const maxZoom = tan(hi) / tan(lo), zoom = tan(hi) / tan(this.vfov);
    const f = maxZoom > 1 ? clamp(Math.log(zoom) / Math.log(maxZoom), 0, 1) : 0;
    const base = h - 4, x0 = 20, x1 = w - 20, x = lerp(x0, x1, f);

    ctx.lineCap = 'round';
    ctx.shadowColor = 'rgba(0, 0, 0, 0.6)';
    ctx.shadowBlur = 3;
    // Graduations.
    const n = 20;
    for (let i = 0; i <= n; i++) {
      const tx = lerp(x0, x1, i / n), major = i % 5 === 0;
      ctx.strokeStyle = `rgba(255, 255, 255, ${major ? 0.85 : 0.55})`;
      ctx.lineWidth = major ? 1.6 : 1.1;
      ctx.beginPath();
      ctx.moveTo(tx, base);
      ctx.lineTo(tx, base - (major ? 7 : 4));
      ctx.stroke();
    }
    // Rail: bright up to the current zoom, dim beyond.
    ctx.lineWidth = 2;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.95)';
    ctx.beginPath();
    ctx.moveTo(x0, base);
    ctx.lineTo(x, base);
    ctx.stroke();
    ctx.lineWidth = 1;
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.4)';
    ctx.beginPath();
    ctx.moveTo(x, base);
    ctx.lineTo(x1, base);
    ctx.stroke();
    // W / T ends.
    ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
    ctx.font = '600 11px system-ui, sans-serif';
    ctx.textBaseline = 'alphabetic';
    ctx.textAlign = 'center';
    ctx.fillText('W', 8, base);
    ctx.fillText('T', w - 8, base);
    // Pointer and readout, like the compass's centre mark.
    ctx.beginPath();
    ctx.moveTo(x - 4, 0);
    ctx.lineTo(x + 4, 0);
    ctx.lineTo(x, 5);
    ctx.closePath();
    ctx.fill();
    ctx.font = '500 10px system-ui, sans-serif';
    ctx.fillText(`${zoom.toFixed(1)}\u00d7`, clamp(x, x0 + 8, x1 - 8), base - 12);
  }

  _highlightAt(clientX, clientY) {
    if (!this.markers?.length) return;
    const dir = this._screenToYawPitch(clientX, clientY);
    const link = dir && this._linkForYaw(dir.yaw);
    for (const el of this.markers) el.classList.toggle('pv-active', el._link === link);
    this.container.classList.toggle('pv-can-move', !!link);
  }

  _updateDebug(f) {
    const r = v => Math.round(v * 10) / 10;
    this.debugBox.textContent =
      `scene  ${this.sceneId}\n` +
      `yaw    ${r(this.yaw)}\npitch  ${r(this.pitch)}\n` +
      `roll   ${r(this.roll)}\nvfov   ${r(this.vfov)}\nhfov   ${r(this.hfov)}\nproj d ${f.d.toFixed(2)} s ${f.s.toFixed(2)}\n` +
      (this.lastClick ? `click  yaw ${r(this.lastClick.yaw)} pitch ${r(this.lastClick.pitch)}` : '');
  }

  // ---- input ----------------------------------------------------------------

  _bindInput() {
    const c = this.container;
    const pointers = new Map();
    let gesture = null;        // { x, y, yaw, pitch, moved, t, target } or pinch
    let lastTap = null;
    let samples = [];

    const pinchDist = () => {
      const [a, b] = [...pointers.values()];
      return Math.hypot(a.x - b.x, a.y - b.y);
    };

    c.addEventListener('pointerdown', e => {
      if (e.button !== 0) return;
      c.focus({ preventScroll: true });
      c.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      this.velocity.yaw = this.velocity.pitch = 0;
      this.zoomTarget = null;
      if (pointers.size === 1) {
        this.dragging = true;
        gesture = {
          x: e.clientX, y: e.clientY, yaw: this.yaw, pitch: this.pitch,
          moved: 0, t: performance.now(), target: e.target,
          motionOffset: this.motion?.offset ?? 0,
        };
        samples = [{ t: e.timeStamp, yaw: this.yaw, pitch: this.pitch }];
      } else if (pointers.size === 2) {
        gesture = { pinch: true, dist: pinchDist(), tan: Math.tan((this.vfov * DEG) / 2), moved: Infinity };
      }
    });

    c.addEventListener('pointermove', e => {
      if (!pointers.has(e.pointerId)) {
        if (e.pointerType === 'mouse') this._highlightAt(e.clientX, e.clientY);
        return;
      }
      pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (gesture?.pinch && pointers.size === 2) {
        const tan = (gesture.tan * gesture.dist) / Math.max(1, pinchDist());
        this.setView({ vfov: (2 * Math.atan(tan)) / DEG });
      } else if (gesture && !gesture.pinch) {
        const dx = e.clientX - gesture.x, dy = e.clientY - gesture.y;
        gesture.moved = Math.max(gesture.moved, Math.hypot(dx, dy));
        // Degrees per pixel at the centre of the view: the image follows the finger.
        const k = (2 * Math.tan((this.vfov * DEG) / 2)) / this.height / DEG;
        // Read the drag in the picture's own level directions: when motion
        // control turns the picture (roll), "sideways in the room" is no
        // longer sideways on the screen. Screen y grows downwards.
        const c = Math.cos(this.roll * DEG), sn = Math.sin(this.roll * DEG);
        const side = dx * c + dy * sn, down = -dx * sn + dy * c;
        if (this.motion?.on) {
          // With motion control, a sideways drag re-aims which way is
          // "ahead"; the pitch keeps following the device.
          this.motion.offset = gesture.motionOffset - side * k;
          return;
        }
        this.setView({ yaw: gesture.yaw - side * k, pitch: gesture.pitch + down * k });
        samples.push({ t: e.timeStamp, yaw: this.yaw, pitch: this.pitch });
        while (samples.length > 2 && e.timeStamp - samples[0].t > 80) samples.shift();
      }
    });

    const end = e => {
      if (!pointers.has(e.pointerId)) return;
      pointers.delete(e.pointerId);
      if (pointers.size > 0) {
        // Pinch ended with one finger left: continue as a drag from here.
        const [p] = pointers.values();
        gesture = {
          x: p.x, y: p.y, yaw: this.yaw, pitch: this.pitch, moved: Infinity,
          motionOffset: this.motion?.offset ?? 0,
        };
        samples = [];
        return;
      }
      this.dragging = false;
      const g = gesture;
      gesture = null;
      if (!g) return;

      if (g.moved < 8 && e.type === 'pointerup') {
        // After a double tap, start counting from scratch (no triple taps).
        lastTap = this._onTap(e, g, lastTap)
          ? null
          : { t: performance.now(), x: e.clientX, y: e.clientY };
        return;
      }
      // Inertia (not while the device drives the view).
      if (this.motion?.on) return;
      const first = samples[0], last = samples[samples.length - 1];
      if (first && last && last.t - first.t > 5 && e.timeStamp - last.t < 60) {
        const dt = last.t - first.t;
        this.velocity.yaw = wrapDeg(last.yaw - first.yaw) / dt;
        this.velocity.pitch = (last.pitch - first.pitch) / dt;
      }
    };
    c.addEventListener('pointerup', end);
    c.addEventListener('pointercancel', end);
    c.addEventListener('pointerleave', () => {
      if (!this.dragging) this.container.classList.remove('pv-can-move');
    });
    c.addEventListener('dblclick', e => e.preventDefault());
    c.addEventListener('contextmenu', e => { if (e.pointerType === 'touch') e.preventDefault(); });

    c.addEventListener('wheel', e => {
      e.preventDefault();
      const delta = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1);
      // Accumulate into a target that the render loop eases towards, so a
      // wheel notch glides instead of jumping. Clamping the target keeps
      // scrolling past a limit from building up lag when reversing.
      const [lo, hi] = this._vfovBounds();
      const from = this.zoomTarget ?? this.vfov;
      const tan = Math.tan((from * DEG) / 2) * Math.exp(delta * 0.0015);
      this.zoomTarget = clamp((2 * Math.atan(tan)) / DEG, lo, hi);
    }, { passive: false });

    // Keys are read page-wide, so they work without clicking the viewer
    // first; typing in a form field elsewhere on the page is left alone.
    // (When the page itself is inside an iframe, the browser still only
    // sends keys once the iframe has been clicked.)
    this.keys = new Set();
    const typing = t =>
      t instanceof Element && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName));
    window.addEventListener('keydown', e => {
      if (typing(e.target) || e.ctrlKey || e.metaKey || e.altKey) return;
      const k = e.key;
      if (k === ' ' && !(e.target instanceof HTMLButtonElement)) {
        // Move towards where the view is pointing, as a double-click at the
        // centre would. Holding Space keeps walking: repeats are ignored
        // while a transition runs, so the next one starts when it ends.
        e.preventDefault();
        const link = this._linkForYaw(this.yaw);
        if (link) this.goTo(link.scene, { link });
        return;
      }
      if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', '+', '=', '-', '_'].includes(k)) {
        e.preventDefault();
        this.keys.add(k);
        if (!k.startsWith('Arrow')) this.zoomTarget = null;
      }
    });
    window.addEventListener('keyup', e => this.keys.delete(e.key));
    window.addEventListener('blur', () => this.keys.clear());
  }

  _onTap(e, g, lastTap) {
    if (this.debug) {
      this.lastClick = this._screenToYawPitch(e.clientX, e.clientY);
      this.dirty = true;
    }
    // A single click/tap on a marker moves there directly.
    const marker = g.target?.closest?.('.pv-marker');
    if (marker) {
      this.goTo(marker._link.scene, { link: marker._link });
      return true;
    }
    const now = performance.now();
    if (lastTap && now - lastTap.t < 350 && Math.hypot(e.clientX - lastTap.x, e.clientY - lastTap.y) < 30) {
      this.navigateAt(e.clientX, e.clientY);
      return true;
    }
    return false;
  }

  /** Ease vfov towards zoomTarget, exponentially in tan(vfov/2) (= zoom factor). */
  _stepZoom(dt) {
    const toLog = v => Math.log(Math.tan((v * DEG) / 2));
    const cur = toLog(this.vfov), target = toLog(this.zoomTarget);
    const tau = this.cfg.navigation.zoomSmoothing;
    const k = tau > 0 ? 1 - Math.exp(-dt / tau) : 1;
    if (Math.abs(target - cur) < 1e-3) {
      this.setView({ vfov: this.zoomTarget });
      this.zoomTarget = null;
    } else {
      this.setView({ vfov: (2 * Math.atan(Math.exp(lerp(cur, target, k)))) / DEG });
    }
  }

  _applyKeys(dt) {
    const speed = (this.vfov / 75) * 0.09 * dt; // degrees per frame, scaled by zoom
    let { yaw, pitch, vfov } = this;
    if (this.keys.has('ArrowLeft')) yaw -= speed;
    if (this.keys.has('ArrowRight')) yaw += speed;
    if (this.keys.has('ArrowUp')) pitch += speed;
    if (this.keys.has('ArrowDown')) pitch -= speed;
    if (this.keys.has('+') || this.keys.has('=')) vfov *= Math.exp(-0.002 * dt);
    if (this.keys.has('-') || this.keys.has('_')) vfov *= Math.exp(0.002 * dt);
    this.setView({ yaw, pitch, vfov });
  }
}
