#!/usr/bin/env node
/**
 * Active Offline Three.js r180 Artifact Inspector (v2) for `agentic_3d_judge.py`.
 *
 * Upgrades over v1:
 *   - In-memory `WebGLRenderer.prototype.render` + `OrbitControls.prototype.update` hook
 *     injected when serving local `three.module.js` / `OrbitControls.js` (zero disk edits).
 *   - Judge-owned `set_camera` action (`azimuth_deg`, `elevation_deg`, `distance_scale`,
 *     `target_offset`, `fov_deg`) that works even when a scene lacks OrbitControls or runs
 *     auto-orbit camera animation.
 *   - Anonymized 3D scene-graph telemetry (`part_01`..`part_N`, zero user/model object names!):
 *     `mesh_count`, `geometry_types` (+ sample params), `material_types` + PBR/texture features,
 *     `lights`, `subject_bbox`, per-timestamp `motion_telemetry`, and `hud_state_diff` after
 *     `click`/`set_input`.
 *
 * Usage:
 *   node judge_inspect_threejs.cjs <htmlPath> <outDir> [--plan <plan.json> | --plan-json '<json>']
 *                                  [--report <report.json>] [--prefix <prefix>] [--prior-shot <png>]
 */
'use strict';

const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { createHash } = require('node:crypto');
const { spawnSync } = require('node:child_process');

const PROJECT_ROOT = path.resolve(__dirname, '..');
const THREE_PKG_ROOT = process.env.THREE_PKG_ROOT || path.join(PROJECT_ROOT, 'node_modules', 'three');
const FFMPEG_BIN = process.env.FFMPEG_BIN || 'ffmpeg';
const THREE_MODULE_ABS = path.join(THREE_PKG_ROOT, 'build', 'three.module.js');
const THREE_MODULE_MIN_ABS = path.join(THREE_PKG_ROOT, 'build', 'three.module.min.js');
const ORBIT_CONTROLS_ABS = path.join(THREE_PKG_ROOT, 'examples', 'jsm', 'controls', 'OrbitControls.js');
const { chromium } = require(path.join(PROJECT_ROOT, 'node_modules', 'playwright-core'));

const MIME_BY_EXT = {
  '.html': 'text/html; charset=utf-8',
  '.htm': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.cjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.svg': 'image/svg+xml',
  '.wasm': 'application/wasm',
};

const THREE_HOOK_SUFFIX = `
// --- Judge Runtime Telemetry & Camera Hook (in-memory only) ---
;(function __installJudgeThreeHook() {
  if (typeof window === 'undefined' || window.__JUDGE_THREE_HOOKED) return;
  window.__JUDGE_THREE_HOOKED = true;
  const J = (window.__JUDGE_THREE = {
    renderer: null,
    scene: null,
    camera: null,
    controls: null,
    cameraOverride: null,
    renderCount: 0,
    sceneScore: -1,
    partIds: new WeakMap(),
    nextPartId: 1,
  });

  function countSceneMeshes(sc) {
    let n = 0;
    try {
      sc.traverse(o => { if (o && o.isMesh && o.visible) n++; });
    } catch {}
    return n;
  }

  function isLikelyMainScene(renderer, scene, camera) {
    if (!scene || !scene.isScene || !camera || !camera.isCamera) return false;
    const rt = typeof renderer.getRenderTarget === 'function' ? renderer.getRenderTarget() : null;
    // Reject cubemap/PMREM passes (square fov=90 cameras on render targets)
    if (rt !== null && camera.isPerspectiveCamera && Math.abs((camera.fov || 0) - 90) < 0.2 && Math.abs((camera.aspect || 0) - 1) < 0.02) {
      return false;
    }
    // Reject EffectComposer fullscreen quad orthographic blit passes
    if (camera.isOrthographicCamera && scene.children && scene.children.length <= 2) {
      return false;
    }
    return true;
  }

  window.__judgeOnBeforeRender = function (renderer, scene, camera) {
    if (!isLikelyMainScene(renderer, scene, camera)) return;
    const rt = typeof renderer.getRenderTarget === 'function' ? renderer.getRenderTarget() : null;
    const mCount = countSceneMeshes(scene);
    const score = (rt === null ? 10000 : 0) + (camera.isPerspectiveCamera ? 1000 : 0) + mCount;
    if (J.scene === null || scene === J.scene || score >= J.sceneScore) {
      J.renderer = renderer;
      J.scene = scene;
      J.camera = camera;
      J.sceneScore = Math.max(J.sceneScore, score);
    }
    J.renderCount++;
    if (J.cameraOverride && camera === J.camera) {
      const ov = J.cameraOverride;
      camera.position.set(ov.pos[0], ov.pos[1], ov.pos[2]);
      camera.up.set(0, 1, 0);
      camera.lookAt(ov.target[0], ov.target[1], ov.target[2]);
      if (ov.fov && camera.isPerspectiveCamera && Math.abs(camera.fov - ov.fov) > 0.1) {
        camera.fov = ov.fov;
        camera.updateProjectionMatrix();
      }
      camera.updateMatrixWorld(true);
    }
  };

  // Also patch WebGLRenderer.prototype.render in case a custom subclass defines render on prototype
  if (typeof WebGLRenderer !== 'undefined' && WebGLRenderer.prototype && typeof WebGLRenderer.prototype.render === 'function') {
    const origProtoRender = WebGLRenderer.prototype.render;
    WebGLRenderer.prototype.render = function (scene, camera) {
      window.__judgeOnBeforeRender(this, scene, camera);
      return origProtoRender.call(this, scene, camera);
    };
  }

  function getPartId(obj) {
    let pid = J.partIds.get(obj);
    if (!pid) {
      pid = 'part_' + String(J.nextPartId++).padStart(3, '0');
      J.partIds.set(obj, pid);
    }
    return pid;
  }

  function computeMeshWorldBox(mesh) {
    const geom = mesh.geometry;
    if (!geom) return null;
    if (!geom.boundingBox) {
      try { geom.computeBoundingBox(); } catch { return null; }
    }
    const bb = geom.boundingBox;
    if (!bb || !bb.min || !bb.max) return null;
    const xs = [bb.min.x, bb.max.x];
    const ys = [bb.min.y, bb.max.y];
    const zs = [bb.min.z, bb.max.z];
    const mn = [Infinity, Infinity, Infinity];
    const mx = [-Infinity, -Infinity, -Infinity];
    const v = new Vector3();
    for (const x of xs) {
      for (const y of ys) {
        for (const z of zs) {
          v.set(x, y, z).applyMatrix4(mesh.matrixWorld);
          if (!Number.isFinite(v.x) || !Number.isFinite(v.y) || !Number.isFinite(v.z)) continue;
          if (v.x < mn[0]) mn[0] = v.x;
          if (v.y < mn[1]) mn[1] = v.y;
          if (v.z < mn[2]) mn[2] = v.z;
          if (v.x > mx[0]) mx[0] = v.x;
          if (v.y > mx[1]) mx[1] = v.y;
          if (v.z > mx[2]) mx[2] = v.z;
        }
      }
    }
    if (!Number.isFinite(mn[0])) return null;
    const ext = [mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]];
    const diag = Math.hypot(ext[0], ext[1], ext[2]);
    return { mn, mx, ext, diag };
  }

  function extractSubjectBox(scene) {
    scene.updateMatrixWorld(true);
    const boxes = [];
    const allMn = [Infinity, Infinity, Infinity];
    const allMx = [-Infinity, -Infinity, -Infinity];
    scene.traverse(obj => {
      if (!obj || !obj.visible || !obj.isMesh || !obj.geometry) return;
      const b = computeMeshWorldBox(obj);
      if (!b || b.diag <= 1e-4) return;
      for (let k = 0; k < 3; k++) {
        allMn[k] = Math.min(allMn[k], b.mn[k]);
        allMx[k] = Math.max(allMx[k], b.mx[k]);
      }
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      const isBackSide = mats.some(m => m && m.side === BackSide);
      const horiz = Math.max(b.ext[0], b.ext[2]);
      const isFlatFloor = b.ext[1] <= Math.max(0.08, 0.04 * horiz);
      boxes.push({ b, isBackSide, isFlatFloor, horiz });
    });
    if (boxes.length === 0) return null;
    const diags = boxes.map(x => x.b.diag).sort((a, b) => a - b);
    const medD = diags[diags.length >> 1] || 1;
    let kept = boxes.filter(x => !x.isBackSide && x.b.diag <= Math.max(medD * 14, 24));
    if (kept.length >= 2) {
      const nonFloor = kept.filter(x => !(x.isFlatFloor && x.horiz >= Math.max(medD * 3.0, 6.0)));
      if (nonFloor.length >= 1) kept = nonFloor;
    }
    if (kept.length === 0) kept = boxes;
    const subMn = [Infinity, Infinity, Infinity];
    const subMx = [-Infinity, -Infinity, -Infinity];
    for (const x of kept) {
      for (let k = 0; k < 3; k++) {
        subMn[k] = Math.min(subMn[k], x.b.mn[k]);
        subMx[k] = Math.max(subMx[k], x.b.mx[k]);
      }
    }
    const ext = [subMx[0] - subMn[0], subMx[1] - subMn[1], subMx[2] - subMn[2]];
    const center = [(subMn[0] + subMx[0]) * 0.5, (subMn[1] + subMx[1]) * 0.5, (subMn[2] + subMx[2]) * 0.5];
    const radius = Math.max(0.15, 0.5 * Math.hypot(ext[0], ext[1], ext[2]));
    return {
      min: subMn.map(v => Number(v.toFixed(4))),
      max: subMx.map(v => Number(v.toFixed(4))),
      extents: ext.map(v => Number(v.toFixed(4))),
      center: center.map(v => Number(v.toFixed(4))),
      radius: Number(radius.toFixed(4)),
      min_y_ground_gap: Number(subMn[1].toFixed(4)),
      all_extents: [allMx[0] - allMn[0], allMx[1] - allMn[1], allMx[2] - allMn[2]].map(v => Number(v.toFixed(4))),
    };
  }

  function warmCoolTag(c) {
    if (!c) return 'neutral';
    if (c.r > c.b + 0.08) return 'warm';
    if (c.b > c.r + 0.08) return 'cool';
    return 'neutral';
  }

  function snapshotSceneGraph() {
    const sc = J.scene;
    if (!sc) {
      return { hook_active: false, render_count: J.renderCount };
    }
    sc.updateMatrixWorld(true);
    let meshCount = 0;
    let instancedCount = 0;
    let pointsCount = 0;
    let lineCount = 0;
    let totalVerts = 0;
    let totalTris = 0;
    const geomTypes = {};
    const matTypes = {};
    const seenMats = new Set();
    const matFeatures = {
      physical_count: 0,
      transmission_count: 0,
      transparent_count: 0,
      emissive_count: 0,
      metallic_count: 0,
      double_sided_count: 0,
      canvas_texture_count: 0,
      data_texture_count: 0,
      env_map_active: Boolean(sc.environment),
    };
    const lights = [];
    const partTransforms = {};
    const wp = new Vector3();
    const ws = new Vector3();

    sc.traverse(obj => {
      if (!obj) return;
      if (obj.isLight && obj.visible) {
        lights.push({
          type: obj.type || 'Light',
          intensity: Number((obj.intensity ?? 0).toFixed(3)),
          color_hex: obj.color ? '#' + obj.color.getHexString() : null,
          warm_cool: warmCoolTag(obj.color),
        });
        return;
      }
      if (obj.isPoints && obj.visible) {
        pointsCount++;
        return;
      }
      if ((obj.isLine || obj.isLineSegments) && obj.visible) {
        lineCount++;
        return;
      }
      if (!obj.isMesh) return;
      if (obj.isInstancedMesh) instancedCount++;
      meshCount++;

      const g = obj.geometry;
      const gtype = (g && g.type) || 'BufferGeometry';
      const vCnt = g && g.attributes && g.attributes.position ? g.attributes.position.count : 0;
      const idxCnt = g && g.index ? g.index.count : vCnt;
      const mult = obj.isInstancedMesh ? Math.max(1, obj.count || 1) : 1;
      totalVerts += vCnt * mult;
      totalTris += Math.floor((idxCnt / 3) * mult);

      if (!geomTypes[gtype]) {
        geomTypes[gtype] = { count: 0, params_samples: [] };
      }
      geomTypes[gtype].count++;
      if (g && g.parameters && geomTypes[gtype].params_samples.length < 4) {
        const p = {};
        for (const k of ['radialSegments', 'tubularSegments', 'widthSegments', 'heightSegments', 'segments', 'steps', 'depth', 'radius', 'radiusTop', 'radiusBottom']) {
          if (typeof g.parameters[k] === 'number') p[k] = Number(g.parameters[k].toFixed(3));
        }
        if (Object.keys(p).length > 0) geomTypes[gtype].params_samples.push(p);
      }

      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      let maxEmissive = 0;
      for (const m of mats) {
        if (!m) continue;
        const mtype = m.type || 'Material';
        if (!seenMats.has(m)) {
          seenMats.add(m);
          matTypes[mtype] = (matTypes[mtype] || 0) + 1;
          if (m.isMeshPhysicalMaterial) matFeatures.physical_count++;
          if (typeof m.transmission === 'number' && m.transmission > 0.01) matFeatures.transmission_count++;
          if (m.transparent) matFeatures.transparent_count++;
          if (m.emissive && (m.emissive.r + m.emissive.g + m.emissive.b) > 0.01 && (m.emissiveIntensity ?? 1) > 0.01) {
            matFeatures.emissive_count++;
          }
          if (typeof m.metalness === 'number' && m.metalness >= 0.5) matFeatures.metallic_count++;
          if (m.side === DoubleSide) matFeatures.double_sided_count++;
          if (m.envMap) matFeatures.env_map_active = true;
          for (const tk of ['map', 'roughnessMap', 'metalnessMap', 'bumpMap', 'normalMap', 'emissiveMap', 'alphaMap']) {
            const tex = m[tk];
            if (!tex) continue;
            if (tex.isCanvasTexture || (tex.image && tex.image.tagName === 'CANVAS')) {
              matFeatures.canvas_texture_count++;
            } else if (tex.isDataTexture) {
              matFeatures.data_texture_count++;
            }
          }
        }
        if (m.emissive && (m.emissive.r + m.emissive.g + m.emissive.b) > 0.01) {
          maxEmissive = Math.max(maxEmissive, Number(m.emissiveIntensity ?? 1));
        }
      }

      // World transform for anonymized motion & HUD diffing (cap to 250 meshes)
      if (Object.keys(partTransforms).length < 250) {
        const pid = getPartId(obj);
        const me = obj.matrixWorld.elements;
        wp.set(me[12], me[13], me[14]);
        // Extract world basis unit axes (handles rotation cleanly without Quaternion import)
        const sx = Math.hypot(me[0], me[1], me[2]) || 1;
        const sy = Math.hypot(me[4], me[5], me[6]) || 1;
        const sz = Math.hypot(me[8], me[9], me[10]) || 1;
        ws.set(sx, sy, sz);
        const basis = [
          me[0] / sx, me[1] / sx, me[2] / sx,
          me[4] / sy, me[5] / sy, me[6] / sy,
          me[8] / sz, me[9] / sz, me[10] / sz,
        ];
        partTransforms[pid] = {
          geom_type: gtype,
          visible: Boolean(obj.visible),
          pos: [Number(wp.x.toFixed(4)), Number(wp.y.toFixed(4)), Number(wp.z.toFixed(4))],
          scale: [Number(ws.x.toFixed(4)), Number(ws.y.toFixed(4)), Number(ws.z.toFixed(4))],
          basis: basis.map(x => Number(x.toFixed(5))),
          emissive_intensity: Number(maxEmissive.toFixed(4)),
          verts: vCnt,
        };
      }
    });

    const cam = J.camera;
    const camState = cam ? {
      pos: [Number(cam.position.x.toFixed(3)), Number(cam.position.y.toFixed(3)), Number(cam.position.z.toFixed(3))],
      fov: cam.isPerspectiveCamera ? Number(cam.fov.toFixed(1)) : null,
    } : null;

    let bgHex = null;
    if (sc.background && sc.background.isColor) {
      bgHex = '#' + sc.background.getHexString();
    }

    return {
      hook_active: true,
      render_count: J.renderCount,
      has_orbit_controls: Boolean(J.controls),
      mesh_count: meshCount,
      instanced_mesh_count: instancedCount,
      points_count: pointsCount,
      line_count: lineCount,
      total_vertices: totalVerts,
      total_triangles: totalTris,
      geometry_types: geomTypes,
      material_types: matTypes,
      material_features: matFeatures,
      lights: lights.slice(0, 16),
      subject_bbox: extractSubjectBox(sc),
      scene_bg_hex: bgHex,
      camera_state: camState,
      part_transforms: partTransforms,
    };
  }

  function setJudgeCamera(spec) {
    if (!J.scene || !J.camera) {
      return { ok: false, error: 'Three.js scene/camera not captured yet' };
    }
    const sbox = extractSubjectBox(J.scene);
    const center = sbox ? sbox.center : [0, 0, 0];
    const radius = sbox ? sbox.radius : 2.0;

    const azDeg = Number.isFinite(Number(spec.azimuth_deg)) ? Number(spec.azimuth_deg) : 40;
    const elDeg = Math.max(-85, Math.min(85, Number.isFinite(Number(spec.elevation_deg)) ? Number(spec.elevation_deg) : 22));
    const distScale = Math.max(0.25, Math.min(4.0, Number.isFinite(Number(spec.distance_scale)) ? Number(spec.distance_scale) : 1.0));
    const fov = spec.fov_deg !== undefined ? Math.max(18, Math.min(90, Number(spec.fov_deg))) : null;
    const rawOff = Array.isArray(spec.target_offset) && spec.target_offset.length === 3 ? spec.target_offset : [0, 0, 0];
    const off = rawOff.map(x => Math.max(-1.5, Math.min(1.5, Number(x) || 0)));

    const target = [
      center[0] + off[0] * radius,
      center[1] + off[1] * radius,
      center[2] + off[2] * radius,
    ];
    const baseDist = Math.max(0.6, radius * 2.75);
    const dist = Math.max(0.2, baseDist * distScale);
    const az = (azDeg * Math.PI) / 180;
    const el = (elDeg * Math.PI) / 180;
    const pos = [
      target[0] + dist * Math.cos(el) * Math.sin(az),
      target[1] + dist * Math.sin(el),
      target[2] + dist * Math.cos(el) * Math.cos(az),
    ];

    J.cameraOverride = { pos, target, fov };
    if (J.renderer && J.scene && J.camera) {
      try { J.renderer.render(J.scene, J.camera); } catch {}
    }
    return {
      ok: true,
      azimuth_deg: Number(azDeg.toFixed(2)),
      elevation_deg: Number(elDeg.toFixed(2)),
      distance_scale: Number(distScale.toFixed(3)),
      target_offset: off.map(v => Number(v.toFixed(3))),
      camera_pos: pos.map(v => Number(v.toFixed(3))),
      camera_target: target.map(v => Number(v.toFixed(3))),
    };
  }

  function clearJudgeCamera() {
    J.cameraOverride = null;
  }

  window.__judgeThreeInspect = { snapshotSceneGraph, setJudgeCamera, clearJudgeCamera };
})();
`;

const ORBIT_CONTROLS_HOOK_SUFFIX = `
// --- Judge OrbitControls Hook (in-memory only) ---
;(function __installJudgeOrbitHook() {
  if (typeof window === 'undefined' || typeof OrbitControls === 'undefined' || OrbitControls.prototype.__judgeHooked) return;
  OrbitControls.prototype.__judgeHooked = true;
  const origUpdate = OrbitControls.prototype.update;
  OrbitControls.prototype.update = function (...args) {
    if (window.__JUDGE_THREE) {
      window.__JUDGE_THREE.controls = this;
      if (window.__JUDGE_THREE.cameraOverride) return false;
    }
    return origUpdate.apply(this, args);
  };
})();
`;

const sha256 = buf => createHash('sha256').update(buf).digest('hex');

function clamp(v, lo, hi) {
  if (!Number.isFinite(v)) return lo;
  return Math.max(lo, Math.min(hi, v));
}

function sanitizeSlug(raw, fallback) {
  const s = String(raw || '').trim().replace(/[^a-zA-Z0-9_-]+/g, '_').replace(/^_+|_+$/g, '').slice(0, 48);
  return s || fallback;
}

function parseCli(argv) {
  const pos = [];
  const opts = {
    planPath: null,
    planJson: null,
    reportName: 'inspect_report.json',
    prefix: '',
    priorShot: null,
    viewport: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const tok = argv[i];
    if (tok === '--plan' && i + 1 < argv.length) {
      opts.planPath = argv[++i];
    } else if (tok === '--plan-json' && i + 1 < argv.length) {
      opts.planJson = argv[++i];
    } else if (tok === '--report' && i + 1 < argv.length) {
      opts.reportName = path.basename(argv[++i]);
    } else if (tok === '--prefix' && i + 1 < argv.length) {
      opts.prefix = sanitizeSlug(argv[++i], '');
    } else if (tok === '--prior-shot' && i + 1 < argv.length) {
      opts.priorShot = argv[++i];
    } else if (tok === '--viewport' && i + 1 < argv.length) {
      opts.viewport = argv[++i];
    } else if (!tok.startsWith('-')) {
      pos.push(tok);
    }
  }
  if (pos.length < 2) {
    console.error('Usage: node judge_inspect_threejs.cjs <htmlPath> <outDir> [--plan <plan.json> | --plan-json <json>]');
    process.exit(2);
  }
  return { htmlPath: path.resolve(pos[0]), outDir: path.resolve(pos[1]), opts };
}

function resolveLocalThreeAsset(urlStr) {
  let u;
  try {
    u = new URL(urlStr);
  } catch {
    return null;
  }
  const p = decodeURIComponent(u.pathname || '');
  const host = (u.hostname || '').toLowerCase();

  let rel = null;
  if (p.startsWith('/__three__/')) {
    rel = p.slice('/__three__/'.length);
  } else if (p.startsWith('/vendor/three/')) {
    rel = p.slice('/vendor/three/'.length);
    if (
      rel === 'three.module.js' ||
      rel === 'three.module.min.js' ||
      rel === 'three.core.js' ||
      rel === 'three.core.min.js'
    ) {
      rel = `build/${rel}`;
    } else if (rel.startsWith('addons/')) {
      rel = `examples/jsm/${rel.slice('addons/'.length)}`;
    }
  } else if (
    host === 'cdn.jsdelivr.net' ||
    host === 'unpkg.com' ||
    host === 'esm.sh' ||
    host === 'threejs.org'
  ) {
    const m = p.match(/(?:^|\/)(?:npm\/)?three(?:@[^/]+)?\/(.+)$/i);
    if (m) {
      rel = m[1];
      if (rel.startsWith('addons/')) rel = `examples/jsm/${rel.slice('addons/'.length)}`;
    } else if (/\/three(?:@[^/]+)?$/i.test(p)) {
      rel = 'build/three.module.js';
    }
  } else if (host === 'cdnjs.cloudflare.com') {
    const m = p.match(/\/ajax\/libs\/three\.js\/[^/]+\/(.+)$/i);
    if (m) {
      const sub = m[1];
      if (sub === 'three.module.js' || sub === 'three.module.min.js' || sub === 'three.min.js') {
        rel = `build/${sub === 'three.min.js' ? 'three.module.min.js' : sub}`;
      } else {
        rel = sub;
      }
    }
  }

  if (!rel) return null;
  rel = rel.replace(/^\/+/, '');
  const candidates = [rel];
  if (!path.extname(rel)) candidates.push(`${rel}.js`);
  if (rel.startsWith('addons/')) candidates.push(`examples/jsm/${rel.slice('addons/'.length)}`);
  for (const c of candidates) {
    const abs = path.resolve(THREE_PKG_ROOT, c);
    if (abs.startsWith(THREE_PKG_ROOT + path.sep) && fs.existsSync(abs) && fs.statSync(abs).isFile()) {
      return abs;
    }
  }
  return null;
}

function readLocalThreeAssetWithHook(absPath) {
  if (absPath === THREE_MODULE_ABS || absPath === THREE_MODULE_MIN_ABS) {
    let src = fs.readFileSync(THREE_MODULE_ABS, 'utf8');
    // Three.js r180 defines `this.render = function ( scene, camera )` inside WebGLRenderer's constructor
    // rather than on WebGLRenderer.prototype, so subclass WebGLRenderer in-memory to wrap `this.render`.
    if (src.includes('class WebGLRenderer {')) {
      src = src.replace('class WebGLRenderer {', 'class __JudgeOrigWebGLRenderer {');
      const wrapperCls = `
class WebGLRenderer extends __JudgeOrigWebGLRenderer {
  constructor(...args) {
    super(...args);
    if (typeof this.render === 'function') {
      const __judgeOrigRender = this.render.bind(this);
      this.render = (scene, camera) => {
        if (typeof window !== 'undefined' && typeof window.__judgeOnBeforeRender === 'function') {
          window.__judgeOnBeforeRender(this, scene, camera);
        }
        return __judgeOrigRender(scene, camera);
      };
    }
  }
}
`;
      const lastExp = src.lastIndexOf('\nexport {');
      if (lastExp !== -1) {
        src = src.slice(0, lastExp) + '\n' + wrapperCls + src.slice(lastExp);
      } else {
        src = src + '\n' + wrapperCls;
      }
    }
    return Buffer.from(src + '\n' + THREE_HOOK_SUFFIX, 'utf8');
  }
  if (absPath === ORBIT_CONTROLS_ABS) {
    const src = fs.readFileSync(ORBIT_CONTROLS_ABS, 'utf8');
    return Buffer.from(src + '\n' + ORBIT_CONTROLS_HOOK_SUFFIX, 'utf8');
  }
  return fs.readFileSync(absPath);
}

function prepareHtmlForServing(rawHtml) {
  const hasImportMap = /<script[^>]*type=["']importmap["'][^>]*>/i.test(rawHtml);
  if (!hasImportMap && /from\s+['"]three(\/addons\/)?/.test(rawHtml)) {
    const inject = `<script type="importmap">\n${JSON.stringify({
      imports: {
        three: '/__three__/build/three.module.js',
        'three/addons/': '/__three__/examples/jsm/',
      },
    }, null, 2)}\n</script>\n`;
    if (/<head[^>]*>/i.test(rawHtml)) {
      return rawHtml.replace(/<head[^>]*>/i, m => `${m}\n${inject}`);
    }
    return inject + rawHtml;
  }
  return rawHtml;
}

function startStaticServer(wsDir, entryHtmlContent) {
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      const urlPath = decodeURIComponent((req.url || '/').split('?')[0]);
      if (urlPath === '/' || urlPath === '/_entry.html') {
        res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' });
        res.end(entryHtmlContent);
        return;
      }
      const localThree = resolveLocalThreeAsset(`http://127.0.0.1${urlPath}`);
      if (localThree) {
        const ext = path.extname(localThree).toLowerCase();
        const body = readLocalThreeAssetWithHook(localThree);
        res.writeHead(200, { 'Content-Type': MIME_BY_EXT[ext] || 'application/octet-stream' });
        res.end(body);
        return;
      }
      const rel = urlPath.replace(/^\/+/, '');
      const abs = path.resolve(wsDir, rel);
      if (abs.startsWith(wsDir + path.sep) && fs.existsSync(abs) && fs.statSync(abs).isFile()) {
        const ext = path.extname(abs).toLowerCase();
        res.writeHead(200, { 'Content-Type': MIME_BY_EXT[ext] || 'application/octet-stream' });
        fs.createReadStream(abs).pipe(res);
        return;
      }
      res.writeHead(404);
      res.end('Not Found');
    });
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

function analyzeCenterPixels(pngPath) {
  const w = 240;
  const h = 135;
  const res = spawnSync(FFMPEG_BIN, [
    '-v', 'error', '-threads', '2', '-filter_threads', '2', '-i', pngPath,
    '-vf', `scale=${w}:${h}`, '-threads', '2', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-',
  ], { maxBuffer: 4 * 1024 * 1024, timeout: 15000 });
  const buf = res.stdout;
  if (!buf || buf.length < w * h * 3) {
    return { center_std: 0, fg_ratio: 0, edge_p95: 0, mean_lum: 0, canvas_non_empty: false };
  }
  const y0 = Math.floor(h * 0.12);
  const y1 = Math.floor(h * 0.86);
  const x0 = Math.floor(w * 0.06);
  const x1 = Math.floor(w * 0.94);
  const br = [];
  const bg = [];
  const bb = [];
  const pushBg = (x, y) => {
    const i = (y * w + x) * 3;
    br.push(buf[i]);
    bg.push(buf[i + 1]);
    bb.push(buf[i + 2]);
  };
  for (let x = x0; x < x1; x++) { pushBg(x, y0); pushBg(x, y1 - 1); }
  for (let y = y0; y < y1; y++) { pushBg(x0, y); pushBg(x1 - 1, y); }
  br.sort((a, b) => a - b);
  bg.sort((a, b) => a - b);
  bb.sort((a, b) => a - b);
  const mid = br.length >> 1;
  const bgr = br[mid];
  const bgg = bg[mid];
  const bgb = bb[mid];

  let fgCnt = 0;
  let total = 0;
  let sumL = 0;
  let sumL2 = 0;
  const grads = [];
  for (let y = y0; y < y1 - 1; y++) {
    for (let x = x0; x < x1 - 1; x++) {
      const i = (y * w + x) * 3;
      const r = buf[i];
      const g = buf[i + 1];
      const b = buf[i + 2];
      const dr = r - bgr;
      const dg = g - bgg;
      const db = b - bgb;
      if (dr * dr + dg * dg + db * db > 18 * 18) fgCnt++;
      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      sumL += lum;
      sumL2 += lum * lum;
      total++;
      const iR = (y * w + (x + 1)) * 3;
      const iD = ((y + 1) * w + x) * 3;
      const gx = (Math.abs(r - buf[iR]) + Math.abs(g - buf[iR + 1]) + Math.abs(b - buf[iR + 2])) / 3;
      const gy = (Math.abs(r - buf[iD]) + Math.abs(g - buf[iD + 1]) + Math.abs(b - buf[iD + 2])) / 3;
      grads.push(gx + gy);
    }
  }
  const meanL = sumL / Math.max(1, total);
  const centerStd = Math.sqrt(Math.max(0, sumL2 / Math.max(1, total) - meanL * meanL));
  const fgRatio = fgCnt / Math.max(1, total);
  grads.sort((a, b) => a - b);
  const edgeP95 = grads.length ? grads[Math.floor(grads.length * 0.95)] : 0;
  const canvasNonEmpty = fgRatio >= 0.012 && edgeP95 >= 4.0;
  return {
    center_std: Number(centerStd.toFixed(2)),
    fg_ratio: Number(fgRatio.toFixed(4)),
    edge_p95: Number(edgeP95.toFixed(2)),
    mean_lum: Number(meanL.toFixed(1)),
    canvas_non_empty: canvasNonEmpty,
  };
}

function rmsImageDiff(pngA, pngB) {
  if (!pngA || !pngB || !fs.existsSync(pngA) || !fs.existsSync(pngB)) return null;
  const w = 240;
  const h = 135;
  const load = p => spawnSync(FFMPEG_BIN, [
    '-v', 'error', '-threads', '2', '-filter_threads', '2', '-i', p,
    '-vf', `scale=${w}:${h}`, '-threads', '2', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-',
  ], { maxBuffer: 4 * 1024 * 1024, timeout: 15000 }).stdout;
  const a = load(pngA);
  const b = load(pngB);
  if (!a || !b || a.length !== b.length || a.length === 0) return null;
  let sumSq = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sumSq += d * d;
  }
  return Number(Math.sqrt(sumSq / a.length).toFixed(2));
}

function basisRotationDeltaDeg(bA, bB) {
  if (!bA || !bB || bA.length !== 9 || bB.length !== 9) return 0;
  // trace(R_A^T * R_B) = sum_i dot(col_i(A), col_i(B))
  let tr = 0;
  for (let i = 0; i < 9; i++) tr += bA[i] * bB[i];
  const cosTheta = Math.max(-1, Math.min(1, (tr - 1) * 0.5));
  return Number(((Math.acos(cosTheta) * 180) / Math.PI).toFixed(2));
}

function diffSceneSnapshots(snapA, snapB) {
  if (!snapA || !snapB || !snapA.hook_active || !snapB.hook_active) {
    return null;
  }
  const pa = snapA.part_transforms || {};
  const pb = snapB.part_transforms || {};
  const movers = [];
  let visChanges = 0;
  let emissiveChanges = 0;

  for (const pid of Object.keys(pb)) {
    const a = pa[pid];
    const b = pb[pid];
    if (!a || !b) continue;
    const dx = b.pos[0] - a.pos[0];
    const dy = b.pos[1] - a.pos[1];
    const dz = b.pos[2] - a.pos[2];
    const transDelta = Number(Math.hypot(dx, dy, dz).toFixed(4));
    const rotDeg = basisRotationDeltaDeg(a.basis, b.basis);
    const emDelta = Number(Math.abs((b.emissive_intensity || 0) - (a.emissive_intensity || 0)).toFixed(4));
    const visChanged = a.visible !== b.visible;
    if (visChanged) visChanges++;
    if (emDelta > 0.01) emissiveChanges++;
    if (transDelta > 0.002 || rotDeg > 0.5 || emDelta > 0.01 || visChanged) {
      movers.push({
        part: pid,
        geom_type: b.geom_type,
        translation_delta: transDelta,
        rotation_delta_deg: rotDeg,
        emissive_delta: emDelta,
        visibility_changed: visChanged,
      });
    }
  }
  movers.sort((x, y) => (y.rotation_delta_deg + y.translation_delta * 20 + y.emissive_delta * 10) - (x.rotation_delta_deg + x.translation_delta * 20 + x.emissive_delta * 10));

  let lightChanges = 0;
  const la = snapA.lights || [];
  const lb = snapB.lights || [];
  for (let i = 0; i < Math.max(la.length, lb.length); i++) {
    const x = la[i];
    const y = lb[i];
    if (!x || !y || Math.abs(x.intensity - y.intensity) > 0.02 || x.color_hex !== y.color_hex) {
      lightChanges++;
    }
  }

  let camDelta = 0;
  if (snapA.camera_state && snapB.camera_state) {
    const ca = snapA.camera_state.pos;
    const cb = snapB.camera_state.pos;
    camDelta = Number(Math.hypot(cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]).toFixed(3));
  }

  return {
    moving_part_count: movers.length,
    visibility_changes: visChanges,
    emissive_changes: emissiveChanges,
    light_changes: lightChanges,
    bg_changed: snapA.scene_bg_hex !== snapB.scene_bg_hex,
    camera_moved_delta: camDelta,
    top_moving_parts: movers.slice(0, 8),
  };
}

function summarizeSceneTelemetry(snap) {
  if (!snap || !snap.hook_active) {
    return { hook_active: false };
  }
  return {
    hook_active: true,
    render_count: snap.render_count,
    has_orbit_controls: snap.has_orbit_controls,
    mesh_count: snap.mesh_count,
    instanced_mesh_count: snap.instanced_mesh_count,
    points_count: snap.points_count,
    line_count: snap.line_count,
    total_vertices: snap.total_vertices,
    total_triangles: snap.total_triangles,
    geometry_types: snap.geometry_types,
    material_types: snap.material_types,
    material_features: snap.material_features,
    lights: snap.lights,
    subject_bbox: snap.subject_bbox,
    scene_bg_hex: snap.scene_bg_hex,
    camera_state: snap.camera_state,
  };
}

function loadPlan(opts) {
  let raw = null;
  if (opts.planPath) {
    raw = JSON.parse(fs.readFileSync(path.resolve(opts.planPath), 'utf8'));
  } else if (opts.planJson) {
    raw = JSON.parse(opts.planJson);
  } else {
    raw = { actions: [{ type: 'overview', name: 'overview', t_sec: 1.0, capture: true }] };
  }
  if (Array.isArray(raw)) {
    raw = { actions: raw };
  }
  const actions = Array.isArray(raw.actions) && raw.actions.length > 0
    ? raw.actions.slice(0, 12)
    : [{ type: 'overview', name: 'overview', t_sec: 1.0, capture: true }];

  let width = 960;
  let height = 540;
  if (raw.viewport && typeof raw.viewport === 'object') {
    width = clamp(Math.round(Number(raw.viewport.width || 960)), 320, 1440);
    height = clamp(Math.round(Number(raw.viewport.height || 540)), 240, 1080);
  }
  if (opts.viewport && /^\d+x\d+$/i.test(opts.viewport)) {
    const [vw, vh] = opts.viewport.toLowerCase().split('x').map(Number);
    width = clamp(vw, 320, 1440);
    height = clamp(vh, 240, 1080);
  }
  const shotPrefix = opts.prefix || sanitizeSlug(raw.shot_prefix || '', '');
  const priorShot = opts.priorShot || raw.prior_shot || null;
  const maxShots = clamp(Math.round(Number(raw.max_shots || 4)), 1, 8);
  return { actions, viewport: { width, height }, shotPrefix, priorShot, maxShots };
}

async function stepVirtualFrames(page, count, dtMs = 20) {
  return await page.evaluate(({ n, dt }) => {
    for (let i = 0; i < n; i++) {
      if (typeof window.__stepVirtualFrame === 'function') {
        window.__stepVirtualFrame(dt);
      }
    }
    return Number(window.__virtualNowMs || 0);
  }, { n: count, dt: dtMs });
}

async function advanceVirtualTimeTo(page, targetSec) {
  const curMs = await page.evaluate(() => Number(window.__virtualNowMs || 0));
  const targetMs = Math.max(0, Number(targetSec) * 1000);
  const deltaMs = targetMs - curMs;
  if (deltaMs <= 1) {
    await stepVirtualFrames(page, 2, 20);
    return { nowMs: await page.evaluate(() => Number(window.__virtualNowMs || 0)), advancedMs: 0 };
  }
  const steps = clamp(Math.ceil(deltaMs / 150), 2, 16);
  const dt = deltaMs / steps;
  const nowMs = await stepVirtualFrames(page, steps, dt);
  return { nowMs, advancedMs: Number(deltaMs.toFixed(1)) };
}

async function takeSceneSnapshot(page) {
  return await page.evaluate(() => {
    if (window.__judgeThreeInspect && typeof window.__judgeThreeInspect.snapshotSceneGraph === 'function') {
      try { return window.__judgeThreeInspect.snapshotSceneGraph(); } catch { return { hook_active: false }; }
    }
    return { hook_active: false };
  });
}

async function getCanvasGeometry(page, vp) {
  return await page.evaluate(({ w, h }) => {
    const c = document.querySelector('canvas');
    if (!c) {
      return { found: false, cx: w / 2, cy: h / 2, left: 0, top: 0, width: w, height: h };
    }
    const r = c.getBoundingClientRect();
    const width = r.width > 10 ? r.width : w;
    const height = r.height > 10 ? r.height : h;
    const left = Number.isFinite(r.left) ? r.left : 0;
    const top = Number.isFinite(r.top) ? r.top : 0;
    return {
      found: true,
      cx: left + width / 2,
      cy: top + height / 2,
      left,
      top,
      width: Math.round(width),
      height: Math.round(height),
    };
  }, vp);
}

async function discoverInteractiveControls(page) {
  return await page.evaluate(() => {
    const els = Array.from(
      document.querySelectorAll('button, input, select, [role="button"], [role="slider"]')
    );
    const results = [];
    const seen = new Set();
    for (let idx = 0; idx < els.length && results.length < 24; idx++) {
      const el = els[idx];
      const style = window.getComputedStyle(el);
      if (style.display === 'none' || style.visibility === 'hidden' || Number(style.opacity) === 0) {
        continue;
      }
      const r = el.getBoundingClientRect();
      if (r.width < 2 || r.height < 2) continue;

      const tag = el.tagName.toLowerCase();
      const id = (el.id || '').trim();
      let selector = '';
      if (id && /^[a-zA-Z_][a-zA-Z0-9_-]*$/.test(id)) {
        selector = `#${id}`;
      } else {
        const sameTag = Array.from(document.querySelectorAll(tag));
        const pos = sameTag.indexOf(el) + 1;
        selector = `${tag}:nth-of-type(${pos})`;
      }
      if (seen.has(selector)) continue;
      seen.add(selector);

      let labelText = '';
      if (id) {
        const lbl = document.querySelector(`label[for="${CSS.escape(id)}"]`);
        if (lbl) labelText = (lbl.textContent || '').trim().replace(/\s+/g, ' ').slice(0, 60);
      }
      if (!labelText && el.closest('label')) {
        labelText = (el.closest('label').textContent || '').trim().replace(/\s+/g, ' ').slice(0, 60);
      }
      const text = (el.textContent || el.getAttribute('aria-label') || el.getAttribute('title') || '')
        .trim()
        .replace(/\s+/g, ' ')
        .slice(0, 60);

      const item = {
        selector,
        tag,
        type: (el.getAttribute('type') || (tag === 'button' ? 'button' : tag)).toLowerCase(),
        id: id || null,
        text: text || null,
        label: labelText || null,
        bbox: {
          x: Math.round(r.left),
          y: Math.round(r.top),
          w: Math.round(r.width),
          h: Math.round(r.height),
        },
      };
      if (tag === 'input' || tag === 'select') {
        item.value = el.type === 'checkbox' ? Boolean(el.checked) : String(el.value ?? '');
        if (el.min !== '') item.min = el.min;
        if (el.max !== '') item.max = el.max;
        if (el.step !== '') item.step = el.step;
      }
      results.push(item);
    }
    return results;
  });
}

async function performDrag(page, vp, rect, { dx, dy, steps, button, startX, startY }) {
  const margin = 12;
  const maxSpanX = Math.max(80, vp.width - margin * 2 - 40);
  const maxSpanY = Math.max(80, vp.height - margin * 2 - 40);
  const segs = Math.max(1, Math.ceil(Math.max(Math.abs(dx) / maxSpanX, Math.abs(dy) / maxSpanY)));
  const segDx = dx / segs;
  const segDy = dy / segs;
  const segSteps = Math.max(2, Math.round(steps / segs));

  for (let s = 0; s < segs; s++) {
    let sx = typeof startX === 'number' ? startX : rect.cx - segDx * 0.45;
    let sy = typeof startY === 'number' ? startY : rect.cy - segDy * 0.45;
    sx = clamp(sx, margin, vp.width - margin);
    sy = clamp(sy, margin, vp.height - margin);
    const ex = clamp(sx + segDx, margin, vp.width - margin);
    const ey = clamp(sy + segDy, margin, vp.height - margin);

    await page.mouse.move(sx, sy);
    await page.mouse.down({ button });
    await page.mouse.move(ex, ey, { steps: segSteps });
    await page.mouse.up({ button });
    await stepVirtualFrames(page, 3, 25);
  }
  await stepVirtualFrames(page, 5, 25);
}

(async () => {
  const tStart = Date.now();
  const { htmlPath, outDir, opts } = parseCli(process.argv.slice(2));
  fs.mkdirSync(outDir, { recursive: true });
  const plan = loadPlan(opts);

  const wsDir = path.dirname(htmlPath);
  const rawHtml = fs.readFileSync(htmlPath, 'utf8');
  const servedHtml = prepareHtmlForServing(rawHtml);

  const { server, port } = await startStaticServer(wsDir, servedHtml);
  const consoleErrors = [];
  const pageErrors = [];
  const actionErrors = [];
  const actionLog = [];
  const shots = [];
  const hudStateDiffs = [];
  const motionTelemetry = [];
  let interactiveControls = [];
  let canvasInfo = { found: false, width: 0, height: 0 };
  let lastShotAbs = plan.priorShot && fs.existsSync(plan.priorShot) ? path.resolve(plan.priorShot) : null;
  let lastPixelStats = { center_std: 0, fg_ratio: 0, edge_p95: 0, mean_lum: 0, canvas_non_empty: false };
  let maxDiffRms = null;
  let latestSnap = null;
  let baselineSnap = null;

  const launchArgs = [
    '--disable-dev-shm-usage',
    '--use-gl=angle',
    '--use-angle=swiftshader',
    '--enable-unsafe-swiftshader',
  ];
  if (process.env.BENCH_DOCKER_SANDBOX === '1') {
    launchArgs.push('--no-sandbox');
  }
  const browser = await chromium.launch({ headless: true, args: launchArgs });

  try {
    const context = await browser.newContext({ viewport: plan.viewport });

    await context.route('**/*', route => {
      const reqUrl = route.request().url();
      if (
        reqUrl.startsWith(`http://127.0.0.1:${port}/`) ||
        reqUrl.startsWith('data:') ||
        reqUrl.startsWith('blob:')
      ) {
        return route.continue();
      }
      const localThree = resolveLocalThreeAsset(reqUrl);
      if (localThree) {
        const ext = path.extname(localThree).toLowerCase();
        return route.fulfill({
          status: 200,
          contentType: MIME_BY_EXT[ext] || 'application/javascript; charset=utf-8',
          body: readLocalThreeAssetWithHook(localThree),
        });
      }
      if (/fonts\.(?:googleapis|gstatic)\.com/i.test(reqUrl)) {
        return route.fulfill({ status: 200, contentType: 'text/css', body: '' });
      }
      return route.abort('blockedbyclient');
    });

    await context.addInitScript(() => {
      let virtualNow = 0;
      let nextId = 1;
      let queue = new Map();
      window.__virtualNowMs = 0;
      performance.now = () => virtualNow;
      Date.now = () => 1700000000000 + Math.floor(virtualNow);
      window.requestAnimationFrame = cb => {
        const id = nextId++;
        queue.set(id, cb);
        return id;
      };
      window.cancelAnimationFrame = id => { queue.delete(id); };
      window.__stepVirtualFrame = dtMs => {
        virtualNow += dtMs;
        window.__virtualNowMs = virtualNow;
        const batch = Array.from(queue.entries());
        queue = new Map();
        for (const [, cb] of batch) {
          try { cb(virtualNow); } catch (e) { setTimeout(() => { throw e; }, 0); }
        }
        return batch.length;
      };
    });

    const page = await context.newPage();
    page.on('pageerror', e => pageErrors.push(String(e.message || e)));
    page.on('console', m => {
      if (m.type() === 'error') consoleErrors.push(String(m.text() || ''));
    });

    async function loadFreshScene() {
      await page.goto(`http://127.0.0.1:${port}/_entry.html`, { waitUntil: 'networkidle', timeout: 30000 })
        .catch(e => actionErrors.push(`goto: ${e.message}`));
      await page.waitForTimeout(350);
      await stepVirtualFrames(page, 2, 25);
    }

    await loadFreshScene();
    canvasInfo = await getCanvasGeometry(page, plan.viewport);
    interactiveControls = await discoverInteractiveControls(page);
    baselineSnap = await takeSceneSnapshot(page);
    latestSnap = baselineSnap;

    const anyExplicitCapture = plan.actions.some(a => typeof a.capture === 'boolean');
    const usedNames = new Set();

    for (let idx = 0; idx < plan.actions.length; idx++) {
      const act = plan.actions[idx] || {};
      const actType = String(act.type || 'overview').toLowerCase();
      const isLast = idx === plan.actions.length - 1;
      const meta = { index: idx, type: actType, ok: true };
      const preSnap = latestSnap;
      const preTimeSec = Number(((await page.evaluate(() => Number(window.__virtualNowMs || 0))) / 1000).toFixed(3));

      try {
        const rect = await getCanvasGeometry(page, plan.viewport);
        if (actType === 'overview') {
          const targetSec = act.t_sec !== undefined ? clamp(Number(act.t_sec), 0, 60) : 1.0;
          const adv = await advanceVirtualTimeTo(page, targetSec);
          meta.t_sec = Number((adv.nowMs / 1000).toFixed(3));
        } else if (actType === 'set_camera') {
          const camRes = await page.evaluate(spec => {
            if (!window.__judgeThreeInspect) return { ok: false, error: 'Three.js runtime hook unavailable' };
            return window.__judgeThreeInspect.setJudgeCamera(spec);
          }, {
            azimuth_deg: act.azimuth_deg ?? 40,
            elevation_deg: act.elevation_deg ?? 22,
            distance_scale: act.distance_scale ?? 1.0,
            target_offset: act.target_offset ?? [0, 0, 0],
            fov_deg: act.fov_deg,
          });
          if (!camRes.ok) throw new Error(camRes.error || 'set_camera failed');
          await stepVirtualFrames(page, 2, 20);
          Object.assign(meta, camRes);
        } else if (actType === 'set_time') {
          const curMs = await page.evaluate(() => Number(window.__virtualNowMs || 0));
          let targetSec;
          if (act.dt_sec !== undefined && act.t_sec === undefined) {
            targetSec = curMs / 1000 + clamp(Number(act.dt_sec), 0.02, 30);
          } else {
            targetSec = clamp(Number(act.t_sec ?? 2.0), 0, 60);
          }
          let reloaded = false;
          if (targetSec * 1000 + 5 < curMs) {
            await loadFreshScene();
            reloaded = true;
            meta.reloaded_for_earlier_time = true;
          }
          const adv = await advanceVirtualTimeTo(page, targetSec);
          meta.t_sec = Number((adv.nowMs / 1000).toFixed(3));
          const postSnap = await takeSceneSnapshot(page);
          if (!reloaded) {
            const diff = diffSceneSnapshots(preSnap, postSnap);
            if (diff) {
              motionTelemetry.push({ from_t_sec: preTimeSec, to_t_sec: meta.t_sec, ...diff });
              meta.moving_part_count = diff.moving_part_count;
            }
          }
          latestSnap = postSnap;
        } else if (actType === 'orbit') {
          await page.evaluate(() => { window.__judgeThreeInspect?.clearJudgeCamera(); });
          const dx = clamp(Number(act.dx ?? 200), -1200, 1200);
          const dy = clamp(Number(act.dy ?? 0), -600, 600);
          const steps = clamp(Math.round(Number(act.steps ?? 10)), 2, 40);
          await performDrag(page, plan.viewport, rect, {
            dx,
            dy,
            steps,
            button: 'left',
            startX: act.x,
            startY: act.y,
          });
          meta.dx = dx;
          meta.dy = dy;
          meta.steps = steps;
        } else if (actType === 'pan') {
          await page.evaluate(() => { window.__judgeThreeInspect?.clearJudgeCamera(); });
          const dx = clamp(Number(act.dx ?? 120), -800, 800);
          const dy = clamp(Number(act.dy ?? 0), -500, 500);
          const steps = clamp(Math.round(Number(act.steps ?? 10)), 2, 40);
          await performDrag(page, plan.viewport, rect, {
            dx,
            dy,
            steps,
            button: 'right',
            startX: act.x,
            startY: act.y,
          });
          meta.dx = dx;
          meta.dy = dy;
          meta.steps = steps;
        } else if (actType === 'zoom') {
          await page.evaluate(() => { window.__judgeThreeInspect?.clearJudgeCamera(); });
          const wheelDelta = clamp(Number(act.wheel_delta ?? -360), -3000, 3000);
          const steps = clamp(Math.round(Number(act.steps ?? 3)), 1, 8);
          const mx = clamp(typeof act.x === 'number' ? act.x : rect.cx, 4, plan.viewport.width - 4);
          const my = clamp(typeof act.y === 'number' ? act.y : rect.cy, 4, plan.viewport.height - 4);
          await page.mouse.move(mx, my);
          for (let s = 0; s < steps; s++) {
            await page.mouse.wheel(0, wheelDelta / steps);
            await stepVirtualFrames(page, 1, 25);
          }
          await stepVirtualFrames(page, 5, 25);
          meta.wheel_delta = wheelDelta;
          meta.steps = steps;
        } else if (actType === 'click') {
          if (act.selector) {
            meta.selector = String(act.selector);
            const loc = page.locator(String(act.selector)).first();
            try {
              await loc.click({ timeout: 5000 });
            } catch {
              const fallbackOk = await page.evaluate(sel => {
                const el = document.querySelector(sel);
                if (!el) return false;
                el.click();
                return true;
              }, String(act.selector));
              if (!fallbackOk) throw new Error(`selector not found: ${act.selector}`);
            }
          } else if (typeof act.x === 'number' && typeof act.y === 'number') {
            const mx = clamp(act.x, 1, plan.viewport.width - 1);
            const my = clamp(act.y, 1, plan.viewport.height - 1);
            meta.x = mx;
            meta.y = my;
            await page.mouse.click(mx, my);
          } else {
            throw new Error('click requires selector or numeric x,y');
          }
          await stepVirtualFrames(page, 5, 25);
          const postSnap = await takeSceneSnapshot(page);
          const diff = diffSceneSnapshots(preSnap, postSnap);
          if (diff) {
            hudStateDiffs.push({ action: 'click', selector: meta.selector || `${meta.x},${meta.y}`, ...diff });
            meta.hud_diff_moving_parts = diff.moving_part_count;
            meta.hud_diff_light_changes = diff.light_changes;
          }
          latestSnap = postSnap;
        } else if (actType === 'set_input') {
          if (!act.selector || act.value === undefined) {
            throw new Error('set_input requires selector and value');
          }
          meta.selector = String(act.selector);
          meta.value = String(act.value);
          const res = await page.evaluate(({ sel, val }) => {
            const el = document.querySelector(sel);
            if (!el) return { ok: false, error: `selector not found: ${sel}` };
            if (el.type === 'checkbox') {
              el.checked = val === 'true' || val === '1' || val === true;
            } else {
              el.value = String(val);
            }
            el.dispatchEvent(new Event('input', { bubbles: true }));
            el.dispatchEvent(new Event('change', { bubbles: true }));
            return { ok: true, value: el.type === 'checkbox' ? el.checked : el.value };
          }, { sel: String(act.selector), val: act.value });
          if (!res.ok) throw new Error(res.error);
          meta.applied_value = res.value;
          await stepVirtualFrames(page, 5, 25);
          const postSnap = await takeSceneSnapshot(page);
          const diff = diffSceneSnapshots(preSnap, postSnap);
          if (diff) {
            hudStateDiffs.push({ action: 'set_input', selector: meta.selector, value: meta.value, ...diff });
            meta.hud_diff_moving_parts = diff.moving_part_count;
            meta.hud_diff_light_changes = diff.light_changes;
          }
          latestSnap = postSnap;
        } else {
          throw new Error(`unknown action type: ${actType}`);
        }
      } catch (e) {
        meta.ok = false;
        meta.error = String(e.message || e);
        actionErrors.push(`action[${idx}:${actType}]: ${meta.error}`);
      }

      if (actType !== 'set_time' && actType !== 'click' && actType !== 'set_input') {
        latestSnap = await takeSceneSnapshot(page);
        if (actType === 'overview') {
          const diff = diffSceneSnapshots(baselineSnap, latestSnap);
          if (diff && diff.moving_part_count > 0) {
            motionTelemetry.push({ from_t_sec: 0.05, to_t_sec: meta.t_sec ?? 1.0, ...diff });
          }
        }
      }

      let shouldCapture;
      if (typeof act.capture === 'boolean') {
        shouldCapture = act.capture;
      } else if (anyExplicitCapture) {
        shouldCapture = false;
      } else {
        shouldCapture =
          isLast ||
          actType === 'overview' ||
          actType === 'set_camera' ||
          actType === 'set_time' ||
          actType === 'click' ||
          actType === 'set_input';
      }
      if (isLast && shots.length === 0) {
        shouldCapture = true;
      }

      if (shouldCapture && shots.length < plan.maxShots) {
        const baseName = sanitizeSlug(act.name || `${actType}_${idx}`, `shot_${idx}`);
        let stem = plan.shotPrefix ? `${plan.shotPrefix}_${baseName}` : baseName;
        let suffix = 1;
        while (usedNames.has(stem)) {
          stem = `${plan.shotPrefix ? `${plan.shotPrefix}_` : ''}${baseName}_${suffix++}`;
        }
        usedNames.add(stem);
        const filename = `${stem}.png`;
        const absPath = path.join(outDir, filename);

        await page.screenshot({ path: absPath, timeout: 30000 });
        const stats = analyzeCenterPixels(absPath);
        lastPixelStats = stats;
        const diffRms = lastShotAbs ? rmsImageDiff(lastShotAbs, absPath) : null;
        if (diffRms !== null) {
          maxDiffRms = maxDiffRms === null ? diffRms : Math.max(maxDiffRms, diffRms);
        }
        const nowMs = await page.evaluate(() => Number(window.__virtualNowMs || 0));
        const shotRec = {
          name: baseName,
          filename,
          action_index: idx,
          action_type: actType,
          t_sec: Number((nowMs / 1000).toFixed(3)),
          canvas_non_empty: stats.canvas_non_empty,
          pixel_stats: stats,
          pixel_diff_rms: diffRms,
          sha256: sha256(fs.readFileSync(absPath)).slice(0, 16),
        };
        shots.push(shotRec);
        meta.shot = filename;
        meta.pixel_diff_rms = diffRms;
        lastShotAbs = absPath;
      }

      actionLog.push(meta);
    }

    interactiveControls = await discoverInteractiveControls(page);
    await context.close();
  } catch (e) {
    actionErrors.push(`fatal: ${e.message}`);
  } finally {
    await browser.close().catch(() => {});
    if (typeof server.closeAllConnections === 'function') server.closeAllConnections();
    server.close();
  }

  const allErrors = [
    ...pageErrors.map(e => `pageerror: ${e}`),
    ...consoleErrors.map(e => `console.error: ${e}`),
    ...actionErrors,
  ];
  const report = {
    inspector: 'threejs_active_v2',
    three_version: '0.180.0-local',
    viewport: plan.viewport,
    runtime_clean: consoleErrors.length === 0 && pageErrors.length === 0 && actionErrors.length === 0,
    has_canvas: Boolean(canvasInfo.found),
    canvas_size: { width: canvasInfo.width, height: canvasInfo.height },
    canvas_non_empty: Boolean(shots.length ? shots.some(s => s.canvas_non_empty) : lastPixelStats.canvas_non_empty),
    pixel_stats: lastPixelStats,
    pixel_diff_rms: maxDiffRms,
    console_errors: consoleErrors,
    page_errors: pageErrors,
    action_errors: actionErrors,
    errors: allErrors,
    interactive_controls: interactiveControls,
    scene_telemetry: summarizeSceneTelemetry(latestSnap),
    motion_telemetry: motionTelemetry,
    hud_state_diffs: hudStateDiffs,
    actions: actionLog,
    shots,
    elapsed_s: Number(((Date.now() - tStart) / 1000).toFixed(2)),
  };

  fs.writeFileSync(path.join(outDir, opts.reportName), JSON.stringify(report, null, 2) + '\n');
  console.log(JSON.stringify(report));
  process.exit(0);
})();
