"""Embedded responsive CSS stylesheet for the `agentic-3d-bench` HTML report."""
from __future__ import annotations

CSS_STYLES = """
:root {
  --bg: #f4f6f9;
  --surface: #ffffff;
  --surface-alt: #f8fafc;
  --text: #0f172a;
  --body: #334155;
  --muted: #475569;
  --border: #e2e8f0;
  --base: #64748b;
  --primary: #0f766e;
  --primary-soft: #ecfdf5;
  --pos: #047857;
  --pos-bg: #d1fae5;
  --neg: #b91c1c;
  --neg-bg: #fee2e2;
  --warn: #b45309;
  --warn-bg: #fef3c7;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.5;
  font-size: 14px;
}
.wrap { max-width: 1460px; margin: 0 auto; padding: 22px 20px 64px; }

.hero {
  background: linear-gradient(135deg, #0f172a 0%, #134e4a 100%);
  color: #f8fafc;
  border-radius: 14px;
  padding: 24px 28px;
  margin-bottom: 18px;
  box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
}
.hero h1 { margin: 0 0 8px; font-size: 24px; font-weight: 800; letter-spacing: -0.01em; }
.hero p { margin: 0; color: #cbd5e1; font-size: 14px; }
.hero-meta { display: flex; flex-wrap: wrap; gap: 9px; margin-top: 14px; }
.hero-tag {
  background: rgba(255,255,255,0.12);
  border: 1px solid rgba(255,255,255,0.2);
  padding: 4px 11px;
  border-radius: 999px;
  font-size: 12px;
  color: #e2e8f0;
  font-variant-numeric: tabular-nums;
}

.pw-banner {
  background: var(--surface);
  border: 1px solid #99f6e4;
  border-radius: 12px;
  padding: 14px 18px;
  margin-bottom: 18px;
  box-shadow: 0 2px 6px rgba(15, 118, 110, 0.06);
}
.pw-top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 10px; }
.pw-title { font-size: 14.5px; color: var(--text); }
.pw-score { font-size: 14.5px; font-variant-numeric: tabular-nums; display: flex; align-items: center; gap: 10px; }
.pw-net { padding: 2px 9px; border-radius: 999px; font-size: 12.5px; font-weight: 700; }
.pw-net.pos { background: var(--pos-bg); color: var(--pos); }
.pw-net.neg { background: var(--neg-bg); color: var(--neg); }
.pw-net.neutral { background: var(--surface-alt); color: var(--muted); }
.pw-bar { height: 10px; border-radius: 999px; overflow: hidden; display: flex; background: #e2e8f0; margin-bottom: 10px; }
.pw-seg-g { background: #10b981; }
.pw-seg-s { background: #94a3b8; }
.pw-seg-b { background: #ef4444; }
.pw-chips { display: flex; flex-wrap: wrap; gap: 7px; }
.pw-chip { font-size: 12px; background: var(--surface-alt); border: 1px solid var(--border); border-radius: 6px; padding: 2px 8px; color: var(--muted); }

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
  gap: 13px;
  margin-bottom: 18px;
}
.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 15px 17px;
  font-variant-numeric: tabular-nums;
}
.kpi-label { font-size: 12px; color: var(--muted); font-weight: 600; margin-bottom: 7px; }
.kpi-pair { display: flex; align-items: baseline; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
.kpi-primary { font-size: 22px; font-weight: 800; color: var(--primary); }
.kpi-base, .kpi-sub-val { font-size: 13px; color: var(--base); font-weight: 600; }
.kpi-delta { margin-top: 6px; font-size: 12px; font-weight: 600; }
.kpi-delta.pos { color: var(--pos); }
.kpi-delta.neg { color: var(--neg); }
.kpi-delta.neutral { color: var(--muted); }
.kpi-multi-list { display: flex; flex-direction: column; gap: 5px; }
.kpi-multi-row { display: flex; align-items: center; gap: 6px; font-size: 12.5px; }
.kpi-multi-name { color: var(--muted); margin-right: auto; }

.arm-dot { display: inline-block; width: 9px; height: 9px; border-radius: 999px; flex-shrink: 0; }

.overview-stack { display: flex; flex-direction: column; gap: 16px; margin-bottom: 18px; }
.ctx-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 16px 18px;
}
.ctx-card h3 { margin: 0 0 11px; font-size: 15px; font-weight: 700; }
.table-scroll { overflow-x: auto; }
.mini-tbl { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
.mini-tbl th, .mini-tbl td { padding: 7px 9px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }
.mini-tbl th:first-child, .mini-tbl td:first-child,
.matrix-tbl th:nth-child(2), .matrix-tbl td:nth-child(2),
.matrix-tbl th:nth-child(3), .matrix-tbl td:nth-child(3) { text-align: left; }
.mini-tbl th { color: var(--muted); font-weight: 600; font-size: 12px; background: var(--surface-alt); }
.matrix-tbl td:first-child { display: flex; align-items: center; gap: 7px; }
.matrix-tbl tr.overall-row { background: #f0fdfa; }
.matrix-tbl tr.track-row { background: #f8fafc; }
.matrix-tbl td.sub-arm { padding-left: 24px; color: var(--muted); }
.pos { color: var(--pos); font-weight: 700; }
.neg { color: var(--neg); font-weight: 700; }
.bar-cell { min-width: 120px; }
.mini-bar { height: 8px; border-radius: 999px; background: #e2e8f0; overflow: hidden; }
.mini-bar-fill { height: 100%; background: var(--primary); border-radius: 999px; }

.charts-grid { display: grid; grid-template-columns: 1fr 1.15fr; gap: 16px; margin-bottom: 18px; }
@media (max-width: 1100px) { .charts-grid { grid-template-columns: 1fr; } }
.chart-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px 16px;
  overflow: hidden;
}
.chart-scroll { overflow-x: auto; }
.chart-svg { width: 100%; height: auto; display: block; }
.chart-svg-scroll { width: auto; min-width: 100%; height: auto; }
.chart-title { font-size: 14px; font-weight: 700; fill: var(--text); }
.chart-sub { font-size: 11px; fill: var(--muted); }
.grid-line { stroke: #e2e8f0; stroke-dasharray: 3,3; }
.axis-base { stroke: #94a3b8; stroke-width: 1.2; }
.axis-lbl { font-size: 10px; fill: var(--muted); }
.legend-txt { font-size: 11px; fill: var(--text); font-weight: 600; }
.bar-val { font-size: 9.5px; fill: var(--text); font-weight: 700; }
.axis-x { font-size: 10px; fill: var(--text); font-weight: 600; }
.axis-x-sub { font-size: 8.5px; fill: var(--muted); }
.svg-bar-link { cursor: pointer; }
.svg-bar-link:hover rect { opacity: 0.82; }

.toc-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 12px 16px;
  margin-bottom: 14px;
}
.toc-card summary { cursor: pointer; font-weight: 700; font-size: 14px; color: var(--text); user-select: none; }
.toc-body { margin-top: 12px; display: flex; flex-direction: column; gap: 12px; }
.toc-group-head { display: flex; align-items: center; gap: 8px; margin-bottom: 7px; }
.toc-group-cnt { font-size: 12px; color: var(--muted); font-weight: 600; }
.toc-grid { display: flex; flex-wrap: wrap; gap: 7px; }
.toc-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  text-decoration: none;
  color: var(--text);
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 4px 9px;
  font-size: 12px;
  transition: border-color 0.15s, background 0.15s;
}
.toc-pill:hover { border-color: var(--primary); background: var(--primary-soft); }
.toc-pill.toc-dim { opacity: 0.36; }
.toc-dot { width: 7px; height: 7px; border-radius: 999px; }
.dot-pass { background: #10b981; }
.dot-mixed { background: #f59e0b; }
.dot-fail { background: #ef4444; }
.dot-pending { background: #94a3b8; }
.toc-tier { font-weight: 700; font-size: 11px; color: var(--muted); }
.toc-title { max-width: 170px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.toc-score { font-weight: 700; color: var(--primary); font-variant-numeric: tabular-nums; }
.toc-gsb { font-size: 10px; font-weight: 800; padding: 0 5px; border-radius: 4px; }
.gsb-g { background: var(--pos-bg); color: var(--pos); }
.gsb-s { background: var(--warn-bg); color: var(--warn); }
.gsb-b { background: var(--neg-bg); color: var(--neg); }

.filter-bar {
  position: sticky;
  top: 0;
  z-index: 25;
  background: rgba(244, 246, 249, 0.96);
  backdrop-filter: blur(8px);
  padding: 8px 0;
  margin-bottom: 16px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 7px;
  border-bottom: 1px solid var(--border);
}
.filter-groups { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; }
.filter-btns { display: flex; flex-wrap: wrap; gap: 6px; padding-right: 10px; border-right: 1px solid var(--border); }
.filter-btns:last-child { border-right: none; padding-right: 0; }
.fbtn {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--text);
  border-radius: 999px;
  padding: 5px 12px;
  font-size: 12.5px;
  font-weight: 600;
  cursor: pointer;
}
.fbtn:hover { border-color: var(--primary); }
.fbtn.active { background: var(--primary); color: #fff; border-color: var(--primary); }
.filter-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.search-input {
  border: 1px solid var(--border);
  background: var(--surface);
  border-radius: 999px;
  padding: 6px 13px;
  font-size: 12.5px;
  min-width: 220px;
  color: var(--text);
}
.search-input:focus { outline: 2px solid rgba(15, 118, 110, 0.25); border-color: var(--primary); }
.btn-reset {
  border: 1px solid var(--border);
  background: var(--surface);
  color: var(--muted);
  border-radius: 999px;
  padding: 5px 11px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
}
.btn-reset:hover { color: var(--text); border-color: #94a3b8; }
.filter-count { font-size: 12.5px; color: var(--muted); font-weight: 600; font-variant-numeric: tabular-nums; }

.track-pill { font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 6px; display: inline-block; }
.track-threejs { background: #e0f2fe; color: #0369a1; }
.track-blender { background: #ffedd5; color: #c2410c; }
.tier-mini { font-size: 11px; font-weight: 800; padding: 2px 7px; border-radius: 6px; display: inline-block; }
.tier-l1 { background: #e0f2fe; color: #0369a1; }
.tier-l2 { background: #ccfbf1; color: #0f766e; }
.tier-l3 { background: #ede9fe; color: #6d28d9; }
.tier-l4 { background: #fef3c7; color: #b45309; }

.case-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 18px 20px;
  margin-bottom: 18px;
  box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
  scroll-margin-top: 148px;
}
.case-card.hidden { display: none; }
.case-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 10px; }
.case-id-group { display: flex; align-items: center; flex-wrap: wrap; gap: 8px; }
.case-title { font-size: 17px; font-weight: 800; color: var(--text); }
.case-id-code { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; background: var(--surface-alt); border: 1px solid var(--border); padding: 1px 6px; border-radius: 5px; color: var(--muted); }
.delta-pill { font-size: 12px; font-weight: 700; padding: 2px 9px; border-radius: 999px; background: #f1f5f9; color: var(--muted); }
.delta-pill.pos { background: var(--pos-bg); color: var(--pos); }
.delta-pill.neg { background: var(--neg-bg); color: var(--neg); }
.gsb-pill { font-size: 12px; font-weight: 700; padding: 2px 9px; border-radius: 999px; }
.gsb-pill-g { background: var(--pos-bg); color: var(--pos); }
.gsb-pill-s { background: var(--warn-bg); color: var(--warn); }
.gsb-pill-b { background: var(--neg-bg); color: var(--neg); }
.case-score-summary { font-size: 13px; color: var(--muted); font-variant-numeric: tabular-nums; }
.pw-case-reason {
  margin-bottom: 10px;
  padding: 8px 12px;
  background: #fffbeb;
  border: 1px solid #fde68a;
  border-radius: 8px;
  font-size: 12.5px;
  color: #78350f;
}

.prompt-details {
  margin-bottom: 14px;
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-left: 3px solid #94a3b8;
  border-radius: 8px;
  padding: 8px 12px;
}
.prompt-details summary {
  cursor: pointer;
  display: flex;
  align-items: center;
  gap: 8px;
  list-style: none;
  font-size: 13px;
  color: var(--body);
}
.prompt-details summary::-webkit-details-marker { display: none; }
.prompt-preview-lbl { font-size: 11px; font-weight: 800; text-transform: uppercase; background: #e2e8f0; color: #334155; padding: 1px 6px; border-radius: 4px; flex-shrink: 0; }
.prompt-preview-txt { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.prompt-toggle-chip { font-size: 11.5px; font-weight: 600; color: var(--primary); flex-shrink: 0; }
.prompt-body { margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--border); }
.case-prompt-full { margin: 0 0 10px; font-size: 13px; color: var(--body); white-space: pre-wrap; }
.checklist-box { font-size: 12.5px; color: var(--body); }
.checklist-box ul { margin: 6px 0 0; padding-left: 18px; }
.checklist-box li { margin-bottom: 3px; }
.prompt-meta-row { margin-top: 8px; font-size: 12px; color: var(--muted); }

.arm-grid { display: grid; gap: 15px; }
.arm-grid.arms-1 { grid-template-columns: minmax(0, 1fr); }
.arm-grid.arms-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.arm-grid.arms-multi { grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); }
@media (max-width: 960px) { .arm-grid.arms-2 { grid-template-columns: minmax(0, 1fr); } }

.model-panel {
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px;
  background: #ffffff;
  display: flex;
  flex-direction: column;
  gap: 10px;
  min-width: 0;
}
.model-panel.panel-highlight {
  border-color: var(--arm-border, #99f6e4);
  background: #fcfffe;
}
.panel-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.panel-title-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.model-name { font-size: 15px; font-weight: 800; }
.badge { font-size: 11px; font-weight: 800; padding: 2px 8px; border-radius: 999px; }
.badge-pass { background: var(--pos-bg); color: var(--pos); }
.badge-timeout { background: var(--warn-bg); color: var(--warn); }
.badge-fail { background: var(--neg-bg); color: var(--neg); }
.badge-pending { background: #e2e8f0; color: var(--muted); }
.vlm-pill { font-size: 13.5px; color: var(--muted); font-variant-numeric: tabular-nums; }
.vlm-pill strong { font-size: 18px; color: var(--text); }

.media-stack { display: flex; flex-direction: column; gap: 8px; }
.media-single-grid { display: grid; grid-template-columns: 1.15fr 0.85fr; gap: 10px; align-items: start; }
@media (max-width: 820px) { .media-single-grid { grid-template-columns: 1fr; } }
.media-main { display: flex; flex-direction: column; gap: 8px; }

.thumb-wrap, .strip-wrap {
  position: relative;
  border: 1px solid var(--border);
  border-radius: 8px;
  overflow: hidden;
  background: #0b1220;
  cursor: zoom-in;
}
.thumb-wrap img { width: 100%; aspect-ratio: 16/9; object-fit: contain; display: block; }
.strip-wrap img { width: 100%; max-height: 155px; object-fit: contain; display: block; background: #0b1220; }
.strip-wrap.strip-views img { max-height: 260px; }
.zoom-hint, .media-label {
  position: absolute;
  right: 8px;
  bottom: 7px;
  background: rgba(15, 23, 42, 0.76);
  color: #f8fafc;
  font-size: 11px;
  padding: 2px 7px;
  border-radius: 5px;
  pointer-events: none;
}
.media-label { right: auto; left: 8px; }
.thumb-empty {
  aspect-ratio: 16/9;
  border: 1px dashed #cbd5e1;
  border-radius: 8px;
  background: var(--surface-alt);
  display: flex;
  align-items: center;
  justify-content: center;
  text-align: center;
  padding: 16px;
  color: var(--muted);
  font-size: 13px;
}
.thumb-empty p { margin: 6px 0 0; font-size: 12px; color: var(--neg); }
.strip-empty {
  padding: 8px 10px;
  border: 1px dashed #cbd5e1;
  border-radius: 6px;
  text-align: center;
  font-size: 12px;
  color: var(--muted);
}

.orbit-row {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 6px 8px;
  border: 1px solid var(--border);
  border-radius: 8px;
  background: var(--surface-alt);
}
.orbit-thumb {
  width: 96px;
  flex-shrink: 0;
  border-radius: 6px;
  overflow: hidden;
  background: #0b1220;
  border: 1px solid var(--border);
  cursor: zoom-in;
}
.orbit-thumb img { width: 100%; aspect-ratio: 16/9; object-fit: cover; display: block; }
.orbit-meta { display: flex; flex-direction: column; font-size: 12px; color: var(--muted); }
.orbit-meta strong { color: var(--text); font-size: 12.5px; }

.sub-row { display: flex; flex-wrap: wrap; gap: 6px; }
.sub-pill {
  font-size: 11.5px;
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 2px 7px;
  color: var(--muted);
  font-variant-numeric: tabular-nums;
}
.sub-pill b { color: var(--text); }
.sub-pill.sub-high { background: #ecfdf5; border-color: #a7f3d0; }
.sub-pill.sub-high b { color: var(--pos); }
.sub-pill.sub-low { background: #fff1f2; border-color: #fecdd3; }
.sub-pill.sub-low b { color: var(--neg); }

.metrics-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 7px;
  background: var(--surface-alt);
  border: 1px solid #eef2f6;
  border-radius: 8px;
  padding: 8px 10px;
  font-size: 12px;
  font-variant-numeric: tabular-nums;
}
.metrics-grid div { display: flex; flex-direction: column; }
.metrics-grid span { color: var(--muted); font-size: 11px; }
.metrics-grid b { font-size: 12.5px; color: var(--text); }
.metric-good b { color: var(--pos); }
.metric-warn b { color: var(--neg); }

.chips-row { display: flex; flex-wrap: wrap; gap: 5px; }
.defect-chip { font-size: 11px; background: #fff1f2; color: #9f1239; border: 1px solid #fecdd3; border-radius: 5px; padding: 1px 6px; }
.ok-chip { font-size: 11px; background: var(--pos-bg); color: var(--pos); border-radius: 5px; padding: 1px 7px; font-weight: 600; }
.verdict-note { margin: 0; font-size: 12.5px; color: var(--body); }

.diag-details { font-size: 12px; color: var(--muted); }
.diag-details summary { cursor: pointer; font-weight: 600; user-select: none; }
.diag-list { margin: 6px 0 0; padding-left: 16px; display: flex; flex-direction: column; gap: 3px; }
.diag-list code { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11.5px; word-break: break-word; }
.diag-err { color: var(--neg); }

.panel-foot { margin-top: auto; padding-top: 6px; display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.btn-scene {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 12px;
  font-weight: 700;
  text-decoration: none;
  color: var(--primary);
  background: var(--primary-soft);
  border: 1px solid #99f6e4;
  border-radius: 7px;
  padding: 5px 11px;
  cursor: pointer;
}
.btn-scene:hover { background: #ccfbf1; }
.btn-scene.disabled { color: var(--muted); background: var(--surface-alt); border-color: var(--border); cursor: default; }
.btn-scene-link {
  font-size: 12px;
  font-weight: 600;
  color: var(--muted);
  text-decoration: none;
  padding: 4px 8px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--surface);
}
.btn-scene-link:hover { color: var(--primary); border-color: #99f6e4; }

.empty-state {
  display: none;
  text-align: center;
  padding: 42px 20px;
  background: var(--surface);
  border: 1px dashed #cbd5e1;
  border-radius: 12px;
  color: var(--muted);
  font-size: 14px;
}
.empty-state.show { display: block; }

.modal {
  display: none;
  position: fixed;
  inset: 0;
  z-index: 100;
  background: rgba(2, 6, 23, 0.86);
  align-items: center;
  justify-content: center;
  padding: 22px;
}
.modal.open { display: flex; }
.modal-inner { max-width: 94vw; max-height: 92vh; text-align: center; position: relative; }
.modal-inner img { max-width: 90vw; max-height: 82vh; border-radius: 10px; background: #000; display: block; margin: 0 auto; }
.modal-cap { color: #e2e8f0; margin-top: 10px; font-size: 13px; }
.modal-close, .modal-nav {
  position: fixed;
  background: rgba(255,255,255,0.16);
  color: #fff;
  border: none;
  border-radius: 999px;
  cursor: pointer;
  display: flex;
  align-items: center;
  justify-content: center;
}
.modal-close { top: 16px; right: 20px; width: 38px; height: 38px; font-size: 22px; }
.modal-nav { top: 50%; transform: translateY(-50%); width: 42px; height: 42px; font-size: 24px; }
.modal-prev { left: 18px; }
.modal-next { right: 18px; }
.modal-close:hover, .modal-nav:hover { background: rgba(255,255,255,0.28); }

.scene-modal-card {
  width: min(94vw, 1180px);
  height: min(86vh, 760px);
  background: #0f172a;
  border: 1px solid #334155;
  border-radius: 12px;
  overflow: hidden;
  display: flex;
  flex-direction: column;
  box-shadow: 0 20px 50px rgba(0, 0, 0, 0.55);
}
.scene-modal-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  padding: 10px 14px;
  background: #1e293b;
  color: #f8fafc;
  font-size: 13.5px;
  font-weight: 700;
}
.scene-modal-actions { display: flex; align-items: center; gap: 8px; }
.scene-act-btn {
  background: rgba(255,255,255,0.12);
  color: #f8fafc;
  border: 1px solid rgba(255,255,255,0.2);
  border-radius: 6px;
  padding: 4px 10px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  text-decoration: none;
}
.scene-act-btn:hover { background: rgba(255,255,255,0.22); }
#sceneFrame { flex: 1; width: 100%; border: 0; background: #020617; }
code { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 12px; }

/* Active Artifact Judge v2 styles */
.badge-active { background: #ccfbf1; color: #0f766e; border: 1px solid #99f6e4; }
.badge-static { background: #f1f5f9; color: #64748b; border: 1px solid #e2e8f0; }
.vlm-pill-wrap { display: flex; flex-direction: column; align-items: flex-end; gap: 1px; flex-shrink: 0; }
.vlm-static-cmp { font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; white-space: nowrap; }
.vlm-static-cmp .pos { color: var(--pos); }
.vlm-static-cmp .neg { color: var(--neg); }

.jshots-details {
  border: 1px solid #cbd5e1;
  border-radius: 8px;
  background: #f8fafc;
  padding: 7px 10px;
  min-width: 0;
  max-width: 100%;
}
.jshots-details summary {
  cursor: pointer;
  font-size: 12px;
  font-weight: 700;
  color: var(--primary);
  user-select: none;
}
.jshots-strip {
  display: flex;
  gap: 8px;
  overflow-x: auto;
  padding: 8px 0 3px;
  scrollbar-width: thin;
}
.jshot-item {
  flex: 0 0 124px;
  border: 1px solid var(--border);
  border-radius: 6px;
  overflow: hidden;
  background: #0b1220;
  cursor: zoom-in;
  display: flex;
  flex-direction: column;
  transition: border-color 0.15s;
}
.jshot-item:hover { border-color: var(--primary); }
.jshot-item img { width: 100%; height: 74px; object-fit: cover; display: block; }
.jshot-lbl {
  font-family: ui-monospace, Menlo, Consolas, monospace;
  font-size: 10px;
  color: #e2e8f0;
  background: #0f172a;
  padding: 3px 5px;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.issues-box {
  border: 1px solid #e2e8f0;
  border-radius: 9px;
  background: #fcfdff;
  padding: 10px 11px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.issues-title { font-size: 12.5px; font-weight: 800; color: var(--text); }
.issues-list { display: flex; flex-direction: column; gap: 8px; }
.issue-item {
  border: 1px solid var(--border);
  border-radius: 8px;
  background: #ffffff;
  padding: 8px 10px;
  display: flex;
  flex-direction: column;
  gap: 5px;
}
.issue-head { display: flex; align-items: center; flex-wrap: wrap; gap: 6px; }
.sev-badge { font-size: 10px; font-weight: 800; padding: 1px 6px; border-radius: 4px; letter-spacing: 0.03em; }
.sev-critical { background: #fee2e2; color: #991b1b; }
.sev-major { background: #ffe4e6; color: #be123c; }
.sev-minor { background: #fef3c7; color: #b45309; }
.sev-info { background: #e2e8f0; color: #475569; }
.issue-cat {
  font-family: ui-monospace, Menlo, Consolas, monospace;
  font-size: 11px;
  color: var(--muted);
  background: var(--surface-alt);
  border: 1px solid var(--border);
  padding: 1px 6px;
  border-radius: 4px;
}
.issue-shot-btn {
  margin-left: auto;
  font-family: ui-monospace, Menlo, Consolas, monospace;
  font-size: 10.5px;
  font-weight: 600;
  color: var(--primary);
  background: var(--primary-soft);
  border: 1px solid #99f6e4;
  border-radius: 5px;
  padding: 1px 7px;
  cursor: pointer;
}
.issue-shot-btn:hover { background: #ccfbf1; }
.issue-shot-lbl {
  margin-left: auto;
  font-family: ui-monospace, Menlo, Consolas, monospace;
  font-size: 10.5px;
  color: var(--muted);
}
.issue-summary { font-size: 12.5px; font-weight: 700; color: var(--text); line-height: 1.45; }
.issue-evidence { font-size: 12px; color: var(--body); line-height: 1.48; }
.rc-details { margin-top: 2px; font-size: 11.5px; color: var(--muted); }
.rc-details summary { cursor: pointer; font-weight: 700; color: #0f766e; user-select: none; }
.rc-body {
  margin-top: 5px;
  padding: 7px 9px;
  border-radius: 6px;
  background: #f8fafc;
  border-left: 2.5px solid #0f766e;
  display: flex;
  flex-direction: column;
  gap: 5px;
  color: var(--body);
  line-height: 1.5;
}
.rc-fix { color: #065f46; }
"""
