const CLASSES = [
  { id: 0, name: "Weed", color: "#3b82f6" },
  { id: 1, name: "Crop / Maize", color: "#22c55e" },
  { id: 2, name: "Unknown", color: "#f59e0b" },
];

const state = {
  images: [],
  currentIndex: -1,
  currentImage: null, // HTMLImageElement
  imageWidth: 0,
  imageHeight: 0,
  annotations: [],
  selectedIndex: -1,
  activeClassId: 0,
  tool: "select", // select | bbox | polygon | sam_point | laser
  panMode: false,
  spacePressed: false,

  // Viewport transform
  scale: 1,
  offsetX: 0,
  offsetY: 0,

  // Visibility
  showBoxes: true,
  showMasks: true,
  showLasers: true,
  maskOpacity: 0.55,

  // Interaction state
  isDragging: false,
  dragType: null, // pan | vertex | shape | laser | draw_bbox
  dragVertexIdx: -1,
  dragStartScreen: { x: 0, y: 0 },
  dragStartImg: { x: 0, y: 0 },
  dragLastImg: { x: 0, y: 0 },
  drawBboxCurrent: null,
  drawingPolygon: [],
  samPoints: [], // { x, y, label: 1 | 0 }
  samPreview: null, // { bbox, polygon, laser_target }

  dirty: false,
  isPredicting: false,

  // Undo / Redo history
  undoStack: [],
  redoStack: [],
  dragSnapshot: null,
  dragMoved: false,

  // Focus Region (centered crop for predict & export)
  focusEnabled: true,
  focusWidth: 224,
  focusHeight: 224,
  focusBox: null, // [fx1, fy1, fx2, fy2]
};

function cloneAnnotations(anns) {
  return JSON.parse(JSON.stringify(anns || []));
}

function pushUndo(snapshot = null) {
  const snap = snapshot || cloneAnnotations(state.annotations);
  state.undoStack.push(snap);
  if (state.undoStack.length > 50) state.undoStack.shift();
  state.redoStack = [];
}

function undo() {
  if (state.undoStack.length === 0) {
    showToast("Nothing to undo.");
    return;
  }
  state.redoStack.push(cloneAnnotations(state.annotations));
  state.annotations = state.undoStack.pop();
  if (state.selectedIndex >= state.annotations.length) {
    state.selectedIndex = state.annotations.length - 1;
  }
  updateHeaderAndProgress();
  markDirtyAndAutoSave();
  render();
  showToast("Undo");
}

function redo() {
  if (state.redoStack.length === 0) return;
  state.undoStack.push(cloneAnnotations(state.annotations));
  state.annotations = state.redoStack.pop();
  if (state.selectedIndex >= state.annotations.length) {
    state.selectedIndex = state.annotations.length - 1;
  }
  updateHeaderAndProgress();
  markDirtyAndAutoSave();
  render();
  showToast("Redo");
}

// DOM elements
const canvas = document.getElementById("annotationCanvas");
const ctx = canvas.getContext("2d");
const viewport = document.getElementById("canvasViewport");
const emptyState = document.getElementById("emptyCanvasState");
const samPromptBar = document.getElementById("samPromptBar");
const samPromptInfo = document.getElementById("samPromptInfo");

// Utility: Toast
let toastTimer = null;
function showToast(msg, duration = 2600) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), duration);
}

// Theme
function initTheme() {
  const saved = localStorage.getItem("agrilabel_theme") || "light";
  applyTheme(saved);
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("agrilabel_theme", theme);
  const label = document.getElementById("themeToggleLabel");
  label.textContent = theme === "dark" ? "Light Mode" : "Dark Mode";
  render();
}

document.getElementById("btnThemeToggle").addEventListener("click", () => {
  const cur = document.documentElement.getAttribute("data-theme");
  applyTheme(cur === "dark" ? "light" : "dark");
});

// Class chips
function renderClassButtons() {
  const container = document.getElementById("classButtons");
  container.innerHTML = "";
  CLASSES.forEach((cls) => {
    const btn = document.createElement("button");
    btn.className = `class-chip ${state.activeClassId === cls.id ? "active" : ""}`;
    btn.innerHTML = `<span class="class-dot" style="background:${cls.color}"></span>${cls.id}: ${cls.name}`;
    btn.addEventListener("click", () => {
      state.activeClassId = cls.id;
      if (state.selectedIndex >= 0 && state.annotations[state.selectedIndex]) {
        pushUndo();
        state.annotations[state.selectedIndex].class_id = cls.id;
        state.annotations[state.selectedIndex].label = cls.name;
        markDirtyAndAutoSave();
      }
      renderClassButtons();
      render();
    });
    container.appendChild(btn);
  });
}

// Tool switching
function setTool(tool) {
  state.tool = tool;
  document.querySelectorAll(".tool-btn[data-tool]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tool === tool);
  });
  if (tool !== "polygon") {
    state.drawingPolygon = [];
  }
  if (tool !== "sam_point" && state.samPoints.length === 0) {
    samPromptBar.classList.add("hidden");
  }
  updateCursor();
  render();
}

document.querySelectorAll(".tool-btn[data-tool]").forEach((btn) => {
  btn.addEventListener("click", () => setTool(btn.dataset.tool));
});

function updateCursor() {
  if (state.panMode || state.spacePressed) {
    canvas.style.cursor = "grab";
  } else if (state.tool === "select") {
    canvas.style.cursor = "default";
  } else {
    canvas.style.cursor = "crosshair";
  }
}

// Hardware Status Polling
async function fetchStatus() {
  try {
    const res = await fetch("/api/status");
    if (!res.ok) return;
    const data = await res.json();
    document.getElementById("statDevice").textContent = data.device;
    document.getElementById("statStatus").textContent = data.status;
    document.getElementById("statVram").textContent = data.has_cuda
      ? `${data.vram_used_gb.toFixed(2)} GB / ${data.vram_total_gb.toFixed(2)} GB`
      : "N/A (CPU)";
    const owlMs = data.last_owl_ms != null ? `${data.last_owl_ms}ms` : "-- ms";
    const samMs = data.last_sam_ms != null ? `${data.last_sam_ms}ms` : "-- ms";
    document.getElementById("statLatency").textContent = `${owlMs} (OWLv2) + ${samMs} (SAM 2)`;
  } catch (e) {
    // ignore transient poll errors
  }
}

// Load Images List
async function fetchImages(preserveFilename = null) {
  const res = await fetch("/api/images");
  const data = await res.json();
  state.images = data.images || [];
  renderImageList();

  if (state.images.length === 0) {
    state.currentIndex = -1;
    state.currentImage = null;
    state.annotations = [];
    emptyState.classList.remove("hidden");
    updateHeaderAndProgress();
    render();
    return;
  }

  emptyState.classList.add("hidden");
  let idx = 0;
  if (preserveFilename) {
    const found = state.images.findIndex((im) => im.filename === preserveFilename);
    if (found >= 0) idx = found;
  } else if (state.currentIndex >= 0 && state.currentIndex < state.images.length) {
    idx = state.currentIndex;
  }
  await selectImage(idx);
}

function renderImageList() {
  const list = document.getElementById("imageList");
  list.innerHTML = "";
  state.images.forEach((im, idx) => {
    const item = document.createElement("div");
    item.className = `image-item ${idx === state.currentIndex ? "active" : ""}`;
    const statusText =
      idx === state.currentIndex
        ? `Active (${im.annotation_count} labels)`
        : im.has_annotations
        ? `Labeled (${im.annotation_count})`
        : "Unlabeled";
    item.innerHTML = `
      <img class="image-thumb" src="${im.image_url}" alt="${im.filename}" loading="lazy" />
      <div class="image-meta">
        <div class="image-name" title="${im.filename}">${im.filename}</div>
        <div class="image-sub">${statusText}</div>
      </div>
    `;
    item.addEventListener("click", () => selectImage(idx));
    list.appendChild(item);
  });
}

function updateHeaderAndProgress() {
  const total = state.images.length;
  const curNum = state.currentIndex >= 0 ? state.currentIndex + 1 : 0;
  const pct = total > 0 ? ((curNum / total) * 100).toFixed(1) : "0.0";
  document.getElementById("progressText").textContent =
    `Current Batch: ${curNum} / ${total} Images (${pct}%)`;
  document.getElementById("progressBarFill").style.width = `${pct}%`;

  const subtitle = document.getElementById("headerSubtitle");
  if (state.currentIndex >= 0 && state.images[state.currentIndex]) {
    const fname = state.images[state.currentIndex].filename;
    const count = state.annotations.length;
    subtitle.textContent = `Current File: ${fname} (${count} weeds detected) - [Laser Weeding Mode]`;
  } else {
    subtitle.textContent = "Current File: No image loaded (0 weeds detected) - [Laser Weeding Mode]";
  }
}

async function selectImage(idx) {
  if (idx < 0 || idx >= state.images.length) return;
  if (state.dirty && document.getElementById("chkAutoSave").checked && state.currentIndex >= 0) {
    await saveAnnotations(false);
  }

  state.currentIndex = idx;
  state.selectedIndex = -1;
  state.drawingPolygon = [];
  state.samPoints = [];
  state.samPreview = null;
  samPromptBar.classList.add("hidden");
  state.dirty = false;
  state.undoStack = [];
  state.redoStack = [];

  const info = state.images[idx];
  renderImageList();

  // Load image element
  const img = new Image();
  img.onload = async () => {
    state.currentImage = img;
    state.imageWidth = img.naturalWidth;
    state.imageHeight = img.naturalHeight;
    resetViewToFit();

    // Load cached annotations
    const res = await fetch(`/api/annotations/${encodeURIComponent(info.filename)}`);
    const annData = await res.json();
    state.annotations = annData.annotations || [];
    if (annData.focus_box && annData.focus_box.length === 4) {
      state.focusBox = annData.focus_box;
      state.focusWidth = Math.max(32, Math.round(annData.focus_box[2] - annData.focus_box[0]));
      state.focusHeight = Math.max(32, Math.round(annData.focus_box[3] - annData.focus_box[1]));
      document.getElementById("inputFocusW").value = state.focusWidth;
      document.getElementById("inputFocusH").value = state.focusHeight;
    } else {
      computeCenteredFocusBox();
    }
    updateHeaderAndProgress();
    render();

    // Auto-run if enabled and no annotations yet
    if (
      document.getElementById("chkAutoRun").checked &&
      state.annotations.length === 0
    ) {
      await runPredict();
    }
  };
  img.src = info.image_url;
}

// Viewport resize & coordinate transforms
function resizeCanvas() {
  const rect = viewport.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  render();
}

window.addEventListener("resize", resizeCanvas);

function resetViewToFit() {
  if (!state.currentImage) return;
  const rect = viewport.getBoundingClientRect();
  const pad = 36;
  const availW = Math.max(100, rect.width - pad * 2);
  const availH = Math.max(100, rect.height - pad * 2);
  const scale = Math.min(availW / state.imageWidth, availH / state.imageHeight, 2.5);
  state.scale = scale;
  state.offsetX = (rect.width - state.imageWidth * scale) / 2;
  state.offsetY = (rect.height - state.imageHeight * scale) / 2;
  updateZoomLabel();
  render();
}

function updateZoomLabel() {
  document.getElementById("zoomLabel").textContent = `Zoom ${Math.round(state.scale * 100)}%`;
}

function screenToImage(sx, sy) {
  return {
    x: (sx - state.offsetX) / state.scale,
    y: (sy - state.offsetY) / state.scale,
  };
}

function imageToScreen(ix, iy) {
  return {
    x: ix * state.scale + state.offsetX,
    y: iy * state.scale + state.offsetY,
  };
}

// Rendering
function getClassColor(classId) {
  const found = CLASSES.find((c) => c.id === classId);
  return found ? found.color : "#3b82f6";
}

function hexToRgba(hex, alpha) {
  const clean = hex.replace("#", "");
  const r = parseInt(clean.substring(0, 2), 16);
  const g = parseInt(clean.substring(2, 4), 16);
  const b = parseInt(clean.substring(4, 6), 16);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function render() {
  const rect = viewport.getBoundingClientRect();
  ctx.clearRect(0, 0, rect.width, rect.height);
  if (!state.currentImage) return;

  ctx.save();
  ctx.translate(state.offsetX, state.offsetY);
  ctx.scale(state.scale, state.scale);

  // Draw base image
  ctx.drawImage(state.currentImage, 0, 0, state.imageWidth, state.imageHeight);

  const invScale = 1 / state.scale;

  // Draw dimmed overlay outside Focus Region
  if (state.focusEnabled && state.focusBox && state.focusBox.length === 4) {
    const [fx1, fy1, fx2, fy2] = state.focusBox;
    ctx.save();
    ctx.fillStyle = "rgba(0, 0, 0, 0.52)";
    ctx.beginPath();
    ctx.rect(0, 0, state.imageWidth, state.imageHeight);
    ctx.rect(fx1, fy1, fx2 - fx1, fy2 - fy1);
    ctx.fill("evenodd");

    ctx.strokeStyle = "#facc15";
    ctx.lineWidth = 2 * invScale;
    ctx.setLineDash([6 * invScale, 4 * invScale]);
    ctx.strokeRect(fx1, fy1, fx2 - fx1, fy2 - fy1);
    ctx.setLineDash([]);

    const fw = Math.round(fx2 - fx1);
    const fh = Math.round(fy2 - fy1);
    const lbl = `Focus: ${fw}x${fh}`;
    const fSize = Math.max(10, 11 * invScale);
    ctx.font = `bold ${fSize}px "Times New Roman", serif`;
    const m = ctx.measureText(lbl);
    const px = 4 * invScale;
    const py = 2 * invScale;
    const bh = fSize + py * 2;
    const by = Math.max(0, fy1 - bh);
    ctx.fillStyle = "rgba(202, 138, 4, 0.9)";
    ctx.fillRect(fx1, by, m.width + px * 2, bh);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(lbl, fx1 + px, by + fSize + py * 0.4);
    ctx.restore();
  }

  // Draw annotations
  state.annotations.forEach((ann, idx) => {
    const isSelected = idx === state.selectedIndex;
    const color = getClassColor(ann.class_id);

    // 1. Mask / Polygon
    if (state.showMasks && ann.polygon && ann.polygon.length >= 3) {
      ctx.beginPath();
      ann.polygon.forEach((pt, i) => {
        if (i === 0) ctx.moveTo(pt[0], pt[1]);
        else ctx.lineTo(pt[0], pt[1]);
      });
      ctx.closePath();
      ctx.fillStyle = hexToRgba(color, state.maskOpacity);
      ctx.fill();
      ctx.lineWidth = (isSelected ? 2.5 : 1.5) * invScale;
      ctx.strokeStyle = isSelected ? "#facc15" : color;
      ctx.stroke();

      // Vertices when selected
      if (isSelected) {
        ann.polygon.forEach((pt) => {
          ctx.beginPath();
          ctx.arc(pt[0], pt[1], 4.5 * invScale, 0, Math.PI * 2);
          ctx.fillStyle = "#ffffff";
          ctx.fill();
          ctx.lineWidth = 1.5 * invScale;
          ctx.strokeStyle = "#1d4ed8";
          ctx.stroke();
        });
      }
    }

    // 2. Bounding Box
    if (state.showBoxes && ann.bbox && ann.bbox.length === 4) {
      const [x1, y1, x2, y2] = ann.bbox;
      ctx.lineWidth = (isSelected ? 2.5 : 1.75) * invScale;
      ctx.strokeStyle = isSelected ? "#facc15" : color;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

      // Label badge
      const confStr =
        ann.confidence != null ? ` (${Math.round(ann.confidence * 100)}%)` : "";
      const text = `${ann.label || "Weed"}${confStr}`;
      const fontSize = Math.max(10, 12 * invScale);
      ctx.font = `bold ${fontSize}px "Times New Roman", serif`;
      const metrics = ctx.measureText(text);
      const padX = 5 * invScale;
      const padY = 3 * invScale;
      const boxH = fontSize + padY * 2;
      const boxY = Math.max(0, y1 - boxH);
      const badgeW = metrics.width + padX * 2;

      ctx.fillStyle = isSelected ? "#ca8a04" : color;
      ctx.fillRect(x1, boxY, badgeW, boxH);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(text, x1 + padX, boxY + fontSize + padY * 0.4);

      // Lock icon button right next to label badge
      const lockSize = boxH;
      const lockX = x1 + badgeW + 2 * invScale;
      const lockY = boxY;
      ann._lockRect = [lockX, lockY, lockX + lockSize, lockY + lockSize];

      ctx.fillStyle = ann.locked ? "#d97706" : "rgba(30, 41, 59, 0.78)";
      ctx.fillRect(lockX, lockY, lockSize, lockSize);

      // Draw crisp vector padlock icon
      const cx = lockX + lockSize * 0.5;
      const cy = lockY + lockSize * 0.58;
      const bodyW = lockSize * 0.46;
      const bodyH = lockSize * 0.36;
      ctx.strokeStyle = "#ffffff";
      ctx.fillStyle = "#ffffff";
      ctx.lineWidth = Math.max(1, 1.3 * invScale);

      // Padlock body
      ctx.fillRect(cx - bodyW / 2, cy - bodyH * 0.25, bodyW, bodyH);

      // Padlock shackle
      ctx.beginPath();
      const shackleR = bodyW * 0.32;
      if (ann.locked) {
        ctx.arc(cx, cy - bodyH * 0.25, shackleR, Math.PI, 0, false);
      } else {
        ctx.arc(cx - shackleR * 0.35, cy - bodyH * 0.38, shackleR, Math.PI, -0.15 * Math.PI, false);
      }
      ctx.stroke();
    } else {
      ann._lockRect = null;
    }

    // 3. Laser Target Point (+)
    if (state.showLasers && ann.laser_target && ann.laser_target.length === 2) {
      const [lx, ly] = ann.laser_target;
      const arm = 9 * invScale;
      ctx.strokeStyle = "#ef4444";
      ctx.lineWidth = 2.2 * invScale;
      ctx.beginPath();
      ctx.moveTo(lx - arm, ly);
      ctx.lineTo(lx + arm, ly);
      ctx.moveTo(lx, ly - arm);
      ctx.lineTo(lx, ly + arm);
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(lx, ly, 2.2 * invScale, 0, Math.PI * 2);
      ctx.fillStyle = "#ffffff";
      ctx.fill();
    }
  });

  // Draw active bbox drag
  if (state.drawBboxCurrent) {
    const [x1, y1, x2, y2] = state.drawBboxCurrent;
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2 * invScale;
    ctx.setLineDash([5 * invScale, 4 * invScale]);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.setLineDash([]);
  }

  // Draw active manual polygon
  if (state.drawingPolygon.length > 0) {
    ctx.beginPath();
    state.drawingPolygon.forEach((pt, i) => {
      if (i === 0) ctx.moveTo(pt[0], pt[1]);
      else ctx.lineTo(pt[0], pt[1]);
    });
    ctx.strokeStyle = "#22d3ee";
    ctx.lineWidth = 2 * invScale;
    ctx.stroke();
    state.drawingPolygon.forEach((pt, i) => {
      ctx.beginPath();
      ctx.arc(pt[0], pt[1], (i === 0 ? 5.5 : 4) * invScale, 0, Math.PI * 2);
      ctx.fillStyle = i === 0 ? "#facc15" : "#ffffff";
      ctx.fill();
      ctx.strokeStyle = "#0284c7";
      ctx.stroke();
    });
  }

  // Draw SAM preview mask & points
  if (state.samPreview && state.samPreview.polygon && state.samPreview.polygon.length >= 3) {
    ctx.beginPath();
    state.samPreview.polygon.forEach((pt, i) => {
      if (i === 0) ctx.moveTo(pt[0], pt[1]);
      else ctx.lineTo(pt[0], pt[1]);
    });
    ctx.closePath();
    ctx.fillStyle = "rgba(16, 185, 129, 0.38)";
    ctx.fill();
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = 2.2 * invScale;
    ctx.stroke();
  }

  state.samPoints.forEach((pt) => {
    ctx.beginPath();
    ctx.arc(pt.x, pt.y, 5 * invScale, 0, Math.PI * 2);
    ctx.fillStyle = pt.label === 1 ? "#22c55e" : "#ef4444";
    ctx.fill();
    ctx.lineWidth = 1.5 * invScale;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();
  });

  ctx.restore();
}

// Geometry Helpers
function pointInPolygon(x, y, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0], yi = poly[i][1];
    const xj = poly[j][0], yj = poly[j][1];
    const intersect =
      yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function distToSegment(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const lenSq = dx * dx + dy * dy;
  if (lenSq === 0) return Math.hypot(px - x1, py - y1);
  let t = ((px - x1) * dx + (py - y1) * dy) / lenSq;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

function recomputeBboxFromPolygon(ann) {
  if (ann.locked) return;
  if (!ann.polygon || ann.polygon.length === 0) return;
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const [x, y] of ann.polygon) {
    if (x < minX) minX = x;
    if (y < minY) minY = y;
    if (x > maxX) maxX = x;
    if (y > maxY) maxY = y;
  }
  ann.bbox = [minX, minY, maxX, maxY];
}

function hitTestVertex(imgPt) {
  if (state.selectedIndex < 0) return -1;
  const ann = state.annotations[state.selectedIndex];
  if (!ann || !ann.polygon) return -1;
  const tol = 8 / state.scale;
  for (let i = 0; i < ann.polygon.length; i++) {
    const [vx, vy] = ann.polygon[i];
    if (Math.hypot(imgPt.x - vx, imgPt.y - vy) <= tol) {
      return i;
    }
  }
  return -1;
}

function hitTestLockIcon(imgPt) {
  if (!state.showBoxes) return -1;
  for (let i = state.annotations.length - 1; i >= 0; i--) {
    const r = state.annotations[i]._lockRect;
    if (!r) continue;
    if (imgPt.x >= r[0] && imgPt.x <= r[2] && imgPt.y >= r[1] && imgPt.y <= r[3]) {
      return i;
    }
  }
  return -1;
}

function hitTestShape(imgPt) {
  for (let i = state.annotations.length - 1; i >= 0; i--) {
    const ann = state.annotations[i];
    if (ann.polygon && ann.polygon.length >= 3 && pointInPolygon(imgPt.x, imgPt.y, ann.polygon)) {
      return i;
    }
    if (ann.bbox && ann.bbox.length === 4) {
      const [x1, y1, x2, y2] = ann.bbox;
      if (imgPt.x >= x1 && imgPt.x <= x2 && imgPt.y >= y1 && imgPt.y <= y2) {
        return i;
      }
    }
  }
  return -1;
}

// Mouse Interactions
canvas.addEventListener("contextmenu", (e) => e.preventDefault());

canvas.addEventListener("wheel", (e) => {
  if (!state.currentImage) return;
  e.preventDefault();
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left;
  const sy = e.clientY - rect.top;
  const imgPt = screenToImage(sx, sy);

  const zoomFactor = e.deltaY < 0 ? 1.12 : 0.89;
  const newScale = Math.min(12, Math.max(0.1, state.scale * zoomFactor));
  state.scale = newScale;
  state.offsetX = sx - imgPt.x * newScale;
  state.offsetY = sy - imgPt.y * newScale;
  updateZoomLabel();
  render();
}, { passive: false });

canvas.addEventListener("mousedown", async (e) => {
  if (!state.currentImage) return;
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left;
  const sy = e.clientY - rect.top;
  const imgPt = screenToImage(sx, sy);

  // Panning (middle button, spacebar, or Pan tool)
  if (e.button === 1 || state.panMode || state.spacePressed) {
    state.isDragging = true;
    state.dragType = "pan";
    state.dragStartScreen = { x: sx, y: sy };
    canvas.style.cursor = "grabbing";
    return;
  }

  if (state.tool === "select") {
    // Check lock icon click first
    if (e.button === 0) {
      const lockIdx = hitTestLockIcon(imgPt);
      if (lockIdx >= 0) {
        pushUndo();
        const target = state.annotations[lockIdx];
        target.locked = !target.locked;
        state.selectedIndex = lockIdx;
        markDirtyAndAutoSave();
        render();
        showToast(target.locked ? "Box locked." : "Box unlocked.");
        return;
      }
    }

    // Check laser target drag first on selected shape
    if (state.selectedIndex >= 0 && state.showLasers) {
      const sel = state.annotations[state.selectedIndex];
      if (sel && sel.laser_target) {
        const tol = 10 / state.scale;
        if (Math.hypot(imgPt.x - sel.laser_target[0], imgPt.y - sel.laser_target[1]) <= tol) {
          state.isDragging = true;
          state.dragType = "laser";
          state.dragSnapshot = cloneAnnotations(state.annotations);
          state.dragMoved = false;
          return;
        }
      }
    }

    // Check vertex hit
    const vIdx = hitTestVertex(imgPt);
    if (vIdx >= 0) {
      const ann = state.annotations[state.selectedIndex];
      if (e.button === 2 || e.altKey) {
        // Delete vertex
        if (ann.polygon.length > 3) {
          pushUndo();
          ann.polygon.splice(vIdx, 1);
          recomputeBboxFromPolygon(ann);
          markDirtyAndAutoSave();
          render();
        }
        return;
      }
      state.isDragging = true;
      state.dragType = "vertex";
      state.dragVertexIdx = vIdx;
      state.dragSnapshot = cloneAnnotations(state.annotations);
      state.dragMoved = false;
      return;
    }

    // Check shape hit
    const hitIdx = hitTestShape(imgPt);
    state.selectedIndex = hitIdx;
    if (hitIdx >= 0) {
      if (!state.annotations[hitIdx].locked) {
        state.isDragging = true;
        state.dragType = "shape";
        state.dragLastImg = imgPt;
        state.dragSnapshot = cloneAnnotations(state.annotations);
        state.dragMoved = false;
      }
    }
    render();
    return;
  }

  if (state.tool === "bbox" && e.button === 0) {
    state.isDragging = true;
    state.dragType = "draw_bbox";
    state.dragStartImg = imgPt;
    state.drawBboxCurrent = [imgPt.x, imgPt.y, imgPt.x, imgPt.y];
    render();
    return;
  }

  if (state.tool === "polygon" && e.button === 0) {
    // Close if clicking near first point
    if (state.drawingPolygon.length >= 3) {
      const first = state.drawingPolygon[0];
      if (Math.hypot(imgPt.x - first[0], imgPt.y - first[1]) <= 10 / state.scale) {
        finishManualPolygon();
        return;
      }
    }
    state.drawingPolygon.push([imgPt.x, imgPt.y]);
    render();
    return;
  }

  if (state.tool === "sam_point") {
    const label = e.button === 2 || e.shiftKey ? 0 : 1;
    state.samPoints.push({ x: imgPt.x, y: imgPt.y, label });
    samPromptBar.classList.remove("hidden");
    samPromptInfo.textContent = `SAM Points: ${state.samPoints.length} (Left: +, Right: -)`;
    render();
    await runSamPointPrompt();
    return;
  }

  if (state.tool === "laser" && e.button === 0) {
    let targetIdx = state.selectedIndex;
    const hit = hitTestShape(imgPt);
    if (hit >= 0) {
      targetIdx = hit;
      state.selectedIndex = hit;
    }
    if (targetIdx >= 0 && state.annotations[targetIdx]) {
      pushUndo();
      state.annotations[targetIdx].laser_target = [
        Math.round(imgPt.x * 10) / 10,
        Math.round(imgPt.y * 10) / 10,
      ];
      markDirtyAndAutoSave();
      render();
    } else {
      showToast("Select or click inside a weed shape to place a laser target.");
    }
  }
});

canvas.addEventListener("mousemove", (e) => {
  if (!state.isDragging) return;
  const rect = canvas.getBoundingClientRect();
  const sx = e.clientX - rect.left;
  const sy = e.clientY - rect.top;
  const imgPt = screenToImage(sx, sy);

  if (state.dragType === "pan") {
    state.offsetX += sx - state.dragStartScreen.x;
    state.offsetY += sy - state.dragStartScreen.y;
    state.dragStartScreen = { x: sx, y: sy };
    render();
    return;
  }

  if (state.dragType === "vertex" && state.selectedIndex >= 0) {
    const ann = state.annotations[state.selectedIndex];
    ann.polygon[state.dragVertexIdx] = [imgPt.x, imgPt.y];
    recomputeBboxFromPolygon(ann);
    state.dirty = true;
    state.dragMoved = true;
    render();
    return;
  }

  if (state.dragType === "laser" && state.selectedIndex >= 0) {
    const ann = state.annotations[state.selectedIndex];
    ann.laser_target = [imgPt.x, imgPt.y];
    state.dirty = true;
    state.dragMoved = true;
    render();
    return;
  }

  if (state.dragType === "shape" && state.selectedIndex >= 0) {
    const dx = imgPt.x - state.dragLastImg.x;
    const dy = imgPt.y - state.dragLastImg.y;
    if (dx !== 0 || dy !== 0) state.dragMoved = true;
    state.dragLastImg = imgPt;
    const ann = state.annotations[state.selectedIndex];
    if (ann.polygon) {
      ann.polygon = ann.polygon.map(([px, py]) => [px + dx, py + dy]);
    }
    if (ann.bbox) {
      ann.bbox = [ann.bbox[0] + dx, ann.bbox[1] + dy, ann.bbox[2] + dx, ann.bbox[3] + dy];
    }
    if (ann.laser_target) {
      ann.laser_target = [ann.laser_target[0] + dx, ann.laser_target[1] + dy];
    }
    state.dirty = true;
    render();
    return;
  }

  if (state.dragType === "draw_bbox") {
    const x1 = Math.min(state.dragStartImg.x, imgPt.x);
    const y1 = Math.min(state.dragStartImg.y, imgPt.y);
    const x2 = Math.max(state.dragStartImg.x, imgPt.x);
    const y2 = Math.max(state.dragStartImg.y, imgPt.y);
    state.drawBboxCurrent = [x1, y1, x2, y2];
    render();
  }
});

window.addEventListener("mouseup", async () => {
  if (!state.isDragging) return;
  const dtype = state.dragType;
  state.isDragging = false;
  state.dragType = null;
  updateCursor();

  if (dtype === "vertex" || dtype === "shape" || dtype === "laser") {
    if (state.dragMoved && state.dragSnapshot) {
      pushUndo(state.dragSnapshot);
    }
    state.dragSnapshot = null;
    state.dragMoved = false;
    markDirtyAndAutoSave();
  } else if (dtype === "draw_bbox" && state.drawBboxCurrent) {
    const box = state.drawBboxCurrent;
    state.drawBboxCurrent = null;
    if (box[2] - box[0] > 6 && box[3] - box[1] > 6) {
      await createAnnotationFromBbox(box);
    }
    render();
  }
});

// Double click: add vertex on edge in Select mode, or finish Polygon
canvas.addEventListener("dblclick", (e) => {
  if (!state.currentImage) return;
  const rect = canvas.getBoundingClientRect();
  const imgPt = screenToImage(e.clientX - rect.left, e.clientY - rect.top);

  if (state.tool === "polygon" && state.drawingPolygon.length >= 3) {
    finishManualPolygon();
    return;
  }

  if (state.tool === "select" && state.selectedIndex >= 0) {
    const ann = state.annotations[state.selectedIndex];
    if (!ann || !ann.polygon || ann.polygon.length < 3) return;
    const tol = 8 / state.scale;
    let bestIdx = -1;
    let bestDist = Infinity;
    for (let i = 0; i < ann.polygon.length; i++) {
      const p1 = ann.polygon[i];
      const p2 = ann.polygon[(i + 1) % ann.polygon.length];
      const d = distToSegment(imgPt.x, imgPt.y, p1[0], p1[1], p2[0], p2[1]);
      if (d < tol && d < bestDist) {
        bestDist = d;
        bestIdx = i + 1;
      }
    }
    if (bestIdx >= 0) {
      pushUndo();
      ann.polygon.splice(bestIdx, 0, [imgPt.x, imgPt.y]);
      markDirtyAndAutoSave();
      render();
    }
  }
});

function finishManualPolygon() {
  if (state.drawingPolygon.length < 3) {
    state.drawingPolygon = [];
    render();
    return;
  }
  const cls = CLASSES.find((c) => c.id === state.activeClassId) || CLASSES[0];
  const poly = state.drawingPolygon.map((p) => [
    Math.round(p[0] * 10) / 10,
    Math.round(p[1] * 10) / 10,
  ]);
  const ann = {
    id: `manual_${Date.now()}`,
    class_id: cls.id,
    label: cls.name,
    confidence: null,
    bbox: [0, 0, 0, 0],
    polygon: poly,
    laser_target: null,
  };
  recomputeBboxFromPolygon(ann);
  ann.laser_target = [
    (ann.bbox[0] + ann.bbox[2]) / 2,
    (ann.bbox[1] + ann.bbox[3]) / 2,
  ];
  ann.locked = false;
  pushUndo();
  state.annotations.push(ann);
  state.selectedIndex = state.annotations.length - 1;
  state.drawingPolygon = [];
  updateHeaderAndProgress();
  markDirtyAndAutoSave();
  render();
}

async function createAnnotationFromBbox(box) {
  const info = state.images[state.currentIndex];
  const cls = CLASSES.find((c) => c.id === state.activeClassId) || CLASSES[0];
  let polygon = [];
  let laser = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2];

  try {
    const res = await fetch(`/api/sam/prompt/${encodeURIComponent(info.filename)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ box }),
    });
    if (res.ok) {
      const data = await res.json();
      if (data.polygon && data.polygon.length >= 3) {
        polygon = data.polygon;
        laser = data.laser_target || laser;
      }
      fetchStatus();
    }
  } catch (e) {
    // fallback to plain bbox
  }

  pushUndo();
  state.annotations.push({
    id: `box_${Date.now()}`,
    class_id: cls.id,
    label: cls.name,
    confidence: null,
    bbox: box,
    polygon,
    laser_target: laser,
    locked: false,
  });
  state.selectedIndex = state.annotations.length - 1;
  updateHeaderAndProgress();
  markDirtyAndAutoSave();
  render();
}

async function runSamPointPrompt() {
  if (state.currentIndex < 0 || state.samPoints.length === 0) return;
  const info = state.images[state.currentIndex];
  try {
    const res = await fetch(`/api/sam/prompt/${encodeURIComponent(info.filename)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        points: state.samPoints.map((p) => [p.x, p.y]),
        labels: state.samPoints.map((p) => p.label),
      }),
    });
    if (!res.ok) return;
    state.samPreview = await res.json();
    fetchStatus();
    render();
  } catch (e) {
    showToast("SAM 2 prompt failed.");
  }
}

function acceptSamPreview() {
  if (!state.samPreview || !state.samPreview.polygon || state.samPreview.polygon.length < 3) {
    clearSamPreview();
    return;
  }
  const cls = CLASSES.find((c) => c.id === state.activeClassId) || CLASSES[0];
  pushUndo();
  state.annotations.push({
    id: `sam_${Date.now()}`,
    class_id: cls.id,
    label: cls.name,
    confidence: state.samPreview.score || null,
    bbox: state.samPreview.bbox,
    polygon: state.samPreview.polygon,
    laser_target: state.samPreview.laser_target,
    locked: false,
  });
  state.selectedIndex = state.annotations.length - 1;
  clearSamPreview();
  updateHeaderAndProgress();
  markDirtyAndAutoSave();
  render();
}

function clearSamPreview() {
  state.samPoints = [];
  state.samPreview = null;
  samPromptBar.classList.add("hidden");
  render();
}

document.getElementById("btnSamAccept").addEventListener("click", acceptSamPreview);
document.getElementById("btnSamClear").addEventListener("click", clearSamPreview);

// Predict (OWLv2 + SAM 2)
async function runPredict() {
  if (state.currentIndex < 0 || state.isPredicting) return;
  const info = state.images[state.currentIndex];
  state.isPredicting = true;
  const btn = document.getElementById("btnRunPredict");
  btn.disabled = true;
  btn.textContent = "Running...";
  fetchStatus();

  try {
    const payload = {
      text_prompt: document.getElementById("inputTextPrompt").value,
      box_threshold: parseFloat(document.getElementById("sliderBoxThresh").value),
      text_threshold: parseFloat(document.getElementById("sliderTextThresh").value),
      nms_iou: parseFloat(document.getElementById("sliderNmsIou").value),
      min_area_px: parseInt(document.getElementById("sliderMinArea").value, 10),
      focus_box: getActiveFocusBox(),
    };
    const res = await fetch(`/api/predict/${encodeURIComponent(info.filename)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || "Prediction failed");
    }
    const data = await res.json();
    pushUndo();
    state.annotations = (data.annotations || []).map((a) => ({
      ...a,
      locked: Boolean(a.locked),
    }));
    state.selectedIndex = -1;
    updateHeaderAndProgress();
    markDirtyAndAutoSave();
    render();
    showToast(`Detected ${state.annotations.length} objects.`);
  } catch (e) {
    showToast(`Error: ${e.message}`);
  } finally {
    state.isPredicting = false;
    btn.disabled = false;
    btn.textContent = "Run Predict";
    fetchStatus();
  }
}

document.getElementById("btnRunPredict").addEventListener("click", runPredict);

// Save & Export
let autoSaveTimer = null;
function markDirtyAndAutoSave() {
  state.dirty = true;
  if (document.getElementById("chkAutoSave").checked) {
    clearTimeout(autoSaveTimer);
    autoSaveTimer = setTimeout(() => saveAnnotations(false), 350);
  }
}

async function saveAnnotations(showNotice = true) {
  if (state.currentIndex < 0) return;
  const info = state.images[state.currentIndex];
  const exportFormat = document.getElementById("selectExportFormat").value;
  const cleanAnnotations = state.annotations.map(({ _lockRect, ...rest }) => rest);
  const res = await fetch(`/api/annotations/${encodeURIComponent(info.filename)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      annotations: cleanAnnotations,
      export_yolo: true,
      export_format: exportFormat,
      focus_box: getActiveFocusBox(),
    }),
  });
  if (res.ok) {
    state.dirty = false;
    info.has_annotations = state.annotations.length > 0;
    info.annotation_count = state.annotations.length;
    renderImageList();
    if (showNotice) showToast(`Saved ${info.filename} to output_labels/`);
  }
}

document.getElementById("btnSaveNow").addEventListener("click", () => saveAnnotations(true));

document.getElementById("btnExportDataset").addEventListener("click", async () => {
  if (state.dirty) await saveAnnotations(false);
  const exportFormat = document.getElementById("selectExportFormat").value;
  const res = await fetch("/api/export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      export_format: exportFormat,
      focus_box: getActiveFocusBox(),
    }),
  });
  if (res.ok) {
    const data = await res.json();
    showToast(`Exported ${data.exported_files} YOLO files to output_labels/`);
  }
});

// Polygon Helpers
async function processSelectedPolygon(action) {
  if (state.selectedIndex < 0) {
    showToast("Select a polygon shape first.");
    return;
  }
  const ann = state.annotations[state.selectedIndex];
  if (!ann || !ann.polygon || ann.polygon.length < 3) return;
  const res = await fetch("/api/polygon/process", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ action, polygon: ann.polygon }),
  });
  if (res.ok) {
    const data = await res.json();
    pushUndo();
    ann.polygon = data.polygon;
    recomputeBboxFromPolygon(ann);
    markDirtyAndAutoSave();
    render();
  }
}

document.getElementById("btnSmoothPoly").addEventListener("click", () => processSelectedPolygon("smooth"));
document.getElementById("btnSimplifyPoly").addEventListener("click", () => processSelectedPolygon("simplify"));
document.getElementById("btnClosePoly").addEventListener("click", finishManualPolygon);

function deleteSelectedShape() {
  if (state.selectedIndex >= 0 && state.annotations[state.selectedIndex]) {
    if (state.annotations[state.selectedIndex].locked) {
      showToast("Box is locked. Click the lock icon to unlock.");
      return;
    }
    pushUndo();
    state.annotations.splice(state.selectedIndex, 1);
    state.selectedIndex = -1;
    updateHeaderAndProgress();
    markDirtyAndAutoSave();
    render();
  }
}

document.getElementById("btnDeleteShape").addEventListener("click", deleteSelectedShape);

// Toolbar Controls
document.getElementById("btnZoomReset").addEventListener("click", resetViewToFit);
document.getElementById("btnPanTool").addEventListener("click", (e) => {
  state.panMode = !state.panMode;
  e.currentTarget.classList.toggle("active", state.panMode);
  updateCursor();
});

document.getElementById("chkToggleBoxes").addEventListener("change", (e) => {
  state.showBoxes = e.target.checked;
  render();
});
document.getElementById("chkToggleMasks").addEventListener("change", (e) => {
  state.showMasks = e.target.checked;
  render();
});
document.getElementById("chkToggleLasers").addEventListener("change", (e) => {
  state.showLasers = e.target.checked;
  render();
});
document.getElementById("sliderOpacity").addEventListener("input", (e) => {
  const val = parseInt(e.target.value, 10);
  state.maskOpacity = val / 100;
  document.getElementById("opacityValueLabel").textContent = `${val}%`;
  render();
});

// Model Sliders live labels
function bindSlider(id, labelId, suffix = "") {
  const el = document.getElementById(id);
  const lbl = document.getElementById(labelId);
  el.addEventListener("input", () => {
    lbl.textContent = `${el.value}${suffix}`;
  });
}
bindSlider("sliderBoxThresh", "valBoxThresh");
bindSlider("sliderTextThresh", "valTextThresh");
bindSlider("sliderNmsIou", "valNmsIou");
bindSlider("sliderMinArea", "valMinArea", " px");

// Navigation & Upload
document.getElementById("btnPrevImage").addEventListener("click", () => {
  if (state.currentIndex > 0) selectImage(state.currentIndex - 1);
});
document.getElementById("btnNextImage").addEventListener("click", () => {
  if (state.currentIndex < state.images.length - 1) selectImage(state.currentIndex + 1);
});
document.getElementById("btnRefreshFolder").addEventListener("click", () => {
  const curName = state.images[state.currentIndex]?.filename || null;
  fetchImages(curName);
  showToast("Refreshed input_images/ folder.");
});

document.getElementById("fileUploadInput").addEventListener("change", async (e) => {
  const files = e.target.files;
  if (!files || files.length === 0) return;
  const fd = new FormData();
  for (const f of files) fd.append("files", f);
  const res = await fetch("/api/upload", { method: "POST", body: fd });
  if (res.ok) {
    const data = await res.json();
    showToast(`Imported ${data.uploaded.length} image(s).`);
    await fetchImages(data.uploaded[0] || null);
  }
  e.target.value = "";
});

// Keyboard Shortcuts
window.addEventListener("keydown", (e) => {
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) {
    return;
  }
  if (e.code === "Space") {
    e.preventDefault();
    state.spacePressed = true;
    updateCursor();
  } else if (e.key.toLowerCase() === "v") {
    setTool("select");
  } else if (e.key.toLowerCase() === "b") {
    setTool("bbox");
  } else if (e.key.toLowerCase() === "p") {
    setTool("polygon");
  } else if (e.key.toLowerCase() === "l") {
    setTool("laser");
  } else if (e.key === "Delete" || e.key === "Backspace") {
    deleteSelectedShape();
  } else if (e.key === "Enter") {
    if (state.tool === "polygon" && state.drawingPolygon.length >= 3) {
      finishManualPolygon();
    } else if (state.samPreview) {
      acceptSamPreview();
    }
  } else if (e.key === "Escape") {
    state.drawingPolygon = [];
    clearSamPreview();
    render();
  } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
    e.preventDefault();
    saveAnnotations(true);
  } else if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key.toLowerCase() === "z") {
    e.preventDefault();
    redo();
  } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
    e.preventDefault();
    undo();
  } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
    e.preventDefault();
    redo();
  }
});

window.addEventListener("keyup", (e) => {
  if (e.code === "Space") {
    state.spacePressed = false;
    updateCursor();
  }
});

// Focus Region helpers
function computeCenteredFocusBox() {
  if (!state.currentImage) {
    state.focusBox = null;
    return;
  }
  const fw = Math.min(state.imageWidth, Math.max(32, state.focusWidth || 224));
  const fh = Math.min(state.imageHeight, Math.max(32, state.focusHeight || 224));
  const fx1 = Math.max(0, Math.round((state.imageWidth - fw) / 2));
  const fy1 = Math.max(0, Math.round((state.imageHeight - fh) / 2));
  const fx2 = Math.min(state.imageWidth, fx1 + fw);
  const fy2 = Math.min(state.imageHeight, fy1 + fh);
  state.focusBox = [fx1, fy1, fx2, fy2];
}

function getActiveFocusBox() {
  if (!state.focusEnabled || !state.focusBox) return null;
  return state.focusBox;
}

document.getElementById("chkFocusEnabled").addEventListener("change", (e) => {
  state.focusEnabled = e.target.checked;
  if (state.focusEnabled && !state.focusBox) computeCenteredFocusBox();
  markDirtyAndAutoSave();
  render();
});

function onFocusDimsInput() {
  const wVal = parseInt(document.getElementById("inputFocusW").value, 10);
  const hVal = parseInt(document.getElementById("inputFocusH").value, 10);
  if (!isNaN(wVal) && wVal >= 32) state.focusWidth = wVal;
  if (!isNaN(hVal) && hVal >= 32) state.focusHeight = hVal;
  computeCenteredFocusBox();
  markDirtyAndAutoSave();
  render();
}

document.getElementById("inputFocusW").addEventListener("input", onFocusDimsInput);
document.getElementById("inputFocusH").addEventListener("input", onFocusDimsInput);
document.getElementById("btnFocusCenter").addEventListener("click", () => {
  computeCenteredFocusBox();
  markDirtyAndAutoSave();
  render();
});

// Collapsible Sidebar Accordions
document.querySelectorAll(".sidebar-card .section-title").forEach((titleEl) => {
  titleEl.addEventListener("click", () => {
    const card = titleEl.closest(".sidebar-card");
    if (card) card.classList.toggle("collapsed");
  });
});

// Hover Explanation Tooltip Box
const helpTooltip = document.getElementById("helpTooltip");
let activeHelpTarget = null;

function positionHelpTooltip(targetEl) {
  const rect = targetEl.getBoundingClientRect();
  const tipRect = helpTooltip.getBoundingClientRect();
  const pad = 8;

  // Prefer placing to the left of sidebar items if near right edge, else below
  let left = rect.left;
  let top = rect.bottom + pad;

  if (rect.left > window.innerWidth * 0.55) {
    left = rect.left - tipRect.width - pad;
    top = rect.top;
  }
  if (left < 8) left = 8;
  if (left + tipRect.width > window.innerWidth - 8) {
    left = window.innerWidth - tipRect.width - 8;
  }
  if (top + tipRect.height > window.innerHeight - 8) {
    top = Math.max(8, rect.top - tipRect.height - pad);
  }
  helpTooltip.style.left = `${Math.round(left)}px`;
  helpTooltip.style.top = `${Math.round(top)}px`;
}

document.addEventListener("mouseover", (e) => {
  const target = e.target.closest("[data-help]");
  if (!target) {
    if (activeHelpTarget) {
      activeHelpTarget = null;
      helpTooltip.classList.add("hidden");
    }
    return;
  }
  if (target === activeHelpTarget) return;
  activeHelpTarget = target;
  helpTooltip.textContent = target.dataset.help;
  helpTooltip.classList.remove("hidden");
  positionHelpTooltip(target);
});

document.addEventListener("mouseout", (e) => {
  if (!activeHelpTarget) return;
  const related = e.relatedTarget ? e.relatedTarget.closest("[data-help]") : null;
  if (related !== activeHelpTarget) {
    activeHelpTarget = null;
    helpTooltip.classList.add("hidden");
  }
});

// Init
initTheme();
renderClassButtons();
resizeCanvas();
fetchStatus();
fetchImages();
setInterval(fetchStatus, 4000);
