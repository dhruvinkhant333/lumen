// Portrait drag/wheel zoom/reset persistence + Mode B orbit, pan, view3d, and click-to-walk input helpers.

import * as THREE from "three";

export const PORTRAIT_VIEW_KEY = "companion_portrait_view";

export function loadPortraitView() {
  const out = { x: 0, y: 0, zoom: 1.0 };
  try {
    const raw = JSON.parse(localStorage.getItem(PORTRAIT_VIEW_KEY) || "null");
    if (raw && typeof raw === "object") {
      if (Number.isFinite(Number(raw.x))) out.x = Math.max(-0.55, Math.min(0.55, Number(raw.x)));
      if (Number.isFinite(Number(raw.y))) out.y = Math.max(-0.75, Math.min(0.75, Number(raw.y)));
      if (Number.isFinite(Number(raw.zoom))) out.zoom = Math.max(0.45, Math.min(1.85, Number(raw.zoom)));
    }
  } catch (_e) {}
  return out;
}

export function savePortraitView(x, y, zoom) {
  try {
    localStorage.setItem(PORTRAIT_VIEW_KEY, JSON.stringify({
      x: Number(x.toFixed(4)),
      y: Number(y.toFixed(4)),
      zoom: Number(zoom.toFixed(4)),
    }));
  } catch (_e) {}
}

export function syncStagePointerEvents(stage) {
  if (!stage._canvas) return;
  const interactive = (stage.isModeB() || stage.isPortrait()) && !stage._pinMode;
  stage._canvas.style.pointerEvents = interactive ? "auto" : "none";
  if (interactive && !stage._ptrBound) {
    stage._ptrBound = true;
    stage._canvas.addEventListener("pointerdown", stage._onPtrDown);
    window.addEventListener("pointermove", stage._onPtrMove);
    window.addEventListener("pointerup", stage._onPtrUp);
    stage._canvas.addEventListener("wheel", stage._onWheel, { passive: false });
    stage._canvas.addEventListener("dblclick", stage._onDblClick);
    stage._canvas.addEventListener("contextmenu", stage._onCtx);
  } else if (!interactive && stage._ptrBound) {
    stage._ptrBound = false; stage._drag = null;
    stage._canvas.removeEventListener("pointerdown", stage._onPtrDown);
    window.removeEventListener("pointermove", stage._onPtrMove);
    window.removeEventListener("pointerup", stage._onPtrUp);
    stage._canvas.removeEventListener("wheel", stage._onWheel);
    stage._canvas.removeEventListener("dblclick", stage._onDblClick);
    stage._canvas.removeEventListener("contextmenu", stage._onCtx);
  }
}

export function handleStagePtrDown(stage, e) {
  if (stage._pinMode || (!stage.isModeB() && !stage.isPortrait())) return;
  if (stage.isPortrait() && e.button !== 0) return;
  stage._drag = { x: e.clientX, y: e.clientY, moved: 0, btn: e.button, pan: e.button === 2 || e.shiftKey, portrait: stage.isPortrait() };
}

export function handleStagePtrMove(stage, e) {
  if (!stage._drag) return;
  const dx = e.clientX - stage._drag.x, dy = e.clientY - stage._drag.y;
  stage._drag.x = e.clientX; stage._drag.y = e.clientY;
  stage._drag.moved += Math.hypot(dx, dy);
  if (stage._drag.portrait) {
    const rect = stage._canvas?.getBoundingClientRect();
    const w = Math.max(1, rect?.width || window.innerWidth || 1);
    const h = Math.max(1, rect?.height || window.innerHeight || 1);
    stage._userOffsetX = Math.max(-0.55, Math.min(0.55, stage._userOffsetX + dx / w));
    stage._userOffsetY = Math.max(-0.75, Math.min(0.75, stage._userOffsetY - dy / h));
    return;
  }
  if (!stage.isModeB()) return;
  if (stage._drag.moved < 6) return;
  if (stage._viewMode === "closeup") stage.setViewMode("room");
  if (stage._world?.isGlb || !stage._editMode) {
    stage._followYaw -= dx * 0.0065;
    stage._followPitch = Math.max(0.06, Math.min(1.15, stage._followPitch + dy * 0.0065));
    return;
  }
  const off = stage._roomCamPos.clone().sub(stage._roomCamTarget);
  if (stage._drag.pan) {
    const right = new THREE.Vector3().crossVectors(stage._camera.up, off).normalize();
    const up = new THREE.Vector3().crossVectors(off, right).normalize();
    const panScale = Math.max(0.002, off.length() * 0.0018);
    const shift = right.multiplyScalar(dx * panScale).add(up.multiplyScalar(-dy * panScale));
    stage._roomCamTarget.add(shift); stage._roomCamPos.add(shift);
  } else {
    const sph = new THREE.Spherical().setFromVector3(off);
    sph.theta -= dx * 0.0065;
    sph.phi = Math.max(0.14, Math.min(Math.PI - 0.14, sph.phi - dy * 0.0065));
    stage._roomCamPos.copy(stage._roomCamTarget).add(new THREE.Vector3().setFromSpherical(sph));
  }
  stage._camPos3d.copy(stage._roomCamPos); stage._camLook3d.copy(stage._roomCamTarget);
}

export function handleStagePtrUp(stage, e) {
  const drag = stage._drag; stage._drag = null;
  if (!drag || stage._pinMode) return;
  if (drag.portrait) {
    if (drag.moved > 0) stage._savePortraitView();
    return;
  }
  if (!stage.isModeB() || stage._editMode) return;
  if (drag.btn === 0 && drag.moved < 6 && stage._viewMode !== "closeup") {
    const hit = stage.pickWorldPoint(e.clientX, e.clientY, true);
    if (hit && Math.hypot(hit.pos[0] - stage._pos3d.x, hit.pos[2] - stage._pos3d.z) > 0.18) {
      stage._dst3d.set(hit.pos[0], hit.pos[1], hit.pos[2]);
      stage._posture = "standing_window";
      stage._walking = true;
      stage._motion.setPosture("walk");
    }
  }
}

export function handleStageWheel(stage, e) {
  if (stage._pinMode) return;
  if (stage.isPortrait()) {
    e.preventDefault();
    stage._userZoom = Math.max(0.45, Math.min(1.85, stage._userZoom * (1 - Math.sign(e.deltaY) * 0.08)));
    stage._savePortraitView();
    return;
  }
  if (!stage.isModeB()) return;
  e.preventDefault();
  if (stage._world?.isGlb || !stage._editMode) {
    stage._followDist = Math.max(1.4, Math.min(12.0, stage._followDist * (1 + Math.sign(e.deltaY) * 0.09)));
    return;
  }
  const off = stage._roomCamPos.clone().sub(stage._roomCamTarget);
  const sph = new THREE.Spherical().setFromVector3(off);
  sph.radius = Math.max(1.0, Math.min(18.0, sph.radius * (1 + Math.sign(e.deltaY) * 0.09)));
  stage._roomCamPos.copy(stage._roomCamTarget).add(new THREE.Vector3().setFromSpherical(sph));
  stage._camPos3d.copy(stage._roomCamPos);
}

export function applyView3dState(stage, v3) {
  const dPos = stage._world?.defaultCamPos || [-0.15, 1.56, 3.85];
  const dTgt = stage._world?.defaultCamTarget || [0.35, 0.94, -1.05];
  stage._defaultCamPos.set(dPos[0], dPos[1], dPos[2]);
  stage._defaultCamTarget.set(dTgt[0], dTgt[1], dTgt[2]);
  if (v3 && Array.isArray(v3.cam_pos) && v3.cam_pos.length === 3) stage._roomCamPos.set(Number(v3.cam_pos[0]) || 0, Number(v3.cam_pos[1]) || 0, Number(v3.cam_pos[2]) || 0);
  else stage._roomCamPos.copy(stage._defaultCamPos);
  if (v3 && Array.isArray(v3.cam_target) && v3.cam_target.length === 3) stage._roomCamTarget.set(Number(v3.cam_target[0]) || 0, Number(v3.cam_target[1]) || 0, Number(v3.cam_target[2]) || 0);
  else stage._roomCamTarget.copy(stage._defaultCamTarget);
  if (stage._world?.isGlb && v3 && Array.isArray(v3.cam_pos) && Array.isArray(v3.cam_target)) {
    const off = stage._roomCamPos.clone().sub(stage._roomCamTarget);
    const sph = new THREE.Spherical().setFromVector3(off);
    stage._followDist = Math.max(1.4, Math.min(12.0, sph.radius));
    stage._followYaw = sph.theta;
    stage._followPitch = Math.max(0.06, Math.min(1.15, Math.PI / 2 - sph.phi));
  } else if (stage._world?.isGlb) {
    stage._followYaw = 0.36; stage._followPitch = 0.24; stage._followDist = 4.1;
  }
  stage._camPos3d.copy(stage._roomCamPos); stage._camLook3d.copy(stage._roomCamTarget);
  stage._modelScale = Math.max(0.25, Math.min(4.0, Number(v3?.model_scale ?? 1.0) || 1.0));
  stage.setFloorOffset(v3?.floor_offset ?? 0.0);
}

export function getView3dStatePayload(stage) {
  const r = (v) => Number(v.toFixed(3));
  if (stage._world?.isGlb) {
    const pivot = new THREE.Vector3(stage._pos3d.x, stage._pos3d.y + 1.25, stage._pos3d.z);
    const phi = Math.PI / 2 - stage._followPitch;
    const pos = pivot.clone().add(new THREE.Vector3().setFromSphericalCoords(stage._followDist, phi, stage._followYaw));
    return { cam_pos: [r(pos.x), r(pos.y), r(pos.z)], cam_target: [r(pivot.x), r(pivot.y), r(pivot.z)], floor_offset: r(stage._floorOffset), model_scale: r(stage._modelScale) };
  }
  return {
    cam_pos: [r(stage._roomCamPos.x), r(stage._roomCamPos.y), r(stage._roomCamPos.z)],
    cam_target: [r(stage._roomCamTarget.x), r(stage._roomCamTarget.y), r(stage._roomCamTarget.z)],
    floor_offset: r(stage._floorOffset),
    model_scale: r(stage._modelScale),
  };
}

export function pickWorldPointAt(stage, clientX, clientY, keepY = false) {
  if (!stage.isModeB() || !stage._camera || !stage._canvas) return null;
  const rect = stage._canvas.getBoundingClientRect();
  const ndc = new THREE.Vector2(((clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1, -((clientY - rect.top) / Math.max(1, rect.height)) * 2 + 1);
  const ray = new THREE.Raycaster();
  ray.setFromCamera(ndc, stage._camera);
  const targets = stage._world?.colliders?.length ? stage._world.colliders : (stage._world?.walkMeshes?.length ? stage._world.walkMeshes : (stage._world?.group ? [stage._world.group] : []));
  let pt = null;
  if (targets.length) {
    const hits = ray.intersectObjects(targets, true).filter((h) => !h.object?.userData?.isInkOutline);
    const floorHit = hits.find((h) => {
      if (!h.face) return true;
      const n = h.face.normal.clone().transformDirection(h.object.matrixWorld);
      return Math.abs(n.y) > 0.55;
    });
    if (floorHit) pt = floorHit.point.clone();
  }
  if (!pt) {
    const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -stage._pos3d.y);
    const hit = new THREE.Vector3();
    if (ray.ray.intersectPlane(plane, hit)) pt = hit;
  }
  if (!pt) return null;
  const yaw = Math.atan2(stage._camera.position.x - pt.x, stage._camera.position.z - pt.z);
  const r = (v) => Number(v.toFixed(3));
  return { pos: [r(pt.x), keepY ? r(pt.y) : 0.0, r(pt.z)], yaw: r(yaw) };
}
