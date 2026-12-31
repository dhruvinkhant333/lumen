// Anime Cel / Soft Studio visual style presets, Three.js light rig, and MToon material styling.

import * as THREE from "three";

export const VISUAL_STYLE_KEY = "companion_visual_style";
export const VISUAL_PRESETS = {
  anime: { ambient: 0.42, hemi: 0.48, key: 0.65, faceFill: 0.14, faceFillClose: 0.18, rim: 0.24, toony: 0.94, shift: -0.08, outline: 0.0028, rimMix: 0.08 },
  studio: { ambient: 0.48, hemi: 0.60, key: 0.88, faceFill: 0.28, faceFillClose: 0.34, rim: 0.34, toony: 0.62, shift: -0.02, outline: 0.0014, rimMix: 0.16 },
};

export function loadSavedVisualStyle() {
  try {
    const sv = localStorage.getItem(VISUAL_STYLE_KEY);
    if (sv === "studio" || sv === "anime") return sv;
  } catch (_e) {}
  return "anime";
}

export function applyAnimeCelStyle(root, styleName = "anime") {
  const cfg = VISUAL_PRESETS[styleName] || VISUAL_PRESETS.anime;
  const seen = new Set();
  root.traverse((obj) => {
    obj.frustumCulled = false;
    obj.castShadow = false;
    obj.receiveShadow = false;
    if (!obj.isMesh || !obj.material) return;
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const mat of mats) {
      if (!mat || seen.has(mat)) continue;
      seen.add(mat);
      if (mat.isMToonMaterial || "shadingToonyFactor" in mat) {
        if (styleName === "anime") {
          mat.shadingToonyFactor = 0.94; mat.shadingShiftFactor = -0.08;
          mat.outlineWidthMode = "worldCoordinates"; mat.outlineWidthFactor = 0.0028;
        } else {
          mat.shadingToonyFactor = cfg.toony; mat.shadingShiftFactor = cfg.shift;
          mat.outlineWidthMode = "worldCoordinates"; mat.outlineWidthFactor = cfg.outline;
        }
        if ("rimLightingMixFactor" in mat) mat.rimLightingMixFactor = cfg.rimMix;
        if ("parametricRimFresnelPowerFactor" in mat) mat.parametricRimFresnelPowerFactor = 8.0;
        if ("parametricRimLiftFactor" in mat) mat.parametricRimLiftFactor = 0.04;
        if (mat.outlineColor && typeof mat.outlineColor.set === "function") mat.outlineColor.set("#1c1824");
        mat.outlineLightingMixFactor = 0.25;
      } else {
        if ("roughness" in mat) mat.roughness = 1.0;
        if ("metalness" in mat) mat.metalness = 0.0;
      }
      mat.needsUpdate = true;
    }
  });
}

export function createLightRig(scene, styleName = "anime") {
  // Balanced Anime Cel studio lighting (total ~1.7, prevents glossy white blowout on MToon skin/hair).
  const lcfg = VISUAL_PRESETS[styleName] || VISUAL_PRESETS.anime;
  const ambientLight = new THREE.AmbientLight(0xffffff, lcfg.ambient);
  const hemiLight = new THREE.HemisphereLight(0xeef4ff, 0x5c5468, lcfg.hemi);
  const keyLight = new THREE.DirectionalLight(0xfff8f0, lcfg.key);
  keyLight.position.set(1.1, 1.8, 3.2);
  keyLight.castShadow = false;
  const faceFill = new THREE.PointLight(0xfff0e4, lcfg.faceFill, 4.2);
  faceFill.position.set(0, 1.45, 1.6);
  faceFill.castShadow = false;
  const rimLight = new THREE.DirectionalLight(0xc8dcff, lcfg.rim);
  rimLight.position.set(-1.6, 2.0, -2.4);
  rimLight.castShadow = false;
  scene.add(ambientLight, hemiLight, keyLight, faceFill, rimLight);
  return { ambientLight, hemiLight, keyLight, faceFill, rimLight };
}

export function applyVisualStyle(renderer, lights, vrmScene, styleName) {
  const clean = String(styleName || "anime").toLowerCase() === "studio" ? "studio" : "anime";
  try { localStorage.setItem(VISUAL_STYLE_KEY, clean); } catch (_e) {}
  const cfg = VISUAL_PRESETS[clean];
  if (renderer) {
    renderer.toneMapping = THREE.NoToneMapping;
    renderer.toneMappingExposure = 1.0;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
  }
  if (lights.ambientLight) lights.ambientLight.intensity = cfg.ambient;
  if (lights.hemiLight) lights.hemiLight.intensity = cfg.hemi;
  if (lights.keyLight) lights.keyLight.intensity = cfg.key;
  if (lights.faceFill) lights.faceFill.intensity = cfg.faceFill;
  if (lights.rimLight) lights.rimLight.intensity = cfg.rim;
  if (vrmScene) applyAnimeCelStyle(vrmScene, clean);
  return clean;
}
