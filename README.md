# ComfyUI Ideogram 4 Quad

Nodes for building, masking, and sampling 2×2 "quad" keyframe canvases with
Ideogram 4 in ComfyUI. Composite reference images into the four panels of a quad
layout, lock or partially regenerate each panel independently, inpaint within a
panel, and release a panel to free generation after a set number of steps.

## Nodes

### Ideogram 4 Quad Keyframe (v2) — `Ideogram4QuadKeyframeV2`
Position-centric quad keyframe builder.

- Connect up to **4 reference images** (`image_1`…`image_4`) and **4 masks**
  (`mask_1`…`mask_4`, paired with the images).
- For **each panel** (top-left / top-right / bottom-left / bottom-right) choose:
  - `<panel>_image` — which loaded image to place there (or `none`). The same
    image can be reused in multiple panels.
  - `<panel>_denoise` — `0` = frozen keyframe, `>0` = soft seed / partial
    regeneration.
  - `<panel>_mask_mode` — `ignore` (uniform), `denoise_masked` (regenerate only
    the painted region — classic inpaint), or `denoise_unmasked` (the inverse).
- Outputs `canvas` (→ `VAEEncode`) and `noise_mask` (→ `SetLatentNoiseMask`).
- `mask_feather` softens mask edges to avoid seams; `lock_gutters` freezes the
  gutter/margin areas.

### Ideogram 4 Quad Keyframe Release — `Ideogram4QuadKeyframeRelease`
A model patch (insert in the MODEL chain before the guider) that overrides the
per-step denoise mask so a panel's reference is only injected for the first N
steps, then that panel generates freely.

- `<panel>_lock_steps` — `-1` = locked the whole run (default, no-op), `0` =
  never injected, `N` = injected for the first N steps then released.
- `release_mode` — `hard` (instant) or `gradual` (fades over `fade_steps`).
- `<panel>_respect_mask` — when on, only the editable part of an inpaint-masked
  panel releases; mask-protected pixels stay locked to the reference for the
  whole run.

Geometry widgets must match the keyframe node so the panel rectangles line up.

### Ideogram 4 Quad Split — `Ideogram4QuadSplit`
Crops the four finished panels back out of the rendered canvas (matching the
keyframe node's margin/gutter geometry), returning each panel plus a 4-image
batch.

### Ideogram 4 Quad Keyframe (legacy) — `Ideogram4QuadKeyframe`
The original image-centric keyframe node, kept for backwards compatibility.

## Installation

Clone into your ComfyUI `custom_nodes` directory:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/reality-comes/comfyui-ideogram4-quad
```

Then restart ComfyUI. The nodes appear under the **image/ideogram4** category.

No extra Python dependencies — uses ComfyUI's bundled `torch` and `comfy`.

## License

MIT — see [LICENSE](LICENSE).
