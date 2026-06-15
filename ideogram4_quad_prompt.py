import json

POSITIONS_ALL = ["none", "top-left", "top-right", "bottom-left", "bottom-right"]
POSITIONS = ["top-left", "top-right", "bottom-left", "bottom-right"]
_COLROW = {
    "top-left": (0, 0),
    "top-right": (1, 0),
    "bottom-left": (0, 1),
    "bottom-right": (1, 1),
}

# render order within a panel: scene first, then who, then props
_TYPE_ORDER = {"location": 0, "subject": 1, "object": 2}


def _parse_palette(s):
    if not s:
        return []
    toks = s.replace(",", " ").split()
    return [t if t.startswith("#") else "#" + t for t in toks if t.strip()]


def _bbox_1000(position, W, H, fw, fh, gutter, margin):
    """Quad cell bbox in Ideogram's 0-1000 coordinate space."""
    col, row = _COLROW[position]
    x0 = margin + col * (fw + gutter)
    y0 = margin + row * (fh + gutter)
    x1, y1 = x0 + fw, y0 + fh
    return [
        round(x0 / W * 1000), round(y0 / H * 1000),
        round(x1 / W * 1000), round(y1 / H * 1000),
    ]


def _dominant_hexes(image, n):
    """Top-n dominant colors of an IMAGE tensor ([B,H,W,C], 0-1) as #RRGGBB, by area."""
    try:
        import numpy as np
        from PIL import Image
    except Exception:
        return []
    try:
        arr = (image[0, :, :, :3].clamp(0, 1).detach().cpu().numpy() * 255).astype("uint8")
        pil = Image.fromarray(arr, "RGB")
        pil.thumbnail((128, 128))  # downscale for speed
        n = max(1, int(n))
        q = pil.quantize(colors=n, method=Image.MEDIANCUT)
        pal = q.getpalette()
        counts = sorted(q.getcolors(maxcolors=4096) or [], key=lambda c: -c[0])[:n]
        return ["#%02X%02X%02X" % tuple(pal[i * 3:i * 3 + 3]) for _, i in counts]
    except Exception:
        return []


def _phrase_entity(e, first, enforce):
    """Phrase one reference for a panel, differently on its first vs. repeat appearance
    and by its type (subject / location / object)."""
    name = (e.get("name") or "").strip()
    desc = (e.get("desc") or "").strip()
    t = e.get("type", "subject")
    if first or not enforce:
        if t == "location":
            return f"Setting - {name}: {desc}" if name else (f"Setting: {desc}" if desc else "")
        return f"{name}: {desc}" if name else desc
    bare = name[4:].strip() if name[:4].lower() == "the " else name  # avoid "the SAME the office"
    body = f" ({desc})" if desc else ""
    if t == "location":
        return f"the SAME {bare} setting{body}" if bare else f"the SAME setting{body}"
    if t == "object":
        return f"the SAME {bare}, identical{body}" if bare else f"the SAME object, identical{body}"
    return f"the EXACT SAME {bare}, identical face and outfit{body}" if bare else f"the EXACT SAME subject{body}"


class Ideogram4QuadLayout:
    """Single source of truth for quad geometry. Emits a LAYOUT object (carrying the
    four per-cell bboxes in 0-1000 space) plus the raw geometry ints, so the same
    numbers can drive the Keyframe, Split, Scheduler and Prompt Builder nodes."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "width": ("INT", {"default": 2656, "min": 16, "max": 16384, "step": 16}),
                "height": ("INT", {"default": 1504, "min": 16, "max": 16384, "step": 16}),
                "frame_width": ("INT", {"default": 1280, "min": 16, "max": 16384, "step": 16}),
                "frame_height": ("INT", {"default": 704, "min": 16, "max": 16384, "step": 16}),
                "gutter": ("INT", {"default": 32, "min": 0, "max": 1024, "step": 16}),
                "margin": ("INT", {"default": 32, "min": 0, "max": 1024, "step": 16}),
            }
        }

    RETURN_TYPES = ("QUAD_LAYOUT", "INT", "INT", "INT", "INT", "INT", "INT")
    RETURN_NAMES = ("layout", "width", "height", "frame_width", "frame_height", "gutter", "margin")
    FUNCTION = "build"
    CATEGORY = "image/ideogram4"
    DESCRIPTION = "Define quad geometry once; outputs a layout (with bboxes) plus the geometry ints."

    def build(self, width, height, frame_width, frame_height, gutter, margin):
        bboxes = {p: _bbox_1000(p, width, height, frame_width, frame_height, gutter, margin)
                  for p in POSITIONS}
        layout = {
            "width": width, "height": height,
            "frame_width": frame_width, "frame_height": frame_height,
            "gutter": gutter, "margin": margin,
            "bboxes": bboxes,
        }
        return (layout, width, height, frame_width, frame_height, gutter, margin)


class Ideogram4QuadSubject:
    """A reusable reference entity: a subject (character), a location (setting), or an
    object (prop). Defined once, wired into every frame it appears in; its description is
    reused wherever it shows up, which is what keeps it consistent across panels."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "name": ("STRING", {"default": "Subject"}),
                "description": ("STRING", {"multiline": True, "default": ""}),
            },
            "optional": {
                "color_palette": ("STRING", {"default": ""}),
                "type": (["subject", "location", "object"], {"default": "subject"}),
                "image": ("IMAGE",),
                "palette_size": ("INT", {"default": 4, "min": 1, "max": 12}),
            },
        }

    RETURN_TYPES = ("QUAD_SUBJECT",)
    RETURN_NAMES = ("reference",)
    FUNCTION = "build"
    CATEGORY = "image/ideogram4"
    DESCRIPTION = ("A reusable reference entity (subject / location / object) for the Prompt Builder. "
                   "Connect an image to auto-extract its dominant colors as the palette.")

    def build(self, name, description, color_palette="", type="subject", image=None, palette_size=4):
        palette = _dominant_hexes(image, palette_size) if image is not None else _parse_palette(color_palette)
        return ({"type": type, "name": name.strip(), "desc": description.strip(), "palette": palette},)


class Ideogram4QuadFrame:
    """One storyboard frame: a target cell, an action/shot description, and the cast
    (wire in up to 3 Subject nodes). The subjects present in this frame are whatever
    you connect; the action describes the moment, not the characters."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "position": (POSITIONS_ALL, {"default": "top-left"}),
                "action": ("STRING", {"multiline": True, "default": ""}),
            },
            "optional": {
                "subject_1": ("QUAD_SUBJECT",),
                "subject_2": ("QUAD_SUBJECT",),
                "subject_3": ("QUAD_SUBJECT",),
                "color_palette": ("STRING", {"default": ""}),
            },
        }

    RETURN_TYPES = ("QUAD_FRAME",)
    RETURN_NAMES = ("frame",)
    FUNCTION = "build"
    CATEGORY = "image/ideogram4"
    DESCRIPTION = "A quad frame: position + action + the subjects (wired in) that appear in it."

    def build(self, position, action, subject_1=None, subject_2=None, subject_3=None, color_palette=""):
        subjects = [s for s in (subject_1, subject_2, subject_3) if s]
        return ({"position": position, "action": action.strip(),
                 "subjects": subjects, "palette": _parse_palette(color_palette)},)


class Ideogram4QuadPromptBuilder:
    """Assemble the quad JSON prompt from a layout + up to four frames, each carrying
    its own cast. Consistency is enforced PER SUBJECT: the first time a character
    appears it is established; every later appearance is stamped 'the EXACT SAME ...'
    so multiple characters can recur in different combinations and each stays locked."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "layout": ("QUAD_LAYOUT",),
                "enforce_consistency": ("BOOLEAN", {"default": True}),
                "high_level_description": ("STRING", {"multiline": True, "default": ""}),
                "aesthetics": ("STRING", {"default": "cinematic, moody, high-contrast"}),
                "lighting": ("STRING", {"default": "dramatic directional light, deep shadows"}),
                "medium": ("STRING", {"default": "cinematic photograph, 35mm film still"}),
                "background": ("STRING", {"multiline": True, "default": "Identical set in every panel."}),
                "shared_palette": ("STRING", {"default": ""}),
            },
            "optional": {
                "frame_a": ("QUAD_FRAME",),
                "frame_b": ("QUAD_FRAME",),
                "frame_c": ("QUAD_FRAME",),
                "frame_d": ("QUAD_FRAME",),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "build"
    CATEGORY = "image/ideogram4"
    DESCRIPTION = "Build the Ideogram 4 quad JSON prompt with per-subject consistency across panels."

    def build(self, layout, enforce_consistency, high_level_description, aesthetics, lighting,
              medium, background, shared_palette, frame_a=None, frame_b=None, frame_c=None, frame_d=None):
        shared = _parse_palette(shared_palette)
        by_pos = {}
        for f in (frame_a, frame_b, frame_c, frame_d):
            if f and f.get("position") in POSITIONS:
                by_pos[f["position"]] = f

        bboxes = layout.get("bboxes", {})
        seen = set()
        cast = []  # subjects in order of first appearance
        elements = []

        for pos in POSITIONS:
            frame = by_pos.get(pos)
            if not frame:
                continue
            entities = sorted(frame.get("subjects", []),
                              key=lambda e: _TYPE_ORDER.get(e.get("type", "subject"), 1))
            parts, palettes = [], []
            for e in entities:
                t = e.get("type", "subject")
                name = (e.get("name") or "").strip()
                key = (t, name.lower() or (e.get("desc") or "").strip().lower())
                if e.get("palette"):
                    palettes += e["palette"]
                first = key not in seen
                if first:
                    seen.add(key)
                    cast.append(e)
                phrase = _phrase_entity(e, first, enforce_consistency)
                if phrase:
                    parts.append(phrase)

            subject_text = "; ".join(parts)
            action = (frame.get("action") or "").strip()
            if subject_text and action:
                desc = f"{subject_text}. {action}"
            else:
                desc = subject_text or action
            label = pos.capitalize()  # "top-left" -> "Top-left"
            desc = f"{label} panel: {desc}" if desc else f"{label} panel"
            pal = frame.get("palette") or palettes or shared
            elements.append({"type": "obj", "bbox": bboxes.get(pos, [0, 0, 1000, 1000]),
                             "desc": desc, "color_palette": pal})

        hld = high_level_description.strip()
        if not hld:
            names = [s["name"] for s in cast if s.get("name")]
            who = ", ".join(names) if names else "the subject(s)"
            note = (" Wherever a character, location or object recurs across panels it is the "
                    "EXACT SAME one — identical in every detail.") if enforce_consistency else ""
            hld = (f"A four-panel 2x2 storyboard featuring {who}: {len(elements)} cinematic frames sharing "
                   f"one set and lighting, shown from different camera angles.{note}")

        prompt = {
            "high_level_description": hld,
            "style_description": {"aesthetics": aesthetics, "lighting": lighting, "medium": medium},
            "compositional_deconstruction": {"background": background, "elements": elements},
        }
        return (json.dumps(prompt, indent=2),)


NODE_CLASS_MAPPINGS = {
    "Ideogram4QuadLayout": Ideogram4QuadLayout,
    "Ideogram4QuadSubject": Ideogram4QuadSubject,
    "Ideogram4QuadFrame": Ideogram4QuadFrame,
    "Ideogram4QuadPromptBuilder": Ideogram4QuadPromptBuilder,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Ideogram4QuadLayout": "Ideogram 4 Quad Layout",
    "Ideogram4QuadSubject": "Ideogram 4 Quad Reference",
    "Ideogram4QuadFrame": "Ideogram 4 Quad Frame",
    "Ideogram4QuadPromptBuilder": "Ideogram 4 Quad Prompt Builder",
}
