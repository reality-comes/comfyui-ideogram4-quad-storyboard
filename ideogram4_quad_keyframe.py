import torch
import torch.nn.functional as F
import comfy.utils

# 2x2 quad positions -> (column, row)
POSITIONS = ["none", "top-left", "top-right", "bottom-left", "bottom-right"]
_COLROW = {
    "top-left": (0, 0),
    "top-right": (1, 0),
    "bottom-left": (0, 1),
    "bottom-right": (1, 1),
}
_ORDER = ["top-left", "top-right", "bottom-left", "bottom-right"]
_BG = {"gray": 0.5, "black": 0.0, "white": 1.0}


def _frame_xy(frame, frame_width, frame_height, gutter, margin):
    """Top-left pixel of a quad cell, with an outer margin and a single shared gutter."""
    col, row = _COLROW[frame]
    x = margin + col * (frame_width + gutter)
    y = margin + row * (frame_height + gutter)
    return x, y


def _resize(image, w, h, mode):
    # image: [B,H,W,C] (0-1) -> [1,h,w,C]
    s = image[:1, :, :, :3].movedim(-1, 1)  # [1,C,H,W]
    crop = "center" if mode == "crop" else "disabled"
    s = comfy.utils.common_upscale(s, w, h, "bilinear", crop)
    return s.movedim(1, -1)


def _resize_mask(mask, w, h, mode):
    # mask: [B,H,W] (0-1) -> [h,w], matching _resize's crop/stretch geometry
    s = mask[:1].unsqueeze(1).float()  # [1,1,H,W]
    crop = "center" if mode == "crop" else "disabled"
    s = comfy.utils.common_upscale(s, w, h, "bilinear", crop)
    return s[0, 0]  # [h,w]


class Ideogram4QuadKeyframe:
    """
    Composite up to 3 reference images into a 2x2 quad canvas and emit a noise mask
    that locks those frames during sampling.

    canvas     -> VAEEncode -> (latent)
    noise_mask -> SetLatentNoiseMask (mask=0 => frozen/keyframe, mask=1 => generate)

    Layout: an outer `margin` on every edge and a single shared `gutter` between the
    two columns/rows, so the canvas should be
        width  = 2*frame_width  + gutter + 2*margin
        height = 2*frame_height + gutter + 2*margin
    """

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
                "background": (["gray", "black", "white"],),
                "fit": (["crop", "stretch"],),
                "mask_feather": ("INT", {"default": 0, "min": 0, "max": 256, "step": 1}),
            },
            "optional": {
                "image_1": ("IMAGE",),
                "frame_1": (POSITIONS, {"default": "top-left"}),
                "image_2": ("IMAGE",),
                "frame_2": (POSITIONS, {"default": "none"}),
                "image_3": ("IMAGE",),
                "frame_3": (POSITIONS, {"default": "none"}),
                "lock_gutters": ("BOOLEAN", {"default": False}),
                "denoise_1": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "denoise_2": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "denoise_3": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("canvas", "noise_mask")
    FUNCTION = "build"
    CATEGORY = "image/ideogram4"
    DESCRIPTION = (
        "Composite up to 3 reference images into a 2x2 quad canvas (outer margin + "
        "shared gutter) and emit a noise mask (0=frozen keyframe, 1=generate). Feed "
        "canvas->VAEEncode and noise_mask->SetLatentNoiseMask to lock keyframes."
    )

    def build(self, width, height, frame_width, frame_height, gutter, margin, background,
              fit, mask_feather, image_1=None, frame_1="none", image_2=None, frame_2="none",
              image_3=None, frame_3="none", lock_gutters=False,
              denoise_1=0.0, denoise_2=0.0, denoise_3=0.0):
        bg = _BG[background]
        canvas = torch.full((1, height, width, 3), bg, dtype=torch.float32)

        # place references, remembering each cell's denoise (0 = hard lock, >0 = soft seed)
        ref_denoise = {}
        for img, frame, dn in ((image_1, frame_1, denoise_1),
                               (image_2, frame_2, denoise_2),
                               (image_3, frame_3, denoise_3)):
            if img is None or frame == "none":
                continue
            x, y = _frame_xy(frame, frame_width, frame_height, gutter, margin)
            fw = min(frame_width, width - x)
            fh = min(frame_height, height - y)
            if fw <= 0 or fh <= 0:
                continue
            r = _resize(img, frame_width, frame_height, fit).to(canvas.dtype)
            canvas[:, y:y + fh, x:x + fw, :] = r[:, :fh, :fw, :]
            ref_denoise[frame] = float(dn)

        def _set_cell(m, pos, val):
            x, y = _frame_xy(pos, frame_width, frame_height, gutter, margin)
            fw = min(frame_width, width - x)
            fh = min(frame_height, height - y)
            if fw > 0 and fh > 0:
                m[:, y:y + fh, x:x + fw] = val

        if lock_gutters:
            # Lock gutters/margins; reference cells use their denoise, open cells generate (=1).
            mask = torch.zeros((1, height, width), dtype=torch.float32)
            for pos in _ORDER:
                _set_cell(mask, pos, ref_denoise.get(pos, 1.0))
        else:
            # Generate everywhere except reference cells, which use their denoise.
            mask = torch.ones((1, height, width), dtype=torch.float32)
            for pos, dn in ref_denoise.items():
                _set_cell(mask, pos, dn)

        if mask_feather > 0:
            k = mask_feather * 2 + 1
            m = mask.unsqueeze(1)
            m = F.pad(m, (mask_feather,) * 4, mode="replicate")
            m = F.avg_pool2d(m, kernel_size=k, stride=1, padding=0)
            mask = m.squeeze(1).clamp(0.0, 1.0)

        return (canvas, mask)


class Ideogram4QuadSplit:
    """
    Crop the four 2x2 quad frames back out of a finished image, using the same
    margin/gutter geometry as Ideogram4QuadKeyframe. Outputs each frame separately
    plus a 4-image batch, so each can be saved on its own (apart from the whole).
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "width": ("INT", {"default": 2656, "min": 16, "max": 16384, "step": 16}),
                "height": ("INT", {"default": 1504, "min": 16, "max": 16384, "step": 16}),
                "frame_width": ("INT", {"default": 1280, "min": 16, "max": 16384, "step": 16}),
                "frame_height": ("INT", {"default": 704, "min": 16, "max": 16384, "step": 16}),
                "gutter": ("INT", {"default": 32, "min": 0, "max": 1024, "step": 16}),
                "margin": ("INT", {"default": 32, "min": 0, "max": 1024, "step": 16}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("top_left", "top_right", "bottom_left", "bottom_right", "all_frames")
    FUNCTION = "split"
    CATEGORY = "image/ideogram4"
    DESCRIPTION = (
        "Crop the four quad frames out of a finished image (matching the keyframe "
        "node's margin/gutter), returning each frame separately plus a 4-image batch."
    )

    def split(self, image, width, height, frame_width, frame_height, gutter, margin):
        # image may have been resized by upstream nodes; rescale crop geometry to match.
        ih, iw = image.shape[1], image.shape[2]
        sx = iw / float(width)
        sy = ih / float(height)
        crops = []
        for frame in _ORDER:
            x, y = _frame_xy(frame, frame_width, frame_height, gutter, margin)
            x0 = int(round(x * sx)); y0 = int(round(y * sy))
            x1 = int(round((x + frame_width) * sx)); y1 = int(round((y + frame_height) * sy))
            x0 = max(0, min(x0, iw)); x1 = max(x0, min(x1, iw))
            y0 = max(0, min(y0, ih)); y1 = max(y0, min(y1, ih))
            crops.append(image[:, y0:y1, x0:x1, :])
        # all_frames: only stack if crops share a shape
        shapes = {c.shape for c in crops}
        all_frames = torch.cat(crops, dim=0) if len(shapes) == 1 else crops[0]
        return (crops[0], crops[1], crops[2], crops[3], all_frames)


class Ideogram4QuadKeyframeV2:
    """
    Position-centric version of Ideogram4QuadKeyframe.

    You connect up to four reference images (image_1..image_4) and then, for each
    of the four panels, choose which image it shows and how much to denoise it:

        <panel>_image    -> which loaded image to place in that panel (or "none")
        <panel>_denoise  -> 0.0 = frozen keyframe, >0 = soft seed, (cell with no
                            image always generates)

    Because each panel selects an image by name, the *same* image can be reused in
    more than one panel (e.g. top_left_image=image_1 @ 0.0 and
    bottom_left_image=image_1 @ 0.5). Everything for a given panel shares that
    panel's name, so the labels line up across the whole node.

    canvas     -> VAEEncode -> (latent)
    noise_mask -> SetLatentNoiseMask (0 => frozen/keyframe, 1 => generate)
    """

    @classmethod
    def INPUT_TYPES(cls):
        image_choices = ["none", "image_1", "image_2", "image_3", "image_4"]
        mask_modes = ["ignore", "denoise_masked", "denoise_unmasked"]
        denoise = {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}
        return {
            "required": {
                "width": ("INT", {"default": 2656, "min": 16, "max": 16384, "step": 16}),
                "height": ("INT", {"default": 1504, "min": 16, "max": 16384, "step": 16}),
                "frame_width": ("INT", {"default": 1280, "min": 16, "max": 16384, "step": 16}),
                "frame_height": ("INT", {"default": 704, "min": 16, "max": 16384, "step": 16}),
                "gutter": ("INT", {"default": 32, "min": 0, "max": 1024, "step": 16}),
                "margin": ("INT", {"default": 32, "min": 0, "max": 1024, "step": 16}),
                "background": (["gray", "black", "white"],),
                "fit": (["crop", "stretch"],),
                "mask_feather": ("INT", {"default": 0, "min": 0, "max": 256, "step": 1}),
                "lock_gutters": ("BOOLEAN", {"default": False}),
                "top_left_image": (image_choices, {"default": "none"}),
                "top_left_denoise": ("FLOAT", denoise),
                "top_left_mask_mode": (mask_modes,),
                "top_right_image": (image_choices, {"default": "none"}),
                "top_right_denoise": ("FLOAT", denoise),
                "top_right_mask_mode": (mask_modes,),
                "bottom_left_image": (image_choices, {"default": "none"}),
                "bottom_left_denoise": ("FLOAT", denoise),
                "bottom_left_mask_mode": (mask_modes,),
                "bottom_right_image": (image_choices, {"default": "none"}),
                "bottom_right_denoise": ("FLOAT", denoise),
                "bottom_right_mask_mode": (mask_modes,),
            },
            "optional": {
                "image_1": ("IMAGE",),
                "image_2": ("IMAGE",),
                "image_3": ("IMAGE",),
                "image_4": ("IMAGE",),
                "mask_1": ("MASK",),
                "mask_2": ("MASK",),
                "mask_3": ("MASK",),
                "mask_4": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("canvas", "noise_mask")
    FUNCTION = "build"
    CATEGORY = "image/ideogram4"
    DESCRIPTION = (
        "Position-centric quad keyframe: connect up to 4 reference images, then for "
        "each panel choose which image it shows and its denoise (0=frozen keyframe, "
        ">0=soft seed). The same image can be reused in multiple panels. Feed "
        "canvas->VAEEncode and noise_mask->SetLatentNoiseMask."
    )

    def build(self, width, height, frame_width, frame_height, gutter, margin,
              background, fit, mask_feather, lock_gutters,
              top_left_image="none", top_left_denoise=0.0, top_left_mask_mode="ignore",
              top_right_image="none", top_right_denoise=0.0, top_right_mask_mode="ignore",
              bottom_left_image="none", bottom_left_denoise=0.0, bottom_left_mask_mode="ignore",
              bottom_right_image="none", bottom_right_denoise=0.0, bottom_right_mask_mode="ignore",
              image_1=None, image_2=None, image_3=None, image_4=None,
              mask_1=None, mask_2=None, mask_3=None, mask_4=None):
        bg = _BG[background]
        canvas = torch.full((1, height, width, 3), bg, dtype=torch.float32)

        images = {
            "image_1": image_1, "image_2": image_2,
            "image_3": image_3, "image_4": image_4,
        }
        masks = {
            "image_1": mask_1, "image_2": mask_2,
            "image_3": mask_3, "image_4": mask_4,
        }
        # each panel: (selected image name, denoise, mask_mode)
        panels = {
            "top-left": (top_left_image, top_left_denoise, top_left_mask_mode),
            "top-right": (top_right_image, top_right_denoise, top_right_mask_mode),
            "bottom-left": (bottom_left_image, bottom_left_denoise, bottom_left_mask_mode),
            "bottom-right": (bottom_right_image, bottom_right_denoise, bottom_right_mask_mode),
        }

        # place references; record each cell's per-pixel denoise (0 = keep reference, >0 = change)
        ref_cells = {}
        for pos in _ORDER:
            sel, dn, mode = panels[pos]
            img = images.get(sel)
            if sel == "none" or img is None:
                continue
            x, y = _frame_xy(pos, frame_width, frame_height, gutter, margin)
            fw = min(frame_width, width - x)
            fh = min(frame_height, height - y)
            if fw <= 0 or fh <= 0:
                continue
            r = _resize(img, frame_width, frame_height, fit).to(canvas.dtype)
            canvas[:, y:y + fh, x:x + fw, :] = r[:, :fh, :fw, :]

            dn = float(dn)
            pmask = masks.get(sel)
            if mode == "ignore" or pmask is None:
                vals = dn  # uniform across the whole cell (no inpaint mask)
            else:
                # denoise only the chosen region; freeze (0) the rest -> classic inpaint
                m = _resize_mask(pmask, frame_width, frame_height, fit)[:fh, :fw]
                if mode == "denoise_unmasked":
                    m = 1.0 - m
                vals = (dn * m).to(torch.float32)  # [fh,fw]
            ref_cells[pos] = (x, y, fw, fh, vals)

        def _set_cell(m, pos, val):
            x, y = _frame_xy(pos, frame_width, frame_height, gutter, margin)
            fw = min(frame_width, width - x)
            fh = min(frame_height, height - y)
            if fw > 0 and fh > 0:
                m[:, y:y + fh, x:x + fw] = val

        if lock_gutters:
            # Lock gutters/margins (=0); open cells generate (=1), reference cells set below.
            mask = torch.zeros((1, height, width), dtype=torch.float32)
            for pos in _ORDER:
                _set_cell(mask, pos, 1.0)
        else:
            # Generate everywhere except reference cells, which are set below.
            mask = torch.ones((1, height, width), dtype=torch.float32)

        for pos, (x, y, fw, fh, vals) in ref_cells.items():
            mask[:, y:y + fh, x:x + fw] = vals

        if mask_feather > 0:
            k = mask_feather * 2 + 1
            m = mask.unsqueeze(1)
            m = F.pad(m, (mask_feather,) * 4, mode="replicate")
            m = F.avg_pool2d(m, kernel_size=k, stride=1, padding=0)
            mask = m.squeeze(1).clamp(0.0, 1.0)

        return (canvas, mask)


class Ideogram4QuadKeyframeRelease:
    """
    Patch a model so each quad panel's keyframe/reference is only re-injected for the
    first N sampling steps, after which that panel switches to free generation.

    Insert this in the MODEL chain (e.g. after CFGOverride, before the guider). It
    overrides, per step, the denoise mask coming from SetLatentNoiseMask. By default
    every panel is locked for the whole run (-1), so dropping it in changes nothing
    until you set a panel's lock_steps:

        <panel>_lock_steps = -1  -> locked the entire run (default; normal behavior)
        <panel>_lock_steps = 0   -> never injected (panel is free from step 0)
        <panel>_lock_steps = N   -> reference injected for the first N steps, then released

    release_mode:
        hard     -> full lock through step N, then instantly free
        gradual  -> after step N the lock fades to free over `fade_steps` steps

    <panel>_respect_mask:
        off (default) -> the whole panel rectangle frees after its lock_steps
        on            -> only the editable part of an inpaint-masked panel frees;
                         mask-protected pixels (base mask == 0) stay locked to the
                         reference for the entire run. Use this when a panel uses a
                         keyframe mask and you want that protection to persist.

    Geometry (width/height/frame_*/gutter/margin) must match the keyframe node so the
    panel rectangles line up; connect them from the same Ideogram4QuadLayout if you
    change the defaults.
    """

    @classmethod
    def INPUT_TYPES(cls):
        steps = {"default": -1, "min": -1, "max": 10000, "step": 1}
        return {
            "required": {
                "model": ("MODEL",),
                "width": ("INT", {"default": 2656, "min": 16, "max": 16384, "step": 16}),
                "height": ("INT", {"default": 1504, "min": 16, "max": 16384, "step": 16}),
                "frame_width": ("INT", {"default": 1280, "min": 16, "max": 16384, "step": 16}),
                "frame_height": ("INT", {"default": 704, "min": 16, "max": 16384, "step": 16}),
                "gutter": ("INT", {"default": 32, "min": 0, "max": 1024, "step": 16}),
                "margin": ("INT", {"default": 32, "min": 0, "max": 1024, "step": 16}),
                "release_mode": (["hard", "gradual"],),
                "fade_steps": ("INT", {"default": 2, "min": 1, "max": 1000, "step": 1}),
                "top_left_lock_steps": ("INT", steps),
                "top_left_respect_mask": ("BOOLEAN", {"default": False}),
                "top_right_lock_steps": ("INT", steps),
                "top_right_respect_mask": ("BOOLEAN", {"default": False}),
                "bottom_left_lock_steps": ("INT", steps),
                "bottom_left_respect_mask": ("BOOLEAN", {"default": False}),
                "bottom_right_lock_steps": ("INT", steps),
                "bottom_right_respect_mask": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "patch"
    CATEGORY = "image/ideogram4"
    DESCRIPTION = (
        "Release quad keyframes after the first N steps per panel. Insert in the MODEL "
        "chain before the guider; overrides the SetLatentNoiseMask each step so a panel "
        "is injected for N steps then generates freely (hard or gradual). -1 = never release."
    )

    def patch(self, model, width, height, frame_width, frame_height, gutter, margin,
              release_mode, fade_steps,
              top_left_lock_steps, top_left_respect_mask,
              top_right_lock_steps, top_right_respect_mask,
              bottom_left_lock_steps, bottom_left_respect_mask,
              bottom_right_lock_steps, bottom_right_respect_mask):
        panels = {
            "top-left": (top_left_lock_steps, top_left_respect_mask),
            "top-right": (top_right_lock_steps, top_right_respect_mask),
            "bottom-left": (bottom_left_lock_steps, bottom_left_respect_mask),
            "bottom-right": (bottom_right_lock_steps, bottom_right_respect_mask),
        }

        # per-pixel maps over the canvas:
        #   lock_map    -> each panel's lock_steps (-1 = never release)
        #   respect_map -> 1 where the panel should keep mask-protected pixels locked forever
        lock_map = torch.full((1, 1, height, width), -1.0, dtype=torch.float32)
        respect_map = torch.zeros((1, 1, height, width), dtype=torch.float32)
        for pos, (n, respect) in panels.items():
            x, y = _frame_xy(pos, frame_width, frame_height, gutter, margin)
            fw = min(frame_width, width - x)
            fh = min(frame_height, height - y)
            if fw > 0 and fh > 0:
                lock_map[:, :, y:y + fh, x:x + fw] = float(n)
                respect_map[:, :, y:y + fh, x:x + fw] = 1.0 if respect else 0.0

        cache = {}

        def _maps_at(h, w):
            if (h, w) not in cache:
                lm = F.interpolate(lock_map, size=(h, w), mode="nearest")
                rm = F.interpolate(respect_map, size=(h, w), mode="nearest")
                cache[(h, w)] = (lm, rm)
            return cache[(h, w)]

        mode = release_mode
        fade = max(1, int(fade_steps))

        def fn(sigma, denoise_mask, extra_options):
            sigmas = extra_options["sigmas"]
            s = float(sigma.max())
            # number of scheduled steps already behind us = current step index (0-based)
            step_index = int((sigmas[:-1] > s).sum().item())

            lm, rm = _maps_at(denoise_mask.shape[-2], denoise_mask.shape[-1])
            lm = lm.to(denoise_mask.device)
            rm = rm.to(denoise_mask.device)

            # t in [0,1]: 0 = keep keyframe lock (base mask), 1 = move to free target
            if mode == "gradual":
                t = (step_index - lm + 1.0) / float(fade)
            else:  # hard
                t = (step_index - lm + 1.0) * 1e9  # snaps to >=1 once step_index >= lm
            t = t.clamp(0.0, 1.0)
            t = torch.where(lm < 0, torch.zeros_like(t), t).to(denoise_mask.dtype)

            # free target: normally 1.0 (whole panel frees). Where respect_mask is on,
            # only the editable part (base mask > 0) may free; protected pixels (base == 0)
            # keep a target of 0 so they stay locked to the reference for the whole run.
            free_target = torch.where(
                rm > 0.5,
                (denoise_mask > 0).to(denoise_mask.dtype),
                torch.ones_like(denoise_mask),
            )

            # lerp the base mask toward its free target
            return denoise_mask * (1.0 - t) + free_target * t

        m = model.clone()
        m.set_model_denoise_mask_function(fn)
        return (m,)


NODE_CLASS_MAPPINGS = {
    "Ideogram4QuadKeyframe": Ideogram4QuadKeyframe,
    "Ideogram4QuadKeyframeV2": Ideogram4QuadKeyframeV2,
    "Ideogram4QuadKeyframeRelease": Ideogram4QuadKeyframeRelease,
    "Ideogram4QuadSplit": Ideogram4QuadSplit,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Ideogram4QuadKeyframe": "Ideogram 4 Quad Keyframe",
    "Ideogram4QuadKeyframeV2": "Ideogram 4 Quad Keyframe (v2)",
    "Ideogram4QuadKeyframeRelease": "Ideogram 4 Quad Keyframe Release",
    "Ideogram4QuadSplit": "Ideogram 4 Quad Split",
}
