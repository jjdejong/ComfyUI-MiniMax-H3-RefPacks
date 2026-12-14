"""H3 reference preparation, storage, assembly and native prompt conditioning."""
import json
import math
import time
from pathlib import Path

import torch
from safetensors import safe_open

import folder_paths

from .core import (
    FORMAT,
    VERSION,
    add_pack,
    assemble,
    join_sections,
    image_label,
    GUIDE_FORMAT,
    LEGACY_FORMAT,
    PROMPT_STRUCTURES,
    CONTINUATIONS,
    guide_subject_numbers,
    attach_refs,
    model_target,
    validate_latent,
    validate_audio_latent,
    validate_pack,
    reference_window,
    reference_layout,
    subject_numbers,
    select_references,
)
from .duration import h3_duration_frames
from .batching import enable_image_batches
from bexplains_refpacks.storage import load_pack, save_pack
from bexplains_refpacks.media import extract_media
from .diagnostics import log, reference_stats, profile_model
from . import cond_cache
from bexplains_refpacks.nodes import (
    ROOT,
    _path,
    _files,
    BExplainsSaveRefPack,
    BExplainsLoadRefPack,
    BExplainsAddRefPack,
    BExplainsRefPacksPreviewText,
)
from .legacy import NODE_CLASS_MAPPINGS as LEGACY_CLASSES, NODE_DISPLAY_NAME_MAPPINGS as LEGACY_NAMES

CATEGORY = "BExplains/RefPacks/H3"
PACK_TYPE = "BEXPLAINS_REFPACK"
SET_TYPE = "BEXPLAINS_REFERENCES"
def _target(value):
    return {"H3 Video": "h3_video", "H3 Image": "h3_image"}[value]


def _vae_target(vae, legacy_target=None):
    names = {cls.__name__ for cls in type(getattr(vae, "first_stage_model", None)).__mro__}
    if names & {"PH3ImageVAE", "MiniMaxH3ImageVAE"}:
        return "h3_image"
    if "MiniMaxH3VideoVAE" in names:
        return "h3_image" if getattr(vae.first_stage_model, "still_frame", None) is not None or getattr(vae, "not_video", False) else "h3_video"
    # Retain old API calls for wrappers that previously supplied their target.
    if legacy_target is not None:
        return _target(legacy_target)
    raise ValueError("Cannot identify this VAE as MiniMax H3. Connect the native H3 Image or Video VAE.")


def _pack(name, target, entries, vae=None):
    encoder = getattr(vae, "first_stage_model", None)
    shared_image = all(e["kind"] == "image" for e in entries)
    return validate_pack({"format": FORMAT, "version": VERSION, "name": name, "target": "h3" if shared_image else target,
                          "source_target": target,
                          "encoder_class": (type(encoder).__module__ + "." + type(encoder).__name__) if encoder is not None else "unspecified",
                          "entries": entries})


def _resize_area(frames, megapixels, short_edge=None):
    from comfy_extras.nodes_minimax_h3 import _resize
    h, w = frames.shape[1:3]
    scale = min(1.0, math.sqrt(megapixels * 1_000_000 / (w * h)))
    if short_edge is not None:
        scale = min(scale, short_edge / min(w, h))
    tw, th = [max(32, round(side * scale / 32) * 32) for side in (w, h)]
    return _resize(frames[..., :3], tw, th, "disabled")


def _entry(kind, latent, vision, timestamps=None, **details):
    return {"kind": kind, "latent": validate_latent(latent, kind).detach().cpu().contiguous(),
            "vision": vision[..., :3].detach().cpu().float().contiguous(),
            **({"timestamps": list(timestamps)} if timestamps is not None else {}), **details}


class BExplainsH3EncodeImages:
    @classmethod
    def INPUT_TYPES(cls):
        image_input = ("IMAGE", {"tooltip": "Accepts one image or a batch. Connect differently sized images to separate inputs to preserve their framing."})
        return {"required": {"vae": ("VAE",), "images": image_input, "name": ("STRING", {"default": "character"}),
                             "reference_megapixels": ("FLOAT", {"default": 0.3, "min": 0.01, "max": 8.0, "step": 0.05})},
                "optional": {f"image_{i}": image_input for i in range(2, 65)}}
    RETURN_TYPES = (PACK_TYPE,)
    RETURN_NAMES = ("refpack",)
    FUNCTION = "encode"
    CATEGORY = CATEGORY
    DESCRIPTION = "Encode each image once and reuse the same saved pack with H3 Image or H3 Ref2VA. Preparation is detected from the connected native H3 VAE; no model selection is needed."

    def encode(self, vae, images, name, target=None, reference_megapixels=0.3, **kwargs):
        task = _vae_target(vae, target)
        batches = [images] + [kwargs[f"image_{i}"] for i in range(2, 65) if kwargs.get(f"image_{i}") is not None]
        individual_images = []
        for batch in batches:
            if not isinstance(batch, torch.Tensor) or batch.ndim != 4 or batch.shape[0] < 1 or batch.shape[-1] < 3:
                raise ValueError("Each image input must be a nonempty IMAGE batch [N,H,W,C] with RGB channels.")
            individual_images.extend(batch[i:i+1] for i in range(batch.shape[0]))
        entries = []
        if task == "h3_image":
            from comfy_extras.nodes_minimax_h3 import _image_refs, _size_short_edge
            # Use the native image model's separate vision and VAE sizing.
            refs = {f"image_{i+1}": image for i, image in enumerate(individual_images)}
            _, visions, blocks = _image_refs(refs, vae, lambda w,h: _size_short_edge(w,h,1024,1024), lambda w,h: _size_short_edge(w,h,1024,2048))
            entries = [_entry("image", b["latent"], v) for b,v in zip(blocks, visions)]
        else:
            for image in individual_images:
                pixels = _resize_area(image, reference_megapixels, short_edge=2048)
                entries.append(_entry("image", vae.encode(pixels), pixels))
        return (_pack(name, task, entries, vae),)


class BExplainsH3EncodeVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae": ("VAE",), "frames": ("IMAGE",), "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0}),
                             "name": ("STRING", {"default": "dance"}),
                             "reference_megapixels": ("FLOAT", {"default": 0.3, "min": 0.01, "max": 2.0, "step": 0.05}),
                             "frame_policy": (["pad final frame", "trim tail"],)}}
    RETURN_TYPES = (PACK_TYPE,)
    RETURN_NAMES = ("refpack",)
    FUNCTION = "encode"
    CATEGORY = CATEGORY
    DESCRIPTION = "Resample video to H3's 24 fps, align to 17n+5 frames, encode once and retain the native 2 fps text-encoder vision frames. Audio is not included."

    def encode(self, vae, frames, fps, name, reference_megapixels, frame_policy):
        if frames.shape[0] < 2:
            raise ValueError("Provide decoded video frames, not a single still image.")
        n = max(5, round(frames.shape[0] * 24.0 / fps))
        indices = (torch.arange(n, device=frames.device) * fps / 24.0).floor().long().clamp(max=frames.shape[0]-1)
        frames = frames[indices]
        original = n
        if frame_policy == "pad final frame":
            while n % 17 != 5:
                n += 1
            if n > frames.shape[0]:
                frames = torch.cat([frames, frames[-1:].expand(n-frames.shape[0], -1, -1, -1)], dim=0)
        else:
            while n % 17 != 5:
                n -= 1
            frames = frames[:n]
        pixels = _resize_area(frames, reference_megapixels)
        indices = list(range(0, n, 12))
        entry = _entry("video", vae.encode(pixels), pixels[indices], [i/24.0 for i in indices],
                       frame_count=n, fps=24.0, original_resampled_frames=original, frame_policy=frame_policy)
        return (_pack(name, "h3_video", [entry], vae),)


class BExplainsH3EncodeAudio:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"audio_vae":("VAE",), "audio":("AUDIO",),
                            "name":("STRING",{"default":"audio"})}}
    RETURN_TYPES = (PACK_TYPE,)
    RETURN_NAMES = ("refpack",)
    FUNCTION = "encode"
    CATEGORY = CATEGORY
    DESCRIPTION = "Encode an audio reference with the H3 audio VAE using the native Ref2VA path. Chain directly for temporary audio, or save once as a reusable RefPack. Reference guidance is not a waveform passthrough."

    def encode(self, audio_vae, audio, name):
        waveform = audio.get("waveform")
        sr = audio.get("sample_rate")
        if not isinstance(waveform,torch.Tensor) or waveform.ndim != 3 or waveform.shape[0] != 1 or min(waveform.shape[1:]) < 1:
            raise ValueError("Provide one audio clip as waveform [1,channels,samples].")
        if not waveform.is_floating_point() or not torch.isfinite(waveform).all() or not isinstance(sr,(int,float)) or sr <= 0 or not math.isfinite(sr):
            raise ValueError("Audio needs a positive sample rate and finite floating-point samples.")
        from comfy_extras.nodes_minimax_h3 import _encode_ref_audio
        z, length = _encode_ref_audio(audio_vae,audio)
        z = validate_audio_latent(z).detach().cpu().contiguous()
        entry = {"kind":"audio", "audio_latent":z, "ref_audio_t":int(length),
                 "duration_seconds":waveform.shape[-1]/sr, "source_sample_rate":sr,
                 "vae_sample_rate":getattr(audio_vae,"audio_sample_rate",32000)}
        return (_pack(name,"h3_video",[entry],audio_vae),)


class BExplainsH3PackLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"latent": ("LATENT",), "vision_images": ("IMAGE",),
                             "kind": (["image", "video"],),
                             "name": ("STRING", {"default": "reference"}), "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0})}}
    RETURN_TYPES = (PACK_TYPE,)
    RETURN_NAMES = ("refpack",)
    FUNCTION = "pack"
    CATEGORY = CATEGORY
    DESCRIPTION = "Wrap an existing VAE encode with its matching reference pixels, without encoding again. Video frames must match the encoded 24 fps, 17n+5 frame input."

    def pack(self, latent, vision_images, kind, target=None, name="reference", fps=24.0):
        task = _target(target) if target is not None else ("h3" if kind == "image" else "h3_video")
        z = validate_latent(latent["samples"], kind)
        if kind == "image":
            if vision_images.shape[0] != 1:
                raise ValueError("Pack one image latent at a time. Use Encode H3 Image Refpack for multiple pictures.")
            entries = [_entry(kind,z,vision_images)]
        else:
            n = vision_images.shape[0]
            expected_t = 2 if n <= 5 else ((n-5)//17)*5+2
            if fps != 24 or n < 5 or n % 17 != 5 or z.shape[2] != expected_t:
                raise ValueError("Video pixels and latent must describe the same H3-aligned 24 fps clip. Use Encode H3 Video Refpack to prepare it automatically.")
            ix = list(range(0,n,12))
            entries = [_entry(kind,z,vision_images[ix], [i/24 for i in ix], frame_count=n, fps=24.0)]
        return (_pack(name,task,entries),)






class BExplainsH3ImportRefMod:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"filename": ("STRING", {"default": "legacy.safetensors"}), "vae": ("VAE",),
                             "name": ("STRING", {"default": "imported"})},
                "optional": {"original_images_or_frames": ("IMAGE",)}}
    RETURN_TYPES = (PACK_TYPE,)
    RETURN_NAMES = ("refpack",)
    FUNCTION = "convert"
    CATEGORY = CATEGORY
    DESCRIPTION = "One-time import of a standalone full-encode H3 RefMod from models/refpacks. Original pixels are preferred; otherwise reconstruct them once using the matching VAE. Save the converted RefPack. Pooled/trained mods and bundles are rejected."

    def convert(self, filename, vae, target=None, name="imported", original_images_or_frames=None):
        with safe_open(str(_path(filename)), framework="pt", device="cpu") as f:
            raw = (f.metadata() or {}).get("refmod_meta")
            if raw is None:
                raise ValueError("Expected a standalone H3 RefMod with refmod_meta. Use Pack Existing Latent for raw latent files.")
            info = json.loads(raw)
            if info.get("mode") not in ("encode", "full") or info.get("kind") not in ("image", "video"):
                raise ValueError("Only standalone full-encode image/video RefMods are supported. Recreate pooled or bundle references from original media.")
            z = f.get_tensor("latent").clone()
        kind = info["kind"]
        validate_latent(z,kind)
        pixels = original_images_or_frames
        reconstructed = pixels is None
        if reconstructed:
            pixels = vae.decode(z)
            if pixels.ndim == 5:
                pixels = pixels.reshape(-1, *pixels.shape[-3:])
        if kind == "image":
            pixels = pixels[:1]
        result = BExplainsH3PackLatent().pack({"samples":z}, pixels, kind, target, name, 24.0)[0]
        # The supplied VAE is used only for reconstruction, not latent creation.
        result["refmod_metadata"] = info
        result["reconstruction_vae_class"] = type(getattr(vae,"first_stage_model",None)).__module__ + "." + type(getattr(vae,"first_stage_model",None)).__name__ if reconstructed else "not used"
        result["vision_source"] = "VAE reconstruction (approximate)" if reconstructed else "original pixels"
        return (result,)




class BExplainsH3Duration:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"seconds": ("FLOAT", {"default": 5.0, "min": 0.01, "max": 170.0, "step": 0.01,
            "tooltip": "Requested video duration at H3's native 24 fps. Rounds up to 17n+5 frames (minimum 5). Connect length to the conditioning node's length input. 170 seconds stays within its 4096-frame limit."})}}
    RETURN_TYPES = ("INT",)
    RETURN_NAMES = ("length",)
    FUNCTION = "calculate"
    CATEGORY = CATEGORY
    DESCRIPTION = "Convert video duration in seconds to H3 frame count at 24 fps, rounded up to 17n+5. For example, 3 seconds gives 73 frames; 5 seconds gives 124 frames."

    def calculate(self, seconds):
        return (h3_duration_frames(seconds),)


# LOCAL PATCH (2026-12-04): MiniMax guide prompt structure (summary + task tag, retention markers,
# continuation). See core.GUIDE_FORMAT.
GUIDE_INPUTS = {
    "summary": ("STRING", {"multiline": True, "default": "",
        "tooltip": "Video only: a short overview for the summary section, e.g. '<Eve> and <Adam> dance a tango in <Stage>.' "
                   "Aliases resolve. The task tag ([reference generation], [video continuation + ...]) is added for you; "
                   "start with your own [tag] to replace it. Empty: the shot prompt is used."}),
    "prompt_structure": (list(PROMPT_STRUCTURES), {"default": GUIDE_FORMAT,
        "tooltip": "MiniMax guide: summary with task tag, retention_analysis with fixed markers, locations/outfits/styles/poses/motion as <Subject N>. "
                   "legacy: the RefPacks 1.3.0 layout. Use it to A/B the two."}),
    "continuation": (list(CONTINUATIONS), {"default": "none",
        "tooltip": "Video only: whether this clip continues fixed footage from another clip (motion context, pinned latents, ...). "
                   "extend = its opening frames are fixed, prepend = its closing frames, bridge = both. "
                   "Adds the video continuation task tag and an opening sentence to detailed_description (MiniMax guide structure only)."}),
}


class BExplainsH3RefPackConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "clip": ("CLIP",), "references": (SET_TYPE,),
                             "prompt": ("STRING", {"multiline": True, "default": "<Subject 1> performs the moves in <Video 1>"}),
                             "negative_prompt": ("STRING", {"multiline": True, "default": ""}),
                             "width": ("INT", {"default": 768, "min": 64, "max": 8192, "step": 8}),
                             "height": ("INT", {"default": 448, "min": 64, "max": 8192, "step": 8}),
                             "length": ("INT", {"default": 175, "min": 1, "max": 4096,
                                                  "tooltip": "Auto: 1-4 means independent images; 5+ means video frames. Video rounds up to 17n+5 at 24 fps, with a minimum of 5 frames. Image mode uses 1-4 images; larger lengths produce one image."}),
                             "auto_outfit": ("BOOLEAN", {"default": True})},
                "optional": {"vae": ("VAE",), "log_performance": ("BOOLEAN", {"default": True,
                    "tooltip": "Log reference sizes, text/vision encoding time and sampling time to the ComfyUI console. Does not alter reference tensors or sampling parameters."}),
                    "compress_motion": ("BOOLEAN", {"default": False,
                        "tooltip": "Off: use the leading reference window, capped at output length, like native H3. On: present the complete reference even for a shorter output; H3 may condense the routine. This is not deterministic retiming."}),
                    "allow_raw_prompt": ("BOOLEAN", {"default": False,
                        "tooltip": "Allow structured H3 section prompts or JSON with H3 section keys to pass through as entered. Only the packs' aliases are resolved (<Eve> -> <Subject 1>, <Room> -> its <Picture N>); role tags, auto-outfit and prompt tag checks are skipped. A prompt without such section headings is not raw and compiles normally; reference tensors remain attached."}),
                    "generation_mode": (["Auto", "Image", "Video"], {"default": "Auto",
                        "tooltip": "Auto: length 1-4 generates that many independent images; length 5+ generates video. Video mode requires an H3 video model and video-capable decoder; length is rounded up to 17n+5 at 24 fps, with 5 frames minimum (even when length is 1-4). Image mode forces still output: length 1-4 is the image batch count; larger lengths produce one image. The VAE no longer selects the mode."}),
                    "use_only_referenced": ("BOOLEAN", {"default": True, "tooltip": "Include only groups named by aliases or numbered tags in the positive shot prompt. Mention outfit aliases explicitly. In a raw structured prompt, write pack aliases only (no numbered tags such as <Picture 3>)."}),
                    # LOCAL PATCH (2026-12-04): soundscape/music sections for compiled video prompts
                    "soundscape": ("STRING", {"multiline": True, "default": "",
                        "tooltip": "Video only: the overall_soundscape section (ambience, action sounds, breathing and other non-verbal sounds). Aliases are resolved like in the prompt. Empty: natural ambient and action sounds incl. breathing, no speech. Ignored for raw prompts."}),
                    "music": ("STRING", {"multiline": True, "default": "",
                        "tooltip": "Video only: the non_diegetic_music section (score the characters cannot hear). Empty: N/A (no music). Ignored for raw prompts."}),
                    **GUIDE_INPUTS,
                    # LOCAL PATCH (2026-12-08): reuse encoded conditioning across runs
                    "conditioning_cache": (list(cond_cache.MODES), {"default": cond_cache.DEFAULT_MODE,
                        "tooltip": "Reuse the encoded positive/negative conditioning when the text encoder, compiled prompt, references and negative prompt are unchanged, "
                                   "so changing attention, LoRAs or sampler settings does not re-run the text encoder. "
                                   "memory + disk also keeps it across restarts (ComfyUI user folder, bexplains-h3-refpacks/conditioning-cache, 10 GB by default). off: always encode."})}}
    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "LATENT", "STRING")
    RETURN_NAMES = ("model", "positive", "negative", "latent", "reference_map_and_prompt")
    FUNCTION = "compile"
    CATEGORY = CATEGORY
    DESCRIPTION = "Assemble all references before fresh prompt encoding. Present cached images/video frames to H3's text encoder and attach the matching cached VAE latents. No VAE runs here."

    def compile(self, model, clip, references, prompt, negative_prompt, width, height, length, auto_outfit, log_performance=True, compress_motion=False, vae=None, allow_raw_prompt=False, generation_mode="Auto", use_only_referenced=False, soundscape="", music="", summary="", prompt_structure=LEGACY_FORMAT, continuation="none", conditioning_cache=cond_cache.DEFAULT_MODE):
        started = time.perf_counter()
        if isinstance(length, int) and generation_mode in ("Auto", "Image", "Video"):
            check_output(output_intent(length, generation_mode), vae, width, height)  # before compiling, as in 1.4.0
        plan = compile_h3_prompt(model_target(model), references, prompt, length, auto_outfit, compress_motion=compress_motion,
                                 allow_raw_prompt=allow_raw_prompt, generation_mode=generation_mode, use_only_referenced=use_only_referenced,
                                 soundscape=soundscape, music=music, summary=summary, prompt_structure=prompt_structure, continuation=continuation)
        return encode_h3_prompt(plan, model, clip, negative_prompt, width, height, vae=vae, log_performance=log_performance,
                                conditioning_cache=conditioning_cache, started=started)


# LOCAL PATCH (2026-12-13): the compile step is separate from the text encoder, so the
# Compile H3 Prompt node can show the compiled prompt without running the encoder.
def output_intent(length, generation_mode):
    return "h3_image" if generation_mode == "Image" or (generation_mode == "Auto" and length <= 4) else "h3_video"


def check_output(intent, vae, width, height):
    if vae is not None:
        decoder_intent = _vae_target(vae)
        if intent == "h3_video" and decoder_intent == "h3_image":
            raise ValueError("Video output requires an H3 Video VAE. Connect a video decoder or select Image mode.")
    if width < 64 or height < 64 or width % 16 or height % 16:
        raise ValueError("H3 output width and height must be multiples of 16 (at least 64).")


def compile_h3_prompt(task, references, prompt, length, auto_outfit, compress_motion=False, allow_raw_prompt=False,
                      generation_mode="Auto", use_only_referenced=False, soundscape="", music="", summary="",
                      prompt_structure=LEGACY_FORMAT, continuation="none"):
    """Select, window and compile the references for one model architecture. No model, CLIP or VAE runs here."""
    params = dict(references=references, prompt=prompt, length=length, auto_outfit=auto_outfit, compress_motion=compress_motion,
                  allow_raw_prompt=allow_raw_prompt, generation_mode=generation_mode, use_only_referenced=use_only_referenced,
                  soundscape=soundscape, music=music, summary=summary, prompt_structure=prompt_structure, continuation=continuation)
    references, prompt, selection_report = select_references(references, join_sections(prompt, soundscape, music, summary), use_only_referenced)
    fallback = ""
    if not isinstance(length, int) or length < 1:
        raise ValueError("Length must be a positive integer.")
    if generation_mode not in ("Auto", "Image", "Video"):
        raise ValueError("Generation mode must be Auto, Image or Video.")
    intent = output_intent(length, generation_mode)
    for group in references.get("groups", []):
        family = group.get("target", group.get("source_target", "h3"))
        if family not in ("h3", "h3_image", "h3_video"):
            raise ValueError(f"Pack '{group['name']}' is for {family}. Re-encode it using an H3 VAE.")
    if intent == "h3_video":
        if task == "h3_image":
            raise ValueError("The H3 Image model cannot generate video. Select Image mode (or Auto with length 1-4), or connect an H3 video model.")
        from comfy_extras.nodes_minimax_h3 import _empty_av_latent
        actual_length = _empty_av_latent(64, 64, length)[1]  # the 17n+5 frame count; the real latent is made at encode time
        references = reference_window(references, actual_length, compress_motion)
        batch_size = 1
    else:
        batch_size = length if length <= 4 else 1
        actual_length = 1
        if length > 4:
            fallback = f"Image mode selected: length {length} exceeds the 4-image limit; generating one image."
            log(fallback)
    compiled, blocks, items, mapping = assemble(references, prompt, task, auto_outfit, allow_raw_prompt=allow_raw_prompt,
                                                prompt_structure=prompt_structure, continuation=continuation)
    mapping = selection_report + "\n\n" + mapping
    if intent == "h3_video":
        mapping += "\nReference policy: " + ("Compress Motion — complete source clips" if compress_motion else "native leading window, capped at output length")
        for group in references["groups"]:
            for e in group["entries"]:
                if e["kind"] == "video":
                    mapping += f"\n{group['name']}: {e.get('source_frame_count',e.get('frame_count','unknown'))} source frames -> {e.get('frame_count','unknown')} reference frames used"
    if intent == "h3_image" and task == "h3_video":
        mapping += "\nReference policy: single-frame output; complete input references retained."
    return {"params": params, "task": task, "intent": intent, "generation_mode": generation_mode, "references": references,
            "compiled": compiled, "blocks": blocks, "items": items, "mapping": mapping,
            "actual_length": actual_length, "batch_size": batch_size, "fallback": fallback}


def h3_prompt_details(plan, canvas=""):
    duration = f" ({plan['actual_length'] / 24.0:.3f} seconds at 24 fps)" if plan["intent"] == "h3_video" else ""
    details = plan["mapping"] + (
        f"\n\nGeneration mode: {plan['generation_mode']}\n"
        f"conditioning architecture: {plan['task']}\n"
        f"output intent: {plan['intent']}\n"
        f"batch size: {plan['batch_size']}\n"
        f"output frames: {plan['actual_length']}{duration}\n"
        f"{canvas}\n"
    ) + plan["compiled"]
    if plan["fallback"]:
        details += "\n" + plan["fallback"]
    return details


def encode_h3_prompt(plan, model, clip, negative_prompt, width, height, vae=None, log_performance=True,
                     conditioning_cache=cond_cache.DEFAULT_MODE, started=None):
    """Encode a compiled H3 prompt and attach its references. Recompiles when the model is another architecture."""
    started = time.perf_counter() if started is None else started
    task = model_target(model)
    note = ""
    if task != plan["task"]:
        note = (f"Compiled for {plan['task']} but the model is {task}: recompiled for {task}. "
                f"Set model_type in Compile H3 Prompt to match to preview the prompt that is encoded.")
        log(note)
        plan = compile_h3_prompt(task, **plan["params"])
    intent, batch_size, actual_length = plan["intent"], plan["batch_size"], plan["actual_length"]
    check_output(intent, vae, width, height)
    if intent == "h3_video":
        from comfy_extras.nodes_minimax_h3 import _empty_av_latent
        latent, _ = _empty_av_latent(width, height, plan["params"]["length"])
    elif task == "h3_video":
        # The video architecture still requires its audio stream. Each batch item
        # has a single visual frame, never multiple time steps for multiple images.
        from comfy_extras.nodes_minimax_h3 import _av_latent
        latent = _av_latent(width, height, 1, 2, batch_size)
    else:
        import comfy.model_management
        latent = {"samples": torch.zeros([batch_size,24,1,height//16,width//16],device=comfy.model_management.intermediate_device())}
    compiled, blocks, items, mapping = plan["compiled"], plan["blocks"], plan["items"], plan["mapping"]
    tokenize_args = {"minimax_ref_items": items} if task == "h3_video" else {"images": [i["data"] for i in items], "picture_label": "Picture %d: "}
    assembled = time.perf_counter()
    if log_performance:
        log(f"Reference assembly and output latent allocation: {assembled-started:.3f}s")
        log("Positive text/vision tokenization starting.")
    tokens = clip.tokenize(compiled, **tokenize_args)
    tokenized = time.perf_counter()
    if log_performance:
        log(f"Positive tokenization: {tokenized-assembled:.3f}s; positive text/vision encoding starting.")
    negative_tokens = clip.tokenize(negative_prompt)
    cache_entry = cond_cache.prepare(clip, tokens, negative_tokens, conditioning_cache)
    cached = cache_entry.load() if cache_entry is not None else None
    if cached is not None:
        positive, negative, source = cached
        encoded = negative_encoded = time.perf_counter()
        log(f"Conditioning reused from the {source} cache ({encoded-tokenized:.3f}s); text encoder not run.")
    else:
        positive = clip.encode_from_tokens_scheduled(tokens)
        encoded = time.perf_counter()
        if log_performance:
            log(f"Positive text/vision encoding: {encoded-tokenized:.3f}s; negative encoding starting.")
    if not positive or any("minimax_token_tags" not in c[1] for c in positive):
        raise ValueError("CLIP did not produce native H3 token tags. Load the H3 Qwen3-VL encoder with CLIPLoader type minimax.")
    if cached is None:
        negative = clip.encode_from_tokens_scheduled(negative_tokens)
        negative_encoded = time.perf_counter()
        if cache_entry is not None:
            cache_entry.store(positive, negative)
    positive = attach_refs(positive,blocks,mapping,compiled)
    details = h3_prompt_details(plan, f"canvas: {width//16*16}x{height//16*16}\n")
    if note:
        details += "\n" + note
    if log_performance:
        stats = reference_stats(blocks,items,latent,positive[0][0].shape[1])
        for line in stats:
            log(line)
        log(f"Negative tokenization + encoding and metadata attachment: {negative_encoded-encoded:.3f}s")
        log(f"Conditioning node total before profiler setup: {negative_encoded-started:.3f}s")
        model = profile_model(model)
        details += "\n\nPERFORMANCE\n" + "\n".join(stats) + f"\nPositive encoding: {encoded-tokenized:.3f}s; conditioning total: {negative_encoded-started:.3f}s\nSampling timings will appear in the ComfyUI console."
    if intent == "h3_image" and batch_size > 1:
        model = enable_image_batches(model)
        details += "\nH3 image batch: native batch-one forward passes are collected per denoising step."
    return (model,positive,negative,latent,details)


class BExplainsRefPackToH3(BExplainsH3RefPackConditioning):
    @classmethod
    def INPUT_TYPES(cls):
        schema = super().INPUT_TYPES()
        schema["required"]["vae"] = schema["optional"].pop("vae")
        return schema
    RETURN_TYPES = BExplainsH3RefPackConditioning.RETURN_TYPES + ("VAE",)
    RETURN_NAMES = BExplainsH3RefPackConditioning.RETURN_NAMES + ("vae",)
    DESCRIPTION = "H3 receiver: Auto selects images for length 1-4 and video for length 5+. Image/Video explicitly overrides Auto. Image lengths 1-4 are independent batch items with T=1; greater lengths fall back to one image. The model still selects native conditioning format. Connect the VAE output to VAEDecode."

    def compile(self, model, clip, references, prompt, negative_prompt, width, height, length, auto_outfit, vae, log_performance=True, compress_motion=False, allow_raw_prompt=False, generation_mode="Auto", use_only_referenced=False, soundscape="", music="", summary="", prompt_structure=LEGACY_FORMAT, continuation="none", conditioning_cache=cond_cache.DEFAULT_MODE):
        result = super().compile(model, clip, references, prompt, negative_prompt, width, height, length, auto_outfit,
                                 log_performance=log_performance, compress_motion=compress_motion, vae=vae, allow_raw_prompt=allow_raw_prompt, generation_mode=generation_mode, use_only_referenced=use_only_referenced, soundscape=soundscape, music=music, summary=summary, prompt_structure=prompt_structure, continuation=continuation, conditioning_cache=conditioning_cache)
        return result + (vae,)


PROMPT_TYPE = "BEXPLAINS_H3_PROMPT"
MODEL_CHOICES = {"auto": None, "H3 Video (Ref2VA)": "h3_video", "H3 Image": "h3_image"}
_COMPILE_KEYS = ("references", "prompt", "length", "auto_outfit", "compress_motion", "allow_raw_prompt", "generation_mode",
                 "use_only_referenced", "soundscape", "music", "summary", "prompt_structure", "continuation")


class BExplainsH3CompilePrompt:
    """The prompt half of RefPack to H3: compiles in milliseconds, without a model, CLIP or VAE."""
    @classmethod
    def INPUT_TYPES(cls):
        schema = BExplainsH3RefPackConditioning.INPUT_TYPES()
        required = {k: v for k, v in schema["required"].items() if k in _COMPILE_KEYS}
        required["model_type"] = (list(MODEL_CHOICES), {"default": "auto",
            "tooltip": "The H3 model the prompt is compiled for. auto: H3 Video for video output, H3 Image for images. "
                       "Choose H3 Video (Ref2VA) when you generate stills with the video model. "
                       "Encode H3 Prompt recompiles for the connected model if this does not match."})
        optional = {k: v for k, v in schema["optional"].items() if k in _COMPILE_KEYS}
        return {"required": required, "optional": optional}
    RETURN_TYPES = (PROMPT_TYPE, "STRING")
    RETURN_NAMES = ("h3_prompt", "reference_map_and_prompt")
    FUNCTION = "compile"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Compile the H3 prompt and select its references, as RefPack to H3 does, without running the text encoder. "
                   "Preview reference_map_and_prompt by queueing only this node's output; connect h3_prompt to Encode H3 Prompt.")

    def compile(self, references, prompt, length, auto_outfit, model_type="auto", generation_mode="Auto", **kwargs):
        task = MODEL_CHOICES.get(model_type) or output_intent(length, generation_mode)
        plan = compile_h3_prompt(task, references, prompt, length, auto_outfit, generation_mode=generation_mode, **kwargs)
        return (plan, h3_prompt_details(plan))


class BExplainsH3EncodePrompt:
    """The encoder half of RefPack to H3."""
    @classmethod
    def INPUT_TYPES(cls):
        schema = BExplainsH3RefPackConditioning.INPUT_TYPES()
        return {"required": {"model": ("MODEL",), "clip": ("CLIP",), "vae": schema["optional"]["vae"],
                             "h3_prompt": (PROMPT_TYPE,),
                             "negative_prompt": schema["required"]["negative_prompt"],
                             "width": schema["required"]["width"], "height": schema["required"]["height"]},
                "optional": {"log_performance": schema["optional"]["log_performance"],
                             "conditioning_cache": schema["optional"]["conditioning_cache"]}}
    RETURN_TYPES = BExplainsRefPackToH3.RETURN_TYPES
    RETURN_NAMES = BExplainsRefPackToH3.RETURN_NAMES
    FUNCTION = "encode"
    CATEGORY = CATEGORY
    DESCRIPTION = "Encode a prompt from Compile H3 Prompt with the H3 text encoder and attach its cached references. Same outputs as RefPack to H3."

    def encode(self, model, clip, vae, h3_prompt, negative_prompt, width, height, log_performance=True, conditioning_cache=cond_cache.DEFAULT_MODE):
        return encode_h3_prompt(h3_prompt, model, clip, negative_prompt, width, height, vae=vae, log_performance=log_performance,
                                conditioning_cache=conditioning_cache) + (vae,)


class BExplainsInspectRefPacks:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":{"references":(SET_TYPE,)},
                "optional":{"prompt":("STRING",{"default":"", "multiline":True,
                    "tooltip":"Optional shot instruction. Leave empty to inspect only the tag map, even before writing a valid prompt."}),
                    "prompt_format":(["H3 Video","H3 Image"],{"tooltip":"Only controls the optional compiled prompt preview; no model or text encoder is loaded."}),
                    "auto_outfit":("BOOLEAN",{"default":True}),
                    "allow_raw_prompt":("BOOLEAN",{"default":False, "tooltip":"Match Allow Raw Prompt on the H3 encoder to preview the exact structured prompt without expansion."}),
                    "vae":("VAE",{"tooltip":"Matching image/video VAE to reconstruct full visual latents; omit to return cached reference pixels."}),
                    "audio_vae":("VAE",{"tooltip":"Matching H3 audio VAE for reconstructing stored audio."}),
                    "use_only_referenced": ("BOOLEAN", {"default": True, "tooltip": "Match the encoder: filter groups by the shot prompt. Filtered references and media are returned."}),
                    "soundscape":("STRING",{"default":"", "multiline":True, "tooltip":"Match the encoder's soundscape to preview it."}),
                    "music":("STRING",{"default":"", "multiline":True, "tooltip":"Match the encoder's music to preview it."}),
                    **GUIDE_INPUTS}}
    RETURN_TYPES = (SET_TYPE,"STRING","STRING","IMAGE","AUDIO")
    RETURN_NAMES = ("references","tag_mapping","compiled_prompt","Images","Audio")
    OUTPUT_IS_LIST = (False,False,False,True,True)
    FUNCTION = "inspect"
    CATEGORY = CATEGORY
    OUTPUT_NODE = True
    DESCRIPTION = "Inspect every Picture/Video/Audio slot and its source pack before text encoding. Run only this node to avoid downstream encoding/sampling. Optional prompt preview uses the same compiler; match prompt format and auto_outfit to the conditioning node."

    def inspect(self,references,prompt="",prompt_format="H3 Video",auto_outfit=True,allow_raw_prompt=False,audio_vae=None,vae=None,use_only_referenced=False,soundscape="",music="",summary="",prompt_structure=LEGACY_FORMAT,continuation="none"):
        has_prompt = bool(prompt.strip())
        prompt = join_sections(prompt, soundscape, music, summary) if has_prompt else prompt
        selection_report = ""
        if use_only_referenced:
            if not prompt.strip():
                raise ValueError("Enter a shot prompt to filter references.")
            references, prompt, selection_report = select_references(references, prompt, True)
        layout=list(reference_layout(references))
        lines=["REFERENCE TAG MAP — native presentation order", ""]
        for gi,ei,e,label in layout:
            group=references['groups'][gi]
            origin=group.get('source_file') or '(temporary / unsaved)'
            kind,text=image_label(e)
            kind=kind if group['role'] in ('subject','character','item') else 'label'
            lines.append(f"{label} -> {origin} | pack: {group['name']} | entry {ei+1} of {len(group['entries'])} | {group['role']} {group['role_id']}"
                         + (f" | {kind}: {text}" if text else ""))
        lines += ["", "ROLE MAPPINGS"]
        subjects = guide_subject_numbers(references) if prompt_structure == GUIDE_FORMAT else subject_numbers(references)
        for gi,g in enumerate(references['groups']):
            tags=[label for index,_,_,label in layout if index == gi]
            alias={"subject":"Subject","character":"Character","item":"Item","motion":"Motion","outfit":"Outfit","location":"Location","style":"Style","pose":"Pose","keyframe":"Keyframe"}.get(g['role'])
            title=f"<{alias} {g['role_id']}>" if alias else f"{g['role']} {g['role_id']}"
            subject = f"<Subject {subjects[gi]}> -> " if g["role"] != "subject" and gi in subjects else ""
            if g.get("alias"):
                title = f"<{g['alias']}> -> " + title
            lines.append(f"{title} -> {subject}{', '.join(tags)}")
        lines += ["", "PACK COUNTS"]
        for g in references['groups']:
            counts={kind:sum(e['kind']==kind for e in g['entries']) for kind in ('image','video','audio')}
            lines.append(f"{g.get('source_file') or g['name']}: {counts['image']} picture(s), {counts['video']} video(s), {counts['audio']} audio clip(s)")
        mapping=selection_report + '\n' + '\n'.join(lines)
        compiled=""
        preview_error=""
        if prompt.strip():
            try:
                compiled=assemble(references,prompt,_target(prompt_format),auto_outfit,allow_raw_prompt=allow_raw_prompt,prompt_structure=prompt_structure,continuation=continuation)[0]
            except ValueError as error:
                preview_error=f"\n\nPROMPT PREVIEW ERROR: {error}\nThe tag map above remains available; correct the prompt and inspect again."
        display=mapping + (preview_error or (f"\n\nCOMPILED PROMPT PREVIEW ({prompt_format})\n{compiled}" if compiled else "\n\nAdd an optional prompt to preview its compiled form. No text encoder has run."))
        images,audio,media_report=extract_media(references,audio_vae,vae)
        display += "\n\n" + media_report
        return {"ui":{"text":[display]},"result":(references,mapping,compiled,images,audio)}




CLASSES = [BExplainsRefPackToH3,BExplainsH3Duration,BExplainsH3EncodeImages,BExplainsH3EncodeVideo,BExplainsH3EncodeAudio,BExplainsH3PackLatent,
           BExplainsH3ImportRefMod,BExplainsH3RefPackConditioning,BExplainsInspectRefPacks,
           BExplainsH3CompilePrompt,BExplainsH3EncodePrompt]
NODE_CLASS_MAPPINGS = {**LEGACY_CLASSES, **{c.__name__:c for c in CLASSES}}
NODE_DISPLAY_NAME_MAPPINGS = {**LEGACY_NAMES,
    "BExplainsRefPackToH3": "BExplains RefPack to H3 Encoder",
    "BExplainsH3Duration": "BExplains H3 Duration",
    "BExplainsH3EncodeImages": "Encode H3 Image Refpack",
    "BExplainsH3EncodeVideo": "Encode H3 Video Refpack",
    "BExplainsH3EncodeAudio": "Encode H3 Audio Refpack",
    "BExplainsH3PackLatent": "BExplains Pack Existing H3 Latent",
    "BExplainsSaveRefPack": "BExplains Save RefPack",
    "BExplainsLoadRefPack": "BExplains Load RefPack",
    "BExplainsH3ImportRefMod": "BExplains Import H3 RefMod",
    "BExplainsAddRefPack": "BExplains Add RefPack",
    "BExplainsH3RefPackConditioning": "BExplains H3 RefPack Conditioning",
    "BExplainsRefPacksPreviewText": "BExplains RefPacks Preview Text",
    "BExplainsInspectRefPacks": "BExplains Inspect Refpacks",
    "BExplainsH3CompilePrompt": "BExplains Compile H3 Prompt",
    "BExplainsH3EncodePrompt": "BExplains Encode H3 Prompt",
}

NODE_DISPLAY_NAME_MAPPINGS = {k: v for k, v in NODE_DISPLAY_NAME_MAPPINGS.items() if k in NODE_CLASS_MAPPINGS}
