"""Reference sets, deterministic addressing and native H3 payload assembly."""
import math
import json
import re

import torch

TARGETS = ("h3", "h3_video", "h3_image")
from bexplains_refpacks.core import FORMAT, VERSION, H3_CONTROL_TAG_NAMES, add_pack, empty_set, subject_numbers, validate_aliases


def model_target(model):
    base = getattr(model, "model", None)
    names = {cls.__name__ for cls in type(base).__mro__}
    if "PH3Image" in names:
        raise ValueError("p-h3-image is not supported by this release. Use native MiniMax H3 Image or H3 Ref2VA.")
    if "MiniMaxH3Image" in names:
        return "h3_image"
    if "MiniMaxH3" in names:
        return "h3_video"
    raise ValueError("The MODEL input must be a native ComfyUI MiniMax H3 model. For video select a Ref2VA checkpoint.")


def validate_latent(z, kind):
    if not isinstance(z, torch.Tensor) or z.is_nested:
        raise ValueError("Expected a plain H3 reference tensor, not a joint generation latent.")
    if z.ndim == 4:
        z = z.unsqueeze(2)
    if z.ndim != 5 or z.shape[0] != 1 or z.shape[1] != 24:
        raise ValueError(f"Expected H3 reference [1,24,T,H,W], got {tuple(z.shape)}. Use the correct H3 VAE.")
    if not z.is_floating_point() or not torch.isfinite(z).all():
        raise ValueError("Reference latents must contain finite floating-point values.")
    if min(z.shape[2:]) < 1:
        raise ValueError("Reference latent dimensions must be positive.")
    if kind == "image" and z.shape[2] != 1:
        raise ValueError("Each image reference must have one latent time step. Use separate entries for multiple images.")
    return z


def validate_pack(pack, require_vision=True):
    if not isinstance(pack, dict) or pack.get("format") != FORMAT or pack.get("version") != VERSION:
        raise ValueError("Not a supported BExplains RefPack.")
    if pack.get("target") not in TARGETS:
        raise ValueError("Unsupported RefPack model family.")
    entries = pack.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("A RefPack must contain at least one reference.")
    for e in entries:
        if e.get("kind") == "audio":
            validate_audio_latent(e.get("audio_latent"))
            if e.get("ref_audio_t") != e["audio_latent"].shape[-1]:
                raise ValueError("Audio reference length does not match its latent.")
            if pack["target"] != "h3_video":
                raise ValueError("Audio references require H3 Ref2VA.")
            continue
        if e.get("kind") not in ("image", "video"):
            raise ValueError("Unsupported reference kind.")
        validate_latent(e.get("latent"), e["kind"])
        if pack["target"] == "h3_image" and e["kind"] == "video":
            raise ValueError("H3 Image does not accept video RefPacks.")
        v = e.get("vision")
        if require_vision and v is None:
            raise ValueError("This pack lacks H3 text-encoder vision inputs. Recreate it with the reference encoder or supply matching vision images when importing a latent.")
        if v is not None:
            if not isinstance(v, torch.Tensor) or v.ndim != 4 or v.shape[-1] != 3 or min(v.shape[:3]) < 1:
                raise ValueError("Vision data must be RGB frames [N,H,W,3].")
            if not v.is_floating_point() or not torch.isfinite(v).all() or v.min() < 0 or v.max() > 1:
                raise ValueError("Vision inputs must be finite floating-point RGB frames in [0,1].")
            if e["kind"] == "image" and v.shape[0] != 1:
                raise ValueError("Each image entry requires exactly one vision image.")
            if e["kind"] == "video":
                ts = e.get("timestamps", [])
                if len(ts) != v.shape[0] or any(not math.isfinite(float(t)) for t in ts):
                    raise ValueError("Each video vision frame needs a finite timestamp.")
                if any(float(b) < float(a) for a, b in zip(ts, ts[1:])):
                    raise ValueError("Video timestamps must be in chronological order.")
    return pack


def validate_audio_latent(z):
    if not isinstance(z, torch.Tensor) or z.is_nested or z.ndim != 4 or tuple(z.shape[:3]) != (1,32,2) or z.shape[-1] < 1:
        raise ValueError("Expected H3 audio reference latent [1,32,2,T]. Use the H3 audio VAE.")
    if not z.is_floating_point() or not torch.isfinite(z).all():
        raise ValueError("Audio latents must contain finite floating-point values.")
    return z


def reference_window(references, output_frames, compress_motion=False):
    """Native leading-window policy by default; full references are opt-in.

    H3's causal video encoder permits slicing a cached latent prefix on the
    native 17n+5 frame grid. Vision frames use the same source-time cutoff.
    Stored files and the caller's reference set are never modified.
    """
    if compress_motion:
        return references
    if output_frames < 5 or output_frames % 17 != 5:
        raise ValueError("Reference window requires an H3-aligned output frame count.")
    groups = []
    for group in references.get("groups", []):
        entries = []
        for entry in group["entries"]:
            if entry["kind"] != "video":
                entries.append(entry)
                continue
            z = validate_latent(entry["latent"], "video")
            if z.shape[2] < 2 or (z.shape[2] - 2) % 5:
                raise ValueError("Reference video does not have a native H3 temporal grid. Recreate it with Encode H3 Video Refpack.")
            source_frames = int(entry.get("frame_count", ((z.shape[2]-2)//5)*17+5))
            expected_t = 2 + ((source_frames-5)//17)*5
            if source_frames < 5 or source_frames % 17 != 5 or expected_t != z.shape[2]:
                raise ValueError("Reference frame count and H3 latent timeline disagree. Recreate this reference pack.")
            if source_frames <= output_frames:
                entries.append(entry)
                continue
            kept_t = 2 + ((output_frames-5)//17)*5
            kept = [i for i,t in enumerate(entry["timestamps"]) if float(t) < output_frames/24.0]
            if not kept:
                raise ValueError("Reference video has no vision frames inside the requested leading window.")
            cropped = dict(entry)
            cropped.update(latent=z[:, :, :kept_t].contiguous(),
                           vision=entry["vision"][kept].contiguous(),
                           timestamps=[entry["timestamps"][i] for i in kept],
                           source_frame_count=source_frames, frame_count=output_frames)
            entries.append(cropped)
        groups.append({**group, "entries": entries})
    return {**references, "groups": groups}


def reference_layout(references):
    """One ordering/numbering implementation for inspection and conditioning."""
    if not isinstance(references, dict) or not isinstance(references.get("groups"), list):
        raise ValueError("Connect a valid reference chain.")
    counters = {"image":0, "video":0, "audio":0}
    for kind in ("image", "video", "audio"):
        for gi,g in enumerate(references["groups"]):
            for ei,e in enumerate(g["entries"]):
                if e["kind"] == kind:
                    counters[kind] += 1
                    label = f"<{dict(image='Picture',video='Video',audio='Audio')[kind]} {counters[kind]}>"
                    yield gi,ei,e,label


# MiniMax's published reference limits for H3 video (Ref2VA). Nothing enforces them locally: beyond them the
# model still runs, outside what it was trained on. 362 frames is 15 seconds on H3's 17n+5 frame grid.
REFERENCE_LIMITS = {"image": (9, "pictures"), "video": (3, "videos"), "audio": (3, "audio clips")}
REFERENCE_VIDEO_FRAMES = 362


def reference_limit_warning(references):
    """Text naming every published H3 video limit these references exceed, or an empty string."""
    entries = [e for g in references["groups"] for e in g["entries"]]
    over = []
    for kind, (limit, noun) in REFERENCE_LIMITS.items():
        count = sum(e["kind"] == kind for e in entries)
        if count > limit:
            over.append(f"{count} {noun} (limit {limit})")
    frames = 0
    for e in entries:
        if e["kind"] == "video":
            n = int(e["frame_count"] if "frame_count" in e else (e["latent"].shape[2] - 2) // 5 * 17 + 5)
            frames += min(n, int(e.get("original_resampled_frames", n)))  # padding is not source footage
    if frames > REFERENCE_VIDEO_FRAMES:
        over.append(f"{frames / 24.0:.1f} seconds of reference video in total (limit 15)")
    if not over:
        return ""
    return ("WARNING: more references than MiniMax documents for H3 video: " + "; ".join(over)
            + ". All of them are still used, but results may be less reliable.")


RAW_PROMPT_SECTIONS = frozenset((
    "subject_definitions", "summary", "retention_analysis", "detailed_description",
    "description", "overall_soundscape", "non_diegetic_music",
))
RAW_PROMPT_HEADER = re.compile(
    r"^[ \t]*(?:" + "|".join(sorted(RAW_PROMPT_SECTIONS)) + r")[ \t]*:",
    re.MULTILINE | re.IGNORECASE,
)


def is_raw_prompt(prompt):
    """Recognize H3 section headers or a JSON object with H3 section keys."""
    if RAW_PROMPT_HEADER.search(prompt):
        return True
    try:
        value = json.loads(prompt)
    except (ValueError, TypeError):
        return False
    return isinstance(value, dict) and bool(RAW_PROMPT_SECTIONS.intersection(value))


# LOCAL PATCH (2026-12-13): pack aliases in raw structured prompts resolve to native H3 labels.
def resolve_raw_aliases(references, prompt):
    """Replace the packs' own aliases (<Eve>) in a raw prompt; everything else stays exactly as entered.

    A subject pack becomes <Subject N>; any other pack becomes its own <Picture N>/<Video N>/<Audio N> labels.
    Role tags (<Outfit 1>), native labels and any other text are not touched, as before.
    """
    groups = references["groups"]
    subjects = subject_numbers(references)
    labels = {i: [] for i in range(len(groups))}
    for gi, ei, entry, label in reference_layout(references):
        labels[gi].append(label)
    aliases = {f"<{g['alias']}>".casefold(): f"<Subject {subjects[gi]}>" if gi in subjects else " and ".join(labels[gi])
               for gi, g in enumerate(groups) if g.get("alias")}
    used = {}
    def resolve(match):
        token = match.group()
        if token.casefold() not in aliases:
            return token
        used[token] = aliases[token.casefold()]
        return used[token]
    resolved = re.sub(r"<[^<>]+>", resolve, prompt) if aliases else prompt
    report = "Raw prompt: structure kept as entered."
    if used:
        report += "\nAliases resolved in the raw prompt: " + ", ".join(f"{k} -> {v}" for k, v in used.items())
    return resolved, report


# LOCAL PATCH (2026-12-14, jjdejong): "Use only referenced" with a raw prompt. Pack aliases are resolved
# after the unused packs are dropped, so their numbers stay right. A numbered tag (<Picture 3>, <Subject 2>,
# <Outfit 1>) would point at the wrong pack once others are dropped, so it is refused with a clear message.
RAW_NUMBERED_TAG = re.compile(r"<(?:Picture|Video|Audio|Subject|Character|Item|Motion|Outfit|Location|Style|Pose|Keyframe|Reference) \d+>",
                              re.IGNORECASE)


def select_raw_references(references, prompt):
    """Keep only the packs whose alias appears in a raw prompt (keyframes always stay)."""
    numbered = sorted(set(RAW_NUMBERED_TAG.findall(prompt)))
    if numbered:
        raise ValueError("Use only referenced needs pack aliases only in a raw prompt, but the raw structured prompt contains "
                         + ", ".join(numbered) + ". Write the pack aliases instead, or turn Use only referenced off.")
    groups = references["groups"]
    aliases = {f"<{g['alias']}>".casefold(): gi for gi, g in enumerate(groups) if g.get("alias")}
    selected = {aliases[t.casefold()] for t in re.findall(r"<[^<>]+>", prompt) if t.casefold() in aliases}
    if not selected:
        raise ValueError("Use only referenced found no pack alias in the raw structured prompt. Mention the packs by alias, "
                         "or turn Use only referenced off.")
    selected |= {i for i, g in enumerate(groups) if g["role"] == "keyframe"}
    report = []
    for gi, group in enumerate(groups):
        name = f"<{group['alias']}> ({group['name']})" if group.get("alias") else group["name"]
        report.append(f"{'Included' if gi in selected else 'Excluded'}: {name}")
    return dict(references, groups=[dict(g) for i, g in enumerate(groups) if i in selected]), "\n".join(report)


def select_references(references, prompt, use_only_referenced=False):
    """Resolve workflow aliases and select whole groups before native slot numbering."""
    validate_aliases(references)
    if is_raw_prompt(prompt):
        if use_only_referenced:
            references, selection = select_raw_references(references, prompt)
            resolved, report = resolve_raw_aliases(references, prompt)
            return references, resolved, report + "\n" + selection
        return (references,) + resolve_raw_aliases(references, prompt)
    groups = references["groups"]
    subjects = subject_numbers(references)
    layout = list(reference_layout(references))
    labels = {i: [] for i in range(len(groups))}
    tags = {}
    for gi, ei, entry, label in layout:
        labels[gi].append(label)
        tags[label] = gi
    aliases = {}
    for gi, group in enumerate(groups):
        role = group["role"]
        if gi in subjects:
            tags[f"<Subject {subjects[gi]}>"] = gi
        if role in ("character", "item", "motion", "outfit", "location", "style", "pose", "keyframe", "reference"):
            tags[f"<{role.title()} {group['role_id']}>"] = gi
        if group.get("alias"):
            tag = f"<{group['alias']}>"
            tags[tag] = gi
            aliases[tag] = gi
    outfits = [i for i, g in enumerate(groups) if g["role"] == "outfit"]
    if len(outfits) == 1:
        tags["<Picture N>"] = outfits[0]
    tokens = [token for token in re.findall(r"<[^<>]+>", prompt)
              if token[1:-1].casefold() not in H3_CONTROL_TAG_NAMES]
    canonical_tags = {tag.casefold(): tag for tag in tags}
    for token in tokens:
        if token.casefold() not in canonical_tags:
            raise ValueError(f"Prompt refers to missing {token}. Check the reference map or alias spelling.")
    selected = {tags[canonical_tags[token.casefold()]] for token in tokens} if use_only_referenced else set(range(len(groups)))
    # keyframes are frames of the clip, not content the prompt picks: always keep them
    selected |= {i for i, g in enumerate(groups) if g["role"] == "keyframe"}
    indices = [i for i in range(len(groups)) if i in selected]
    result = dict(references, groups=[dict(groups[i]) for i in indices])
    # Freeze legacy inferred subject IDs before removing groups.
    for new_index, old_index in enumerate(indices):
        if old_index in subjects:
            result["groups"][new_index]["subject_id"] = subjects[old_index]
    new_labels = {old: [] for old in indices}
    remap = {}
    old_entry_labels = {(gi, ei): label for gi, ei, _, label in layout}
    for gi, ei, entry, label in reference_layout(result):
        old_index = indices[gi]
        new_labels[old_index].append(label)
        remap[old_entry_labels[(old_index, ei)]] = label
    for gi in indices:
        group = groups[gi]
        if group["role"] == "reference":
            remap[f"<Reference {group['role_id']}>"] = " and ".join(new_labels[gi])
    for tag, gi in aliases.items():
        if gi not in selected:
            continue
        role = groups[gi]["role"]
        if gi in subjects:
            remap[tag] = f"<Subject {subjects[gi]}>"
        elif role in ("outfit", "location", "style", "motion", "pose", "keyframe"):
            remap[tag] = f"<{role.title()} {groups[gi]['role_id']}>"
        else:
            remap[tag] = " and ".join(new_labels[gi])
    def resolve_tag(match):
        if match.group()[1:-1].casefold() in H3_CONTROL_TAG_NAMES:
            return match.group()
        canonical = canonical_tags[match.group().casefold()]
        return remap.get(canonical, canonical)
    resolved = re.sub(r"<[^<>]+>", resolve_tag, prompt)
    report = []
    for gi, group in enumerate(groups):
        name = f"<{group['alias']}> ({group['name']})" if group.get('alias') else group['name']
        report.append(f"{'Included' if gi in selected else 'Excluded'}: {name}")
    if use_only_referenced:
        report.append("Auto Outfit applies only to explicitly selected outfit groups; mention the outfit tag or alias to include it.")
    return result, resolved, "\n".join(report) if use_only_referenced or aliases else ""


# LOCAL PATCH (2026-12-04, jjdejong): the stock compiler always wrote "No dialogue." as the whole
# overall_soundscape and "No music is requested." with no override, so compiled prompts could not ask
# for breathing, footsteps or music. Default to the non-verbal sounds of the action and accept optional
# soundscape/music text. They ride along with the prompt through select_references (joined by
# sentinels) so workflow aliases resolve and "use only referenced" sees their tags too.
# An empty music section is "N/A", as in MiniMax's own examples: even "No music is requested." names
# music, and some generations then add a score.
DEFAULT_MUSIC = "N/A"
DEFAULT_SOUNDSCAPE = ("Natural ambient sound of the setting and the physical sounds of the action, such as "
                      "footsteps, fabric movement and breathing. No speech.")
# With <d> dialogue in the prompt, "No speech." would contradict it; the guide keeps dialogue in
# detailed_description only, so the soundscape then just leaves speech out.
DEFAULT_SOUNDSCAPE_WITH_DIALOGUE = ("Natural ambient sound of the setting and the physical sounds of the action, "
                                    "such as footsteps, fabric movement and breathing.")
DIALOGUE = re.compile(r"<d>.*?(?:</d>|$)", re.S)


def without_dialogue(text):
    """The prompt as a summary fallback: <d> dialogue stays in detailed_description only.

    Each line is cut out ("says, <d>[English] Hi.</d> She smiles." -> "says. She smiles."),
    so the model is not asked to speak it twice."""
    if not DIALOGUE.search(text):
        return text
    text = re.sub(r"[,:]?\s*<d>.*?(?:</d>|$)", ".", text, flags=re.S)
    text = re.sub(r"\.\s*([,;])", r"\1", text)  # "shouts, <d>...</d>, then" -> "shouts, then"
    text = re.sub(r"\.(?:\s*[.:!?])+", ".", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()
_SECTION_SEP = "\n\u241e{}\u241e\n"
_SECTIONS = ("summary", "soundscape", "music")


def join_sections(prompt, soundscape="", music="", summary=""):
    """One string for select_references, so aliases resolve and filtering sees every section; split_sections undoes it."""
    values = {"summary": summary, "soundscape": soundscape, "music": music}
    if not any((v or "").strip() for v in values.values()):
        return prompt
    return prompt + "".join(_SECTION_SEP.format(name.upper()) + (values[name] or "") for name in _SECTIONS)


def split_sections(text):
    """(prompt, {"summary", "soundscape", "music"}) from join_sections' output."""
    sections = dict.fromkeys(_SECTIONS, "")
    first = _SECTION_SEP.format(_SECTIONS[0].upper())
    if first not in text:
        return text, sections
    text, rest = text.split(first, 1)
    for name, following in zip(_SECTIONS, _SECTIONS[1:] + (None,)):
        if following:
            sections[name], rest = rest.split(_SECTION_SEP.format(following.upper()), 1)
        else:
            sections[name] = rest
    return text, {k: v.strip() for k, v in sections.items()}


# LOCAL PATCH (2026-12-04, jjdejong): MiniMax's reference-mode prompt guide
# (MiniMaxAI/MiniMax-H3, docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md) gives the six sections distinct jobs:
# a short summary opening with a [task type] tag, retention_analysis lines with fixed markers
# (fully_preserved, attribute_transfer, ...), and every reused visual (location, outfit, style, pose,
# motion) defined as a <Subject N>. The "MiniMax guide" structure follows it; "legacy" is the 1.3.0 output.
GUIDE_FORMAT = "MiniMax guide"
LEGACY_FORMAT = "legacy"
PROMPT_STRUCTURES = (GUIDE_FORMAT, LEGACY_FORMAT)
CONTINUATIONS = ("none", "extend", "prepend", "bridge")
CONTINUATION_TEXT = {
    "extend": "The video continues existing footage whose opening frames are already fixed. Match that footage's "
              "camera position, framing, subject positions, lighting and motion at the start, then continue the action without a cut.",
    "prepend": "The video leads into existing footage whose closing frames are already fixed. Converge smoothly into that "
               "footage's camera position, framing, subject positions, lighting and motion by the end, without a cut.",
    "bridge": "The video bridges two pieces of existing footage whose opening and closing frames are already fixed. "
              "Continue smoothly from the opening footage and converge into the closing footage, without a cut.",
}
GUIDE_SUBJECT_ROLES = ("outfit", "location", "style", "pose", "motion")
ROLE_ORDER = {"subject": 0, "character": 0, "item": 0, "outfit": 1, "location": 2, "style": 3, "pose": 3,
              "reference": 3, "picture": 3, "keyframe": 3, "video": 4, "motion": 4, "audio": 5}


def presentation_order(references, subjects):
    return sorted(enumerate(references["groups"]), key=lambda pair: (ROLE_ORDER[pair[1]["role"]], subjects.get(pair[0], pair[1]["role_id"])))


def guide_subject_numbers(references):
    """Subject IDs for the guide structure: characters/items/subjects keep theirs, other reused visuals follow."""
    numbers = dict(subject_numbers(references))
    used = set(numbers.values())
    for gi, group in presentation_order(references, numbers):
        if group["role"] in GUIDE_SUBJECT_ROLES:
            numbers[gi] = next(i for i in range(1, len(used) + 2) if i not in used)
            used.add(numbers[gi])
    return numbers


def sentences(text):
    """The prompt's sentences; a [Shot N] marker also starts a new one."""
    return [part for part in re.split(r"(?<=[.!?])\s+|\[Shot \d+\]", text) if part.strip()]


def shot_mentions(text):
    """{native tag: [shot numbers]}; text before the first [Shot N] counts as shot 1."""
    parts = re.split(r"\[Shot (\d+)\]", text)
    found = {}
    for number, segment in [(1, parts[0])] + [(int(parts[i]), parts[i + 1]) for i in range(1, len(parts), 2)]:
        for tag in re.findall(r"<(?:Subject|Picture|Video|Audio) \d+>", segment):
            found.setdefault(tag, [])
            if number not in found[tag]:
                found[tag].append(number)
    return found


# LOCAL PATCH (2026-12-08, jjdejong): optional per-image labels from the shared pack's Label RefPack
# Images node. On a person, object or subject, a "view" label (front view, profile, full body ...) stays
# in the main list of pictures; any other label is a close-up detail (face, left hand, mouth, earrings),
# defined as a close-up of that subject and named in its retention line. Other roles show labels in
# brackets. Unlabelled packs compile exactly as before.
VIEW_LABEL = re.compile(r"\b(?:view|profile|angle|full[- ]?(?:body|length)|half[- ]body|upper[- ]body|"
                        r"head[- ]to[- ]toe|portrait|headshot)\b|3/4", re.I)


def image_label(entry):
    """("view" | "detail" | None, label text) for one pack entry; a 'view:' or 'detail:' prefix decides."""
    label = (entry.get("label") or "").strip()
    if not label:
        return None, ""
    forced = re.match(r"(view|detail)\s*:\s*", label, re.I)
    if forced:
        return forced.group(1).lower(), label[forced.end():].strip()
    return ("view" if VIEW_LABEL.search(label) else "detail"), label


def _bracketed(group, ls):
    """Each picture tag, followed by its label in brackets when it has one."""
    out = []
    for entry, tag in zip(group["entries"], ls):
        text = image_label(entry)[1]
        out.append(f"{tag} ({text})" if text else tag)
    return out


def _views_and_details(group, ls):
    """(view tags with labels, [(tag, detail label)]) for a subject group."""
    views, details = [], []
    for entry, tag in zip(group["entries"], ls):
        kind, text = image_label(entry)
        if kind == "detail" and text:
            details.append((tag, re.sub(r"^(?:the|a|an|his|her|their|its)\s+", "", text, flags=re.I)))
        else:
            views.append(f"{tag} ({text})" if text else tag)
    return views, details


def _close_ups(details):
    """"close-ups of the face in <Picture 3> and the left hand in <Picture 4>": cited inside the subject's
    definition, as the guide asks for pictures that only define a subject (standalone <Picture N> entries
    are for keyframes and composition anchors)."""
    return ("a close-up" if len(details) == 1 else "close-ups") + " of " + _and(f"the {text} in {tag}" for tag, text in details)


def _detail_note(texts):
    return f", including the close-up details: {_and(texts)}" if texts else ""


# LOCAL PATCH (2026-12-08, jjdejong): the keyframe role. MiniMax's guide (sections 2.2, 3, 4.1 and 5.3)
# gives a picture that is a concrete frame of the clip a standalone <Picture N> definition ("<Picture 2> is
# the first frame of [Shot 1], ..."), a retention line "<Picture 2> ([Shot 1] first frame): fully_preserved",
# the [keyframe completion] task tag, and an anchor phrase in the shot ("the shot begins from <Picture 1>").
# Positions are tied to shots, not to timestamps; each image's label gives its position.
KEYFRAME_LABEL = re.compile(r"^(first|last|key)(?:\s*frame)?(?:\s+(?:of\s+)?\[?shot\s+(\d+)\]?)?\s*(?:[:,]\s*(.*))?$", re.I)
KEYFRAME_WORDING = {"first": ("the first frame of {shot}", "{shot} first frame", "The shot begins from {tag}."),
                    "last": ("the last frame of {shot}", "{shot} last frame", "The shot ends on {tag}."),
                    "key": ("a keyframe of {shot}", "{shot} keyframe", "The shot's keyframe corresponds to {tag}.")}


def keyframe_position(entry, group_name):
    """(first | last | key, shot number, description) from a keyframe image's label."""
    match = KEYFRAME_LABEL.match((entry.get("label") or "").strip())
    if not match:
        raise ValueError(f"Keyframe pack {group_name}: label each image with its position, e.g. 'first', 'last of shot 2' "
                         "or 'keyframe of shot 1: she reaches the door' (Label RefPack).")
    return match.group(1).lower(), int(match.group(2) or 1), (match.group(3) or "").strip()


def _anchor_keyframes(text, anchors):
    """Append the guide's anchor sentence to each keyframe's shot, unless the text already names the picture."""
    parts = re.split(r"(\[Shot \d+\])", text)
    shots = {int(m) for m in re.findall(r"\[Shot (\d+)\]", text)}
    for tag, position, shot, _ in anchors:
        if tag in text:
            continue
        if shot != 1 and shot not in shots:
            raise ValueError(f"Keyframe {tag} belongs to [Shot {shot}], but the prompt has no [Shot {shot}].")
        sentence = KEYFRAME_WORDING[position][2].format(tag=tag)
        # shot 1 without its own marker is the text before the first marker (or the whole text)
        index = parts.index(f"[Shot {shot}]") + 1 if shot in shots else 0
        body = parts[index]
        if position == "first":
            # open the shot with it; a cut's "At MM:SS.mmm, ..." sentence stays first, as the guide lays shots out
            lead = re.match(r"\s*At \d+:\d+(?:\.\d+)?,[^.]*\.\s*", body) or re.match(r"\s*", body)
            head, rest = body[:lead.end()], body[lead.end():]
            parts[index] = head.rstrip() + (" " if head.strip() or index else "") + sentence + (" " + rest if rest else "")
        else:
            stripped = body.rstrip()
            parts[index] = stripped + (" " if stripped else "") + sentence + body[len(stripped):]
    return "".join(parts)


def _and(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _guide_video(definitions, text, summary, soundscape, music, continuation, references, subjects, guide_ids,
                 item_ids, character_ids, wearer_ids, retention, transfers, labels, counters, details=None, keyframes=(), plain=None,
                 outfit_wearers=None):
    """summary, retention_analysis and detailed_description as MiniMax's reference-mode guide lays them out."""
    shots = shot_mentions(text)
    def where(tag):
        return ", ".join(f"[Shot {n}]" for n in shots.get(tag, [1]))
    lines = []
    for gi, group in presentation_order(references, subjects):
        role = group["role"]
        if gi in guide_ids:
            sid = guide_ids[gi]
            tag = f"<Subject {sid}>"
            if sid in transfers:
                present = set(shots.get(tag, [1]))
                if tag in (outfit_wearers or {}):
                    targets = [outfit_wearers[tag]]
                elif role == "outfit":
                    # LOCAL PATCH (2026-12-17, jjdejong): unless Auto Outfit dressed the only wearer, an outfit goes
                    # to the characters named in the same sentence of the shot text or summary ("<Eve> wears
                    # <Outfit 1>."), and to no one when neither names it, instead of every character in the shot.
                    targets = sorted({i for sentence in sentences(text) + sentences(summary) if tag in sentence
                                      for i in wearer_ids if f"<Subject {i}>" in sentence})
                    if not targets:
                        lines.append(f"{tag} (not assigned in the shot instruction): attribute_transfer - the clothing only, "
                                     "applied only where the shot instruction asks for it.")
                        continue
                else:
                    targets = [i for i in sorted(wearer_ids) if present & set(shots.get(f"<Subject {i}>", [1]))] or sorted(wearer_ids)
                target = _and([f"<Subject {i}>" for i in targets]) if targets else "the target subject"
                keep = ("the target keeps its defined identity and physique." if len(targets) < 2 else
                        "the targets keep their defined identities and physiques.")
                lines.append(f"{tag} (transferred to {target} in {where(tag)}): attribute_transfer - {transfers[sid].format(keep=keep)}")
            elif retention.get(sid) == "STYLE":
                lines.append(f"{tag} (applied to the whole video): attribute_transfer - aesthetic, colors, lighting and rendering only.")
            elif sid in retention:
                lines.append(f"{tag} (appears in {where(tag)}): {retention[sid]}")
            elif sid in item_ids:
                lines.append(f"{tag} (appears in {where(tag)}): fully_preserved - shape, proportions, colors, materials and distinctive details{_detail_note((details or {}).get(sid))}.")
            elif sid in character_ids:
                lines.append(f"{tag} (appears in {where(tag)}): fully_preserved - identity, face, hair and body proportions{_detail_note((details or {}).get(sid))}.")
            else:
                lines.append(f"{tag} (appears in {where(tag)}): fully_preserved - defining visual features{_detail_note((details or {}).get(sid))}.")
        elif role == "video":
            for tag in _bracketed(group, [labels[(gi, ei)] for ei in range(len(group["entries"]))]):
                lines.append(f"{tag} (movement and temporal structure): partially_preserved - its performance, movement and timing guide the target video.")
        elif role == "audio":
            for ei in range(len(group["entries"])):
                lines.append(f"{labels[(gi, ei)]}: reference - used as described in the shot instruction.")
    for tag, position, shot, _ in keyframes:
        lines.append(f"{tag} ({KEYFRAME_WORDING[position][1].format(shot=f'[Shot {shot}]')}): fully_preserved - "
                     "its composition, framing, subject positions and appearance.")
    tags = (["video continuation"] if continuation != "none" else []) + (
        ["keyframe completion"] if keyframes else []) + (
        ["reference generation"] if counters["image"] > len(keyframes) or counters["video"] else []) + (
        ["audio reference"] if counters["audio"] else [])
    if summary and re.match(r"\s*\[(?!Shot \d)[^\]]+\]", summary):
        head = summary.strip()  # the user chose the task types
    else:
        head = (f"[{' + '.join(tags)}] " if tags else "") + (summary or without_dialogue(plain or text))
    detailed = (CONTINUATION_TEXT[continuation] + "\n\n" if continuation != "none" else "") + text
    return ("subject_definitions:\n" + "\n".join(definitions) + "\n\nsummary:\n" + head
            + "\n\nretention_analysis:\n" + ("\n".join(lines) or "Preserve the explicitly referenced visual content.")
            + "\n\ndetailed_description:\n" + detailed
            + "\n\noverall_soundscape:\n" + soundscape + "\n\nnon_diegetic_music:\n" + music)


def assemble(references, prompt, task, auto_outfit=True, allow_raw_prompt=False, soundscape="", music="",
             summary="", prompt_structure=LEGACY_FORMAT, continuation="none"):
    if prompt_structure not in PROMPT_STRUCTURES:
        raise ValueError(f"Prompt structure must be one of: {', '.join(PROMPT_STRUCTURES)}.")
    if continuation not in CONTINUATIONS:
        raise ValueError(f"Continuation must be one of: {', '.join(CONTINUATIONS)}.")
    guide = prompt_structure == GUIDE_FORMAT
    references, prompt, selection_report = select_references(references, join_sections(prompt, soundscape, music, summary))
    prompt, sections = split_sections(prompt)
    soundscape, music, summary = sections["soundscape"], sections["music"], sections["summary"]
    ordered = list(reference_layout(references))
    if task not in ("h3_image", "h3_video"):
        raise ValueError("Unsupported receiving model family.")
    if task == "h3_image" and any(g["role"] == "keyframe" for g in references["groups"]):
        raise ValueError("Keyframe references are frames of a video clip. Remove them for H3 Image.")
    if task == "h3_image" and any(e["kind"] != "image" for g in references["groups"] for e in g["entries"]):
        raise ValueError("H3 Image accepts still-image references only. Remove motion/video and audio packs; still-image packs work with either H3 model.")
    # H3's native Ref2VA presentation is images, then videos, then audio.
    labels, counters, blocks, items = {}, {"image": 0, "video": 0, "audio": 0}, [], []
    for gi, ei, e, label in ordered:
        kind = e["kind"]
        counters[kind] += 1
        labels[(gi, ei)] = label
        if kind == "audio":
            z = validate_audio_latent(e["audio_latent"])
            blocks.append({"kind":"audio", "ref_audio_t":z.shape[-1], "audio_latent":z})
            items.append({"type":"audio"})
            continue
        z = validate_latent(e["latent"], kind)
        block = {"kind": kind, "latent_h": z.shape[-2], "latent_w": z.shape[-1], "latent": z}
        item = {"type": kind, "data": e["vision"]}
        if kind == "video":
            block.update(latent_t=z.shape[2], ref_audio_t=0, audio_latent=None)
            item["timestamps"] = list(e["timestamps"])
        blocks.append(block)
        items.append(item)
    definitions, outfit_aliases, location_aliases, report, subject_ids = [], {}, {}, [], set()
    typed_aliases, item_ids, wearer_ids, character_ids = {}, set(), set(), set()
    subjects = subject_numbers(references)
    guide_ids = guide_subject_numbers(references) if guide else subjects
    outfit_labels, retention, transfers, subject_details, keyframes = set(), {}, {}, {}, []
    for gi, g in presentation_order(references, subjects):
        ls = [labels[(gi, ei)] for ei in range(len(g["entries"]))]
        described = _bracketed(g, ls)
        report.append(f"{g['role']} {g['role_id']}: {g['name']} -> {', '.join(ls)}")
        if guide and g["role"] in GUIDE_SUBJECT_ROLES:
            sid = guide_ids[gi]
            alias = f"<{g['role'].title()} {g['role_id']}>"
            subject_ids.add(sid)
            typed_aliases[alias] = f"<Subject {sid}>"
            report[-1] = f"{alias} -> <Subject {sid}>: {g['name']} -> {', '.join(ls)}"
            shown = " and ".join(described)
            if g["role"] == "outfit":
                outfit_aliases[alias] = f"<Subject {sid}>"
                outfit_labels.update(ls)
                definitions.append(f"<Subject {sid}> is the outfit shown in {shown}. It defines clothing only, not an additional person.")
                transfers[sid] = "the clothing only; {keep}"
            elif g["role"] == "location":
                definitions.append(f"<Subject {sid}> is the location shown in {shown}, defining its environment and architecture.")
                retention[sid] = "fully_preserved - environment and architecture."
            elif g["role"] == "style":
                definitions.append(f"<Subject {sid}> is the visual style shown in {shown}: its aesthetic, colors, lighting and rendering, not its content.")
                retention[sid] = "STYLE"
            elif g["role"] == "pose":
                definitions.append(f"<Subject {sid}> is the body pose shown in {shown}: body arrangement, contacts, balance and limb placement only, not the people, clothing or setting in the pictures.")
                transfers[sid] = "the pose only; {keep}"
            else:
                definitions.append(f"<Subject {sid}> is the motion in {shown}: movement, poses and timing only, not the performer's appearance.")
                transfers[sid] = "the motion only; {keep}"
            continue
        if g["role"] in ("subject", "character", "item"):
            sid = subjects[gi]
            subject_ids.add(sid)
            views, details = _views_and_details(g, ls)
            subject_details[sid] = [text for _, text in details]
            shown = " and ".join(views)
            if details:
                shown = f"{shown}, with {_close_ups(details)}" if views else _close_ups(details)
            if g["role"] == "character":
                alias = f"<Character {g['role_id']}>"
                typed_aliases[alias] = f"<Subject {sid}>"
                report[-1] = f"{alias} -> <Subject {sid}>: {g['name']} -> {', '.join(ls)}"
                wearer_ids.add(sid)
                character_ids.add(sid)
                definitions.append(f"<Subject {sid}> is one person whose identity, facial features, hairstyle and body proportions are shown in {shown}. These pictures show the same person.")
            elif g["role"] == "item":
                alias = f"<Item {g['role_id']}>"
                typed_aliases[alias] = f"<Subject {sid}>"
                report[-1] = f"{alias} -> <Subject {sid}>: {g['name']} -> {', '.join(ls)}"
                item_ids.add(sid)
                definitions.append(f"<Subject {sid}> is one object shown in {shown}. These pictures show the same item; preserve its shape, proportions, colors, materials and distinctive details.")
            else:
                wearer_ids.add(sid)
                definitions.append(f"<Subject {sid}> is one subject shown in {shown}. These pictures show the same subject; preserve its defining visual features.")
        elif g["role"] == "outfit":
            alias = f"<Outfit {g['role_id']}>"
            outfit_aliases[alias] = " and ".join(ls)
            outfit_labels.update(ls)
            report[-1] = f"{alias}: {g['name']} -> {', '.join(ls)}"
            definitions.append(f"{' and '.join(described)} supplies the same outfit reference; it does not define an additional person.")
        elif g["role"] == "location":
            alias = f"<Location {g['role_id']}>"
            location_aliases[alias] = "the location shown in " + " and ".join(ls)
            report[-1] = f"{alias}: {g['name']} -> {', '.join(ls)}"
            definitions.append(f"{' and '.join(described)} defines the same location, environment and architecture.")
        elif g["role"] == "style":
            alias = f"<Style {g['role_id']}>"
            typed_aliases[alias] = " and ".join(ls)
            report[-1] = f"{alias}: {g['name']} -> {', '.join(ls)}"
            definitions.append(f"{' and '.join(described)} supplies the visual style reference; use its aesthetic, colors, lighting and rendering style as requested, without defining an additional subject.")
        elif g["role"] == "pose":
            alias = f"<Pose {g['role_id']}>"
            typed_aliases[alias] = " and ".join(ls)
            report[-1] = f"{alias}: {g['name']} -> {', '.join(ls)}"
            definitions.append(f"{' and '.join(described)} supplies a body pose to transfer: body arrangement, contacts, balance and limb placement only, not the people, clothing or setting in the pictures.")
        elif g["role"] == "keyframe":
            alias = f"<Keyframe {g['role_id']}>"
            typed_aliases[alias] = " and ".join(ls)
            report[-1] = f"{alias}: {g['name']} -> {', '.join(ls)}"
            for entry, tag in zip(g["entries"], ls):
                position, shot, what = keyframe_position(entry, g["name"])
                keyframes.append((tag, position, shot, what))
                definitions.append(f"{tag} is {KEYFRAME_WORDING[position][0].format(shot=f'[Shot {shot}]')}"
                                   + (f", showing {what}" if what else "") + ".")
        elif g["role"] in ("reference", "picture") and guide:
            definitions.append(f"{' and '.join(described)} is a general reference; use it as described in the shot instruction.")
        elif g["role"] in ("video", "motion"):
            if g["role"] == "motion":
                alias = f"<Motion {g['role_id']}>"
                typed_aliases[alias] = " and ".join(ls)
                report[-1] = f"{alias}: {g['name']} -> {', '.join(ls)}"
            for label in described:
                definitions.append(f"{label} supplies the requested motion, poses, movement and temporal structure for the target subject." if g["role"] == "motion" else f"{label} supplies the source performance, movement and temporal structure.")
        elif g["role"] == "audio":
            for label in described:
                definitions.append(f"{label} supplies an audio reference; use it as requested in the shot instruction.")
    if not prompt.strip():
        raise ValueError("Enter a shot prompt.")
    if is_raw_prompt(prompt):
        if not allow_raw_prompt:
            raise ValueError("Structured H3 prompt detected. Enable Allow Raw Prompt to pass it through unchanged, or enter a shot instruction.")
        return prompt, blocks, items, "\n".join(report)
    text = prompt.strip()
    if "<Picture N>" in text:
        if len(outfit_aliases) != 1:
            raise ValueError("<Picture N> requires exactly one outfit group. Use <Outfit 1>, <Outfit 2>, etc. for multiple outfits.")
        text = text.replace("<Picture N>", next(iter(outfit_aliases.values())))
    explicit_outfit = any(alias in text for alias in outfit_aliases) or any(label in text for label in outfit_labels)
    def expand(value, where):
        for alias, actual in {**typed_aliases, **outfit_aliases, **location_aliases}.items():
            value = value.replace(alias, actual)
        unknown_role = re.search(r"<(Character|Item|Motion|Outfit|Location|Style|Pose|Keyframe|Reference) \d+>", value)
        if unknown_role:
            raise ValueError(f"{where} refers to missing {unknown_role.group(0)}. Check the reference map.")
        return value
    text = expand(text, "Prompt")
    soundscape = expand(soundscape, "Soundscape") if soundscape else ""
    music = expand(music, "Music") if music else ""
    summary = expand(summary, "Summary") if summary else ""
    outfit_assignments = {}  # outfit tag -> wearer subject ID, for the retention line
    if auto_outfit and len(outfit_aliases) == 1 and len(wearer_ids) == 1 and not explicit_outfit:
        outfit, wearer = next(iter(outfit_aliases.values())), next(iter(wearer_ids))
        outfit_assignments[outfit] = wearer
        if guide:
            text = text.rstrip(" .") + f", wearing the outfit {outfit}."
        elif item_ids:
            text = text.rstrip() + f" <Subject {wearer}> is wearing the outfit in {outfit}."
        else:
            text = text.rstrip(" .") + f", wearing the outfit in {outfit}."
    all_labels = set(labels.values())
    for kind, number in re.findall(r"<(Picture|Video|Audio|Subject) (\d+)>", " ".join((text, soundscape, music, summary))):
        if (kind == "Subject" and int(number) not in subject_ids) or (kind != "Subject" and f"<{kind} {number}>" not in all_labels):
            raise ValueError(f"Prompt refers to missing <{kind} {number}>. Check the reference map.")
    if task == "h3_video":
        plain = text  # the summary falls back to the prompt without the keyframe anchor sentences
        text = _anchor_keyframes(text, keyframes)
        soundscape = soundscape or ("Follow the shot instruction for referenced audio, speech and music." if counters['audio'] else DEFAULT_SOUNDSCAPE_WITH_DIALOGUE if DIALOGUE.search(text) else DEFAULT_SOUNDSCAPE)
        music = music or ("Use referenced music only as requested in the shot instruction." if counters['audio'] else DEFAULT_MUSIC)
        subject_retention = "\n".join(
            f"<Subject {i}>: preserve object identity, shape, proportions, colors, materials and distinctive details{_detail_note(subject_details.get(i))}."
            if i in item_ids else
            f"<Subject {i}>: preserve identity, face, hair and body proportions{_detail_note(subject_details.get(i))}; apply an explicitly referenced outfit where requested."
            if i in character_ids else
            f"<Subject {i}>: preserve defining visual features{_detail_note(subject_details.get(i))}; apply an explicitly referenced outfit where requested."
            for i in sorted(subject_ids))
        subject_retention = "\n".join(filter(None, [subject_retention] + [
            f"{tag}: reproduce as {KEYFRAME_WORDING[position][0].format(shot=f'[Shot {shot}]')}." for tag, position, shot, _ in keyframes]))
        if guide:
            compiled = _guide_video(definitions, text, summary, soundscape, music, continuation, references, subjects,
                                    guide_ids, item_ids, character_ids, wearer_ids, retention, transfers, labels, counters,
                                    subject_details, keyframes, plain, outfit_assignments)
        else:
            compiled = ("subject_definitions:\n" + "\n".join(definitions) + "\n\nsummary:\n" + (summary or without_dialogue(plain))
                        + "\n\nretention_analysis:\n" + (subject_retention or "Preserve the explicitly referenced visual content.")
                        + "\n\ndetailed_description:\n" + text
                        + "\n\noverall_soundscape:\n" + soundscape + "\n\nnon_diegetic_music:\n" + music)
    else:
        compiled = "subject_definitions:\n" + "\n".join(definitions) + "\n\ndescription:\n" + text
    return compiled, blocks, items, (selection_report + "\n" if selection_report else "") + "\n".join(report)


def attach_refs(conditioning, blocks, report, compiled):
    result = []
    for tensor, meta in conditioning:
        d = dict(meta)
        d["minimax_refs"] = list(blocks)
        d["bexplains_refpacks"] = {"version": VERSION, "reference_map": report, "prompt": compiled}
        result.append([tensor, d])
    return result
