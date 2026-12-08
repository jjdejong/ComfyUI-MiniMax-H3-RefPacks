"""Cache of encoded H3 conditioning, in memory and on disk.

ComfyUI re-runs the conditioning node whenever anything upstream of its MODEL
input changes (attention patches, LoRAs, sigma shift, ...), although the text
encoder output only depends on the CLIP and the tokens. Encoding 10k+ tokens
of text and vision through the 32B encoder takes many minutes, so the encoded
positive/negative pair is cached under a key built from:

- the tokens themselves (text ids and every reference image/video tensor);
- the text encoder: loader file paths (with size and modification time),
  clip type and loader options, encoder class, layer, dtype and device;
- the source of every Python module the encoder is built from, so editing
  the encoder code invalidates the cache.

A CLIP with hooks is never cached. A CLIP with LoRA patches, or one whose
loader is unknown, is cached in memory for this ComfyUI process only.
"""
import hashlib
import json
import os
import sys
import time
from collections import OrderedDict

import torch

from .diagnostics import log

MODES = ("memory + disk", "memory", "off")
DEFAULT_MODE = MODES[0]
FORMAT = "bexplains-h3-conditioning-cache/1"
MEMORY_ENTRIES = 2
DISK_BUDGET_GB = float(os.environ.get("BEXPLAINS_H3_COND_CACHE_GB", "10"))

_memory = OrderedDict()
_source_hashes = {}


class Uncacheable(Exception):
    pass


def _feed(h, value):
    """Feed a token structure into a hash, deterministically."""
    if isinstance(value, torch.Tensor):
        t = value.detach().to("cpu").contiguous()
        h.update(f"T{t.dtype}{tuple(t.shape)}".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(value, dict):
        h.update(b"D%d" % len(value))
        for k in sorted(value, key=repr):
            _feed(h, k)
            _feed(h, value[k])
    elif isinstance(value, (list, tuple)):
        h.update(b"L%d" % len(value))
        for v in value:
            _feed(h, v)
    elif value is None or isinstance(value, (bool, int, float, str)):
        h.update(f"{type(value).__name__}:{value!r};".encode())
    else:
        raise Uncacheable(f"token value of type {type(value).__name__}")


def _source_hash(module_name):
    module = sys.modules.get(module_name)
    path = getattr(module, "__file__", None)
    if not path or not os.path.isfile(path):
        return module_name
    st = os.stat(path)
    stamp = (path, st.st_size, st.st_mtime_ns)
    if _source_hashes.get(path, (None,))[0] != stamp:
        with open(path, "rb") as f:
            _source_hashes[path] = (stamp, hashlib.blake2b(f.read(), digest_size=16).hexdigest())
    return f"{module_name}:{_source_hashes[path][1]}"


def _encoder_identity(clip):
    """(identity string, stable across restarts) for a CLIP, or raise Uncacheable."""
    patcher = getattr(clip, "patcher", None)
    model = getattr(clip, "cond_stage_model", None)
    if patcher is None or model is None:
        raise Uncacheable("not a ComfyUI CLIP")
    if getattr(patcher, "forced_hooks", None) is not None or getattr(clip, "apply_hooks_to_conds", None):
        raise Uncacheable("the CLIP has hooks")
    stable = True
    parts = [f"{type(model).__module__}.{type(model).__qualname__}",
             f"layer={getattr(clip, 'layer_idx', None)!r}",
             f"schedule={getattr(clip, 'use_clip_schedule', None)!r}",
             f"tokenizer_options={sorted(getattr(clip, 'tokenizer_options', {}).items())!r}"]
    first = next(model.parameters(), None)
    parts.append(f"param_dtype={getattr(first, 'dtype', None)}")
    try:
        import comfy.model_management as mm
        parts.append(f"te_device={mm.text_encoder_device()} te_dtype={mm.text_encoder_dtype()}")
    except Exception:
        pass
    modules = {c.__module__ for c in type(model).__mro__}
    modules.update(type(m).__module__ for m in model.modules())
    parts.extend(_source_hash(m) for m in sorted(modules) if not m.startswith(("torch", "builtins")))

    init = getattr(patcher, "cached_patcher_init", None)
    if init and len(init) > 1 and init[1] and isinstance(init[1][0], (list, tuple)):
        for p in init[1][0]:
            st = os.stat(p)
            parts.append(f"file={os.path.realpath(p)}:{st.st_size}:{st.st_mtime_ns}")
        parts.append(f"loader_args={init[1][1:]!r}")
    else:
        stable = False
        parts.append(f"process_model={id(model)}")
    if getattr(patcher, "patches", None):
        stable = False
        parts.append(f"patches={getattr(patcher, 'patches_uuid', id(patcher.patches))}")
    options = repr(getattr(patcher, "model_options", {}))
    parts.append(f"model_options={options}")
    if " at 0x" in "".join(parts):
        stable = False
    return "\n".join(parts), stable


def _cache_dir():
    try:
        import folder_paths
        return os.path.join(folder_paths.get_user_directory(), "bexplains-h3-refpacks", "conditioning-cache")
    except Exception:
        return None


def _shallow_copy(conditioning):
    return [[c, dict(d)] for c, d in conditioning]


def _to_disk(path, positive, negative):
    from safetensors.torch import save_file
    tensors, names = {}, {}

    def encode(v):
        if isinstance(v, torch.Tensor):
            name = names.get(id(v))
            if name is None:
                name = names[id(v)] = f"t{len(names)}"
                tensors[name] = v.detach().to("cpu").contiguous().clone()
            return {"__tensor__": name}
        if isinstance(v, dict):
            if not all(isinstance(k, str) for k in v):
                raise Uncacheable("non-string conditioning key")
            return {"__dict__": {k: encode(x) for k, x in v.items()}}
        if isinstance(v, (list, tuple)):
            return [encode(x) for x in v]
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        raise Uncacheable(f"conditioning value of type {type(v).__name__}")

    structure = json.dumps({"positive": encode(positive), "negative": encode(negative)})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    save_file(tensors, tmp, metadata={"format": FORMAT, "structure": structure})
    os.replace(tmp, path)


def _from_disk(path):
    from safetensors import safe_open
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if meta.get("format") != FORMAT:
            return None
        tensors = {k: f.get_tensor(k) for k in f.keys()}

    def decode(v):
        if isinstance(v, dict):
            if "__tensor__" in v:
                return tensors[v["__tensor__"]]
            return {k: decode(x) for k, x in v["__dict__"].items()}
        if isinstance(v, list):
            return [decode(x) for x in v]
        return v

    structure = json.loads(meta["structure"])
    return decode(structure["positive"]), decode(structure["negative"])


def _prune(directory, keep):
    budget = DISK_BUDGET_GB * 1024 ** 3
    entries = []
    for name in os.listdir(directory):
        if name.endswith(".safetensors"):
            p = os.path.join(directory, name)
            st = os.stat(p)
            entries.append((st.st_mtime, st.st_size, p))
    total = sum(e[1] for e in entries)
    for _, size, p in sorted(entries):
        if total <= budget:
            break
        if p != keep:
            os.remove(p)
            total -= size


class Entry:
    """One cache slot: load() the cached pair or store() a freshly encoded one."""

    def __init__(self, key, disk_path):
        self.key = key
        self.disk_path = disk_path

    def load(self):
        hit = _memory.get(self.key)
        if hit is not None:
            _memory.move_to_end(self.key)
            return _shallow_copy(hit[0]), _shallow_copy(hit[1]), "memory"
        if self.disk_path and os.path.isfile(self.disk_path):
            try:
                pair = _from_disk(self.disk_path)
            except Exception as e:
                log(f"Conditioning cache: could not read {self.disk_path}: {e}")
                pair = None
            if pair is not None:
                os.utime(self.disk_path)
                self._remember(*pair)
                return _shallow_copy(pair[0]), _shallow_copy(pair[1]), "disk"
        return None

    def _remember(self, positive, negative):
        _memory[self.key] = (_shallow_copy(positive), _shallow_copy(negative))
        _memory.move_to_end(self.key)
        while len(_memory) > MEMORY_ENTRIES:
            _memory.popitem(last=False)

    def store(self, positive, negative):
        self._remember(positive, negative)
        if not self.disk_path:
            return
        try:
            _to_disk(self.disk_path, positive, negative)
            _prune(os.path.dirname(self.disk_path), self.disk_path)
        except Exception as e:
            log(f"Conditioning cache: not saved to disk ({e})")


def prepare(clip, tokens, negative_tokens, mode=DEFAULT_MODE):
    """A cache Entry for this encoding, or None when caching is off or impossible."""
    if mode not in MODES or mode == "off":
        return None
    started = time.perf_counter()
    try:
        identity, stable = _encoder_identity(clip)
        h = hashlib.blake2b(digest_size=20)
        h.update(FORMAT.encode())
        h.update(identity.encode())
        _feed(h, tokens)
        _feed(h, negative_tokens)
    except Uncacheable as e:
        log(f"Conditioning cache: not used ({e}).")
        return None
    key = h.hexdigest()
    disk_path = None
    if mode == "memory + disk" and stable:
        directory = _cache_dir()
        if directory:
            disk_path = os.path.join(directory, key + ".safetensors")
    log(f"Conditioning cache key {key[:12]} ({time.perf_counter() - started:.3f}s"
        + ("" if disk_path or mode == "memory" else ", memory only: encoder not identifiable across restarts") + ")")
    return Entry(key, disk_path)


def clear_memory():
    _memory.clear()
