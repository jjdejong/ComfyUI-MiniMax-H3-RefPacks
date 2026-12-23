# Changelog

## Unreleased

- Warn in the H3 receiver's report, the console and Inspect RefPacks when a video-model shot exceeds MiniMax's documented reference limits: 9 pictures, 3 videos, 3 audio clips or 15 seconds of reference video in total. References are still all used.
- MiniMax guide structure: an outfit's `attribute_transfer` line names the characters mentioned in the same sentence as the outfit (shot text or summary), instead of every character in the shot. An outfit the prompt never names, kept because filtering is off, is marked as not assigned. Auto Outfit is unchanged: one outfit, one wearer.

## 1.4.2 — 2026-12-19

- Make image, video and audio encoder media sockets optional. Disconnected inputs return no pack without VAE encoding; later image sockets can be used without the first one.

## 1.4.1 — 2026-12-18

- Resolve `<Reference n>` for general reference groups to their actual Picture, Video or Audio slots during H3 prompt compilation and per-shot filtering. Show the same tag in the inspector; support the shared image-only `picture` role through native `<Picture n>` slots.
- Requires shared BExplains RefPacks 1.4.2 or newer for the `picture` role. Update the shared package before this companion.

## 1.4.0 — 2026-12-10

- Connect H3 preparation, inspection and conditioning nodes to RefPack Viewer, including ad-hoc preparation and inspection of unsaved encoder outputs.
- Expose an Inspect node's existing visual-VAE reconstructions for full video playback in the Viewer without another decode or generation run.
- Add official RefPacks branding to the README and Registry icon metadata. Preserve existing node inputs, outputs and version-1 containers.
- Requires shared BExplains RefPacks 1.4.0 or newer. Update the shared package before this companion.

## 1.3.1 — 2026-12-04

- Preserve official `<d>`, `</d>`, `<scenetrans>` and `<cutoff>` control tags unchanged during prompt compilation; ignore them when selecting reference groups instead of treating them as missing aliases.
- Reject their names as workflow aliases, including case variants. Requires shared BExplains RefPacks 1.3.1 or newer.

## 1.3.0 — 2026-12-03

- Add workflow-only aliases to Add RefPack; preserve aliases across reference chains and merges, reject duplicates, and omit aliases from saved bundles.
- Add H3 filtering by positive shot prompt, with alias resolution before native slot remapping and matching filtered inspector outputs.

- Match aliases and numbered tags case-insensitively. Use readable English socket and control labels.
- Default Use Only Referenced Packs on for new nodes; preserve saved choices and turn it off when loading older workflows without the setting.

## 1.2.0 — 2026-11-30

- Add expanding image inputs to Encode H3 Image Refpack. Each socket accepts one image or a batch; independently sized inputs are collected into one RefPack without resizing them to match each other. Preserve the existing `images` input and widget order for saved workflows.

## 1.1.3 — 2026-11-27

- Remove the unnecessary PH3ImageVAE rejection and classify it as an H3 image VAE. Image encoding and still-output selection now accept it; video output still requires a video-capable VAE.
- Credit @eulbart on YouTube for discovering and reporting that PH3ImageVAE works after removing the restriction.
- Add CPU regression checks for PH3 detection, reference encoding, still-output selection and video rejection. These checks do not assess GPU image quality.

## 1.1.2 — 2026-11-24

- Rename the shared load/save node display names to Load RefPack Bundles and Save RefPack Bundles; update usage documentation.
- Preserve internal node IDs, existing workflows, the models/refpacks/references folder and .references.safetensors files.

## 1.1.1 — 2026-11-23

- Format imports and generation diagnostics across lines to address the registry's minified-code false positive. Generation behavior is unchanged.
- Include updated dance and character/outfit preparation workflow templates.

## 1.1.0 — 2026-11-23

- Add Auto/Image/Video generation mode to H3 encoders. Auto uses length 1-4 for images and 5+ for video; explicit Video rounds up to at least five frames. VAE selection no longer chooses generation mode.

- Add image-only style groups and H3 `<Style n>` aliases resolving to actual Picture slots; preserve style roles through scene save/load.

- Add Images and Audio list outputs to both inspectors, with optional visual/audio VAEs for reconstruction and cached-pixel extraction without a VAE.
- Preserve existing output indices and entry dimensions; keep video frames batched and audio clips separate.
- Rename the H3 inspector to BExplains Inspect Refpacks without changing its internal ID.

- Stop tracking Python bytecode caches; keep them excluded from source and release archives.

## 1.0.1

- Rename encoder display names to Encode H3 Image Refpack, Encode H3 Video Refpack and Encode H3 Audio Refpack.
- Update README, workflow instructions and error messages to use the new names.
- Preserve internal node IDs, saved workflow compatibility and encoding behavior.

## 1.0.0

- Prepare Comfy Registry metadata, MIT licensing and clean release archives.
- Document registry installation and explicit companion-package installation.
- Discover the shared package under registry, source and legacy folder names and configured custom-node paths.

- Prepare both packages for the first public release at version 1.0.0.
- Rewrite each README with installation, quick start, node reference, prompting,
  compatibility, performance, troubleshooting, FAQ, issue reporting and credits.
- Document the actual repositories and explicit sibling installation folder names.
- Include structured text and JSON examples, exact raw-prompt detection behavior,
  typed roles, Auto Outfit, H3 image/video intent and reusable scene collections.
- Retain Flux 2 and LTXV 0.9.8 as experimental testing targets, without promoting
  them to officially supported integrations.
- Keep existing node IDs, version-1 asset/set formats and generation behavior.

## 0.9.2 — unreleased development build

- Add Character, Item and Motion reference roles to the shared Add RefPack node.
- Compile Character/Item aliases into distinct native H3 Subject IDs, with
  person-specific and object-specific definitions and retention guidance.
- Compile Motion aliases into their actual native Video slots.
- Make generic Subject definitions neutral rather than assuming a person.
- Preserve legacy Subject IDs and store stable shared subject_id metadata for new
  groups so appending packs or saving/loading reference sets does not renumber them.
- Show typed aliases and native Subject IDs in H3 inspection and prompt reports.
- Auto Outfit excludes items and explicitly targets the sole wearer when items
  are also present. Raw prompt passthrough continues to bypass all alias expansion.

## 0.9.1 — unreleased development build

- Add Save RefPacks References and Load RefPacks References to the shared package.
- Store the full assembled set in one .references.safetensors file, including
  cached tensors, group/entry order, names, role IDs, provenance and metadata.
- Preserve references exactly on loading; original individual files are not needed.
- Use atomic writes and the existing explicit overwrite protection.
- Keep collection files in models/refpacks/references with a separate loader list.

## 0.9.0 — unreleased development build

- Keep development at 0.9.0; a 1.0 release requires the project owner's decision.
- Mark Flux 2 and LTXV 0.9.8 as experimental testing targets, not officially supported integrations.
- Add opt-in Allow Raw Prompt on both H3 receiver nodes and the H3 inspector.
  Recognized structured text/JSON passes through exactly, with reference tensors retained.
- Split shared RefPack persistence, grouping, preparation and receiver interfaces
  from the separate H3 node collection; preserve legacy node IDs and version-1 packs.
- Add RefPack to Image Encoder with a Flux 2 adapter, and RefPack to Video Encoder
  with an LTXV 0.9.8 adapter, plus preparation nodes and two demo workflows.
- Add RefPack to H3 Encoder with VAE-based output intent and VAE passthrough.
- Image lengths 1–4 allocate independent batch items, each with one temporal frame.
  Values above 4 fall back to one image with an explicit report.
- Add a composable diffusion wrapper that processes image batch items separately
  per denoising step to satisfy native H3's explicit batch-one restriction.
- Keep architecture-specific conditioning when using an H3 video model for stills;
  support normal image VAEs and still-frame-tuned H3 video decoders.
- Update four H3 render examples to connect decoding VAE intent explicitly.
- Keep H3 Duration and all existing H3 preparation, inspection and audio support.

## 0.6.0 — H3 Duration calculator (minor)

- Add seconds-to-frame conversion at 24 fps, rounding up to the 17n+5 grid.
- This feature was delivered before version labels were synchronized; the prior
  archive still displayed 0.5.0. Version labels are synchronized from 0.9.0 onward.

## 0.5.0

- Add reference tag inspection and compiled prompt previews.
- Save RefPack filename defaults subsequently changed to plain names with automatic
  .safetensors suffix handling; extension-appending behavior was already present.
