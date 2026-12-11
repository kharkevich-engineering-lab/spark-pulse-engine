# Updating engines

Status: **proposal**. Parts that exist today are marked *(exists)*; everything
else is what this document proposes, and nothing here is enforced yet.

## Why

A version of an engine should name one set of bits. That was not true for
`engines/vllm`: it built from release tags that move, on a weekly schedule,
under an unchanged version. On 2026-12-05 a change that only added ffmpeg
(0.4.0) also moved vLLM from 0.34.0rc1.dev1160 to 0.35.0rc1.dev249 and
FlashInfer to 0.7.7. What that cost on two Sparks:

- The first start of every model after the change recompiled its kernel
  caches. Qwen3.8-27B went from about 70 s to 250–610 s once, and was back at
  about 80 s on the second start. Other models moved less. Nothing was broken,
  but nothing said it would happen either, and a readiness timeout tuned to the
  old start time fails on that first start.
- A derivative image that applies a patch on top of this one stopped building.
  Its patch had to be re-applied by hand in five places.

Neither is a reason not to update. Both are reasons for an update to be a
decision someone made, with a version that says so.

## Rules

1. **Every input is pinned to something that cannot change.** A git SHA or a
   release tag, a package version, a checksum for anything downloaded
   (`TENSORFOLD_SHA256` *(exists)*), and `assets` digests for wheels taken from
   a release whose files are replaced in place (the vllm wheel-pin pull
   request). `scripts/validate.py --strict` already rejects branch names
   *(exists)*. Base images should be pinned by digest; today the validator only
   warns.
2. **An update is its own pull request.** It changes the pins and the engine's
   `version`, and nothing else. A feature (a package, a flag, a patch) goes in
   a different pull request, so that when something changes on a Spark it is
   clear which of the two did it.
3. **A version is published once.** A rebuild of an unchanged version must
   produce the same engine, or fail. If the inputs are gone upstream, that is
   an update (rule 2), not a rebuild.
4. **`version` is ours, not upstream's** *(exists)*: patch for a fix in the
   image that leaves the engine alone, minor when the engine inside changes
   or the image gains something, major when the runtime contract in
   `engine.yaml` changes in a way a recipe can notice.

## What an update pull request must show

In the description:

- old → new for every pin that moved, and the engine's own version string
  before and after (for vllm: the `vllm:` line of
  `/workspace/build-metadata.yaml`);
- upstream's changes that matter to a recipe: removed or renamed serve flags,
  changed defaults, a new minimum for NCCL, torch or the driver;
- which patches in `patches/` skipped themselves because the fix is upstream,
  and which had to be touched *(the skip logic exists; reporting it is by
  hand)*.

From CI *(exists)*: `validate` green, and the engine's build workflow green
for every platform the engine declares. For a prebuilt-wheel engine the build
log names the wheels it installed; they must be the ones pinned.

CI has no GPU, so a green build only proves the image assembles.

## Checking on a Spark

Before the pull request is merged, on the image the pull request describes
(built locally with `scripts/build.sh`, or by a manual run of the build
workflow with a throwaway tag — the second does not exist yet; today a manual
run pushes the real version tag):

1. `scripts/smoke-test.sh engines/<name> <image>` *(exists)* — the image
   starts, serves `/v1/models` (where it declares one) and answers one request
   of the kind it serves: a chat completion, a picture, a clip, a sentence
   spoken, a recording written down, a short instrumental, or two typed
   questions answered with probabilities at `/v1/systemone`. `SMOKE_KIND` picks among the kinds
   an engine claims (vllm: `SMOKE_KIND=transcription`; vllm-omni:
   `video`, `speech`, `music`).
2. One real recipe for each way the engine is used in practice. For vllm that
   is at least: a single-node model, a two-node tensor-parallel model, a
   quantised (NVFP4) model, a model with image or audio input, and a model
   that uses speculative decoding if any recipe does. Start each one **twice**
   and note both start times: the first shows the cache rebuild, the second
   shows whether start time really changed.
3. Tokens per second for those recipes against the previous version. A drop
   of more than a few percent is reported in the pull request, not discovered
   later.

Record it under `verified` in `engine.yaml` *(the field exists)*, one entry
per recipe, in the same pull request:

```yaml
verified:
  - {nodes: 2, tp: 2, model: <org>/<model>, date: "2026-12-05",
     notes: "image 0.5.0 digest <first 8>, vllm <version string>; first start 430 s, second 80 s; 75 tok/s at 8 parallel, was 74 on 0.4.0"}
```

`verified` entries for older versions stay; the list is the history.

If nobody has a Spark free, the pull request waits. An update that is merged
unverified should say so in `verified` rather than leave it empty.

## What users of the image need to be told

The release note of an engine update (the pull request description is enough)
states, in this order: the engine version before and after; that the first
start of each model will be slower once, with a measured example; anything a
recipe has to change. And for anyone building on top of the image: a patched
derivative must be rebuilt against the new version, and its patch may no
longer apply.

## Finding out that an update exists

Today `build-vllm` runs every Monday and rebuilds *(exists — and with pinned
wheels it now either rebuilds the same engine or fails once upstream has
moved)*.

Proposed instead: the scheduled job builds nothing. It compares each engine's
pins with upstream (the release's current assets, the newest tag) and, when
they differ, opens one issue per engine, "update available: vllm
0.35.0rc1.dev249 → …", and keeps that issue current instead of opening a new
one each week. Opening the update pull request automatically, with the new
pins and a version bump filled in, is a possible second step; the Spark check
above stays manual either way.

## Open questions

- Wheels pinned by digest in someone else's moving release cannot be fetched
  again once upstream replaces them. Either accept that an old version cannot
  be rebuilt, or copy the pinned wheels into a release in this repository
  (about 3 GB per vLLM update).
- Whether the `latest` tag should follow every merge or only verified
  versions.
- The amd64 and arm64 halves of the vllm image are pinned separately and are
  different vLLM commits today. An update should move both, or the
  description of the image should stop saying they are the same.
