# IdentitySeed ↔ ComfyUI binding

`identityseed.bindings.example.json` is not a workflow. It is a map from
IdentitySeed controls to nodes in **your exported ComfyUI API workflow**.

## Required graph contract

Your graph must expose these inputs:

| Binding | What it controls |
| --- | --- |
| `prompt` | positive prompt text |
| `width`, `height` | target image size |
| `seed` | sampler seed |
| `identity_strength` | optional weight on an adapter node; native Flux.2 uses it inside the identity instruction instead |
| five `references.*` entries | five independent image inputs: front, both three-quarter views, both profiles |

`requested_angle` is optional. It can point to a text node that your graph uses
for an angle-specific instruction. `anchor_image` is optional too; use it only
for a legacy graph that requires one additional single-image identity anchor.

## How to connect it

1. For the ready lightweight graph, import `IdentitySeed_Flux2Klein4B_Light.json`.
   It uses your native `flux-2-klein-base-4b-fp8.safetensors` Base model, five
   independent references, twenty steps and batch size one. No custom nodes are required.
2. Choose **Save (API Format)** in ComfyUI and save the resulting JSON outside
   this repository, for example `C:\\IdentitySeed\\workflow_api.json`.
3. Or copy the included `IdentitySeed_Flux2Klein4B_Light_api.json` directly to
   `C:\\IdentitySeed\\workflow_api.json`, then copy
   `identityseed.flux2-klein-light.bindings.json` to
   `C:\\IdentitySeed\\identityseed.bindings.json`.
4. For a custom graph, copy `identityseed.bindings.example.json` to a private
   file and replace the placeholder node IDs and input names with IDs from that API JSON.
5. Leave optional keys out completely if your graph does not use them. Do not
   leave placeholder strings in the file: the IdentitySeed status screen will
   keep the backend "not ready" until every required binding is real.
6. Put both absolute paths into `backend/.env`, start the backend, and open
   `/identity/status` from the iPhone app.

IdentitySeed uploads five files with unique names per generation, then patches a
fresh copy of the API graph for every candidate. It never relies on five images
with the same `front.jpg` filename, so two projects cannot overwrite each
other in ComfyUI's upload directory.

## Dataset workflow from your Flux2 template

`Flux2-dataset_api.json` is the exact API-format template you supplied. It has
the same five independent `LoadImage` nodes (`1`–`5`), encodes each reference,
then chains all five through positive and zero-negative `ReferenceLatent`
nodes. `Flux2-dataset_light_api.json` is the recommended derivative: it keeps
that graph intact and inserts five native `ImageScaleToTotalPixels` nodes at
0.35 MP before VAE encoding. The matching file is
`identityseed.flux2-dataset.bindings.json`.

To enable **Датасет LoRA** in the iPhone app, copy those two files to a stable
location on the Windows PC and set:

```env
IDENTITY_DATASET_WORKFLOW_PATH=C:/IdentitySeed/Flux2-dataset_light_api.json
IDENTITY_DATASET_BINDINGS_PATH=C:/IdentitySeed/identityseed.flux2-dataset.bindings.json
```

This template expects `flux-2-klein-4b-fp8.safetensors`,
`qwen_3_4b.safetensors` and `flux2-vae.safetensors`. Keep it separate from the
lighter Base workflow: status reports readiness for generation and dataset
mode independently.

## Universal 1–10 reference workflow

`IdentitySeed_Flux2Klein4B_Universal10Ref_Light_api.json` is a Base-model
workflow for arbitrary visual inputs. Every potential input has its own native
`LoadImage → ImageScaleToTotalPixels (0.35 MP) → VAEEncode → ReferenceLatent`
path. `identityseed.flux2-klein-universal10ref.bindings.json` tells the backend
how to patch all ten input nodes.

The backend sets the guider to the **last active** reference chain. With two
uploaded images, branches 3–10 are disconnected, so they do not need placeholder
files or VRAM. This is suitable for combinations such as face + body + outfit,
or product + logo + packaging.

```env
IDENTITY_UNIVERSAL_WORKFLOW_PATH=C:/IdentitySeed/IdentitySeed_Flux2Klein4B_Universal10Ref_Light_api.json
IDENTITY_UNIVERSAL_BINDINGS_PATH=C:/IdentitySeed/identityseed.flux2-klein-universal10ref.bindings.json
```

The model receives each user-entered reference role in its prompt. It is a
generative visual reference, not a graphic-design compositor: add a source
transparent logo after generation when every pixel of a brand mark must match.
