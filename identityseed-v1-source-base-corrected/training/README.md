# Future IdentitySeed adapter training

IdentitySeed v1 is a working multi-reference generation and selection system.
It is **not** a foundation model trained from scratch like Seedream. The next
real model step is a fine-tuned identity adapter on an open base model.

The iPhone app can now create this layout automatically through **Датасет
LoRA** when `IDENTITY_DATASET_WORKFLOW_PATH` is configured. Each completed run
is saved under `backend/data/datasets/<dataset-id>/`; review `targets/` and
remove failures before building the manifest.

## Dataset contract

Each training identity needs exactly five stable references and one or more
target images. Put licensed, consented data into this layout:

```text
dataset/
  identity_001/
    references/
      front.jpg
      three_quarter_left.jpg
      three_quarter_right.jpg
      left_profile.jpg
      right_profile.jpg
    targets/
      0001.jpg
      0002.jpg
    captions.json                 # optional
```

`captions.json` is a simple filename-to-prompt map:

```json
{
  "0001.jpg": "cinematic studio portrait, dark jacket",
  "0002.jpg": "outdoor portrait at sunset, casual outfit"
}
```

Create the trainer-neutral manifest with:

```bash
cd backend
python ../training/build_identity_manifest.py --dataset ../dataset --output ../dataset/identityseed.jsonl
```

For datasets created by the app, the equivalent is:

```bash
cd backend
python ../training/build_identity_manifest.py --dataset data/datasets --output data/datasets/identityseed.jsonl
```

The script refuses incomplete identities instead of silently training on a
single frontal picture.

## What to collect before training

- For one private character LoRA: usually 15–30 clean, varied photos are a
  better start than only five photos.
- For a reusable multi-reference adapter: collect many identities, each with
  five references and multiple different target scenes. Use only images you
  own or have permission to use.
- Keep natural skin texture, age, and facial asymmetry in targets. Avoid filters
  and aggressive beauty retouching; otherwise the adapter learns to erase them.

The manifest is intentionally independent of a specific trainer. Once a
reliable FLUX.2 Klein 4B fine-tuning path is selected for your PC or cloud GPU,
it becomes the input for that adapter training run.
