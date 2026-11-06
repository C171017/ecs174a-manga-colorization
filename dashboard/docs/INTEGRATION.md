# Manga Lab data integration · contract v1

This private Site is the persistent project record. No training source is connected yet. Browser reload/focus and Refresh fetch saved data; there is no background source polling. Import is manual until an authorized producer calls the API. A data timestamp is distinct from the time the dashboard was checked.

## Storage and immutability

D1 stores architecture configurations and run snapshots; R2 stores result images. These survive browser resets and deploys. IDs are supplied by the producer, stable and unique (letters, digits, dot, underscore, hyphen; up to 100 characters). SHA-256 digests of normalized payloads are saved server-side. Reimporting identical content is safe. Changing existing content under the same ID is rejected. Architecture changes need a new ID; run updates need a new snapshot ID. One runId cannot change architecture. There are no deletion endpoints. Current version is a separate mutable pointer. Back up all records with Version history → Export all. The export contains asset URLs, not image bytes; retain original images and checkpoints in your source archive.

## Import

POST /api/import, Content-Type: application/json, maximum 8 MB.

```
{
  "schemaVersion": 1,
  "architectures": [],
  "runs": [],
  "currentVersionId": "cnn-3-v1"
}
```

The architecture and run lists may be omitted. Only include currentVersionId when changing the current-version pointer. Import is an atomic batch: invalid references or conflicting immutable records reject the bundle. A concurrent conflicting insert can fail; retry the same bundle safely. Unknown fields are rejected so misspelled measurements cannot silently disappear.

Architecture fields:
- Required: id, name, createdAt (ISO UTC), status (proposed or implemented), description, nodes, edges.
- Optional/null: loss, receptiveField, source (code/revision/reference), parentId, coreML (conversion/device check notes).
- Each node: id, label, type, shape [height,width,channels]. Dimensions may be positive integers or symbolic strings; channels must be a positive integer. Types: input, conv, relu, output, pool, upsample, concat, add, other.
- Optional node fields: kernel, stride, padding, inChannels, bias (boolean or null), parameters (explicit count), description, position [schematic X,Y].
- Edges: {from,to,kind:"flow"|"skip"}. Every endpoint must exist and the graph must be acyclic. Generic encoder/decoder/skip graphs are supported. Geometry is schematic, not a measured activation map and not physically proportional to tensor dimensions; shape labels are authoritative. Node position controls layout only.
- Declared shapes/parameter counts remain producer assertions; the dashboard does not execute models or prove their equivalence. Validate exported architecture against actual model code before recording an implemented version.

Run snapshot fields:
- Required: id (unique snapshot ID), runId (stable across training), architectureId, createdAt (ISO UTC), status (proposed, running, completed, failed).
- Optional previousSnapshotId links an earlier immutable snapshot of the same run and architecture.
- datasetVersion, splitVersion, seed, imageSize, cropSize, hardware, durationSeconds, checkpoint, source, coreML, notes: use null/omit for unknown values. Preserve versioned dataset and split manifests outside this Site and reference them here.
- hyperparameters: flat map of strings, finite numbers, booleans or null, e.g. optimizer and learningRate. Do not fill unselected settings with guesses.
- cost: {amount: nonnegative number, currency: ISO-style 3-letter code, basis:"measured"|"estimated"}, or null.
- history: [{step: number, train: number|null, validation: number|null}], strictly increasing steps; each snapshot should contain the complete curve to date. Record the loss definition in the linked architecture. For this baseline it is pixelwise MSE.
- metrics: [{name,value,definition,split,datasetVersion,checkpoint}], split is train/validation/test. Define normalization/range, aggregation, evaluation subset and metric procedure in definition. Record only measured results. PSNR/SSIM need a data range; no generic classification accuracy.
- samples: [{id,input,prediction,target,datasetVersion,split,checkpoint,notes?}], image URLs are https or /api/assets?key=<sha256>. Each trio must be spatially aligned. They should match the referenced checkpoint and dataset; this is the producer's responsibility.
- Completed runs must have datasetVersion, splitVersion and checkpoint.

Use Import experiment → Run template for an empty run payload. Architecture downloads include the exact selected version. New version clones the selected version into an editable JSON configuration with a new ID. It saves a proposal and does not train a model.

## Images

POST /api/assets with the raw PNG/JPEG/WebP body (up to 10 MB). Returns {url,sha256}. Storage keys are content hashes. GET the returned relative URL through the same private Site. Checkpoints should be referenced using a stable repository/object-storage URL or artifact ID; uploading model weights is not implemented.

## Authenticated producer

The Site is owner-private. Browser imports use the existing ChatGPT session. A non-browser producer requires the Site service-access bearer credential, obtained through supported Sites connection tooling. Send it only to this exact Site as OAI-Sites-Authorization: Bearer <token>. Never embed it in browser code, JSON, Git, logs or command-line arguments. The local scripts/import_experiment.py reads it from MANGA_LAB_TOKEN and refuses non-HTTPS or cross-host requests. MANGA_LAB_URL can point only at this Site or localhost for development.

```
python3 scripts/import_experiment.py --bundle /path/to/experiment.json
```

The script uploads local sample-image paths before importing, replacing them with asset URLs. New files already uploaded will remain as content-addressed assets if the final import is rejected; no experiment record is partially written. Invoke after a training checkpoint/log export; there is no recurring task. It prints the saved time or exits on an error. Training scripts and data preparation are not connected yet.

## Baseline and provenance

cnn-3-v1 is a proposed learning baseline from the project brief of 2026-11-01: H×W×1 → padded 3×3 Conv 1→16 → ReLU → padded 3×3 Conv 16→16 → ReLU → padded 3×3 Conv 16→3 → H×W×3. Stride 1 throughout; 7×7 receptive field. 2,880 kernel weights; total is 2,915 if biases are enabled on all three convolutions, but bias is currently unset. No trained checkpoint, real loss, measured performance, dataset inventory or Core ML conversion has been claimed. MobileNet/U-Net is a future comparison, not this baseline.

Split by title/chapter before cropping and detect duplicates before assignment. Keep grayscale and RGB target aligned through all resizing/padding/crops. Record synthetic grayscale versus real ink/screentone evaluation separately.


## Fixed checkpoint preview metadata

Samples may optionally include `preview: true` and a `provenance` object with `sourcePairId`, nonnegative `step`, `splitVersion`, SHA256 `candidateDigest`, integer `selectionSeed`, and `imageSha256` (`input`, `prediction`, `target`). A fixed preview must belong to validation or final test and match the run snapshot's dataset, split version, and checkpoint. Existing v1 samples without these optional fields remain valid.

The preview logger replaces only the latest complete preview set, retaining ordinary samples; previously exported snapshots remain immutable. This keeps six fixed examples from accumulating beyond the 100-sample limit. The Results gallery preserves the selected source pair across refreshed checkpoints. The browser checks saved records every 15 seconds while visible; publishing/import timing is separate.
