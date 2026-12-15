# MetSeg longitudinal review

This workstream contains a browser viewer, a private NIfTI packer, and a separate inference runner for Kaile's frozen three-view model. The CPU Space never receives files chosen inside the viewer and never holds weights. Keep the outputs of pack.py and worker.py private, even when identifiers and the original header have been removed. Only show cases approved for the audience. Do not use the sealed test partition.

## Offline and Hugging Face build

From this directory, download the exact template linked in [web/ATLAS.txt](web/ATLAS.txt) using GitHub's raw-file download. The builder checks its SHA-256. Do not add the volume or generated folder to the team repository.

    python build.py /path/to/mni_icbm152_t1_tal_nlin_sym_09a_converted.nii.gz space

Open space/MetSeg_Review.html directly in a recent browser supporting DecompressionStream. No network is needed. For an isolated CPU Gradio Space, use only the four files generated under space/ at its repository root. Never add weights, derived studies, private workspaces, credentials or cache directories. This build does not deploy or modify the original Space. To smoke-test that wrapper locally with Gradio 6.1.0, run python space/app.py. Verify the iframe on the target Gradio release before presenting. The online preview uses the same browser code with the atlas served as a static asset. It does not test the Gradio wrapper.

### Rehearsal

1. Show the synthetic reference pair, scroll across slices or click a voxel. The template stays fixed and only simulated masks change.
2. Click lesion 02. Show a growing lesion despite the decline in aggregate volume. Switch to Follow-up 2, select 04 and compare the same plane on the earlier visit.
3. Switch to 3D and drag. This is a projected volume with depth-independent masks. Return to the axial view to inspect precise locations. The reset control resets the view of the selected pair.
4. To compare a real prediction with GT, import a privately prepared .mscase file via Open study. Select GT + MetSeg. GT is teal, prediction is orange, and intersections are pale yellow. Dice is full-grid binary Dice. Empty/empty is undefined. The row list remains GT-based. Local files have independent coordinates and 26-connected component IDs within each visit. No real cross-visit correspondence is inferred.

## Private case preparation

Install NumPy and SimpleITK. Make a private manifest like this, using two or three consecutive visits of a single authorized non-test subject. Paths are relative to the manifest. Check subject identity, actual intervals, modality order, membership, and the source mask mapping from the original manifest before use. This packer cannot verify these from stripped NIfTI files alone.

~~~json
[
  {"day":0, "t1c":"v0/t1c.nii.gz", "gt":"v0/seg.nii.gz"},
  {"day":42,"t1c":"v1/t1c.nii.gz", "gt":"v1/seg.nii.gz"}
]
~~~

    python pack.py /private/visits.json /private/review.mscase

Use original integer labels 0–4. Only label 3 is included. For already computed masks, add "prediction" with a verified binary MetSeg NIfTI path on every visit. The viewer cannot authenticate user-supplied provenance. The packaged image is an 8-bit display window of T1c with binary masks and millimetre spacing. The original image is untouched. Grid validation checks shape, direction, origin, and spacing against each visit's reference. Only axis-aligned NIfTI-1 in mm with a defined transform is supported. RAS display uses axis permutation and flips without resampling. Oversized or oblique studies require a separately validated display workflow. Maximum 50 Mi voxels per visit and 420 MiB uncompressed overall. Memory usage can exceed file size.

## Private inference path

Use [Kaile's reproduction workspace](https://github.com/Strange-Noah/BrainSeg-Longitudinal/blob/1803705483c6ca4654c422dcce3935adfc2388c9/experiments/met_seg/REPRODUCE.md) built at 1803705483c6ca4654c422dcce3935adfc2388c9 in a trusted private environment. Add SimpleITK to that environment. The setup kit needs all five private files. Inference uses four trained members, grouped into three views. The upstream checkout stays outside this package. The runner checks tracked source/config file fingerprints, upstream HEAD and patch presence, and SHA-256 of each inference checkpoint. Use a clean workspace. The check does not exclude arbitrary extra files.

Add "t1", "t2" and "flair" paths to each manifest row. Begin with the actual first visit, then the immediately following visit(s). The worker receives the preceding T1c for follow-ups. It receives no label path. Do not pass an existing prediction. Use a single authorized GPU supporting native bfloat16 or explicitly select cpu. The original worker is not a T4-compatible GPU worker. No silent fallback is accepted.

    python worker.py --workspace /private/ws --device cuda

This checks runtime and assets only. Once authorized, append the following flags to execute. Use a new output path and a persistent private cache.

    --run --manifest /private/visits.json --cache /private/cache --out /private/model.mscase

Inference is sequential by visit and view. Each successful view gets a checksum receipt. Repeating the same run reuses matching views, verifies checksums and recomputes the fused mask. If an external kill leaves active.lock, first verify that the recorded process and job have ended on the worker host. Keep the cache private. Do not use the result for presentation until an authorized reference comparison confirms output shape, class values, mask identity or explained differences, and wall time. No GPU runtime or performance is claimed by this release.

## Tests

From this directory, with Python 3.12, NumPy, SimpleITK, SciPy and Node.js 18+:

    python -m unittest test_review -v

Test data include labels 1, 2 and 4, a shifted grid, anisotropic spacing, an empty study, a synthetic prediction and an interrupted mock member process. The mocked subprocess tests orchestration, fusion, cache and corruption rejection, not network inference. No other project branch or GitHub workflow is needed.
