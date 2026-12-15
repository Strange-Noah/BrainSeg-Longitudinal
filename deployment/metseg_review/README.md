# MetSeg longitudinal review

This workstream contains a browser viewer, a private NIfTI packer, and a separate inference runner for Kaile's frozen three-view model. The CPU Space never receives files chosen inside the viewer and never holds weights. Keep the outputs of pack.py and worker.py private, even when identifiers and the original header have been removed. Only show cases approved for the audience. Do not use the sealed test partition.

## Offline and Hugging Face build

Use Python 3.12 with Pillow (WebP enabled) and Node.js 18+. From this directory, download the exact template linked in [web/ATLAS.txt](web/ATLAS.txt) using GitHub's raw-file download. The builder checks its SHA-256. Do not add the volume or generated folder to the team repository.

    python build.py /path/to/mni_icbm152_t1_tal_nlin_sym_09a_converted.nii.gz space

Open space/MetSeg_Review.html directly in a recent browser supporting DecompressionStream. No network is needed. For an isolated CPU Gradio Space, use only the four files generated under space/ at its repository root. Never add weights, derived studies, private workspaces, credentials or cache directories. This build does not deploy or modify the original Space. To smoke-test that wrapper locally with Gradio 6.1.0, run python space/app.py. Verify the iframe on the target Gradio release before presenting. The online preview uses the same browser code with the atlas served as a static asset. It does not test the Gradio wrapper.

### Rehearsal

1. Choose one of three illustrative five-visit time courses on the same atlas. These are simulated masks, not model outputs. D0 opens D0 and D42. Each later selection opens its immediate predecessor and the chosen visit.
2. In Mixed response, select lesion 01 and enable Detail to center the two views on a shrinking lesion. Then jump to D84 and select lesion 04. The violet volume on the left shows the later mask in the earlier scan. Toggle 3D Ghost to inspect the earlier mask alone. In 2D the corresponding violet contour stays on the earlier sections. In the combined GT + MetSeg mode the ghost uses both later masks as one layer. The Ghost slider controls only its 3D opacity.
3. Rotate by dragging either volume or click Rotate. Brain controls the gray anatomy and Mask controls the primary segmentation. The blue, green and gold frames and guide lines follow the sagittal, coronal and axial sections. Click any section to recenter or scroll it to change depth. The slider operates on the most recently active plane.
4. Inspired by the summer Plotly volume viewer, the offline renderer integrates eight MRI intensity bands in physical RAS space. The gray volume is shown separately from the depth-ordered composite of both visits' masks. The brain layer is translucent context, so it does not occlude lesions. Volumetric rendering interpolates display values only. Use sections to inspect boundaries. The gray atlas and default simulated masks use a precomputed 180-angle turntable. The default overlay stores lossless sparse frames calculated by the same 3D ray integrator. Other mask opacities, arbitrary pitch and local files use on-demand rendering. Test Study details → Check playback on the presenting machine. Frame callbacks are a proxy for display refresh. Drawing time excludes compositing.
5. Load cases accepts up to three approved private .mscase files. Switch between them in the case menu. GT is teal and prediction is orange. Pale yellow shows intersections on slices. Full-grid binary Dice is undefined for two empty masks. GT component IDs in real studies are local to each visit and no automatic lesion pairing is assumed.

## Private case preparation

Install NumPy and SimpleITK. Make a private manifest like this, using two to eight consecutive visits of a single authorized non-test subject. Paths are relative to the manifest. Check subject identity, actual intervals, modality order, membership, and the source mask mapping from the original manifest before use. This packer cannot verify these from stripped NIfTI files alone.

~~~json
[
  {"day":0, "t1c":"v0/t1c.nii.gz", "gt":"v0/seg.nii.gz"},
  {"day":42,"t1c":"v1/t1c.nii.gz", "gt":"v1/seg.nii.gz"}
]
~~~

    python pack.py /private/visits.json /private/review.mscase

If all visits have already been registered, resampled to a shared display grid and independently checked, add --registered to pack.py. This flag records an operator attestation and checks matching grid geometry. The flag never registers images. Registration alone does not establish lesion identities. Keep native-space metrics separate from display-grid statistics. Never feed the resampled display studies to the model in place of the original inputs. For a native worker result, use the cached et.nii.gz files as sources for the independently registered display copies.

For a single private offline presentation, after confirming audience approval, include two or three prepared studies via

    python private_show.py space/MetSeg_Review.html /private/show.html /private/a.mscase /private/b.mscase

Keep the resulting HTML private and outside all repositories, online viewers and HF builds. It contains the complete study data in recoverable form. Prefer Load cases if combined compressed inputs exceed 150 MiB. Check every study before presenting. The case menu loads one at a time.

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
    node test_volume.cjs

Test data include labels 1, 2 and 4, a shifted grid, anisotropic spacing, an empty study, a synthetic prediction and an interrupted mock member process. The mocked subprocess tests orchestration, fusion, cache and corruption rejection, not network inference. No other project branch or GitHub workflow is needed.
