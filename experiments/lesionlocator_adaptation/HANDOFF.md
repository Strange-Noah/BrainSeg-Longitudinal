# LesionLocator BMETS input adaptation

- [N1 training intensity transfer](N1.md)
- [N2 validation intensity fidelity](N2.md)
- [S1 published-CT spatial reference](S1.md)
- [S2 Train selection and independent validation](S2.md)
- [S3 coordinates and CPU acceptance](S3.md)
- [Frozen parameters and artifact hashes](FREEZE.json)
- [Combined inference adapter](geometry_contract.py)

The combined plans object is identified by SHA-256 `70be3284157a1122dd8c49b33ad1f852a970a2b6888f400b16b34b487d75fa93` in private R2. Its bytes, the official fold-0 checkpoint and dataset definition are required by the adapter. The linked CPU evidence covers preprocessing, geometry and execution invariants. Model performance requires a separately authorized inference experiment. This campaign used CPU only.

[Train selection](https://github.com/Strange-Noah/BrainTumour-CNNViT-Segmentation/actions/runs/46292774918) · [Validation](https://github.com/Strange-Noah/BrainTumour-CNNViT-Segmentation/actions/runs/46304810204) · [Acceptance](https://github.com/Strange-Noah/BrainTumour-CNNViT-Segmentation/actions/runs/46305061533)
