# Supplementary plots

| Script | Content | Study |
|---|---|---|
| [optimizer_starts.py](optimizer_starts.py) | Two-pole optimization from other initial designs and with other step sizes (Section VII-B) | [12](../../sim/twopole_square/README.md) |
| [single_pole_meshes.py](single_pole_meshes.py) | Single-pole optimum on three meshes (Sections VII-A and VIII-B) | [10](../../sim/single_pole/README.md) |
| [ad_and_differences.py](ad_and_differences.py) | Forward-mode AD and Richardson differences in double precision | [21](../../sim/n13_ad_differences/README.md) |

The scripts read `data/supplementary/` and write PDF and PNG files to `figures/out/`. Run them from the repository root, for example

```sh
python figures/supplementary/optimizer_starts.py
```
