# Response figures

From the companion root use the plotting environment and run

```sh
python figures/letter/r1.py
python figures/letter/r3.py
python figures/letter/r4.py
```

These scripts read `data/letter/` and write PDF and PNG files in `figures/out/`.
Studies 12, 10 and 21 generate the respective numerical inputs. Use CPU plotting with NumPy, Matplotlib,
SciencePlots and SciPy. Allow 4 GiB for rendering as a planning estimate.
