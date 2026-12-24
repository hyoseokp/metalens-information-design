# Published designs

Three width maps from the paper, all on the same SiN platform:

| file | description |
|---|---|
| `hyperbolic_reference.pt` | 600 nm hyperbolic phase, projected onto the feasible set |
| `information_design.pt` | target-information optimized (v5d production, seed 20260805, after the five-step full-field refinement) |
| `mtf_volume_control.pt` | broadband MTF-volume proxy (v5d production, seed 20260805, after the five-step full-field refinement) |

All three share the same material, height, pitch, width bounds and field
quadrature. The only difference is the objective used to optimize the width map.

## Earlier maps

`earlier/hyperbolic_reference.pt` and `earlier/information_design.pt` are from an
earlier stage of the project. They are not the designs of Table 1. They are kept
because the colour matrices of the manuscript imaging tables and the raw frames
of its Kodak table were computed with them. `image.py` reads them for
`--calibration manuscript` and `--raw-maps earlier`.
