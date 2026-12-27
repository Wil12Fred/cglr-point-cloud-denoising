# C-GLR: 3D point cloud denoising with a graph Laplacian regularizer

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue.svg)

A C++17 implementation of **C-GLR**, the method proposed in the bachelor's thesis
[*Reducción de ruido de una nube de puntos densa 3D, basado en el regularizador de grafo laplaciano y
preservando las características de forma fina*](https://hdl.handle.net/20.500.12590/17123)
(Wilber E. Cutire Sivincha, Universidad Católica San Pablo, 2022), together with the methods it is compared with.
It depends only on Eigen: the k-d tree, the normals, the solvers and the metric learning are part of the code.

![Surfaces reconstructed from the Bunny clouds](results/figures/bunny.png)

*Screened Poisson surfaces of the clean, noisy (σ = 0.02) and denoised clouds.*

## Method

A scanned cloud `P` is the true surface `Y` plus noise. Neighbouring patches of a surface look alike, so similar
points are joined in a graph, and the filter looks for the `Y` that stays close to `P` and varies little along the
strong edges:

```
min over Y, M   ||Y - P||²_F  +  γ · tr( (TY - C)ᵀ L(M) (TY - C) )
```

`T` selects the points of each patch, `C` holds the patch centres and `L(M)` is the graph Laplacian. The weight of an
edge is `exp(-gᵀ M g)`, where `g` is the difference between the features of its two points and `M` is a learned metric.

Each iteration:

1. estimates the normals and the next position of every point;
2. samples the patch centres, builds the patches and joins each one to its nearest patches;
3. learns `M` by proximal gradient, alternating its diagonal and its rows;
4. solves `(γ Tᵀ L T + I) Y = Yᵢ + γ Tᵀ L C` by conjugate gradient, where `Yᵢ` is the current cloud;
5. updates the stability of every point, and stops when the mean stability reaches the threshold.

The baseline, FGL-GLR, uses 6 features per point (position and normal) and a fixed number of iterations. C-GLR adds the
displacement of the point and the change of its normal (12 features), and the stability that defines when to stop.

## Build

Requires a C++17 compiler, CMake 3.16 or later and Eigen 3 (`libeigen3-dev` on Debian and Ubuntu, `eigen` on Arch).
OpenMP is used when available.

```sh
cmake -S . -B build
cmake --build build -j
ctest --test-dir build
```

## Usage

```sh
build/add_noise model.ply 0.02 clean.xyz noisy.xyz                      # Gaussian noise
build/denoise noisy.xyz out.xyz                                         # C-GLR
build/denoise noisy.xyz out.xyz --method fgl                            # FGL-GLR
build/denoise noisy.xyz out.xyz --clean clean.xyz                       # also reports the error
```

Clouds are read from `.xyz`, `.obj` and binary `.ply` files. Run `build/denoise` without arguments to list every option.

### Default parameters

| Parameter | Option | Default |
|---|---|---|
| Noise added by `add_noise` | `SIGMA` | Gaussian, standard deviation `SIGMA · diagonal / 10`; for σ = 0.02, 0.2 % of the diagonal |
| Neighbours per patch, `K` | `--k` | 10 (Bunny 12, Daratech 15) |
| Neighbouring patches, `ε` | `--eps` | 4 |
| Patch centres | | half of the points, by uniform sampling |
| Normals | `--normals` | PCA with 32 neighbours |
| Bound of the trace of `M` | `--trace` | 6 |
| Margin over the Gershgorin radius | `--margin` | 0.1 |
| Weight of the regularizer, `γ` | `--gamma` | `0.2^i · (e - 1)^(1 - i)` in iteration `i` |
| Initial influence, `PS` | `--ps` | 2 |
| Constant of the predicted displacement, `ψ` | `--psi` | 1 |
| Mean stability to stop | `--threshold` | 0.35 |
| Iterations | `--iterations` | C-GLR: until stable, 20 at most; FGL-GLR: 3 |
| Working scale | `--diagonal` | the cloud is scaled to a diagonal of 100 while it is filtered |

### Extensions

Two options are not part of the thesis and are off by default:

- `--matching plane` joins the points of two patches by their positions projected on a plane, as in
  [Zeng et al.](https://arxiv.org/abs/1803.07252)
- `--centers joint` solves the patch centres together with the points.

## Results

Mean distance to the closest point between the result and the clean cloud (lower is better). Full clouds at a diagonal
of 100, one noise sample per case, default parameters.

| Model | σ | Noisy | AWLOP | BGA-TV | FGL-GLR | C-GLR |
|---|---|---|---|---|---|---|
| Anchor | 0.02 | 0.1728 | **0.1604** | 0.1710 | 0.1622 | 0.1618 |
| Bunny | 0.02 | 0.2050 | **0.1650** | 0.1978 | 0.1919 | 0.1911 |
| Daratech | 0.02 | 0.1552 | **0.1370** | 0.1539 | 0.1433 | 0.1430 |
| Dancing Children | 0.02 | 0.1504 | 0.1524 | 0.1486 | 0.1410 | **0.1408** |
| Gargoyle | 0.02 | 0.1498 | 0.1525 | 0.1491 | 0.1405 | **0.1402** |
| Quasimoto | 0.02 | 0.1502 | 0.1449 | 0.1489 | 0.1409 | **0.1406** |
| Anchor | 0.04 | 0.2581 | 0.2729 | 0.2571 | 0.2472 | **0.2465** |
| Bunny | 0.04 | 0.3004 | 0.2914 | 0.2969 | 0.2905 | **0.2893** |
| Daratech | 0.04 | 0.2368 | 0.2534 | 0.2393 | 0.2265 | **0.2261** |
| Dancing Children | 0.04 | 0.2360 | 0.2495 | 0.2367 | 0.2265 | **0.2260** |
| Gargoyle | 0.04 | 0.2344 | 0.2474 | 0.2352 | 0.2252 | **0.2248** |
| Quasimoto | 0.04 | 0.2363 | 0.2546 | 0.2364 | 0.2264 | **0.2260** |

The same with 50,000 points taken from each cloud, mean of five noise samples:

| Model | σ | Noisy | AWLOP | BGA-TV | FGL-GLR | C-GLR |
|---|---|---|---|---|---|---|
| Anchor | 0.02 | 0.2463 | **0.2118** | 0.2323 | 0.2309 | 0.2297 |
| Bunny | 0.02 | 0.2292 | **0.1949** | 0.2200 | 0.2154 | 0.2145 |
| Daratech | 0.02 | 0.2205 | **0.1856** | 0.2127 | 0.2083 | 0.2077 |
| Dancing Children | 0.02 | 0.2414 | **0.2050** | 0.2293 | 0.2277 | 0.2267 |
| Gargoyle | 0.02 | 0.2422 | **0.2093** | 0.2305 | 0.2303 | 0.2294 |
| Quasimoto | 0.02 | 0.2282 | **0.1840** | 0.2168 | 0.2145 | 0.2136 |
| Anchor | 0.04 | 0.3636 | **0.3214** | 0.3559 | 0.3572 | 0.3558 |
| Bunny | 0.04 | 0.3382 | **0.2891** | 0.3337 | 0.3300 | 0.3285 |
| Daratech | 0.04 | 0.3193 | **0.2870** | 0.3203 | 0.3088 | 0.3078 |
| Dancing Children | 0.04 | 0.3585 | **0.3165** | 0.3522 | 0.3522 | 0.3509 |
| Gargoyle | 0.04 | 0.3597 | **0.3205** | 0.3539 | 0.3533 | 0.3520 |
| Quasimoto | 0.04 | 0.3368 | **0.2855** | 0.3320 | 0.3295 | 0.3283 |

C-GLR improves on its baseline, FGL-GLR, in every case, by less than 1 %. On the full clouds C-GLR has the smallest
distance in 9 of the 12 cases. On the smaller clouds AWLOP has it in all of them: the size of its neighbourhoods
follows the spacing of the points, so they shrink on dense clouds while the noise does not.

Complete tables, with the angle between normals, the point-to-point distance and the SNR:
[full clouds](results/full.md) and [50,000 points with five noise samples](results/50k.md). With `--centers joint`:
[full clouds](results/full-joint.md) and [50,000 points](results/50k-joint.md). Those of AWLOP and BGA-TV are in their
branches.

These values come from this implementation and are not a reproduction of the tables in the thesis, which does not
specify the unit of the noise or every parameter.

### Reproduce

The six models are not redistributed here. With them in a folder:

```sh
python3 scripts/experiments.py MODELS_DIR results/full.csv --points 0 --seeds 1
python3 scripts/experiments.py MODELS_DIR results/50k.csv --points 50000 --seeds 5
uv run scripts/reconstruct.py OUT.png --view RX RY RZ "Clean=clean.xyz" "Noisy=noisy.xyz" "C-GLR=out.xyz"
```

## BGA-TV (this branch)

[Dinesh et al. 2018](https://arxiv.org/abs/1804.10831), in `src/bga_tv`. The graph of nearest neighbours is approximated by a
bipartite one, so that the normal of each point is a linear function of its position given two points of the other side. The
total variation of the normals is then minimized by ADMM, one side at a time.

```sh
build/denoise_bga_tv noisy.xyz out.xyz --clean clean.xyz
python3 scripts/experiments.py MODELS_DIR results/bga-tv-full.csv --points 0 --seeds 1 --methods BGA-TV
```

| Parameter | Option | Default | Source |
|---|---|---|---|
| Neighbours, `k` | `--k` | 8 | paper |
| Width of the weights, `σ_p` | `--sigma-p` | 1.5 | paper |
| ADMM penalty, `ρ` | `--rho` | 5 | paper |
| Total variation, `γ` | `--gamma` | 0.05 | paper, for its lower noise level |
| Passes over both sides | `--iterations` | 5 | chosen here |

Two details differ from the paper. The Kullback-Leibler divergence that assigns a side to each point is computed on the point
and its neighbours, not on the whole graph. The inner proximal iterations are replaced by their limit, which has a closed
form. With the noise and parameters of the paper (σ = 0.1) and 10,000 points, the distance on Anchor falls by about 4 %; the
paper reports 19 %, without giving the number of points. Results: [full clouds](results/bga-tv-full.md),
[50,000 points](results/bga-tv-50k.md).

## Compared methods

| Method | Reference | Branch |
|---|---|---|
| C-GLR | Cutire Sivincha 2022 | `main` |
| FGL-GLR | [Hu et al. 2019](https://arxiv.org/abs/1907.09138) | `main` |
| AWLOP | [Huang et al. 2013](https://doi.org/10.1145/2421636.2421645) | [`method/awlop`](../../tree/method/awlop) |
| BGA-TV | [Dinesh et al. 2018](https://arxiv.org/abs/1804.10831) | [`method/bga-tv`](../../tree/method/bga-tv) |

Each branch is `main` plus one method, written from its paper and measured with the same clouds and noise.

## Layout

| Path | Contents |
|---|---|
| `src/cloud`, `src/kdtree`, `src/normals` | reading clouds, noise, neighbours and normals |
| `src/patches`, `src/graph` | patches, edges, weights and Laplacian |
| `src/metric`, `src/solver`, `src/stability` | metric learning, linear system and stopping rule |
| `src/metrics` | error measures |
| `src/denoise.cpp` | the filter; the other programs in `src/` run single stages |
| `tests/` | one test program per module |
| `scripts/`, `results/` | experiments, surfaces and their output |

## References

- W. E. Cutire Sivincha. *Reducción de ruido de una nube de puntos densa 3D, basado en el regularizador de grafo
  laplaciano y preservando las características de forma fina*. Universidad Católica San Pablo, 2022.
  [hdl.handle.net/20.500.12590/17123](https://hdl.handle.net/20.500.12590/17123)
- W. Hu, X. Gao, G. Cheung, Z. Guo. *Feature Graph Learning for 3D Point Cloud Denoising*. 2019.
  [arXiv:1907.09138](https://arxiv.org/abs/1907.09138)
- J. Zeng, G. Cheung, M. Ng, J. Pang, C. Yang. *3D Point Cloud Denoising using Graph Laplacian Regularization of a Low
  Dimensional Manifold Model*. 2018. [arXiv:1803.07252](https://arxiv.org/abs/1803.07252)
- H. Huang, S. Wu, M. Gong, D. Cohen-Or, U. Ascher, H. Zhang. *Edge-Aware Point Set Resampling*. ACM Transactions on
  Graphics 32(1), 2013. [doi:10.1145/2421636.2421645](https://doi.org/10.1145/2421636.2421645)
- C. Dinesh, G. Cheung, I. V. Bajić, C. Yang. *Fast 3D Point Cloud Denoising via Bipartite Graph Approximation & Total
  Variation*. 2018. [arXiv:1804.10831](https://arxiv.org/abs/1804.10831)

## License

[MIT](LICENSE)
