# Synthetic Shapes generation performance study

[English](shapes_generation.md) | [日本語](shapes_generation_ja.md)


## Cause

The main source of performance variation is the runtime difference between shape types. `draw_multiple_polygons` takes about 100 ms per image, around 167 times longer than line drawing. It checks intersections for up to 30 polygons and generates 3,000 background blobs for each accepted polygon. Ordinary shapes take about 5.7 ms per image and heavy shapes about 106 ms. In full serial generation, ordinary-shape sections reach about 175 images/s, while heavy-shape sections reach about 9.5 images/s. Since samples are grouped by shape type, transitions between types create visible steps in throughput.

Progress reporting does not explain the large slowdown. On a 708-image benchmark preserving formal proportions, the old serial loop ran at 47.1 images/s. An initial comparison found progress enabled about 9.5% slower, so detailed strings were changed to be assembled only when the reporting interval is reached. The median of three post-change measurements was 49.7 images/s with progress disabled and 48.7 with it enabled, a difference of about 2%. This cannot explain the roughly 18-fold difference between shape sections.

Serial generation of all 70,620 images took 24 min 05 s; generation with 8 workers took 4 min 43 s, a 5.11× speedup. The full manifest was 49.6 MB; building split lists and atomic saving took 0.705 s. Both runs passed full manifest validation, which took about 5 s.

The 4 min 43 s full-run measurement was made before per-sample progress details were reduced. Sample generation and saving did not change; after the progress change, the reduced benchmark was measured three times per condition.

## Comparison by worker count

Measurements used Python 3.12.7, NumPy 2.1.3, and OpenCV 4.13.0 on a 12-logical-CPU host. Each formal-recipe split and shape count was reduced to about 1%, with at least one image for each split/shape, for 708 images total. PNG/NPZ generation and hashing are included. CPU use is total process-tree CPU time expressed as logical CPUs used. Memory is the maximum sampled sum of parent and worker RSS.

| Workers | Throughput | Speedup | CPU use | Share of 12 CPUs | Peak memory |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 48.8 images/s | 1.00× | 1.66 CPU | 13.8% | 402 MiB |
| 2 | 76.7 images/s | 1.57× | 2.24 CPU | 18.6% | 1,243 MiB |
| 4 | 127.0 images/s | 2.60× | 4.27 CPU | 35.6% | 2,037 MiB |
| 8 | 157.1 images/s | 3.22× | 8.09 CPU | 67.4% | 3,665 MiB |
| 12 | 146.0 images/s | 2.99× | 11.38 CPU | 94.8% | 5,294 MiB |

Eight workers were fastest. Twelve were about 6.6% slower than eight and used about 1.6 GiB more memory. On a 12-CPU system, automatic configuration uses 8 workers, leaving one CPU idle and capping the count at 8.

## Full-run reproducibility

For each of 70,620 samples generated serially and with 8 workers, all 70,620 PNG and 70,620 NPZ byte streams matched. Extracted NPZ teacher-coordinate arrays and XY order were also compared for every sample and matched. Filenames, sample order, seeds, splits, and manifests matched; only `created_at_utc` was excluded from manifest comparison. Full manifest verification succeeded on both datasets.

After the full comparison, the only change was to assemble parent-process progress details at reporting intervals. Sample generation, saving, order, and manifest construction were untouched. Fixture tests also pass byte-for-byte comparisons between serial and parallel output after this change.

## Time by processing stage

Values are average time per image over 20 samples for each shape. PNG/NPZ encode and save were measured separately in memory and on disk; normal generation still uses the existing `cv2.imwrite` and `np.savez_compressed` paths.

| Operation | Ordinary shape | `draw_multiple_polygons` |
| --- | ---: | ---: |
| Background generation | 3.5–3.8 ms | 3.5 ms |
| Shape generation and drawing | 0.5–1.7 ms | 100.1 ms |
| Gaussian blur and image resize | 0.6–0.9 ms | 1.0 ms |
| Teacher-coordinate transform and statistics | 0.05–0.16 ms | 0.17 ms |
| PNG encode | 0.17–0.21 ms | 0.22 ms |
| PNG save | 0.05–0.06 ms | 0.10 ms |
| NPZ compression | 0.12–0.14 ms | 0.18 ms |
| NPZ save | 0.04 ms | 0.04 ms |
| Image and label SHA-256 | 0.04 ms | 0.06 ms |

PNG/NPZ encoding, saving, and hashing are more than an order of magnitude faster than drawing the heavy shape, so I/O is not the main cause. After reducing progress-string work, the difference with progress on or off was about 2%. CPU time in the shape-generation algorithm dominates the slow sections. The algorithm itself was not changed.

Creating and saving a profiling manifest with 180 entries took 7.0 ms. Hash validation for 708 reduced-benchmark PNG/NPZ samples took about 20–30 ms. Neither is a major part of generation time.

## Rerun measurements

```bash
python tests/benchmark_shapes_generation.py \
  --workers 1 2 4 8 12 --fraction 0.01 --profile-repeats 20

python tests/benchmark_shapes_generation.py \
  --workers 1 --fraction 0.01 --profile-repeats 20 --runs 3

python tests/benchmark_shapes_generation.py \
  --workers 1 --fraction 0.01 --profile-repeats 20 --runs 3 --progress
```

The benchmark creates temporary data under `data/` and removes it on exit. Even for a reduced benchmark, it directly compares PNG/NPZ bytes from one worker with outputs from other worker counts. Full-run measurements directly compared all 70,620 PNGs and 70,620 NPZs across serial/parallel output, checked all NPZ teacher arrays, and compared sample order, seeds, splits, and manifests except `created_at_utc`.
