# Improvements in SuperPoint-Open-PyTorch

[English](improvements.md) | [日本語](improvements_ja.md)


[README](../README.md)

The experiment values below come from comparisons performed while investigating each change. For comparisons between the trained model and the TensorFlow-derived model, see the [benchmarks](benchmarks/comparison.md).

The project retains the original SuperPoint approach: train MagicPoint on synthetic shapes, use Homographic Adaptation, jointly train keypoints and descriptors, and use a model with cells spaced 8 pixels apart. We revised images, teacher points, and transforms at each stage, and improved coordinate consistency, training conditions, and teacher-generation execution. [SuperPoint paper](https://arxiv.org/abs/1712.07629) · [TensorFlow implementation](https://github.com/rpautrat/SuperPoint)

## 1. Training-image generation

**Independent transforms for two views.** We replaced the setup where one image is a reference and only the other is transformed with two independently sampled projective transforms of the same image region. We ported Glue Factory's sampling of convex quadrilaterals, rotation, and translation, and fixed a 240 × 320 coordinate system and per-view random streams. Both views are made from the source image, and the relative transform is composed from the two transforms. These changes affect view-wise transforms, visible regions, and interpolation in training-image generation. [Geometry implementation](../src/superpoint_open/training/stage3_geometry.py) · [Upstream attribution](../THIRD_PARTY.md#glue-factory)

In a comparison with 50,000 updates from the same initialization, mean matching precision within 3 px on HPatches viewpoint pairs rose from 56.14% to 62.17%. The paired, sequence-level 95% interval for the 6.03-point difference was +4.49 to +7.38 points. This result used the transform recipe and fixed development data from that experiment; sampler, interpolation, and mask effects were not isolated. Strong transforms can reduce valid overlap between views.

**Variable crops and filtering during downsampling.** A fixed 408 × 544 crop excludes smaller images. Given source height and width `H, W`, this implementation uses `k = min(136, H // 3, W // 4)` and a crop of `3k × 4k`. Images with `k ≥ 80` are eligible, and crop locations are sampled. An image-dimension survey found 82,118 eligible images with variable crops, compared with 50,925 for fixed crops. Output remains 240 × 320, while local enlargement and reduction from the source image change.

With only bilinear interpolation at reduction locations, fine patterns can appear as different patterns. The implementation interpolates between adjacent Gaussian-pyramid levels according to the local reduction scale of the inverse map. Both views share the pyramid, and the margin needed for filtering is included in valid-region calculations. A 100,000-update comparison changed several conditions together and results varied by metric.

**Shared translation and artificial boundaries.** Before the two projective transforms, both views receive the same translation in a shared coordinate system, up to 20% of the corresponding axis length. This introduces regions originating outside the image, while the shared translation cancels in the relative homography. Labeled valid regions and the range where descriptors can be compared change, so they are recomputed per view.

In a single-seed, 100,000-update comparison of a recipe mixing some old-style pairs with a two-view recipe using shared translation, HPatches viewpoint matching precision at 3 px changed from 63.22% to 65.90%, and ScanNet relative-pose AUC at 20° from 32.85% to 34.65%. The full recipes differed. The pretrained model was trained on two-view image pairs generated with shared translation.

## 2. Keypoint detection

**Alignment between synthetic images and teacher coordinates.** Synthetic Shapes generation was retained, with a half-pixel correction to teacher coordinates during image resizing: `(p + 0.5) * scale - 0.5`. Coordinates are stored continuously, checked for bounds, then rounded to pixels during training. On a saved independent evaluation of 512 images at 120 × 160 px using the corrected ground-truth coordinates in both cases, single-view MagicPoint AP at 1 px increased from 78.84% when trained on the old labels to 92.48% when trained on corrected labels. This is detection accuracy on synthetic shapes with seed 0. See the [Synthetic Shapes guide](stage1.md).

**Train cells including background.** The original classification of the 64 pixels in each 8 × 8 cell plus a “no point” class is retained. Public recipes supervise every cell with cross-entropy, including empty cells, even in real-image and joint training with sparse teacher points. Teacher points are filtered by valid regions, and hard class labels are used at each stage.

**Image edges and artificial boundaries.** Stages 2 and 3 exclude teacher points within 8 px of image borders. Stage 3 creates examples with artificial boundaries through shared translation and uses inverse mapping and teacher coverage to define valid regions. Teacher-point selection during training is separate from the diagnostic that counts detections in artificial regions after inference. See [benchmark details](benchmarks/comparison.md#detector-diagnostics) for final-model border and black-region measurements.

**Selecting the real-image MagicPoint model.** Candidates were filtered by repeatability within 3 px on fixed transformed images at comparable detection counts, then ranked using border detection rate, detections in artificial regions, localization accuracy, and other measures. Among the compared checkpoints from 1,000 to 15,000 updates, the 15,000-update model was selected. This model generates SuperPoint teachers and is also used to initialize training. See [checkpoint selection](stage2.md#strict-reproduction-and-checkpoint-selection).

## 3. Pseudo-label generation

**Full-image Homographic Adaptation.** A center crop alone cannot provide teachers across the full area of later training crops. Stage 3 covers each source image with 240 × 320 tiles, normally moving 176 px vertically and 256 px horizontally, with additional tiles at the ends. Each tile is observed 100 times (identity plus 99 homographies); detection scores are mapped to source coordinates and divided by the valid observation count at each pixel. Padding and out-of-warp pixels are tracked with validity masks, so observation counts can vary across a single image.

Nearby points are suppressed within tiles, and covered tiles are assigned in full-image coordinates. In overlaps, margin from tile edges is used; after merging, full-image NMS is applied again in a fixed order based on edge distance and score. Merged coordinates and scores are saved as FP32. The trained model's teacher set covers 82,118 images, including 81,927 training and 191 monitoring images. [Teacher tiling and merge implementation](../src/superpoint_open/training/stage3_teacher.py)

**Two thresholds for saving and training.** Stage 2 calibrates a threshold for the number of points after adaptation. Stage 3 separately calibrates the count saved over the full image and the number of positive cells retained after projection into each training view. It separates a search over low candidate thresholds for saved-point counts from selection of a training retention threshold that accounts for valid regions, border exclusion, and within-cell competition, then checks on a separate image set. When multiple retention candidates fall in one cell, the highest score is used.

The pretrained model uses two thresholds calibrated for the data. Downstream accuracy differences include effects from changing teachers, boundary handling, and training conditions together. See the [teacher-generation guide](stage3.md).

## 4. Descriptor learning

**Loss balance.** Detector and descriptor losses are optimized jointly. The coefficient applied to the total descriptor loss changed from 10,000 to 20,000. This coefficient is distinct from the positive-example weight (0.05) inside the descriptor loss. In a development comparison with 100,000 updates and seed 0, HPatches matching precision at 3 px changed from 70.338% to 70.786%, and ScanNet AUC at 20° from 36.27% to 38.39%. MegaDepth AUC at 20° changed from 53.46% to 53.29%; intervals for the MegaDepth fixed-threshold AUC differences included zero at every threshold. This compared models using the old coordinates. The pretrained model also uses coefficient 20,000.

**Positive-pair criteria and coordinate correction.** We use Euclidean distance between the projected corresponding point and descriptor-cell centers. The relative homography passed during training is FP32; projection and distance calculations for positives are promoted to FP64. We inspect up to 4 grid cells surrounding the projected point and mark cells with squared distance at most `7.5²` as positive. Near image edges, candidate cells on the descriptor grid are evaluated before clipping the projected point to pixel bounds. [Positive-pair implementation](../src/superpoint_open/training/stage3_loss.py)

With integer image coordinates at pixel centers, the center of an 8-pixel cell is `8i + 3.5`. The implementation changed from `8i + 4.0`; sparse descriptor extraction also uses `(p - 3.5) / 8`. Extraction first L2-normalizes channels on the coarse grid, bilinearly interpolates at each point, then L2-normalizes again. In the coordinate-change comparison, MegaDepth AUC at 20° changed from 53.29% to 53.86%, and ScanNet from 38.39% to 37.21%. The correction aligns image and descriptor coordinate conventions. [Inference extraction](../src/superpoint_open/inference.py)

**Valid overlap between views.** The first view's valid region is mapped into the second to find pixels valid in both. The second view includes cells only when all 64 pixels in an 8 × 8 cell are in the shared region; all cells in the first view are comparison rows. Descriptor similarity calculation applies channel normalization, dot products, clipping negatives to zero, then row and column normalization. Full-cell detector supervision and the shared-region descriptor mask serve different purposes.

## 5. Training conditions

| Stage | Initial weights | Training conditions |
| --- | --- | --- |
| MagicPoint on synthetic shapes | Xavier uniform initialization | Adam, learning rate 0.001, batch 64, 50,000 updates |
| MagicPoint on real images | Final weights trained on synthetic shapes | Adam, learning rate 0.001, batch 32, 15,000 updates |
| Joint detector and descriptor training | Transfer shared layers and detector head from selected MagicPoint; initialize descriptor head | Adam, 32 image pairs/update, 100,000 updates. 0.0004 through update 70,000, then cosine decay to 0.00004 |

Stages 2 and 3 carry forward model weights from the previous stage and initialize the optimizer (Adam) anew. Stage 3 also initializes the descriptor head.

The TensorFlow joint-training implementation uses batch size 2. This implementation uses 32 image pairs to process more pairs at once on GPU while maintaining accuracy and improving training efficiency. Compared with a small batch, parameter and Batch Normalization-statistic update counts also differ.

With learning rate 0.0004, MegaDepth AUC at 10° was 35.83% at 70,000 updates. In a late-decay comparison branching from the same 70,000-update state, the difference at 100,000 updates was +0.77 points (95% interval −0.70 to +2.23). See the [configuration list](../configs/README.md).

## 6. Performance improvements

| Operation | Implementation |
| --- | --- |
| Real-image MagicPoint teacher generation | CUDA FP32, channels-last, batched inference in groups of 16 observations and aggregation within valid regions |
| Full-image SuperPoint teacher generation | 8 tiles per batch, inference batches up to 32 transforms. Transforms, inverse mapping, valid masks, and score/observation aggregation run on CUDA. Model inference uses FP16 autocast, aggregation FP32, channels-last, and `torch.compile`. |
| Teacher-generation preprocessing and postprocessing | Parallel image loading and homography generation with ordered prefetch. Reuses fixed grids, dimensions, tile indices, mask kernels, and coordinates for warping and masks. Uses batched transfers and matrix operations that reduce synchronization; CPU NMS uses stable ordering and batched marking of suppressed neighborhoods. |
| Joint-training input | Shares a stride-2 convolution Gaussian pyramid across two views. Reuses inverse maps and local scale for mask calculations. The 8 DataLoader workers prefetch 2 batches each, with pinned memory and asynchronous GPU transfer. Training remains FP32 and passes the two views through the model sequentially. |
| Inference | Padding aligned to the 8-pixel grid, stable-order NMS over candidate points, and descriptor interpolation only for selected points. Extraction runs on GPU; OpenCV L2 matching can run on CPU. |

Teacher-generation speed depends on candidate-point density, image size, and environment. See [teacher-generation measurement conditions and results](benchmarks/comparison.md#teacher-generation-time).

In a 400-update comparison of variable-crop training speed, a condition that changed worker count and shared computation together ran at 1.793 → 2.562 updates/s. Full training duration varies with images and runtime environment. See [environment](environments.md).
