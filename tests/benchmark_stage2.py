"""Small HA100 and NMS timing fixture. Run against either installed package."""
import argparse
import statistics
import time

import torch

from superpoint_open.inference import box_nms
from superpoint_open.model import MagicPoint
from superpoint_open.teachers import ha100_score_map, positive_nms_candidates, sample_ha_sequence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(41)
    model = MagicPoint(channels=(8, 8, 16, 16, 16)).to(
        args.device, memory_format=torch.channels_last).eval()
    image = torch.rand(1, 1, 240, 320, device=args.device).contiguous(memory_format=torch.channels_last)
    transforms, _, _ = sample_ha_sequence("COCO_train2014_000000000001")
    transforms = transforms.to(args.device)

    def sync():
        if torch.device(args.device).type == "cuda":
            torch.cuda.synchronize()

    def measure(fn):
        elapsed = []
        for _ in range(args.repeats):
            sync()
            start = time.perf_counter()
            fn()
            sync()
            elapsed.append(time.perf_counter() - start)
        return statistics.median(elapsed)

    for _ in range(2):
        score, _ = ha100_score_map(model, image, transforms)
    print(f"HA100 median seconds: {measure(lambda: ha100_score_map(model, image, transforms)):.4f}")
    score = score.cpu()
    floor = float(torch.nextafter(torch.tensor(0.), torch.tensor(1.)))
    points, values = positive_nms_candidates(score)
    reference_points, reference_values = box_nms(score, size=4, threshold=floor)
    assert torch.equal(points, reference_points) and torch.equal(values, reference_values)
    print(f"NMS {len(points)} points, optimized {measure(lambda: positive_nms_candidates(score)):.4f}s, "
          f"baseline {measure(lambda: box_nms(score, size=4, threshold=floor)):.4f}s")


if __name__ == "__main__":
    main()
