#!/usr/bin/env python3
"""FastWAM open-loop checkpoint evaluation on a LeRobot-style test set.

Uses ``model.infer_action(...)`` (action-only, first-frame video KV cache) instead
of AHAWAM's chunk ``model.infer(...)`` path.

Example:

    python bt/fastwam_eval_policy.py \\
        --checkpoint user_checkpoints/0-50-fastwam/checkpoints/weights/step_002500.pt \\
        --dataset-stats user_checkpoints/0-50-fastwam/dataset_stats.json \\
        --test-data /mnt/r/DATA/FW/r1_pro_data_convert_chassis \\
        --config-override data.train.text_embedding_cache_dir=./data/text_embeds_cache/r1_pro_chassis \\
        --episode-index 0 \\
        --steps 300 \\
        --action-horizon 32 \\
        --save-plot results/fastwam_openloop.png
"""

from __future__ import annotations

import ahawam_eval_policy as ep


def main() -> None:
    ep._infer_openloop_action = ep._infer_openloop_action_only
    ep.run(
        ep._parse_cli(
            default_task="r1_pro_chassis_fastwam",
            description="FastWAM open-loop checkpoint evaluation (model.infer_action).",
        )
    )


if __name__ == "__main__":
    main()
