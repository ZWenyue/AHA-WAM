#!/usr/bin/env python3
"""FastWAM open-loop eval — CSV export only, all episodes by default.

Same as ``ahawam_eval_policy_csv.py`` but uses ``model.infer_action(...)``.

Example:

    python bt/fastwam_eval_policy_csv.py \\
        --checkpoint user_checkpoints/0-50-fastwam/checkpoints/weights/step_002500.pt \\
        --dataset-stats user_checkpoints/0-50-fastwam/dataset_stats.json \\
        --test-data /mnt/r/DATA/FW/r1_pro_data_convert_chassis \\
        --config-override data.train.text_embedding_cache_dir=./data/text_embeds_cache/r1_pro_chassis \\
        --save-csv results/fastwam_openloop_csv/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(BT_ROOT) not in sys.path:
    sys.path.insert(0, str(BT_ROOT))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import ahawam_eval_policy as ep  # noqa: E402
from ahawam.utils import misc as ahawam_misc  # noqa: E402

from ahawam_eval_policy_csv import (  # noqa: E402
    _episode_csv_path,
    _episode_indices,
    _num_episodes,
)

ep._infer_openloop_action = ep._infer_openloop_action_only

DEFAULT_TASK = "r1_pro_chassis_fastwam"


def run(args: argparse.Namespace) -> None:
    ahawam_misc.register_work_dir(PROJECT_ROOT / "runs")

    checkpoints = ep._expand_checkpoints(args.checkpoint)
    cfg = ep._compose_cfg(args.task, args.config_override)
    mixed_precision = args.mixed_precision or str(cfg.get("mixed_precision", "bf16"))
    model_dtype = ep._mixed_precision_to_model_dtype(mixed_precision)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        print("[device] CUDA unavailable; falling back to cpu.")
        device = "cpu"

    dataset_cache: dict[Path, object] = {}
    total_saved = 0

    for checkpoint in checkpoints:
        dataset_stats = ep._resolve_dataset_stats(checkpoint, args.dataset_stats)
        if dataset_stats not in dataset_cache:
            print(f"Loading eval dataset with stats: {dataset_stats}")
            dataset_cache[dataset_stats] = ep._make_eval_dataset(
                cfg,
                test_data=args.test_data,
                dataset_stats=dataset_stats,
                val_set_proportion=args.val_set_proportion,
            )
        dataset = dataset_cache[dataset_stats]

        model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
        model_cfg.load_text_encoder = False
        model = instantiate(model_cfg, model_dtype=model_dtype, device=str(device))
        ep._load_model_checkpoint(model, checkpoint)
        model.eval()
        print(f"Loaded checkpoint: {checkpoint}")

        action_horizon = args.action_horizon or int(
            getattr(model, "action_horizon", None) or cfg.data.train.num_frames - 1
        )
        episode_range = None
        if args.episode_start is not None or args.episode_end is not None:
            if args.episode_start is None or args.episode_end is None:
                raise SystemExit("Pass both --episode-start and --episode-end.")
            episode_range = (int(args.episode_start), int(args.episode_end))
        if args.episode_index is not None and episode_range is not None:
            raise SystemExit("Use either --episode-index or --episode-start/--episode-end, not both.")

        episode_indices = _episode_indices(dataset, args.episode_index, episode_range)
        multi_episode = len(episode_indices) > 1
        multi_ckpt = len(checkpoints) > 1

        for episode_index in episode_indices:
            info = ep.collect_ahawam_openloop(
                model,
                dataset,
                episode_index=int(episode_index),
                steps=int(args.steps),
                action_horizon=int(action_horizon),
                num_inference_steps=int(args.num_inference_steps),
                seed=args.seed,
                rand_device=str(args.rand_device),
                sigma_shift=args.sigma_shift,
                tiled=bool(args.tiled),
                plot_state=False,
                mse_drop_dims=list(args.mse_drop_dims) if args.mse_drop_dims else None,
                save_input_image_dir=None,
            )
            csv_path = _episode_csv_path(
                args.save_csv,
                int(episode_index),
                multi_episode=multi_episode,
                checkpoint=checkpoint,
                multi_ckpt=multi_ckpt,
            )
            ep.save_ahawam_openloop_csv(
                info,
                csv_path=csv_path,
                checkpoint=checkpoint,
                dataset_stats=dataset_stats,
            )
            print(
                f"episode={episode_index} MSE={info['mse']:.6f} MAE={info['mae']:.6f} "
                f"-> {csv_path.resolve()}"
            )
            total_saved += 1

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"Done. Saved {total_saved} CSV file(s).")


def _parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FastWAM open-loop eval: export per-step GT/pred CSV for all episodes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", nargs="+", required=True, help="Checkpoint .pt path(s) or glob(s).")
    parser.add_argument("--dataset-stats", type=str, default=None, help="Path to training dataset_stats.json.")
    parser.add_argument("--task", type=str, default=DEFAULT_TASK)
    parser.add_argument("--test-data", type=str, default=None, help="Override data.train.dataset_dirs.")
    parser.add_argument(
        "--config-override",
        action="append",
        default=[],
        help="Extra Hydra override, e.g. data.train.text_embedding_cache_dir=/path.",
    )
    parser.add_argument(
        "--episode-index",
        type=int,
        default=None,
        help="Evaluate a single episode only. Default: all episodes in the dataset.",
    )
    parser.add_argument("--episode-start", type=int, default=None, help="Inclusive start episode (with --episode-end).")
    parser.add_argument("--episode-end", type=int, default=None, help="Inclusive end episode (with --episode-start).")
    parser.add_argument(
        "--steps",
        type=int,
        default=1_000_000,
        help="Max steps per episode (capped by episode length).",
    )
    parser.add_argument("--action-horizon", type=int, default=None)
    parser.add_argument("--num-inference-steps", type=int, default=10)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--mixed-precision", type=str, default=None, choices=["no", "fp16", "bf16"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rand-device", type=str, default="cpu")
    parser.add_argument("--sigma-shift", type=float, default=None)
    parser.add_argument("--tiled", action="store_true")
    parser.add_argument("--val-set-proportion", type=float, default=None)
    parser.add_argument(
        "--save-csv",
        type=str,
        required=True,
        help="Output .csv file (single episode) or directory / template path (all episodes).",
    )
    parser.add_argument(
        "--mse-drop-dims",
        type=int,
        nargs="*",
        default=None,
        help="Action dims to exclude from reported MSE only, e.g. 14 15.",
    )
    return parser.parse_args()


def main() -> None:
    run(_parse_cli())


if __name__ == "__main__":
    main()
