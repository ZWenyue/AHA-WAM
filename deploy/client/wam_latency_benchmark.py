#!/usr/bin/env python3
"""Control-latency benchmark client for the AHAWAM async policy server.

Measures the *real control latency* of AHAWAM in async decoupled mode:
- one background TCP connection continuously pushes ``image`` frames so the
  server keeps its video KV state fresh (the expensive video prefill runs off
  the critical path);
- the foreground connection issues ``action_request`` messages and times them.

For each action request we record:
- ``rtt_ms``          : end-to-end round trip the robot would actually feel
- ``model_latency_ms``: pure server-side action-head compute (video prefill excluded)
- ``kv_age_ms``       : how stale the video state was when the action was produced

Warmup requests are excluded from the summary. Per-request samples can be dumped
to CSV for later analysis.

Example:
    python deploy/client/wam_latency_benchmark.py \
        --host 127.0.0.1 --port 10123 --action-dim 23 \
        --instruction "pick up the object" \
        --warmup 5 --num-requests 50 --action-request-rate 10 \
        --image-push-fps 30 --csv-out deploy/_latency.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import socket
import statistics
import threading
import time

import numpy as np

from deploy.common.tcp_protocol import recv_message, send_message

logger = logging.getLogger("wam_latency_benchmark")


def make_image(height: int, width: int, mode: str, seed: int) -> np.ndarray:
    if mode == "random":
        rng = np.random.default_rng(seed)
        return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    return np.full((height, width, 3), 127, dtype=np.uint8)


def connect(host: str, port: int, timeout_s: float) -> socket.socket:
    conn = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    conn.settimeout(timeout_s)
    conn.connect((host, port))
    return conn


def image_push_loop(args, image, stop_event, stats):
    interval = 1.0 / args.image_push_fps
    try:
        conn = connect(args.host, args.port, args.socket_timeout)
    except Exception as exc:
        logger.error("Image channel failed to connect: %s", exc)
        return
    pushed = 0
    logger.info("Image channel started: fps=%s", args.image_push_fps)
    try:
        while not stop_event.is_set():
            t0 = time.perf_counter()
            try:
                send_message(conn, {"type": "image", "images": {"front": image}, "timestamp": time.time()})
                reply, _ = recv_message(conn)
            except Exception as exc:
                if not stop_event.is_set():
                    logger.error("Image channel error: %s", exc)
                break
            if reply.get("ok"):
                pushed += 1
            sleep_time = interval - (time.perf_counter() - t0)
            if sleep_time > 0:
                time.sleep(sleep_time)
    finally:
        conn.close()
        stats["images_pushed"] = pushed
        logger.info("Image channel stopped: pushed=%d", pushed)


def pct(values, q):
    if not values:
        return float("nan")
    return float(np.percentile(np.asarray(values), q))


def summarize(name, values):
    if not values:
        logger.info("%s: no samples", name)
        return
    logger.info(
        "%-14s p50=%.1f p90=%.1f p99=%.1f mean=%.1f min=%.1f max=%.1f (n=%d)",
        name,
        pct(values, 50), pct(values, 90), pct(values, 99),
        statistics.mean(values), min(values), max(values), len(values),
    )


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s.%(msecs)03d [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    image = make_image(args.image_height, args.image_width, args.image_mode, args.seed)
    state = np.zeros(args.action_dim, dtype=np.float32)

    logger.info("Connecting action channel to %s:%d", args.host, args.port)
    action_conn = connect(args.host, args.port, args.socket_timeout)

    try:
        logger.info("Sending reset instruction=%r", args.instruction)
        send_message(action_conn, {"type": "reset", "instruction": args.instruction})
        reply, _ = recv_message(action_conn)
        if not reply.get("ok"):
            logger.error("Reset failed: %s", reply)
            return 1

        stop_event = threading.Event()
        stats = {"images_pushed": 0}
        image_thread = threading.Thread(
            target=image_push_loop, args=(args, image, stop_event, stats), daemon=True
        )
        image_thread.start()

        logger.info("Waiting %.1f s for initial video prefill", args.prefill_wait)
        time.sleep(args.prefill_wait)

        interval = 1.0 / args.action_request_rate
        total = args.warmup + args.num_requests
        rows = []
        rtt_measured, model_measured, age_measured = [], [], []
        errors = 0

        logger.info("Issuing %d action requests (%d warmup + %d measured)", total, args.warmup, args.num_requests)
        for idx in range(total):
            is_warmup = idx < args.warmup
            t0 = time.perf_counter()
            try:
                send_message(action_conn, {
                    "type": "action_request",
                    "images": {"front": image},
                    "state": state,
                    "timestamp": time.time(),
                })
                reply, reply_bytes = recv_message(action_conn)
            except Exception as exc:
                logger.error("Action request #%d failed: %s", idx + 1, exc)
                errors += 1
                continue

            rtt_ms = (time.perf_counter() - t0) * 1000.0
            if not reply.get("ok"):
                logger.warning("Action request #%d rejected: %s", idx + 1, reply.get("error", reply))
                errors += 1
                time.sleep(max(0.0, interval - (time.perf_counter() - t0)))
                continue

            action_chunk = np.asarray(reply["action_chunk"], dtype=np.float32)
            if action_chunk.ndim != 2 or action_chunk.shape[1] != args.action_dim:
                logger.error("Bad action shape: %s", action_chunk.shape)
                errors += 1
            if not np.all(np.isfinite(action_chunk)):
                logger.error("Action chunk contains NaN/Inf")
                errors += 1

            model_ms = float(reply.get("model_latency_ms", -1.0))
            age_ms = float(reply.get("kv_age_ms", reply.get("state_age_ms", -1.0)))
            version = int(reply.get("kv_version", reply.get("state_version", -1)))

            rows.append({
                "idx": idx, "warmup": int(is_warmup), "rtt_ms": rtt_ms,
                "model_latency_ms": model_ms, "kv_age_ms": age_ms, "kv_version": version,
                "chunk_len": int(action_chunk.shape[0]),
            })
            if not is_warmup:
                rtt_measured.append(rtt_ms)
                if model_ms >= 0:
                    model_measured.append(model_ms)
                if age_ms >= 0:
                    age_measured.append(age_ms)

            logger.info(
                "%s %d/%d: chunk=%s model=%.1fms rtt=%.1fms kv_v=%d kv_age=%.1fms",
                "warmup" if is_warmup else "measure",
                idx + 1, total, action_chunk.shape, model_ms, rtt_ms, version, age_ms,
            )

            sleep_time = interval - (time.perf_counter() - t0)
            if sleep_time > 0:
                time.sleep(sleep_time)

        stop_event.set()
        image_thread.join(timeout=2.0)

        logger.info("=" * 64)
        logger.info("AHAWAM ASYNC CONTROL-LATENCY BENCHMARK")
        logger.info("images_pushed=%d  measured_requests=%d  errors=%d",
                    stats["images_pushed"], len(rtt_measured), errors)
        summarize("model_ms", model_measured)
        summarize("rtt_ms", rtt_measured)
        summarize("kv_age_ms", age_measured)
        if model_measured:
            mean_model = statistics.mean(model_measured)
            logger.info("Implied max control rate (model-only): %.1f Hz", 1000.0 / mean_model if mean_model > 0 else float("nan"))
        logger.info("RESULT: %s", "PASS" if errors == 0 else f"FAIL ({errors} errors)")
        logger.info("=" * 64)

        if args.csv_out and rows:
            with open(args.csv_out, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
            logger.info("Wrote per-request samples to %s", args.csv_out)

        return 0 if errors == 0 else 1
    finally:
        action_conn.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AHAWAM async control-latency benchmark.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=10123)
    p.add_argument("--socket-timeout", type=float, default=60.0)
    p.add_argument("--instruction", default="pick up the object")
    p.add_argument("--action-dim", type=int, default=23)
    p.add_argument("--image-height", type=int, default=384)
    p.add_argument("--image-width", type=int, default=320)
    p.add_argument("--image-mode", choices=("random", "gray"), default="gray")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--image-push-fps", type=float, default=30.0)
    p.add_argument("--action-request-rate", type=float, default=10.0)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--num-requests", type=int, default=50)
    p.add_argument("--prefill-wait", type=float, default=3.0)
    p.add_argument("--csv-out", default=None)
    p.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return p.parse_args()


if __name__ == "__main__":
    raise SystemExit(main())
