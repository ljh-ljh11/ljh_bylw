#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_channel_beta_functionality.py

用途：
    测试修改后的 MultiUserMultipathChannel 是否真正实现了“不同用户间信道差异拉大”。

放置位置：
    建议放在项目根目录运行，也就是和 option.py 同级，且 models/semantic_ofdma_uplink_v2.py 已经被替换为新版。

运行示例：
    python test_channel_beta_functionality.py
    python test_channel_beta_functionality.py --beta-min 0.1 --beta-max 4.0 --batch-size 2048
    python test_channel_beta_functionality.py --save-json channel_beta_test_report.json

测试内容：
    1) mode=none: beta 应全为 1，用户间大尺度差异关闭。
    2) mode=random: beta 应在 [beta_min, beta_max] 内随机采样。
    3) mode=sorted: beta 应按用户索引从 beta_max 递减到 beta_min。
    4) channel_gain.mean(dim=-1) 应与 beta 高度相关。
    5) state 中应包含 beta 和 channel_beta_mode，便于评估脚本记录。
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import torch


def add_project_to_path():
    """让脚本既能在项目根目录运行，也能在临时目录运行。"""
    here = Path(__file__).resolve().parent
    cwd = Path.cwd().resolve()
    for p in [str(here), str(cwd)]:
        while p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


def import_channel_class():
    """优先按正常项目结构导入，失败时兼容扁平文件结构。"""
    try:
        from models.semantic_ofdma_uplink_v2 import MultiUserMultipathChannel
        return MultiUserMultipathChannel, "models.semantic_ofdma_uplink_v2"
    except Exception as e_models:
        try:
            from semantic_ofdma_uplink_v2 import MultiUserMultipathChannel
            return MultiUserMultipathChannel, "semantic_ofdma_uplink_v2"
        except Exception as e_flat:
            raise ImportError(
                "无法导入 MultiUserMultipathChannel。请确认脚本在项目根目录运行，"
                "并且 models/semantic_ofdma_uplink_v2.py 存在。\n"
                f"models 导入错误: {repr(e_models)}\n"
                f"flat 导入错误: {repr(e_flat)}"
            )


def make_opt(args, mode: str) -> SimpleNamespace:
    """构造 MultiUserMultipathChannel 所需的最小 opt。"""
    return SimpleNamespace(
        users=int(args.users),
        M=int(args.M),
        L=int(args.L),
        decay=float(args.decay),
        channel_beta_min=float(args.beta_min),
        channel_beta_max=float(args.beta_max),
        channel_beta_mode=str(mode),
        use_log_channel_feature=True,
        normalize_channel_feature=True,
        bs_channel_feature_mode="normalized_plus_raw",
    )


def corrcoef_1d(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.reshape(-1).float()
    y = y.reshape(-1).float()
    vx = x - x.mean()
    vy = y - y.mean()
    denom = vx.pow(2).sum().sqrt() * vy.pow(2).sum().sqrt()
    if float(denom) < 1e-12:
        return float("nan")
    return float((vx * vy).sum() / denom)


def summarize_mode(channel_cls, args, mode: str, device: torch.device) -> Tuple[Dict, List[str]]:
    torch.manual_seed(int(args.seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(args.seed))

    opt = make_opt(args, mode)
    channel = channel_cls(opt, device=device)
    channel.eval()

    with torch.no_grad():
        state = channel.sample_state(batch_size=int(args.batch_size))

    failures: List[str] = []
    required_keys = ["taps", "H_true", "channel_gain", "channel_feat", "beta", "channel_beta_mode"]
    for k in required_keys:
        if k not in state:
            failures.append(f"mode={mode}: state 缺少 key: {k}")

    beta = state.get("beta", None)
    gain = state.get("channel_gain", None)
    feat = state.get("channel_feat", None)

    if beta is None or gain is None:
        return {
            "mode": mode,
            "ok": False,
            "error": "missing beta or channel_gain",
            "state_channel_beta_mode": str(state.get("channel_beta_mode", "missing")),
            "beta_shape": None,
            "channel_gain_shape": list(gain.shape) if gain is not None else None,
            "channel_feat_shape": list(feat.shape) if feat is not None else None,
            "beta_min_observed": float("nan"),
            "beta_max_observed": float("nan"),
            "beta_mean": float("nan"),
            "beta_spread_mean_max_over_min": float("nan"),
            "channel_gain_mean": float(gain.mean().item()) if gain is not None else float("nan"),
            "channel_gain_spread_mean_max_over_min": float("nan"),
            "corr_beta_vs_avg_gain": float("nan"),
            "mean_avg_gain_over_beta": float("nan"),
            "beta_per_user_mean": [],
            "channel_gain_per_user_mean": [],
        }, failures

    beta = beta.detach().cpu().float()
    gain = gain.detach().cpu().float()
    feat_shape = list(feat.shape) if feat is not None else None

    B, U, M = gain.shape
    if list(beta.shape) != [B, U]:
        failures.append(f"mode={mode}: beta shape 应为 [{B},{U}]，实际 {list(beta.shape)}")
    if list(gain.shape) != [int(args.batch_size), int(args.users), int(args.M)]:
        failures.append(f"mode={mode}: channel_gain shape 异常: {list(gain.shape)}")

    avg_gain = gain.mean(dim=-1)             # [B,U]
    gain_per_user_mean = avg_gain.mean(dim=0)
    beta_per_user_mean = beta.mean(dim=0)

    eps = 1e-12
    beta_spread_each = beta.max(dim=1).values / beta.min(dim=1).values.clamp_min(eps)
    gain_spread_each = avg_gain.max(dim=1).values / avg_gain.min(dim=1).values.clamp_min(eps)

    beta_gain_corr = corrcoef_1d(beta, avg_gain)
    gain_over_beta_mean = float((avg_gain / beta.clamp_min(eps)).mean().item())

    if mode == "none":
        if not torch.allclose(beta, torch.ones_like(beta), atol=1e-6):
            failures.append("mode=none: beta 不是全 1，说明关闭大尺度差异失败")

    if mode == "random":
        if float(beta.min()) < float(args.beta_min) - 1e-6:
            failures.append("mode=random: beta 小于 beta_min")
        if float(beta.max()) > float(args.beta_max) + 1e-6:
            failures.append("mode=random: beta 大于 beta_max")
        if float(beta_spread_each.mean()) <= 1.5:
            failures.append("mode=random: beta 用户间 spread 太小，未明显拉开用户差异")
        if not math.isnan(beta_gain_corr) and beta_gain_corr < 0.65:
            failures.append(f"mode=random: beta 与平均 channel_gain 相关性过低: {beta_gain_corr:.4f}")

    if mode == "sorted":
        expected = torch.linspace(float(args.beta_max), float(args.beta_min), int(args.users)).view(1, -1).expand_as(beta)
        if not torch.allclose(beta, expected, atol=1e-6):
            failures.append(
                "mode=sorted: beta 不等于从 beta_max 到 beta_min 的固定递减序列"
            )
        if not torch.all(beta_per_user_mean[:-1] >= beta_per_user_mean[1:] - 1e-6):
            failures.append("mode=sorted: beta 均值没有按用户索引递减")
        if not torch.all(gain_per_user_mean[:-1] >= gain_per_user_mean[1:] - 1e-3):
            failures.append("mode=sorted: 平均 channel_gain 没有按用户索引递减，建议增大 batch_size 再测")
        if not math.isnan(beta_gain_corr) and beta_gain_corr < 0.75:
            failures.append(f"mode=sorted: beta 与平均 channel_gain 相关性过低: {beta_gain_corr:.4f}")

    summary = {
        "mode": mode,
        "ok": len(failures) == 0,
        "state_channel_beta_mode": str(state.get("channel_beta_mode", "missing")),
        "beta_shape": list(beta.shape),
        "channel_gain_shape": list(gain.shape),
        "channel_feat_shape": feat_shape,
        "beta_min_observed": float(beta.min().item()),
        "beta_max_observed": float(beta.max().item()),
        "beta_mean": float(beta.mean().item()),
        "beta_spread_mean_max_over_min": float(beta_spread_each.mean().item()),
        "channel_gain_mean": float(avg_gain.mean().item()),
        "channel_gain_spread_mean_max_over_min": float(gain_spread_each.mean().item()),
        "corr_beta_vs_avg_gain": beta_gain_corr,
        "mean_avg_gain_over_beta": gain_over_beta_mean,
        "beta_per_user_mean": [float(x) for x in beta_per_user_mean.tolist()],
        "channel_gain_per_user_mean": [float(x) for x in gain_per_user_mean.tolist()],
    }
    return summary, failures


def print_mode_summary(s: Dict):
    print("\n" + "=" * 88)
    print(f"mode = {s['mode']}")
    print("-" * 88)
    print(f"state_channel_beta_mode        : {s['state_channel_beta_mode']}")
    print(f"beta shape                     : {s['beta_shape']}")
    print(f"channel_gain shape             : {s['channel_gain_shape']}")
    print(f"channel_feat shape             : {s['channel_feat_shape']}")
    print(f"beta observed min / max / mean : {s['beta_min_observed']:.6f} / {s['beta_max_observed']:.6f} / {s['beta_mean']:.6f}")
    print(f"beta spread mean max/min       : {s['beta_spread_mean_max_over_min']:.6f}")
    print(f"gain mean                      : {s['channel_gain_mean']:.6f}")
    print(f"gain spread mean max/min       : {s['channel_gain_spread_mean_max_over_min']:.6f}")
    print(f"corr(beta, avg_gain)           : {s['corr_beta_vs_avg_gain']:.6f}" if not math.isnan(s['corr_beta_vs_avg_gain']) else "corr(beta, avg_gain)           : nan")
    print(f"mean(avg_gain / beta)          : {s['mean_avg_gain_over_beta']:.6f}")
    print(f"beta per user mean             : {[round(x, 6) for x in s['beta_per_user_mean']]}")
    print(f"gain per user mean             : {[round(x, 6) for x in s['channel_gain_per_user_mean']]}")
    print(f"status                         : {'PASS' if s['ok'] else 'FAIL'}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Test whether channel_beta_mode/channel_beta_min/channel_beta_max are effective."
    )
    parser.add_argument("--users", type=int, default=4)
    parser.add_argument("--M", type=int, default=256)
    parser.add_argument("--L", type=int, default=8)
    parser.add_argument("--decay", type=float, default=4.0)
    parser.add_argument("--beta-min", type=float, default=0.1)
    parser.add_argument("--beta-max", type=float, default=4.0)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--save-json", type=str, default="")
    return parser.parse_args()


def main():
    args = parse_args()
    add_project_to_path()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 --device cuda，但当前环境 torch.cuda.is_available() 为 False")
    device = torch.device(args.device)

    channel_cls, import_from = import_channel_class()
    print(f"Imported MultiUserMultipathChannel from: {import_from}")
    print(f"device={device}, users={args.users}, M={args.M}, L={args.L}, batch_size={args.batch_size}")
    print(f"beta_min={args.beta_min}, beta_max={args.beta_max}, seed={args.seed}")

    all_summaries = []
    all_failures: List[str] = []
    for mode in ["none", "random", "sorted"]:
        summary, failures = summarize_mode(channel_cls, args, mode, device)
        summary["ok"] = len(failures) == 0
        all_summaries.append(summary)
        all_failures.extend(failures)
        print_mode_summary(summary)
        if failures:
            print("Failures:")
            for f in failures:
                print(f"  - {f}")

    # 额外比较：random/sorted 的 beta spread 应明显大于 none。
    by_mode = {s["mode"]: s for s in all_summaries}
    none_spread = by_mode["none"]["beta_spread_mean_max_over_min"]
    random_spread = by_mode["random"]["beta_spread_mean_max_over_min"]
    sorted_spread = by_mode["sorted"]["beta_spread_mean_max_over_min"]
    if random_spread <= none_spread + 0.5:
        all_failures.append("总体检查: random 的 beta spread 没有明显大于 none")
    if sorted_spread <= none_spread + 0.5:
        all_failures.append("总体检查: sorted 的 beta spread 没有明显大于 none")

    report = {
        "overall_ok": len(all_failures) == 0,
        "import_from": import_from,
        "config": vars(args),
        "summaries": all_summaries,
        "failures": all_failures,
    }

    if args.save_json:
        out = Path(args.save_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved JSON report to: {out}")

    print("\n" + "=" * 88)
    if report["overall_ok"]:
        print("OVERALL RESULT: PASS")
        print("说明：beta 已经进入信道采样流程，并且 channel_gain 与 beta 存在预期相关性。")
        return 0

    print("OVERALL RESULT: FAIL")
    print("请查看上面的 Failures。常见原因：没有替换新版 semantic_ofdma_uplink_v2.py，或运行目录不对。")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
