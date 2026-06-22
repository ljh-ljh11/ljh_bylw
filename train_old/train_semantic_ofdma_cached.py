import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F



from option import get_args

from dataloader_patch_scores import get_dataloader_with_cached_patch_scores
from models.bs_channel_state import BSChannelFeatureBuilder
from models.bs_subcarrier_allocator import BSSubcarrierAllocator
from models.semantic_ofdma_uplink_v2 import MultiUserSemanticOFDMAUplink
from models import networks


def parse_extra_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--patch_scores_dir", type=str, default="./precomputed_patch_scores")
    parser.add_argument("--max_train_steps_per_epoch", type=int, default=0)
    parser.add_argument("--max_val_steps_per_epoch", type=int, default=0)
    parser.add_argument("--val_freq", type=int, default=1)
    parser.add_argument("--cudnn_benchmark", type=str, default="true")
    extra, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    return extra


def str2bool_local(v):
    if isinstance(v, bool):
        return v
    v = str(v).lower()
    if v in ("yes", "true", "t", "1", "y"):
        return True
    if v in ("no", "false", "f", "0", "n"):
        return False
    raise ValueError(f"Cannot parse bool value: {v}")


def ensure_defaults(opt):
    defaults = {
        "seed": 42,
        "lambda_recon": 1.0,
        "lambda_fairness": 0.01,
        "lambda_sharpness": 0.0,
        "lambda_sharpness_start_epoch": 6,
        "train_hard_alloc": True,
        "equalizer": "mmse",
        "channel_forward_mode": "freq",
        "max_grad_norm": 1.0,
        "save_freq": 1,
        "log_interval": 20,
        "resume_path": "",
        "best_metric": "val_loss",
        "train_bs_allocator": True,
        "train_ms_patch_encoder": True,
        "train_ms_symbol_head": True,
        "train_rx_decoder": True,
        "use_pretrained_vit": True,
        "ms_soft_prefix_tau": 0.25,
        "fixed_alloc_epochs": 3,
        "fixed_alloc_strategy": "round_robin",
        "alloc_temperature_start": 1.5,
        "alloc_temperature_end": 0.7,
        "alloc_temperature_anneal_epochs": 20,
        "bs_channel_feature_mode": "normalized_plus_raw",
                "rx_use_reliability": True,
        "rx_decoder_res_blocks": 1,
        "val_channel_seed": 12345,
        "prefetch_factor": 2,
    }
    for k, v in defaults.items():
        if not hasattr(opt, k):
            setattr(opt, k, v)
    return opt


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(opt) -> torch.device:
    if len(getattr(opt, "gpu_ids", [])) > 0 and torch.cuda.is_available():
        return torch.device(f"cuda:{opt.gpu_ids[0]}")
    return torch.device("cpu")


def denorm_to_01(x: torch.Tensor) -> torch.Tensor:
    return (x * 0.5 + 0.5).clamp(0.0, 1.0)


def compute_psnr_from_minus1_1(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_01 = denorm_to_01(pred)
    target_01 = denorm_to_01(target)
    mse = torch.mean((pred_01 - target_01) ** 2).clamp_min(1e-10)
    return 10.0 * torch.log10(1.0 / mse)


def build_recon_loss(opt) -> nn.Module:
    if opt.recon_loss.lower() == "mse":
        return nn.MSELoss()
    if opt.recon_loss.lower() == "l1":
        return nn.L1Loss()
    raise ValueError(f"Unsupported recon_loss: {opt.recon_loss}")


def set_module_trainable(module: nn.Module, trainable: bool) -> None:
    for p in module.parameters():
        p.requires_grad = bool(trainable)
    module.train() if trainable else module.eval()


def collect_trainable_parameters(*modules: nn.Module) -> List[torch.nn.Parameter]:
    params: List[torch.nn.Parameter] = []
    for module in modules:
        params.extend([p for p in module.parameters() if p.requires_grad])
    return params


def configure_trainable_modules(
    bs_allocator: BSSubcarrierAllocator,
    uplink: MultiUserSemanticOFDMAUplink,
    opt,
) -> Dict[str, int]:
    set_module_trainable(bs_allocator, opt.train_bs_allocator)
    set_module_trainable(uplink.ms_encoder.patch_encoder, opt.train_ms_patch_encoder)
    set_module_trainable(uplink.ms_encoder.symbol_head, opt.train_ms_symbol_head)
    set_module_trainable(uplink.rx_decoder, opt.train_rx_decoder)

    def total(m):
        return sum(p.numel() for p in m.parameters())

    def trainable(m):
        return sum(p.numel() for p in m.parameters() if p.requires_grad)

    return {
        "vit_total": 0,
        "vit_trainable": 0,
        "bs_allocator_total": total(bs_allocator),
        "bs_allocator_trainable": trainable(bs_allocator),
        "ms_patch_encoder_total": total(uplink.ms_encoder.patch_encoder),
        "ms_patch_encoder_trainable": trainable(uplink.ms_encoder.patch_encoder),
        "ms_symbol_head_total": total(uplink.ms_encoder.symbol_head),
        "ms_symbol_head_trainable": trainable(uplink.ms_encoder.symbol_head),
        "rx_decoder_total": total(uplink.rx_decoder),
        "rx_decoder_trainable": trainable(uplink.rx_decoder),
    }


def apply_runtime_mode(train: bool, bs_allocator: nn.Module, uplink: nn.Module, opt) -> None:
    bs_allocator.train() if train else bs_allocator.eval()
    uplink.train() if train else uplink.eval()

    if not opt.train_bs_allocator:
        bs_allocator.eval()
    if not opt.train_ms_patch_encoder:
        uplink.ms_encoder.patch_encoder.eval()
    if not opt.train_ms_symbol_head:
        uplink.ms_encoder.symbol_head.eval()
    if not opt.train_rx_decoder:
        uplink.rx_decoder.eval()


def get_alloc_temperature(opt, epoch: int) -> float:
    start = float(getattr(opt, "alloc_temperature_start", getattr(opt, "bs_softmax_temperature", 1.0)))
    end = float(getattr(opt, "alloc_temperature_end", start))
    n = max(1, int(getattr(opt, "alloc_temperature_anneal_epochs", 1)))
    # Annealing begins after fixed allocation warmup.
    learned_epoch = max(0, epoch - int(getattr(opt, "fixed_alloc_epochs", 0)))
    t = min(1.0, learned_epoch / float(n))
    return start + (end - start) * t


def get_effective_lambda_sharpness(opt, epoch: int) -> float:
    start_epoch = int(getattr(opt, "lambda_sharpness_start_epoch", 1))
    return float(opt.lambda_sharpness) if epoch >= start_epoch else 0.0


def build_fixed_allocation(batch_size: int, users: int, M: int, device: torch.device) -> Dict[str, torch.Tensor]:
    assign = (torch.arange(M, device=device) % users).view(1, M).expand(batch_size, -1).contiguous()
    hard = F.one_hot(assign, num_classes=users).permute(0, 2, 1).float()
    return {
        "alloc_logits": hard.log().clamp_min(-20.0),
        "alloc_prob": hard,
        "alloc_soft_mask": hard,
        "alloc_mask": hard,
        "hard_mask": hard,
        "alloc_hard_mask": hard,
        "assign_idx": assign,
        "temperature": torch.tensor(0.0, device=device),
        "mode": "fixed_round_robin",
    }


def save_checkpoint(
    save_path: Path,
    epoch: int,
    bs_feature_builder: nn.Module,
    bs_allocator: nn.Module,
    uplink: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    history: List[Dict[str, float]],
    best_score: float,
    opt,
    extra_config: Dict,
) -> None:
    payload = {
        "epoch": epoch,
        "bs_feature_builder": bs_feature_builder.state_dict(),
        "bs_allocator": bs_allocator.state_dict(),
        "uplink": uplink.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "history": history,
        "best_score": best_score,
        "opt": vars(opt),
        "extra_config": extra_config,
    }
    torch.save(payload, save_path)


def maybe_resume(
    opt,
    bs_feature_builder: nn.Module,
    bs_allocator: nn.Module,
    uplink: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    save_dir: Path,
    device: torch.device,
) -> Tuple[int, List[Dict[str, float]], float]:
    start_epoch = 1
    history: List[Dict[str, float]] = []
    best_score = float("inf") if opt.best_metric == "val_loss" else -float("inf")

    candidate = None
    if opt.resume_path:
        candidate = Path(opt.resume_path)
    elif getattr(opt, "continue_train", False):
        candidate = save_dir / "latest.pt"

    if candidate is None or not candidate.exists():
        return start_epoch, history, best_score

    ckpt = torch.load(candidate, map_location=device)
    if "bs_feature_builder" in ckpt:
        bs_feature_builder.load_state_dict(ckpt["bs_feature_builder"], strict=False)
    bs_allocator.load_state_dict(ckpt["bs_allocator"])
    uplink.load_state_dict(ckpt["uplink"])
    optimizer.load_state_dict(ckpt["optimizer"])

    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])

    start_epoch = int(ckpt["epoch"]) + 1
    history = ckpt.get("history", [])
    best_score = ckpt.get("best_score", best_score)

    print(f"[Resume] Loaded checkpoint from: {candidate}")
    print(f"[Resume] Start epoch: {start_epoch}")
    return start_epoch, history, best_score


def run_one_epoch(
    loader,
    bs_feature_builder: BSChannelFeatureBuilder,
    bs_allocator: BSSubcarrierAllocator,
    uplink: MultiUserSemanticOFDMAUplink,
    optimizer: torch.optim.Optimizer,
    recon_criterion: nn.Module,
    device: torch.device,
    opt,
    train: bool,
    epoch: int,
    max_steps: int,
) -> Dict[str, float]:
    apply_runtime_mode(train=train, bs_allocator=bs_allocator, uplink=uplink, opt=opt)

    meter = {
        "total_loss": 0.0,
        "recon_loss": 0.0,
        "fairness_loss": 0.0,
        "sharpness_loss": 0.0,
        "psnr": 0.0,
        "num_samples": 0,
    }

    total_steps = len(loader) if max_steps <= 0 else min(len(loader), max_steps)
    use_fixed_alloc = int(getattr(opt, "fixed_alloc_epochs", 0)) > 0 and epoch <= int(opt.fixed_alloc_epochs)
    alloc_temperature = get_alloc_temperature(opt, epoch)
    lambda_sharpness_eff = get_effective_lambda_sharpness(opt, epoch)

    for step, batch in enumerate(loader, start=1):
        if max_steps > 0 and step > max_steps:
            break

        imgs, _labels, patch_scores = batch
        imgs = imgs.to(device, non_blocking=True)
        patch_scores = patch_scores.to(device, non_blocking=True).float()
        batch_size = imgs.shape[0]

        with torch.set_grad_enabled(train):
            channel_state = uplink.sample_shared_channel_state(batch_size)
            channel_gain = channel_state["channel_gain"]
            channel_feat = bs_feature_builder._build_feature(channel_gain)

            if use_fixed_alloc:
                alloc_dict = build_fixed_allocation(batch_size, opt.users, opt.M, device)
            else:
                hard_alloc = bool(opt.train_hard_alloc) if train else True
                alloc_dict = bs_allocator(
                    patch_scores=patch_scores,
                    channel_feat=channel_feat,
                    temperature=alloc_temperature,
                    hard=hard_alloc,
                )

            uplink_out = uplink(
                imgs=imgs,
                patch_scores=patch_scores,
                alloc_hard_mask=alloc_dict["hard_mask"],
                alloc_soft_mask=alloc_dict["alloc_prob"],
                assign_idx=alloc_dict["assign_idx"],
                snr_db=opt.snr,
                channel_taps=channel_state["taps"],
                equalizer=opt.equalizer,
                soft_prefix_tau=opt.ms_soft_prefix_tau,
            )

            rec_imgs = uplink_out["rec_imgs"]
            recon_loss = recon_criterion(rec_imgs, imgs)
            fairness_loss = BSSubcarrierAllocator.fairness_regularizer(alloc_dict["alloc_prob"])
            sharpness_loss = BSSubcarrierAllocator.sharpness_regularizer(alloc_dict["alloc_prob"])

            total_loss = (
                opt.lambda_recon * recon_loss
                + opt.lambda_fairness * fairness_loss
                + lambda_sharpness_eff * sharpness_loss
            )

            if train:
                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                if opt.max_grad_norm is not None and opt.max_grad_norm > 0:
                    params = collect_trainable_parameters(bs_allocator, uplink)
                    torch.nn.utils.clip_grad_norm_(params, max_norm=float(opt.max_grad_norm))
                optimizer.step()

        psnr = compute_psnr_from_minus1_1(rec_imgs.detach(), imgs.detach())

        meter["total_loss"] += float(total_loss.detach().cpu()) * batch_size
        meter["recon_loss"] += float(recon_loss.detach().cpu()) * batch_size
        meter["fairness_loss"] += float(fairness_loss.detach().cpu()) * batch_size
        meter["sharpness_loss"] += float(sharpness_loss.detach().cpu()) * batch_size
        meter["psnr"] += float(psnr.detach().cpu()) * batch_size
        meter["num_samples"] += batch_size

        if train and (step % int(opt.log_interval) == 0 or step == total_steps):
            mode = "fixed" if use_fixed_alloc else f"learned,T={alloc_temperature:.2f}"
            print(
                f"[Epoch {epoch:03d}][Train][{step:04d}/{total_steps:04d}] "
                f"mode={mode} total={float(total_loss.detach().cpu()):.4f} "
                f"recon={float(recon_loss.detach().cpu()):.4f} "
                f"fair={float(fairness_loss.detach().cpu()):.4f} "
                f"sharp={float(sharpness_loss.detach().cpu()):.4f} "
                f"lambda_sharp={lambda_sharpness_eff:.4g} "
                f"psnr={float(psnr.detach().cpu()):.2f}dB"
            )

    num = max(1, meter["num_samples"])
    return {
        "total_loss": meter["total_loss"] / num,
        "recon_loss": meter["recon_loss"] / num,
        "fairness_loss": meter["fairness_loss"] / num,
        "sharpness_loss": meter["sharpness_loss"] / num,
        "psnr": meter["psnr"] / num,
        "alloc_temperature": alloc_temperature,
        "lambda_sharpness_eff": lambda_sharpness_eff,
        "fixed_alloc": float(use_fixed_alloc),
    }


def run_validation_with_optional_fixed_rng(fn, opt, device: torch.device):
    seed = int(getattr(opt, "val_channel_seed", -1))
    if seed < 0:
        return fn()
    devices = [device.index] if device.type == "cuda" and device.index is not None else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        return fn()


def main():
    extra = parse_extra_args()
    opt = ensure_defaults(get_args())
    torch.backends.cudnn.benchmark = str2bool_local(extra.cudnn_benchmark)

    set_seed(int(opt.seed))
    device = get_device(opt)
    print(f"[Device] {device}")

    train_loader, test_loader = get_dataloader_with_cached_patch_scores(
        root=opt.data_root,
        users=opt.users,
        batch_size=opt.batch_size,
        num_workers=opt.num_workers,
        pin_memory=(opt.pin_memory and device.type == "cuda"),
        image_size=opt.image_size,
        patch_scores_dir=extra.patch_scores_dir,
        tx_patch_grid=opt.tx_patch_grid,
        vit_model_name=opt.vit_model_name,
        prefetch_factor=getattr(opt, "prefetch_factor", 2),
    )

    bs_feature_builder = BSChannelFeatureBuilder(opt, device=device)
    bs_allocator = BSSubcarrierAllocator(opt).to(device)
    uplink = MultiUserSemanticOFDMAUplink(opt, device=device)
    recon_criterion = build_recon_loss(opt)

    trainable_summary = configure_trainable_modules(bs_allocator, uplink, opt)
    print("[Trainable Summary]")
    for k, v in trainable_summary.items():
        print(f"  {k}: {v}")

    trainable_params = collect_trainable_parameters(bs_allocator, uplink)
    if len(trainable_params) == 0:
        raise ValueError("No trainable parameters found. 请至少打开一个训练开关。")
    print(f"[Params] trainable = {sum(p.numel() for p in trainable_params) / 1e6:.3f} M")

    optimizer = torch.optim.Adam(trainable_params, lr=opt.lr, betas=(opt.beta1, opt.beta2))
    scheduler = networks.get_scheduler(optimizer, opt)

    save_dir = Path(opt.checkpoints_dir) / opt.name
    save_dir.mkdir(parents=True, exist_ok=True)

    start_epoch, history, best_score = maybe_resume(
        opt=opt,
        bs_feature_builder=bs_feature_builder,
        bs_allocator=bs_allocator,
        uplink=uplink,
        optimizer=optimizer,
        scheduler=scheduler,
        save_dir=save_dir,
        device=device,
    )

    extra_config = {
        "patch_scores_dir": extra.patch_scores_dir,
        "max_train_steps_per_epoch": extra.max_train_steps_per_epoch,
        "max_val_steps_per_epoch": extra.max_val_steps_per_epoch,
        "val_freq": extra.val_freq,
        "cudnn_benchmark": str2bool_local(extra.cudnn_benchmark),
        "cached_patch_scores": True,
        "optimized_version": "v2",
    }
    (save_dir / "train_config_cached.json").write_text(
        json.dumps({**vars(opt), **extra_config}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"[Train] save_dir = {save_dir}")
    print(f"[Cache] patch_scores_dir = {extra.patch_scores_dir}")
    print(f"[Mode] equalizer={opt.equalizer}, bs_channel_feature_mode={opt.bs_channel_feature_mode}, fixed_alloc_epochs={opt.fixed_alloc_epochs}")

    last_val_metrics = {"total_loss": float("nan"), "recon_loss": float("nan"), "fairness_loss": float("nan"), "sharpness_loss": float("nan"), "psnr": float("nan")}

    for epoch in range(start_epoch, int(opt.epochs) + 1):
        t0 = time.time()
        train_metrics = run_one_epoch(
            loader=train_loader,
            bs_feature_builder=bs_feature_builder,
            bs_allocator=bs_allocator,
            uplink=uplink,
            optimizer=optimizer,
            recon_criterion=recon_criterion,
            device=device,
            opt=opt,
            train=True,
            epoch=epoch,
            max_steps=int(extra.max_train_steps_per_epoch),
        )

        do_val = int(extra.val_freq) > 0 and (epoch % int(extra.val_freq) == 0)
        if do_val:
            def _val_call():
                with torch.no_grad():
                    return run_one_epoch(
                        loader=test_loader,
                        bs_feature_builder=bs_feature_builder,
                        bs_allocator=bs_allocator,
                        uplink=uplink,
                        optimizer=optimizer,
                        recon_criterion=recon_criterion,
                        device=device,
                        opt=opt,
                        train=False,
                        epoch=epoch,
                        max_steps=int(extra.max_val_steps_per_epoch),
                    )
            val_metrics = run_validation_with_optional_fixed_rng(_val_call, opt, device)
            last_val_metrics = val_metrics
        else:
            val_metrics = last_val_metrics

        if opt.lr_policy == "plateau":
            scheduler.step(val_metrics["total_loss"] if do_val else train_metrics["total_loss"])
        else:
            scheduler.step()

        lr_cur = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        epoch_log = {
            "epoch": epoch,
            "lr": lr_cur,
            "train_total_loss": train_metrics["total_loss"],
            "train_recon_loss": train_metrics["recon_loss"],
            "train_fairness_loss": train_metrics["fairness_loss"],
            "train_sharpness_loss": train_metrics["sharpness_loss"],
            "train_psnr": train_metrics["psnr"],
            "val_total_loss": val_metrics["total_loss"],
            "val_recon_loss": val_metrics["recon_loss"],
            "val_fairness_loss": val_metrics.get("fairness_loss", float("nan")),
            "val_sharpness_loss": val_metrics.get("sharpness_loss", float("nan")),
            "val_psnr": val_metrics["psnr"],
            "alloc_temperature": train_metrics.get("alloc_temperature", float("nan")),
            "lambda_sharpness_eff": train_metrics.get("lambda_sharpness_eff", float("nan")),
            "fixed_alloc": bool(train_metrics.get("fixed_alloc", 0.0)),
            "elapsed_sec": elapsed,
        }
        history.append(epoch_log)

        print(
            f"[Epoch {epoch:03d}] lr={lr_cur:.6e} | "
            f"train_total={train_metrics['total_loss']:.4f}, train_psnr={train_metrics['psnr']:.2f}dB | "
            f"val_total={val_metrics['total_loss']:.4f}, val_psnr={val_metrics['psnr']:.2f}dB | "
            f"time={elapsed:.1f}s"
        )

        save_checkpoint(save_dir / "latest.pt", epoch, bs_feature_builder, bs_allocator, uplink, optimizer, scheduler, history, best_score, opt, extra_config)
        if epoch % int(opt.save_freq) == 0:
            save_checkpoint(save_dir / f"epoch_{epoch:03d}.pt", epoch, bs_feature_builder, bs_allocator, uplink, optimizer, scheduler, history, best_score, opt, extra_config)

        if do_val:
            current_score = val_metrics["total_loss"] if opt.best_metric == "val_loss" else val_metrics["psnr"]
            is_better = current_score < best_score if opt.best_metric == "val_loss" else current_score > best_score
            if is_better:
                best_score = current_score
                save_checkpoint(save_dir / "best.pt", epoch, bs_feature_builder, bs_allocator, uplink, optimizer, scheduler, history, best_score, opt, extra_config)
                print(f"[Best] {opt.best_metric} updated -> {best_score:.6f}")

        (save_dir / "history_cached.json").write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[Done] Cached patch-score training finished.")


if __name__ == "__main__":
    main()
