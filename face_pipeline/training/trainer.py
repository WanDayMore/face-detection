"""3-Stage Progressive LIAE-UD Trainer (Stage A -> B -> C), live 4-column preview grids, and resumable retraining."""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from face_pipeline.storage.schemas import TrainingConfig, TrainingRunMeta, TrimWindow
from face_pipeline.storage.workspace import WorkspaceManager, atomic_write_bytes

from .augmentations import DenseFacesetDataset
from .losses import (
    VGGPerceptualLoss,
    hinge_discriminator_loss,
    hinge_generator_loss,
    mask_bce_dice_loss,
    priority_weighted_recon_loss,
)
from .model import LIAEUDModel, ModelEMA, PatchGANDiscriminator
from .presets import stage_for_step

ProgressCallback = Callable[[float, int, int, int, int, float, str], None]


def _atomic_torch_save(payload: dict, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp.{uuid.uuid4().hex[:8]}"
    try:
        torch.save(payload, str(tmp))
        for attempt in range(6):
            try:
                os.replace(tmp, dest)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.025 * (attempt + 1))
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _tensor_to_bgr_u8(t: torch.Tensor) -> np.ndarray:
    arr = t.detach().float().clamp(0.0, 1.0).cpu().numpy()
    if arr.ndim == 3 and arr.shape[0] == 3:
        rgb = np.transpose(arr, (1, 2, 0))
        return cv2.cvtColor((rgb * 255.0).astype(np.uint8), cv2.COLOR_RGB2BGR)
    if arr.ndim == 3 and arr.shape[0] == 1:
        gray = (arr[0] * 255.0).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    raise ValueError(f"Unexpected tensor shape for preview: {arr.shape}")


def render_preview_grid(
    ema_model: LIAEUDModel,
    preview_tensors: torch.Tensor,
    *,
    step: int,
    target_steps: int,
    stage: str,
    loss_val: float,
    dest_path: Path,
) -> Path:
    """Render a 4-column comparison grid: Target Orig | Target Recon | Source->Target Swap | Pred Mask."""
    ema_model.eval()
    with torch.no_grad():
        dst_rgb, _, swap_rgb, swap_mask = ema_model.forward_target(preview_tensors)

    rows: list[np.ndarray] = []
    n = preview_tensors.shape[0]
    for i in range(n):
        c0 = _tensor_to_bgr_u8(preview_tensors[i])
        c1 = _tensor_to_bgr_u8(dst_rgb[i])
        c2 = _tensor_to_bgr_u8(swap_rgb[i])
        c3 = _tensor_to_bgr_u8(swap_mask[i])
        rows.append(np.hstack([c0, c1, c2, c3]))

    body = np.vstack(rows)
    header_h = 30
    header = np.full((header_h, body.shape[1], 3), (18, 24, 38), dtype=np.uint8)
    title = (
        f"Step {step}/{target_steps} | Stage {stage} | Loss {loss_val:.4f}   "
        f"[1: Target Orig | 2: Target Recon | 3: Swapped (EMA) | 4: Mask]"
    )
    cv2.putText(
        header,
        title,
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (230, 240, 255),
        1,
        cv2.LINE_AA,
    )
    grid = np.vstack([header, body])
    ok, buf = cv2.imencode(".png", grid)
    if ok:
        atomic_write_bytes(dest_path, buf.tobytes())
    return dest_path


def _reseed_dataloader_worker(worker_id: int) -> None:
    """Ensure each DataLoader worker has an independent NumPy RNG and single-threaded OpenCV (fork-safe)."""
    cv2.setNumThreads(1)
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "reseed"):
        info.dataset.reseed(int(info.seed % (2**31 - 1)) + worker_id * 997)


def _build_training_loader(
    ds: DenseFacesetDataset,
    batch_size: int,
    *,
    use_cuda: bool,
) -> DataLoader:
    # Size background CPU workers dynamically so T4 (2 vCPU) isn't oversubscribed while L4/A100 stay saturated
    if use_cuda and os.name != "nt" and len(ds) >= 8:
        cpus = os.cpu_count() or 2
        num_workers = 2 if cpus >= 6 else 1
    else:
        num_workers = 0
    kwargs: dict = {
        "batch_size": batch_size,
        "sampler": ds.build_balanced_sampler(num_samples=max(batch_size * 64, len(ds))),
        "drop_last": False,
        "num_workers": num_workers,
        "pin_memory": use_cuda,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
        kwargs["worker_init_fn"] = _reseed_dataloader_worker
    return DataLoader(ds, **kwargs)


def _make_adamw(params, *, lr: float, use_cuda: bool) -> torch.optim.AdamW:
    """Create fused AdamW on CUDA (single multi-tensor kernel) with safe fallback."""
    if use_cuda:
        try:
            return torch.optim.AdamW(params, lr=lr, betas=(0.5, 0.999), weight_decay=1e-4, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(params, lr=lr, betas=(0.5, 0.999), weight_decay=1e-4)


class LIAEUDTrainer:
    """Executes resumable 3-stage progressive LIAE-UD training & unlimited retraining batches."""

    def __init__(
        self,
        workspace: WorkspaceManager,
        *,
        device: Literal["auto", "cpu", "cuda"] = "auto",
    ) -> None:
        self.ws = workspace
        if device == "cuda" or (device == "auto" and torch.cuda.is_available()):
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

    def _select_diverse_preview_tensors(self, dst_ds: DenseFacesetDataset, max_rows: int = 6) -> torch.Tensor:
        """Pick up to `max_rows` target samples from distinct pose/expression clusters."""
        seen_clusters: set[int] = set()
        picked: list[int] = []
        for idx, item in enumerate(dst_ds.samples):
            cid = int(item.get("cluster_id", 0))
            if cid not in seen_clusters:
                seen_clusters.add(cid)
                picked.append(idx)
                if len(picked) >= max_rows:
                    break
        if len(picked) < min(max_rows, len(dst_ds)):
            for idx in range(len(dst_ds)):
                if idx not in picked:
                    picked.append(idx)
                    if len(picked) >= min(max_rows, len(dst_ds)):
                        break

        tensors: list[torch.Tensor] = []
        for idx in picked:
            img_bgr, _, _ = dst_ds._load_raw(idx)
            rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensors.append(torch.from_numpy(np.transpose(rgb, (2, 0, 1))))
        return torch.stack(tensors, dim=0).to(self.device)

    def export_inference_bundle(
        self,
        ema_model: LIAEUDModel,
        meta: TrainingRunMeta,
        dest_path: Path,
    ) -> Path:
        payload = {
            "format": "liae_ud_v2",
            "run_id": meta.run_id,
            "project_id": meta.project_id,
            "track_id": meta.track_id,
            "step": meta.current_step,
            "hparams": ema_model.model_hparams(),
            "ema_state_dict": {k: v.detach().cpu() for k, v in ema_model.state_dict().items()},
        }
        _atomic_torch_save(payload, dest_path)
        return dest_path

    def train(
        self,
        project_id: str,
        run_id: str,
        src_faceset_dir: Path | str,
        dst_faceset_dir: Path | str,
        *,
        track_id: int = 1,
        source_dataset_id: str = "default",
        config: TrainingConfig | None = None,
        trim_window: TrimWindow | None = None,
        progress_cb: ProgressCallback | None = None,
    ) -> TrainingRunMeta:
        run_dir = self.ws.training_run_dir(project_id, run_id)
        previews_dir = run_dir / "previews"
        previews_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = run_dir / "checkpoint.pt"
        inf_path = run_dir / "inference.pt"
        metrics_path = run_dir / "metrics.jsonl"

        # Load existing run meta (if extending / resuming) or initialize new run
        try:
            meta = self.ws.load_training_run(project_id, run_id)
            cfg = config or meta.config
        except FileNotFoundError:
            cfg = config or TrainingConfig()
            meta = TrainingRunMeta(
                run_id=run_id,
                project_id=project_id,
                track_id=track_id,
                source_dataset_id=source_dataset_id,
                status="running",
                current_step=0,
                target_steps=cfg.total_steps,
                current_stage="A",
                config=cfg,
            )

        src_ds = DenseFacesetDataset(
            src_faceset_dir,
            resolution=cfg.resolution,
            eye_mouth_weight=cfg.eye_mouth_weight,
            enable_warp=True,
            enable_relight=True,
            seed=101,
        )
        dst_ds = DenseFacesetDataset(
            dst_faceset_dir,
            resolution=cfg.resolution,
            eye_mouth_weight=cfg.eye_mouth_weight,
            enable_warp=True,
            enable_relight=True,
            seed=202,
        )

        use_amp = self.device.type == "cuda"
        model = LIAEUDModel(
            resolution=cfg.resolution,
            ae_dims=cfg.ae_dims,
            e_dims=cfg.e_dims,
            d_dims=cfg.d_dims,
        ).to(self.device)
        disc = PatchGANDiscriminator().to(self.device)
        if use_amp:
            model = model.to(memory_format=torch.channels_last)
            disc = disc.to(memory_format=torch.channels_last)
        ema = ModelEMA(model, decay=0.995)

        opt_g = _make_adamw(model.parameters(), lr=cfg.lr, use_cuda=use_amp)
        opt_d = _make_adamw(disc.parameters(), lr=cfg.lr, use_cuda=use_amp)

        start_step = 0
        if ckpt_path.is_file():
            saved = torch.load(str(ckpt_path), map_location=self.device, weights_only=False)
            model.load_state_dict(saved["model"])
            ema.load_state_dict(saved["ema"])
            if "disc" in saved:
                disc.load_state_dict(saved["disc"])
            if "opt_g" in saved:
                opt_g.load_state_dict(saved["opt_g"])
            if "opt_d" in saved:
                opt_d.load_state_dict(saved["opt_d"])
            start_step = int(saved.get("step", 0))

        # Support explicit Extend / Retrain batches beyond previous target_steps
        if cfg.extend_steps > 0:
            target_steps = start_step + cfg.extend_steps
        else:
            target_steps = max(start_step, cfg.total_steps)

        meta.status = "running"
        meta.current_step = start_step
        meta.target_steps = target_steps
        meta.config = cfg
        if trim_window is not None:
            meta.trim_window = trim_window
        self.ws.save_training_run(meta)

        vgg_loss_fn = VGGPerceptualLoss(enabled=cfg.use_vgg_loss).to(self.device)
        if use_amp:
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

        preview_tensors = self._select_diverse_preview_tensors(dst_ds, max_rows=6)
        if use_amp:
            preview_tensors = preview_tensors.to(memory_format=torch.channels_last)
        eff_batch = min(cfg.batch_size, max(2, min(len(src_ds), len(dst_ds)) * 2))

        current_stage: Literal["A", "B", "C"] = stage_for_step(start_step, target_steps, cfg)
        src_ds.set_stage_flags(current_stage)
        dst_ds.set_stage_flags(current_stage)
        src_loader = _build_training_loader(src_ds, eff_batch, use_cuda=use_amp)
        dst_loader = _build_training_loader(dst_ds, eff_batch, use_cuda=use_amp)
        src_iter = iter(src_loader)
        dst_iter = iter(dst_loader)

        def next_batch(it, loader):
            try:
                return next(it), it
            except StopIteration:
                it = iter(loader)
                return next(it), it

        t_start = time.perf_counter()
        last_report_t = t_start
        report_interval_sec = 10.0 if use_amp else 1.5
        latest_loss = meta.latest_loss or 0.0

        try:
            for step in range(start_step + 1, target_steps + 1):
                stage = stage_for_step(step - 1, target_steps, cfg)
                if stage != current_stage or step == start_step + 1:
                    stage_changed = stage != current_stage
                    current_stage = stage
                    src_ds.set_stage_flags(stage)
                    dst_ds.set_stage_flags(stage)
                    # Rebuild worker loaders on stage change so background workers inherit new enable_warp flag
                    if stage_changed and use_amp and (src_loader.num_workers > 0 or dst_loader.num_workers > 0):
                        del src_iter, dst_iter
                        src_loader = _build_training_loader(src_ds, eff_batch, use_cuda=use_amp)
                        dst_loader = _build_training_loader(dst_ds, eff_batch, use_cuda=use_amp)
                        src_iter = iter(src_loader)
                        dst_iter = iter(dst_loader)
                    lr_now = cfg.lr * (0.35 if stage == "C" else 1.0)
                    for pg in opt_g.param_groups:
                        pg["lr"] = lr_now
                    for pg in opt_d.param_groups:
                        pg["lr"] = lr_now

                sb, src_iter = next_batch(src_iter, src_loader)
                db, dst_iter = next_batch(dst_iter, dst_loader)

                mem_fmt = torch.channels_last if use_amp else torch.contiguous_format
                s_inp = sb["inp"].to(self.device, non_blocking=use_amp, memory_format=mem_fmt)
                s_tgt = sb["tgt"].to(self.device, non_blocking=use_amp, memory_format=mem_fmt)
                s_mask = sb["mask"].to(self.device, non_blocking=use_amp)
                s_prio = sb["prio"].to(self.device, non_blocking=use_amp)

                d_inp = db["inp"].to(self.device, non_blocking=use_amp, memory_format=mem_fmt)
                d_tgt = db["tgt"].to(self.device, non_blocking=use_amp, memory_format=mem_fmt)
                d_mask = db["mask"].to(self.device, non_blocking=use_amp)
                d_prio = db["prio"].to(self.device, non_blocking=use_amp)

                use_gan_now = cfg.use_gan_loss and stage in ("B", "C")
                use_vgg_now = cfg.use_vgg_loss and stage in ("B", "C")

                is_final = step == target_steps
                need_preview = (step % cfg.preview_interval == 0) or is_final
                now = time.perf_counter()
                need_progress = bool(progress_cb and (now - last_report_t >= report_interval_sec or is_final))
                need_scalars = need_preview or need_progress

                # --- 1. Single Generator Forward Pass (2 decodes only; skips discarded swap decode) ---
                opt_g.zero_grad(set_to_none=True)
                with torch.amp.autocast(self.device.type, enabled=use_amp, dtype=amp_dtype):
                    s_pred, s_pmask = model.forward_source(s_inp)
                    d_pred, d_pmask, _, _ = model.forward_target(d_inp, compute_swap=False)

                # --- 2. Discriminator Update (Stages B & C, reusing detached generator outputs) ---
                d_loss_t: torch.Tensor | None = None
                if use_gan_now:
                    opt_d.zero_grad(set_to_none=True)
                    with torch.amp.autocast(self.device.type, enabled=use_amp, dtype=amp_dtype):
                        real_batch = torch.cat([s_tgt, d_tgt], dim=0)
                        fake_batch = torch.cat([s_pred.detach(), d_pred.detach()], dim=0)
                        d_loss = hinge_discriminator_loss(disc(real_batch), disc(fake_batch))
                    scaler.scale(d_loss).backward()
                    scaler.step(opt_d)
                    d_loss_t = d_loss.detach()

                # --- 3. Generator Loss & Backward (freeze disc params so no wasted disc grads) ---
                if use_gan_now:
                    disc.requires_grad_(False)
                try:
                    with torch.amp.autocast(self.device.type, enabled=use_amp, dtype=amp_dtype):
                        loss_src = priority_weighted_recon_loss(s_pred, s_tgt, s_mask, s_prio)
                        loss_dst = priority_weighted_recon_loss(d_pred, d_tgt, d_mask, d_prio)
                        loss_mask = 0.35 * (
                            mask_bce_dice_loss(s_pmask, s_mask) + mask_bce_dice_loss(d_pmask, d_mask)
                        )

                        total_g = loss_src + loss_dst + loss_mask

                        v_loss_t: torch.Tensor | None = None
                        if use_vgg_now:
                            v_loss = 0.08 * (vgg_loss_fn(s_pred, s_tgt) + vgg_loss_fn(d_pred, d_tgt))
                            total_g = total_g + v_loss
                            v_loss_t = v_loss.detach()

                        g_adv_t: torch.Tensor | None = None
                        if use_gan_now:
                            gan_w = 0.015 if stage == "B" else 0.010
                            g_adv = gan_w * hinge_generator_loss(disc(torch.cat([s_pred, d_pred], dim=0)))
                            total_g = total_g + g_adv
                            g_adv_t = g_adv.detach()

                    scaler.scale(total_g).backward()
                finally:
                    if use_gan_now:
                        disc.requires_grad_(True)

                scaler.unscale_(opt_g)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(opt_g)
                scaler.update()

                ema.update(model)
                meta.current_step = step
                meta.current_stage = stage

                if need_scalars:
                    latest_loss = float(total_g.detach().item())
                    meta.latest_loss = round(latest_loss, 5)

                if need_preview:
                    prev_name = f"step_{step:06d}.png"
                    render_preview_grid(
                        ema.shadow,  # type: ignore[arg-type]
                        preview_tensors,
                        step=step,
                        target_steps=target_steps,
                        stage=stage,
                        loss_val=latest_loss,
                        dest_path=previews_dir / prev_name,
                    )
                    rel_prev = f"training_runs/{run_id}/previews/{prev_name}"
                    meta.latest_preview_rel_path = rel_prev
                    if rel_prev not in meta.preview_rel_paths:
                        meta.preview_rel_paths.append(rel_prev)

                    # Append structured metrics record
                    rec = {
                        "step": step,
                        "stage": stage,
                        "total_loss": round(latest_loss, 5),
                        "src_loss": round(float(loss_src.detach().item()), 5),
                        "dst_loss": round(float(loss_dst.detach().item()), 5),
                        "mask_loss": round(float(loss_mask.detach().item()), 5),
                        "vgg_loss": round(float(v_loss_t.item()), 5) if v_loss_t is not None else 0.0,
                        "g_gan_loss": round(float(g_adv_t.item()), 5) if g_adv_t is not None else 0.0,
                        "d_loss": round(float(d_loss_t.item()), 5) if d_loss_t is not None else 0.0,
                    }
                    with open(metrics_path, "a", encoding="utf-8") as mfh:
                        mfh.write(json.dumps(rec) + "\n")

                if step % cfg.checkpoint_interval == 0 or is_final:
                    _atomic_torch_save(
                        {
                            "step": step,
                            "stage": stage,
                            "hparams": model.model_hparams(),
                            "model": model.state_dict(),
                            "ema": ema.state_dict(),
                            "disc": disc.state_dict(),
                            "opt_g": opt_g.state_dict(),
                            "opt_d": opt_d.state_dict(),
                        },
                        ckpt_path,
                    )
                    self.export_inference_bundle(ema.shadow, meta, inf_path)  # type: ignore[arg-type]
                    meta.checkpoint_rel_path = f"training_runs/{run_id}/checkpoint.pt"
                    meta.inference_rel_path = f"training_runs/{run_id}/inference.pt"
                    self.ws.save_training_run(meta)

                if need_progress and progress_cb is not None:
                    sps = (step - start_step) / max(1e-3, now - t_start)
                    progress_cb(
                        min(0.99, step / max(1, target_steps)),
                        step,
                        target_steps,
                        step,
                        target_steps,
                        sps,
                        f"Training Stage {stage} · Step {step}/{target_steps} · Loss {latest_loss:.4f}",
                    )
                    last_report_t = now

            meta.status = "completed"
            self.ws.save_training_run(meta)
            return meta
        except Exception:
            meta.status = "failed"
            self.ws.save_training_run(meta)
            raise
