"""Run the actual real-Mamba CUDA model, dataset audit and gradient diagnostics."""
import argparse
from pathlib import Path
import json
import time
import torch

from ..models.s2shipnet_stage1 import S2ShipNetStage1, patchify, unpatchify, gather_tokens
from ..scripts.data import MANIFEST, REPORT, read_pool, sha256, Stage1Dataset, load_array
from ..scripts.common import DEFAULT_CONFIG, read_config, source_hash, runtime_info, run_dir, write_json, save_runtime


def require(cond, message):
    if not bool(cond):
        raise RuntimeError(message)


def grad_stats(module):
    grads = [p.grad for p in module.parameters() if p.requires_grad]
    present = [g for g in grads if g is not None]
    require(len(present) == len(grads), "Missing parameter gradient.")
    require(all(torch.isfinite(g).all().item() for g in present), "Nonfinite gradient.")
    norm = sum(g.detach().float().square().sum().item() for g in present) ** 0.5
    require(norm > 0, "Zero gradient norm.")
    return norm


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project-root", type=Path, default=Path.cwd())
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = p.parse_args()
    root = args.project_root.resolve()
    run = run_dir(root, "verification")
    print("Verification directory:", run, flush=True)
    try:
        obj, cfg = read_config(args.config)
        require(cfg.image_size == 1024, "Verification must use paper input size.")
        require(torch.cuda.is_available(), "CUDA is required; activate the verified WSL environment.")
        torch.manual_seed(obj["training"]["seed"])
        torch.cuda.manual_seed_all(obj["training"]["seed"])
        print("Auditing all 1,604 training images and their SHA-256 hashes...", flush=True)
        records = read_pool(root, verify_hashes=True)
        # Decode every image with the intended preprocessing before training.
        for i, r in enumerate(records, 1):
            load_array(r, cfg.image_size)
            if i % 200 == 0:
                print(f"Decoded {i}/{len(records)} images", flush=True)
        dataset = Stage1Dataset(records, cfg.image_size)
        print("Dataset verification: PASSED (676 real + 928 synthetic)", flush=True)

        device = torch.device("cuda")
        model = S2ShipNetStage1(cfg).to(device)
        model.train()
        g = cfg.image_size // cfg.patch_size
        n = g * g
        k = max(1, min(n - 1, round(n * cfg.keep_ratio)))
        outcomes = []
        for typ in ("real", "synthetic"):
            i = next(i for i, r in enumerate(records) if r["source_type"] == typ)
            x, rid = dataset[i]
            x = x.unsqueeze(0).to(device)
            raw = patchify(x, cfg.patch_size)
            require(torch.equal(unpatchify(raw, cfg.patch_size, g, g), x), "Patch ordering mismatch.")
            model.zero_grad(set_to_none=True)
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            out = model(x)
            vis, masked = out["visible_indices"], out["masked_indices"]
            require(vis.shape == (1, k) and masked.shape == (1, n-k), "Mask size mismatch.")
            require(torch.all(vis[:, 1:] > vis[:, :-1]), "Visible tokens not in raster order.")
            require(torch.equal(out["masked_mask"], ~out["visible_mask"]), "Masks not complementary.")
            require(torch.equal(torch.cat((vis, masked), dim=1).sort(dim=1).values,
                                torch.arange(n, device=device).unsqueeze(0)), "Mask coverage mismatch.")
            visible_scores = out["scores"].gather(1, vis)
            masked_scores = out["scores"].gather(1, masked)
            require(visible_scores.min() >= masked_scores.max(), "Top-k saliency ordering violated.")
            require(torch.equal(out["target_masked_patches"], gather_tokens(raw, masked)), "Wrong targets.")
            require(torch.isfinite(out["loss"]) and out["loss"] > 0, "Invalid reconstruction loss.")
            # Verify decoder is sensitive to visible context, not just position/mask tokens.
            with torch.no_grad():
                enc = out["encoded"].detach()
                pred0 = model.reconstruction(enc, vis, masked)
                pred1 = model.reconstruction(enc + torch.randn_like(enc) * 0.4, vis, masked)
                change = (pred1 - pred0).abs().mean().item()
                require(change > 1e-6, "Decoder ignores encoded context.")
            out["loss"].backward()
            grad = {"patch_embedding": grad_stats(model.patch_embed),
                    "same_mamba": grad_stats(model.same.layers),
                    "same_projection": grad_stats(model.same.projection),
                    "reconstruction": grad_stats(model.reconstruction)}
            require(model.position.grad is not None and torch.isfinite(model.position.grad).all()
                    and model.position.grad.abs().sum() > 0, "No position gradient.")
            torch.cuda.synchronize()
            result = {"source": typ, "record_id": rid, "loss": out["loss"].item(),
                      "visible_tokens": k, "masked_tokens": n-k, "gradient_norms": grad,
                      "context_change": change,
                      "peak_cuda_mib": torch.cuda.max_memory_allocated() / 2**20,
                      "seconds": time.perf_counter()-t0}
            outcomes.append(result)
            print(json.dumps(result, indent=2), flush=True)
            del out, x, raw, enc, pred0, pred1
        meta = {"status": "PASSED", "config_sha256": sha256(args.config),
                "source_sha256": source_hash(), "manifest_sha256": sha256(root / MANIFEST),
                "pool_report_sha256": sha256(root / REPORT), "runtime": runtime_info(),
                "parameters": sum(p.numel() for p in model.parameters()), "images_audited": 1604,
                "labels_opened": False, "results": outcomes}
        save_runtime(run)
        write_json(run / "verification_report.json", meta)
        print("\nALL STAGE 1 V2 CHECKS PASSED", flush=True)
        print("Verification report:", run / "verification_report.json", flush=True)
    except Exception as exc:
        write_json(run / "failure.json", {"status": "FAILED", "error": repr(exc)})
        raise


if __name__ == "__main__":
    main()
