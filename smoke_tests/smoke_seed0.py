import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from lib.utils import get_args
from lib.dataset import MLDataset
from models.factory import create_model

def main():
    print("===== CoCo Official Seed 0 Smoke Test =====")

    assert torch.cuda.is_available(), "CUDA unavailable"

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    # Parse official CLI defaults without modifying train.py
    parser = get_args(parsing=False)
    cfg = parser.parse_args([
        "--model", "mlic",
        "--arch", "resnet101",
        "--data", "voc_target3_official",
        "--seed", "0",
        "--img-size", "448",
        "--num-heads", "8",
        "--enc-layers", "1",
        "--dec-layers", "2",
        "--num-steps", "2",
        "--lamda", "1.0",
        "--loss", "asl",
        "--gamma-neg", "0.0",
    ])

    root = ROOT / "data" / "voc_target3_official"

    cfg.label_path = str(root / "label.txt")
    cfg.train_path = str(root / "train.txt")
    cfg.num_classes = 3

    print("GPU:", torch.cuda.get_device_name(0))
    print("Backbone:", cfg.arch)
    print("Labels:", cfg.num_classes)
    print("Image size:", cfg.img_size)
    print("Lambda:", cfg.lamda)

    # Load one real Frozen Train282 sample
    dataset = MLDataset(
        cfg, cfg.train_path, training=True
    )

    sample = dataset[0]

    x = sample["img"].unsqueeze(0).cuda()
    y = torch.as_tensor(
        sample["target"],
        dtype=torch.float32,
        device="cuda"
    ).unsqueeze(0)

    assert x.shape == (1, 3, 448, 448)
    assert y.shape == (1, 3)
    assert y.sum() >= 1

    print("Input shape:", tuple(x.shape))
    print("Target:", y.tolist())

    # Full MLIC: pretrained ResNet101 + Transformer + GNN
    print("Creating official MLIC model...")
    model = create_model(cfg.model, cfg=cfg).cuda()
    model.train()

    torch.cuda.reset_peak_memory_stats()

    # Forward
    print("Running forward...")
    result = model(x, y)

    logits = result["logits"]
    bce = result["bce"]
    ctr = result["ctr"]
    loss = bce + cfg.lamda * ctr

    print("Logits shape:", tuple(logits.shape))
    print("ASL:", float(bce.detach()))
    print("Contrastive:", float(ctr.detach()))
    print("Total loss:", float(loss.detach()))

    assert logits.shape == (1, 3)
    assert torch.isfinite(loss).item(), "Non-finite loss"

    # Backward
    print("Running backward...")
    loss.backward()

    grad_count = sum(
        p.grad is not None
        and torch.isfinite(p.grad).all().item()
        for p in model.parameters()
        if p.requires_grad
    )

    assert grad_count > 0, "No finite gradients"

    torch.cuda.synchronize()

    peak_gib = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    print("Parameters with finite gradients:", grad_count)
    print(f"Peak allocated VRAM: {peak_gib:.3f} GiB")

    print("===================================")
    print("CoCo Forward/Backward: PASS")
    print("===================================")

if __name__ == "__main__":
    main()
