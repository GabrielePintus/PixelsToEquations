import csv
import math
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import lance
import numpy as np
import torch
import yaml
from PIL import Image
from safetensors.torch import load_file

from pixels_to_equations.data.dataset import Clips
from pixels_to_equations.data.generation import generate
from pixels_to_equations.data.lotka_volterra.rendering import DotRenderer
from pixels_to_equations.extraction import extract
from pixels_to_equations.models import CNNEncoder

ROOT = Path(__file__).resolve().parents[1]


def test_cpu_pipeline(tmp_path):
    data = tmp_path / "data"
    cfg = yaml.safe_load((ROOT / "configs/data/lotka_volterra.yaml").read_text())
    generate(
        cfg
        | {
            "output": str(data),
            "families": 10,
            "replicas": 2,
            "steps": 8,
            "workers": 1,
            "fractions": [0.6, 0.2, 0.2],
        }
    )
    frames = lance.dataset(str(data / "frames.lance"))
    assert frames.count_rows() == 160
    assert lance.dataset(str(data / "states.lance")).count_rows() == 80
    images = frames.take([0, 8], columns=["image"])["image"].to_pylist()
    assert images[0] != images[1]
    image = Image.open(BytesIO(images[0]))
    assert image.size == (112, 112) and image.format == "WEBP"
    state = lance.dataset(str(data / "states.lance")).take([0]).to_pylist()[0]
    rng = np.random.default_rng([cfg["seed"], 0, 0, 0x52454E44])
    raw = DotRenderer(**cfg["renderer"]).render([state["prey"], state["predator"]], rng)
    assert image.tobytes() == raw.tobytes()
    assert not Clips(data, "train", packed=True).packed
    dense = Clips(data, "train", rollout_steps=0)
    direct = Clips(data, "train", context_frames=2, frame_skip=4, rollout_steps=1)
    # The last window in video 0 ends at its last frame.
    assert torch.equal(direct[2][1], torch.cat([dense[6][0], dense[7][0]]))
    assert torch.equal(direct[3][0, :3], dense[8][0])
    config = yaml.safe_load((ROOT / "configs/training/lotka_volterra.yaml").read_text())
    config["data"].update(root=str(data), num_workers=0, batch_size=4)
    config["trainer"].update(
        default_root_dir=str(tmp_path / "runs"),
        accelerator="cpu",
        max_steps=5,
        val_check_interval=1,
        logger={
            "class_path": "lightning.pytorch.loggers.CSVLogger",
            "init_args": {"save_dir": str(tmp_path / "logs")},
        },
        enable_progress_bar=False,
        log_every_n_steps=1,
    )
    config["trainer"]["callbacks"][1]["init_args"]["every_n_train_steps"] = 1
    path = tmp_path / "training.yaml"
    path.write_text(yaml.safe_dump(config))
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/train.py"), "fit", "--config", str(path)], check=True
    )
    with next(tmp_path.glob("logs/**/metrics.csv")).open() as file:
        logged = list(csv.DictReader(file))
    phases = [float(row["train/exploitation"]) for row in logged if row["train/exploitation"]]
    assert phases == [0, 0, 1, 1, 1]
    for metric in [
        "latent/twonn_dimension",
        "latent/covariance_rank",
        "latent/participation_ratio",
        "latent/mean_displacement",
        "latent/mean_cosine_similarity",
        "latent/mean_vector_norm",
        "probe/prey_r2",
        "probe/predator_r2",
        "probe/mean_r2",
        "val/skill_score",
        "optimization/encoder_gradient_norm",
        "optimization/predictor_gradient_norm",
        "fereg/gradient_norm",
    ]:
        assert any(row[metric] and math.isfinite(float(row[metric])) for row in logged), metric
    ckpt = next(tmp_path.glob("runs/*/checkpoints/best.ckpt"))
    assert (ckpt.parent / "step_00001.ckpt").exists()
    assert torch.load(ckpt.with_name("last.ckpt"), weights_only=True)["global_step"] == 5
    out = extract(ckpt, batch_size=17)
    encoder = CNNEncoder(**config["model"]["encoder"]["init_args"])
    weights = torch.load(ckpt, weights_only=True)["state_dict"]
    encoder.load_state_dict(
        {k.removeprefix("encoder."): v for k, v in weights.items() if k.startswith("encoder.")}
    )
    families = set()
    for split, n in [("train", 12), ("val", 4), ("test", 4)]:
        result = load_file(out / f"{split}.safetensors")
        assert result["latents"].shape == (n, 8, 16)
        assert result["latents"].dtype == torch.bfloat16
        ids = set(result["family_id"].tolist())
        assert not families.intersection(ids)
        families.update(ids)
        clips = Clips(data, split, rollout_steps=0)
        assert result["trajectory_id"].tolist() == clips.videos.tolist()
        expected = encoder(clips[7].float() / 255)
        torch.testing.assert_close(
            result["latents"][0, 7].float(), expected[0], rtol=0.005, atol=0.0001
        )
    assert len(families) == 10


def test_generation_is_independent_of_worker_count(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs/data/lotka_volterra.yaml").read_text())
    cfg.update(families=6, fractions=[0.5, 0.25, 0.25], steps=5, replicas=2)
    for workers in (1, 2):
        generate(cfg | {"workers": workers, "output": str(tmp_path / str(workers))})
    for name in ("states.lance", "frames.lance"):
        serial, parallel = [
            lance.dataset(str(tmp_path / run / name)).to_table() for run in ("1", "2")
        ]
        assert serial.equals(parallel)


def test_optional_jpeg_packing(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs/data/lotka_volterra.yaml").read_text())
    data = tmp_path / "jpeg"
    generate(
        cfg
        | {
            "storage": {"format": "jpeg"},
            "output": str(data),
            "families": 10,
            "steps": 8,
            "workers": 1,
            "replicas": 1,
        }
    )
    direct = Clips(data, "train", context_frames=2, frame_skip=4, rollout_steps=1, packed=True)
    # Duplicate clips and overlapping context windows must survive packing in order.
    indices = [3, 0, 1, 0]
    packed = direct.read_batch(indices, packed=True)
    reference = torch.stack([direct[i] for i in indices])
    assert len(packed.sizes) < packed.indices.numel()
    assert torch.equal(packed.decode("cpu"), reference)
    if torch.cuda.is_available():
        pinned = packed.pin_memory()
        assert pinned.payload.is_pinned() and pinned.indices.is_pinned()
        delta = (pinned.decode("cuda").cpu().float() - reference.float()).abs()
        assert delta.mean() < 1
