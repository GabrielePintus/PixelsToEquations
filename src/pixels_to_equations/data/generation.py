"""Generate physical states once per family and stream independent renderings into Lance."""

import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from io import BytesIO
from itertools import batched
from multiprocessing import get_context
from pathlib import Path

import lance
import numpy as np
import pyarrow as pa
from tqdm import tqdm

from .lotka_volterra.rendering import DotRenderer
from .lotka_volterra.simulation import LotkaVolterra
from .projectile_motion.rendering import BallRenderer
from .projectile_motion.simulation import ProjectileMotion

ENVIRONMENTS = {
    "lotka_volterra": (LotkaVolterra, DotRenderer, ("prey", "predator")),
    "projectile_motion": (ProjectileMotion, BallRenderer, ("x", "y", "vx", "vy")),
}


def encode(image, *, format="webp", **options):
    buf = BytesIO()
    if format == "webp":
        options.setdefault("lossless", True)
        options.setdefault("method", 4)
    elif format == "jpeg":
        options.setdefault("quality", 90)
        options.setdefault("subsampling", 0)
    else:
        raise ValueError(f"Unknown image format: {format}")
    image.save(buf, format.upper(), **options)
    return buf.getvalue()


def split_families(count, fractions, seed):
    if len(fractions) != 3 or min(fractions) <= 0 or not np.isclose(sum(fractions), 1):
        raise ValueError("Expected three positive split fractions summing to one")
    exact = np.array(fractions) * count
    sizes = exact.astype(int)
    sizes[np.argsort(sizes - exact, kind="stable")[: count - sizes.sum()]] += 1
    if not sizes.all():
        raise ValueError("Increase families to populate all splits")
    ids = np.random.default_rng([seed, 0x53504C49]).permutation(count)
    labels = np.empty(count, dtype="U5")
    labels[ids] = np.repeat(["train", "val", "test"], sizes)
    return labels.tolist()


def render_family(job):
    cfg, renderer, family, states = job
    images = []
    for replica in range(cfg["replicas"]):
        video = family * cfg["replicas"] + replica
        for t, state in enumerate(states):
            rng = np.random.default_rng([cfg["seed"], video, t, 0x52454E44])
            images.append(encode(renderer.render(state, rng), **cfg["storage"]))
    return images


def generate(cfg):
    root = Path(cfg["output"])
    n, r, t = cfg["families"], cfg["replicas"], cfg["steps"]
    if min(r, cfg["workers"], cfg["fps"]) <= 0 or t < 2:
        raise ValueError("Invalid generation dimensions")
    splits = split_families(n, cfg["fractions"], cfg["seed"])
    environment = cfg.get("environment", "lotka_volterra")
    if environment not in ENVIRONMENTS:
        raise ValueError(f"Unknown environment: {environment}")
    simulation, rendering, columns = ENVIRONMENTS[environment]
    system = simulation(**cfg["system"])
    renderer = rendering(**cfg["renderer"])
    if (
        isinstance(renderer, BallRenderer)
        and system.margin * min(renderer.width, renderer.height) <= renderer.radius
    ):
        raise ValueError("Increase the flight margin to keep the ball fully visible")
    root.mkdir(parents=True, exist_ok=False)
    workers = min(n, cfg["workers"])
    simulate = partial(system.simulate, cfg["seed"], steps=t, fps=cfg["fps"])
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        # Ordered results preserve the family IDs used by the renderer and split assignments.
        trajectories = pool.map(simulate, range(n))
        states = np.stack(list(tqdm(trajectories, total=n, desc="Simulating")))
        lance.write_dataset(
            pa.table(
                {
                    "family_id": np.repeat(np.arange(n), t),
                    "frame_id": np.tile(np.arange(t), n),
                    **{name: states[:, :, i].ravel() for i, name in enumerate(columns)},
                }
            ),
            str(root / "states.lance"),
        )
        schema = pa.schema(
            [
                ("trajectory_id", pa.int32()),
                ("frame_id", pa.int32()),
                ("split", pa.string()),
                ("image", pa.binary()),
            ]
        )

        def batches():
            for ids in batched(range(n), workers * 2):
                jobs = ((cfg, renderer, i, states[i]) for i in ids)
                for i, images in zip(ids, pool.map(render_family, jobs), strict=True):
                    yield pa.record_batch(
                        [
                            np.repeat(np.arange(i * r, (i + 1) * r), t),
                            np.tile(np.arange(t), r),
                            [splits[i]] * (r * t),
                            images,
                        ],
                        schema=schema,
                    )

        reader = pa.RecordBatchReader.from_batches(
            schema, tqdm(batches(), total=n, desc="Rendering")
        )
        frames = lance.write_dataset(reader, str(root / "frames.lance"), max_rows_per_file=32768)
    if frames.count_rows() != n * r * t:
        raise RuntimeError("Incomplete frame dataset")
    metadata = {"config": cfg, "splits": splits, "frame_version": frames.version}
    (root / "metadata.json").write_text(json.dumps(metadata, indent=2))
