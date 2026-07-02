"""Evaluate all SEM1 best models on one fixed SEM1 graph."""

from __future__ import annotations

import copy
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import RecurrentPPO

from cyclic_mcd_proto.config import PrototypeConfig
from cyclic_mcd_proto.runtime.collector import collect_fixed_horizon_rollout
from cyclic_mcd_proto.sem_family import BicycleSyntheticFamily


ROOT = Path(__file__).resolve().parents[2]
SEM1_ROOT = ROOT / "cyclic_mcd_proto" / "experiments" / "internal_ablations_10node" / "SEM1"
OUT_DIR = ROOT / "cyclic_mcd_proto" / "experiments" / "fixed_graph_sem1_eval"

FIXED_GRAPH_SEED = 314159
ROLLOUT_SEED = 20260430


def _load_cfg(run_dir: Path) -> PrototypeConfig:
    with open(run_dir / "config.json", "r", encoding="utf-8") as f:
        payload = json.load(f)
    cfg = PrototypeConfig(**payload)
    cfg.env_device = "cpu"
    return cfg


def _patch_fixed_sem(cfg: PrototypeConfig):
    family = BicycleSyntheticFamily(
        n_nodes=cfg.n_nodes,
        sem_type="SEM1",
        seed=FIXED_GRAPH_SEED,
        device="cpu",
    )
    fixed_adapter, beta_true = family.sample_sem()
    beta_true = beta_true.astype(np.float32, copy=True)

    original = BicycleSyntheticFamily.sample_sem

    def fixed_sample_sem(self):
        return copy.deepcopy(fixed_adapter), beta_true.copy()

    BicycleSyntheticFamily.sample_sem = fixed_sample_sem
    return original, fixed_adapter, beta_true


def _restore_sample_sem(original) -> None:
    BicycleSyntheticFamily.sample_sem = original


def _metric_row(condition: str, info: dict) -> dict[str, float | str]:
    return {
        "condition": condition,
        "d_shd": float(info.get("d_shd", float("nan"))),
        "normalized_d_shd": float(info.get("normalized_d_shd", float("nan"))),
        "precision": float(info.get("precision", float("nan"))),
        "recall": float(info.get("recall", float("nan"))),
        "f1": float(info.get("f1", float("nan"))),
        "auroc": float(info.get("auroc", float("nan"))),
        "auprc": float(info.get("auprc", float("nan"))),
        "reward_terminal": float(info.get("reward_terminal", float("nan"))),
        "l1_beta": float(info.get("l1_beta", float("nan"))),
        "stability_penalty": float(info.get("stability_penalty", float("nan"))),
    }


def main() -> None:
    run_dirs = sorted(p for p in SEM1_ROOT.iterdir() if p.is_dir() and (p / "best_model.zip").exists())
    if not run_dirs:
        raise RuntimeError(f"No SEM1 best_model.zip files found under {SEM1_ROOT}")

    base_cfg = _load_cfg(run_dirs[0])
    original_sample_sem, fixed_adapter, beta_true = _patch_fixed_sem(base_cfg)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, float | str]] = []
    try:
        fixed_payload = {
            "seed": FIXED_GRAPH_SEED,
            "sem_type": "SEM1",
            "n_nodes": int(base_cfg.n_nodes),
            "beta_true": beta_true.tolist(),
            "true_edge_count": int((np.abs(beta_true) > 1e-8).sum() - np.trace(np.abs(beta_true) > 1e-8)),
            "base_config": asdict(base_cfg),
        }
        with open(OUT_DIR / "fixed_graph.json", "w", encoding="utf-8") as f:
            json.dump(fixed_payload, f, indent=2, sort_keys=True)

        for run_dir in run_dirs:
            cfg = _load_cfg(run_dir)
            model_path = run_dir / "best_model.zip"
            model = RecurrentPPO.load(str(model_path), device="cpu")
            result = collect_fixed_horizon_rollout(
                model=model,
                cfg=cfg,
                n_envs=1,
                seed=ROLLOUT_SEED,
                deterministic=True,
            )
            info = dict(result.final_infos[0])
            row = _metric_row(run_dir.name, info)
            summary_rows.append(row)
            with open(OUT_DIR / f"{run_dir.name}.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "condition": run_dir.name,
                        "model_path": str(model_path),
                        "rollout_seed": ROLLOUT_SEED,
                        "metrics": row,
                        "final_info": info,
                    },
                    f,
                    indent=2,
                    sort_keys=True,
                )
            print(
                f"{run_dir.name}: "
                f"dSHD={row['d_shd']:.3f}, ndSHD={row['normalized_d_shd']:.3f}, "
                f"P={row['precision']:.3f}, R={row['recall']:.3f}, F1={row['f1']:.3f}, "
                f"AUROC={row['auroc']:.3f}, AUPRC={row['auprc']:.3f}"
            )

        with open(OUT_DIR / "summary.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "condition",
                    "d_shd",
                    "normalized_d_shd",
                    "precision",
                    "recall",
                    "f1",
                    "auroc",
                    "auprc",
                    "reward_terminal",
                    "l1_beta",
                    "stability_penalty",
                ],
            )
            writer.writeheader()
            writer.writerows(summary_rows)
        with open(OUT_DIR / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary_rows, f, indent=2, sort_keys=True)
    finally:
        _restore_sample_sem(original_sample_sem)


if __name__ == "__main__":
    np.random.seed(ROLLOUT_SEED)
    torch.manual_seed(ROLLOUT_SEED)
    main()
