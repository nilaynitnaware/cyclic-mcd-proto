"""Shared SEM family specifications."""

from __future__ import annotations

from typing import Tuple


def expected_density_for_sem_type(sem_type: str) -> float:
    if sem_type == "SEM1":
        return 3.0
    if sem_type == "SEM2":
        return 5.0
    raise ValueError(f"Unknown sem_type={sem_type!r}. Expected 'SEM1' or 'SEM2'.")


def weight_params_for_sem_type(sem_type: str) -> Tuple[float, float, float]:
    if sem_type == "SEM1":
        return 0.2, 0.9, 0.5
    if sem_type == "SEM2":
        return 0.05, 1.0, 0.7
    raise ValueError(f"Unknown sem_type={sem_type!r}. Expected 'SEM1' or 'SEM2'.")
