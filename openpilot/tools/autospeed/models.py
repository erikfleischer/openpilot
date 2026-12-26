"""Fitted vehicle models, each able to load its saved JSON file."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

WHEEL_TORQUE_MODEL_PATH = Path(__file__).with_name("wheel_torque_model.json")
REAR_LOSS_MODEL_PATH = Path(__file__).with_name("rear_drive_loss_model.json")

RPM_TO_RAD_PER_S = 2.0 * np.pi / 60.0


class WheelTorqueModel:
    """Wheel torque from road load and longitudinal acceleration.

    Rolling and grade torque share m * g * r. Inertial torque is m * r * a,
    so the same radius converts both forces. Aerodynamic torque does not
    depend on mass.

    ``WheelTorqueModel()`` loads ``wheel_torque_model.json``. Pass a path to
    load a different file, or pass the coefficients to build a fitted model.
    """

    GRAVITY_MPS2 = 9.81

    def __init__(
        self,
        path: Path | str | None = None,
        *,
        mass_kg: float | None = None,
        r_wheel_m: float | None = None,
        c_rr: float | None = None,
        c_aero: float | None = None,
        g_mps2: float | None = None,
    ) -> None:
        if mass_kg is None:
            source = WHEEL_TORQUE_MODEL_PATH if path is None else Path(path)
            payload = json.loads(source.read_text())
            mass_kg = float(payload["m_kg"])
            r_wheel_m = float(payload["r_wheel_m"])
            c_rr = float(payload["c_rr"])
            c_aero = float(payload["c_aero"])
            g_mps2 = float(payload["g_mps2"])
        if r_wheel_m is None or c_rr is None or c_aero is None:
            raise TypeError("mass_kg, r_wheel_m, c_rr, and c_aero are required")
        self.mass_kg = float(mass_kg)
        self.r_wheel_m = float(r_wheel_m)
        self.c_rr = float(c_rr)
        self.c_aero = float(c_aero)
        self.g_mps2 = self.GRAVITY_MPS2 if g_mps2 is None else float(g_mps2)

    @classmethod
    def from_coefficients(
        cls,
        coefficients: np.ndarray,
        mass_kg: float,
    ) -> WheelTorqueModel:
        """Build from the regression of rolling torque, aero, and grade torque."""
        rolling_nm, c_aero, grade_nm = (float(value) for value in coefficients)
        r_wheel_m = grade_nm / (mass_kg * cls.GRAVITY_MPS2)
        return cls(
            mass_kg=mass_kg,
            r_wheel_m=r_wheel_m,
            c_rr=rolling_nm / grade_nm,
            c_aero=c_aero,
        )

    def predict(
        self,
        speed_kmh: np.ndarray,
        grade: np.ndarray,
        accel_mps2: np.ndarray,
    ) -> np.ndarray:
        speed_mps = np.asarray(speed_kmh, dtype=float) / 3.6
        slope = np.asarray(grade, dtype=float)
        accel = np.asarray(accel_mps2, dtype=float)
        radius_force = self.mass_kg * self.r_wheel_m
        return (
            radius_force * self.g_mps2 * (self.c_rr + slope)
            + self.c_aero * speed_mps**2
            + radius_force * accel
        )


class RearLossModel:
    """Rear drive-unit loss plus the rest of the vehicle.

    Rear loss is a base term plus torque squared. ``p_aux_w`` is the
    additional power drawn from the battery beyond the rear DC cable,
    ``uBatt * (SmoothBattCurrent132 - iDcRe)``.

    ``RearLossModel()`` loads ``rear_drive_loss_model.json``. Pass a path to
    load a different file, or pass the coefficients to build a fitted model.
    """

    def __init__(
        self,
        path: Path | str | None = None,
        *,
        p_base_w: float | None = None,
        k_inv: float | None = None,
        p_aux_w: float | None = None,
    ) -> None:
        if p_base_w is None:
            source = REAR_LOSS_MODEL_PATH if path is None else Path(path)
            payload = json.loads(source.read_text())
            p_base_w = float(payload["p_base_W"])
            k_inv = float(payload["k_inv"])
            p_aux_w = float(payload["p_aux_W"])
        if k_inv is None or p_aux_w is None:
            raise TypeError("p_base_w, k_inv, and p_aux_w are required")
        self.p_base_w = float(p_base_w)
        self.k_inv = float(k_inv)
        self.p_aux_w = float(p_aux_w)

    def predict(self, torque_nm: np.ndarray) -> np.ndarray:
        """Rear drive-unit loss only, in W."""
        torque = np.asarray(torque_nm, dtype=float)
        return self.p_base_w + self.k_inv * torque**2

    def predict_vehicle(self, torque_nm: np.ndarray) -> np.ndarray:
        """Rear drive-unit loss plus the additional vehicle load, in W."""
        return self.predict(torque_nm) + self.p_aux_w
