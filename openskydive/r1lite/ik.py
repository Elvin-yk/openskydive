"""Galaxea R1 Lite dual 6-DOF A1X arm damped-least-squares inverse kinematics solver."""

from __future__ import annotations

from typing import Literal

import mujoco
import numpy as np


ArmSide = Literal["left", "right"]

R1LITE_TORSO_HOME = np.array([0.10, 0.25, 0.35], dtype=float)
R1LITE_LEFT_HOME_EE = np.array([0.43, 0.255, 0.995], dtype=float)
R1LITE_RIGHT_HOME_EE = np.array([0.43, -0.255, 0.995], dtype=float)
R1LITE_ARM_Q_SEED = np.array([0.0, 1.55, -1.60, 0.72, 0.0, 0.0], dtype=float)


class R1LiteDualArmIK:
    """Jacobian DLS IK solver for Galaxea R1 Lite left and right 6-DOF arms."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self._ik_data = mujoco.MjData(model)

        self.torso_jnt_ids = [
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"torso_joint{i}") for i in (1, 2, 3)
        ]
        self.torso_qadr = [int(model.jnt_qposadr[j]) for j in self.torso_jnt_ids]

        self.arm_jnt_ids: dict[ArmSide, list[int]] = {}
        self.arm_qadr: dict[ArmSide, list[int]] = {}
        self.arm_dofadr: dict[ArmSide, list[int]] = {}
        self.arm_jnt_min: dict[ArmSide, np.ndarray] = {}
        self.arm_jnt_max: dict[ArmSide, np.ndarray] = {}
        self.site_ids: dict[ArmSide, int] = {}
        self.shoulder_body_ids: dict[ArmSide, int] = {}

        for side in ("left", "right"):
            jids = [
                mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_arm_joint{i}") for i in range(1, 7)
            ]
            if any(j < 0 for j in jids):
                raise ValueError(f"MuJoCo R1 Lite model missing {side} arm joints")
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_grasp_site")
            if site_id < 0:
                raise ValueError(f"MuJoCo R1 Lite model missing site: {side}_grasp_site")
            sh_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_arm_link1")

            self.arm_jnt_ids[side] = jids
            self.arm_qadr[side] = [int(model.jnt_qposadr[j]) for j in jids]
            self.arm_dofadr[side] = [int(model.jnt_dofadr[j]) for j in jids]
            self.arm_jnt_min[side] = np.array([model.jnt_range[j, 0] for j in jids], dtype=float)
            self.arm_jnt_max[side] = np.array([model.jnt_range[j, 1] for j in jids], dtype=float)
            self.site_ids[side] = site_id
            self.shoulder_body_ids[side] = sh_bid

        self._jacp = np.zeros((3, model.nv), dtype=float)
        self._jacr = np.zeros((3, model.nv), dtype=float)

    @staticmethod
    def top_down_rotation(yaw: float = 0.0) -> np.ndarray:
        c, s = float(np.cos(yaw)), float(np.sin(yaw))
        return np.array(
            [
                [0.0, -s, c],
                [0.0, c, s],
                [-1.0, 0.0, 0.0],
            ],
            dtype=float,
        )

    def home_ee_pos(self, side: ArmSide) -> np.ndarray:
        return R1LITE_LEFT_HOME_EE.copy() if side == "left" else R1LITE_RIGHT_HOME_EE.copy()

    def solve(
        self,
        target_pos: np.ndarray,
        side: ArmSide = "right",
        q_init: np.ndarray | None = None,
        torso_q: np.ndarray | None = None,
        yaw: float = 0.0,
        max_iters: int = 85,
        pos_tol: float = 8e-4,
        rot_tol: float = 1.6e-2,
    ) -> tuple[np.ndarray, float]:
        target_pos = np.asarray(target_pos, dtype=float)
        r_des = self.top_down_rotation(yaw)
        t_q = R1LITE_TORSO_HOME if torso_q is None else np.asarray(torso_q, dtype=float)

        qadr = self.arm_qadr[side]
        dadr = self.arm_dofadr[side]
        jmin = self.arm_jnt_min[side]
        jmax = self.arm_jnt_max[side]
        site_id = self.site_ids[side]

        d = self._ik_data
        d.qpos[:] = 0.0
        for idx, val in zip(self.torso_qadr, t_q):
            d.qpos[idx] = float(val)

        if q_init is None:
            mujoco.mj_kinematics(self.model, d)
            sh = d.xpos[self.shoulder_body_ids[side]]
            az = float(np.arctan2(target_pos[1] - sh[1], max(0.05, target_pos[0] - sh[0])))
            q = R1LITE_ARM_Q_SEED.copy()
            q[0] = float(np.clip(az, jmin[0], jmax[0]))
        else:
            q = np.asarray(q_init, dtype=float).copy()

        eye6 = np.eye(6)
        q_err = np.zeros(4, dtype=float)
        pos_err = float("inf")

        for _ in range(max_iters):
            for idx, val in zip(qadr, q):
                d.qpos[idx] = float(val)
            mujoco.mj_kinematics(self.model, d)
            mujoco.mj_comPos(self.model, d)

            ep = target_pos - d.site_xpos[site_id]
            pos_err = float(np.linalg.norm(ep))
            r_cur = d.site_xmat[site_id].reshape(3, 3)
            r_err = r_des @ r_cur.T
            mujoco.mju_mat2Quat(q_err, r_err.ravel())
            if q_err[0] < 0.0:
                q_err = -q_err
            er = 2.0 * q_err[1:]
            rot_err = float(np.linalg.norm(er))

            if pos_err < pos_tol and rot_err < rot_tol:
                break

            mujoco.mj_jacSite(self.model, d, self._jacp, self._jacr, site_id)
            rot_w = 0.36
            j_mat = np.vstack([self._jacp[:, dadr], rot_w * self._jacr[:, dadr]])
            err = np.concatenate([ep, rot_w * er])

            jjt = j_mat @ j_mat.T + 2.2e-3 * eye6
            j_pinv = j_mat.T @ np.linalg.inv(jjt)
            dq = j_pinv @ err + 0.012 * (eye6 - j_pinv @ j_mat) @ (R1LITE_ARM_Q_SEED - q)
            dq = np.clip(dq, -0.35, 0.35)
            q = np.clip(q + 0.65 * dq, jmin, jmax)

        return q, pos_err
