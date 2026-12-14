"""CPU MuJoCo forward-kinematics model of the training robot (compiled by mjlab, so it is
identical to what training sees). Everything is addressed by NAME."""
import re
from functools import lru_cache

import mujoco
import numpy as np

TASK = "Unitree-G1-23DOF-Tracking-No-State-Estimation"
# Policy joint order = mjlab order; verified against robot_spec.json at runtime by tests.
JOINT_NAMES_23 = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint", "waist_yaw_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint",
]
# Unitree 29-DoF order (csv_to_npz.py). 29->23 drops waist_roll/pitch and wrist pitch/yaw.
JOINT_NAMES_29 = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]


class RobotFK:
    def __init__(self):
        import mjlab.tasks  # noqa
        import src.tasks  # noqa
        from mjlab.scene import Scene
        from mjlab.tasks.registry import load_env_cfg
        cfg = load_env_cfg(TASK)
        self.cfg = cfg
        self.model = Scene(cfg.scene, device="cpu").compile()
        m = self.model
        self.data = mujoco.MjData(m)
        jn = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j).split("/")[-1]: j for j in range(m.njnt)
              if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE}
        self.joint_names = list(JOINT_NAMES_23)
        assert set(jn) == set(JOINT_NAMES_23), f"model joints != expected 23: {set(jn) ^ set(JOINT_NAMES_23)}"
        self.qadr = np.array([m.jnt_qposadr[jn[n]] for n in self.joint_names])
        self.jnt_range = np.array([m.jnt_range[jn[n]] for n in self.joint_names])
        self.body_ids = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b).split("/")[-1]: b for b in range(m.nbody)}
        self.foot_geoms = [g for g in range(m.ngeom)
                           if re.fullmatch(r"(.*/)?(left|right)_foot[1-5]_collision",
                                           mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")]
        self.default_joint_pos = np.zeros(23)
        for k, v in cfg.scene.entities["robot"].init_state.joint_pos.items():
            for i, n in enumerate(self.joint_names):
                if re.fullmatch(k, n):
                    self.default_joint_pos[i] = v
        self.default_root_z = float(cfg.scene.entities["robot"].init_state.pos[2])
        self.total_mass = float(m.body_mass.sum())

    def set_state(self, root_pos, root_quat_wxyz, q):
        d = self.data
        d.qpos[:3] = root_pos; d.qpos[3:7] = root_quat_wxyz; d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, d); mujoco.mj_comPos(self.model, d)

    def foot_points_z(self):
        """Lowest z of every foot geom (spheres/boxes approximated by center z - extent)."""
        m, d = self.model, self.data
        out = []
        for g in self.foot_geoms:
            z = d.geom_xpos[g, 2]
            R = d.geom_xmat[g].reshape(3, 3)
            sz = m.geom_size[g]
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
                ext = sz[0]
            elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                ext = np.abs(R[2, :]) @ sz[:3]
            else:
                ext = sz[0]
            out.append(z - ext)
        return np.array(out)

    def com(self):
        m, d = self.model, self.data
        return (m.body_mass[:, None] * d.xipos).sum(0) / m.body_mass.sum()


@lru_cache(maxsize=1)
def get_fk() -> RobotFK:
    return RobotFK()
