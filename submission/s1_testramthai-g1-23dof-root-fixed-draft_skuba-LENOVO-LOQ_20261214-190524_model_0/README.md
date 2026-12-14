# G1 23-DoF motion-tracking policy

Files
- policy.onnx       actor network, observation normalizer included. input `obs` [1,124] -> output `actions` [1,23]
- policy_meta.json  joint names (policy order), kp, kd, effort limits, default pose, action scale, dt, decimation, obs layout
- testramthai-g1-23dof-root-fixed-draft.npz          reference motion (npz). Policy observation needs its joint_pos/joint_vel and torso orientation.
- mujoco_runner.py  plain CPU MuJoCo + onnxruntime reference implementation (observation math + explicit PD loop)

Run (needs only: numpy, mujoco, onnxruntime)
    python mujoco_runner.py --onnx policy.onnx --motion testramthai-g1-23dof-root-fixed-draft.npz --mjcf <23-dof scene.xml> --dt 0.005 --video out.mp4

Contract (what any other simulator must reproduce)
- policy rate = 1/control_dt (see meta: physics_dt 0.005 x decimation 4 = 0.02 s). Robot must START at motion frame 0 (pose AND heading).
- obs (124) = [ref joint_pos(23), ref joint_vel(23)] at step t, torso-anchor orientation of the reference in the robot torso frame
  (first two columns of the 3x3 rotation matrix, row-major, 6), pelvis gyro (3), joint_pos - default (23), joint_vel (23), previous raw action (23)
- target q = default_joint_pos + action_scale * action     (all arrays by joint NAME order in policy_meta.json)
- torque = kp*(q_target - q) - kd*qd, clipped to the effort limits, applied every physics step
- checkpoint: model_0.pt (iteration 0) from run s1_testramthai-g1-23dof-root-fixed-draft_skuba-LENOVO-LOQ_20261214-190524
