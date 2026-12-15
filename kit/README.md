# Starter Kit · Simulation Trial

**GVHMR** estimates 3D human motion from a video. **GMR** maps that motion to the joints of a robot. If you have human-motion data in a supported format, you can start with GMR. These tools are optional for teams. The organizers supply the reference used for scoring, and teams submit source code and an ONNX policy. [GVHMR project](https://zju3dv.github.io/gvhmr/) · [GMR project](https://github.com/YanjieZe/GMR)

The organizers will email your VM hostname, SSH username, connection instructions, and SSH key. Contact the organizers if your access details are missing.

This trial uses the G1 EDU 23-DoF in simulation. The official interface is pending the 15 December handover.

## Trial policy interface

Use one float32 tensor named obs of shape [1,80] in ONNX opset 18. Emit one float32 actions tensor of shape [1,23]. Check tensor names, order and timing before submission.

| Zero-based columns | Signal |
| --- | --- |
| 0–2 | Pelvis angular velocity in rad/s |
| 3–5 | Gravity direction in the pelvis frame |
| 6–8 | Forward, lateral and yaw command, zero during rehearsal |
| 9–10 | Sine and cosine of the rehearsal clock, period 22.4 s for Street or 34 s for Temple |
| 11–33 | Joint positions minus the default pose in radians |
| 34–56 | Joint velocities in rad/s |
| 57–79 | Previous raw actions, all zero at reset |

The 40 Hz controller converts each raw output to a joint target using default_joint_pos + scale * actions and clamps it to the joint limits. Keep normalization in the model. Joint order, gains, per-joint scales and default pose are in interface.json. The practice simulator runs at 400 Hz. For this trial the simulator adds joint armature equal to proportional gain divided by (20π)². The command, clock and armature are rehearsal settings. The exported fixture demonstrates the interface.

The signal order and constants follow the Velocity policy in awsdkk/Unitree_g1_23dof_Training_Template, commit 10254bffe3e2527da7f7669fbb5a6c2a97b1eb43. The kit includes one G1 rehearsal reference and public practice conditions. Grading seeds and scenario definitions stay with the organizers.

## Ground contact check

Both round kits run check_ground.py before scoring. The trial uses one floor and sets friction on both the floor and raised patches. The script checks the effective coefficient at the robot contacts and stops if a condition fails. The public values are 0.90 on the baseline, 0.82 for Practice A and 0.65 for Practice B. This correction is part of pilot-checker-v8. Old scores used a different contact model.

## Dance timing and rehearsal scores

This release uses the same order of 80 observations and 23 actions as the previous pilot. Inputs 9 and 10 now encode sin and cos of 2π times the absolute control tick divided by 896 in Round 1 or 1360 in Round 2. At a pose start use the reference tick, including the opening. Earlier walking-clock checkpoints require revalidation. The 22.4 s sequence has three seconds standing, one second entering, 14.4 seconds dancing, one second exiting and three seconds standing.

Round 1 uses Street with pose starts at ticks 256, 448 and 640. Round 2 uses Temple with 26 seconds of dance and the same holds and transitions, totaling 34 seconds. Its starts are at ticks 332, 680 and 1028. Each environment also includes a standing start at tick zero. The organizer controls Round 2 access in the portal. A pose run tracks the remaining sequence. The trial averages the four starts equally in each environment and averages those environment scores. Unfinished frames earn zero. The replay shows the baseline standing run. The start results in score.json identify how each run ended. Practice conditions include ground height changes, sensor noise, altered mass, inertia, control gains, friction and horizontal pushes. Official settings and aggregation remain pending.

## Find the evaluator and test files

Unpack the authorized Street or Temple ZIP on a Linux workspace with Python 3.13 or 3.14. On T01, Street is preinstalled at ~/humanoid-dance-bootstrap/kit. After organizer release, extract Temple to a separate, fresh ~/dance-r2 folder. Run setup only on a fresh installation. No trained dance policy is included.

| File | Purpose |
| --- | --- |
| `runner.py` | Shared MuJoCo evaluator for the trial |
| `test_submission.sh` | Runs the evaluator on your ONNX with `practice.json` |
| `practice.json` | Public baseline and randomized practice conditions |
| `reference-R1.json` or `reference-R2.json` | Only the selected round reference is packaged |
| `interface.json`, `submission.json` | Trial ONNX input/output contract and upload requirements |

## Run a practice evaluation

The demonstration export checks the input and output format. It can lose balance in simulation. Use a fresh output folder for every run, for example --out practice-02 on your second test. Check the exit code before opening the report. Keep the supplied interface.json unchanged.

    unset PYTHONPATH
    test -x .venv/bin/python || bash setup.sh
    mkdir -p ~/dance-work
    .venv/bin/python runner.py inspect
    .venv/bin/python runner.py features
    bash export_onnx.sh --onnx ~/dance-work/example.onnx
    MODEL="$HOME/dance-work/example.onnx"
    .venv/bin/python runner.py validate --onnx "$MODEL"
    bash test_submission.sh --onnx "$MODEL" --out practice

To run your file, set MODEL to its path, validate it, then use a new output folder such as practice-r1 or practice-r2. Open evaluator.log, score.json and replay.mp4 there. The replay shows the baseline standing start.

Staging permits one self-contained ONNX up to 100 MB (100,000,000 bytes). Portal testing also requires the separate source artifact, up to 16 MiB. The official event limits are not yet confirmed.

By default the baseline and two randomized practice environments are evaluated concurrently on CPU. Results stay in manifest order. To compare serially, add --environment-workers 1 to test_submission.sh.

Open `practice/score.json` and `practice/replay.mp4` to review the round practice result. Repeat with your own ONNX before uploading. The organizer uses the same evaluator build and interface with a separate private suite. That suite uses different terrain-generation and domain-randomization seeds from the public practice file, including variations in terrain roughness and noise. Each round uses one reference motion across its environments, and the same private suite applies to all entries in the round.

## Submit through the trial portal

1. Sign in with the team account provided by the organizers. Open **Submit an Entry** and select the round.
2. Attach your source and one self-contained ONNX. Attach your own implementation and exclude keys. The portal keeps source for review and evaluates the ONNX.
3. Confirm the attempt and select **Submit Entry**. Save your receipt ID and file hashes. Open **Submissions and Results** to follow its status and select an attempt for judging while trial selection is open.

The preliminary deadline is 12:00 noon ICT on 16 December 2026. The final deadline is 09:00 ICT on 18 December. The competition kit, exact robot configuration, official clips and interface, access details, submission rules, scoring, and safety procedures are due at the 15 December technical handover. See [FAQ.md](FAQ.md) for the full participant rules.

Scores are pilot diagnostics only. The runner averages the three staged technical results. Frames after a pre-end stop get no credit. Missing expected stance gets no contact or slip credit. The trial measures horizontal speed at loaded contact points. Tilt compares the base up direction to the reference. Joint accuracy uses framewise absolute angular errors over all 23 joints. Replay is a simplified visualization of actual baseline body poses emitted by the CPU simulation. Private per-frame telemetry written for your own local practice is not part of the central participant release.
