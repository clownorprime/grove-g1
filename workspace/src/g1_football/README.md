# G1 football simulation

Build and run in the same DDS environment as `g1_bringup`:

```bash
colcon build --packages-select g1_controllers g1_football
source install/setup.bash
ros2 launch g1_football play.launch.py headless:=false
```

Use `seed:=42` to repeat the ball placement. The C++ `spawn_ball` executable creates a separate
scene per launch. Ball XY is uniform in `[1.0,2.0] x [-0.2,0.2]` relative to the initial pelvis
heading. The physical sphere is radius 0.11 m, mass 0.43 kg, friction `(0.8,0.005,0.0001)` and
condim 6, matching `football_description/football_constants.py`. MuJoCo uses native MJCF rather
than importing the USD assets. Original robot XML is not overwritten.

## Approach and kick

The controller instances are `amp_controller` and `kick_controller` (the latter uses the
`g1_football/SoccerController` plugin). Both write the same 29-joint reference interfaces of
`locomotion_safety_controller`; only one policy may be active. The freeze controller is configured
inactive before AMP/safety activation. Kick is also configured inactive before approach starts.

`football_approach` traverses all ten NPZ files in filename order. For each candidate it:

1. Takes the last frame of the specified kicking ankle-roll body (left/right from `kick_leg`).
2. Rotates the whole motion about world Z so the foot's local +X points from ball to goal.
3. Translates the motion so the final foot origin lies 0.11 m behind the ball center on that line.
4. Computes required initial torso XY/yaw, then scores
   `translation_weight * translation_metres + rotation_weight_m_per_rad * abs(wrapped_yaw_error)`.

Translation weight defaults to 0.5, rotation weight to 1.0 m/rad. This is a weighted compromise, not simultaneous independent
minimization of distance and angle. Foot +X and ankle-origin contact offset are geometric
approximations, not a verified impact/ballistic model. Roll, pitch and endpoint foot height are
not optimized. There is no obstacle avoidance: the approach is a local controller on the flat floor.

AMP receives `/cmd_vel`. The supervisor compares actual torso XY and pelvis heading to the plan.
Within 3.5 cm and 0.06 rad for 0.5 s, it sends a STRICT controller switch: stop AMP, start kick,
keep safety active. Motion identity and world alignment are published once on the transient-local
`/football/kick_plan`. The world goal is fixed 5 m in front of the initial robot, not moved along
with the robot. A failed switch leaves approach at zero command and retries.

## Observations and truth

`policy/soccer.yaml` specifies all 170 actor observations. Joint positions/velocities in command
come from the selected NPZ at its 50 Hz frame rate (interpolated). Reference anchor is torso_link;
relative anchor position/orientation use the live torso truth. The 6D rotation is row-major
flattening of the first two columns of the relative rotation matrix. Ball/goal and base linear
velocity observations are in the pelvis frame. `has_ball=1`. After the motion ends, the final
reference frame is retained while actor inference continues; the controller does not loop the kick.

The ONNX contains its own normalization. Its misleadingly named `time_step` selects one of ten
motion banks (0..9), while actor actions depend on `obs`. Trajectory playback time is separate.

`soccer_truth` reads the existing simulator's sensor socket protocol (version 8), validates it,
and publishes `/football/truth`: PoseArray in world with torso, pelvis, ball, goal in that order. Header
time is simulation time. Linear velocities are finite differences of 50 Hz MuJoCo positions;
angular velocity comes from ros2_control IMU state. The AMP extension `base_velocity_topic` is
optional and enabled only by the football config at `/football/base_velocity` (TwistStamped in
pelvis frame). This is explicitly simulation ground truth, not perception or state estimation.

The hands remain inactive separate hardware components; they are not part of the 29-DoF policy.

## Validation

`ctest --test-dir build/g1_football --output-on-failure` checks all ten NPZ files, joint order,
Fortran-layout conversion by successful archive loading, and yaw/translation alignment invariants.
The complete physical kick and goal crossing must be assessed in simulation; successful controller
activation alone does not establish kick accuracy. Candidate costs, chosen target, approach error,
and controller switch are logged to the launch output.

## Current measured result

With seed 42, the selected motion is `soccer-standard-001_right.npz`. AMP reached the target and
switched to kick after approximately five seconds; kick executed all reference frames. However,
subsequent ground-truth samples showed robot collapse and ball travel away from the goal line.
This is not yet a validated goal-scoring policy deployment. The NPZ joint trajectories and torso
positions were compared against all ten embedded ONNX motion banks and match exactly.
The remaining integration checks require the training implementations of ball/goal observations
and the training G1 MJCF, since the YAML only identifies those fields as body-frame quantities.

Safety now filters its configured upstream candidates through controller_manager's active states
before a STRICT freeze switch. This avoids requesting deactivation of inactive AMP while kick
runs, or inactive kick while AMP runs. Compilation and existing safety arithmetic/plugin tests
pass. The latest emergency integration retest was interrupted by a concurrent GUI simulation;
run only one simulation/controller-manager pair on these shared DDS channels. Launch rejects an
already-running simulator/controller manager rather than starting a conflicting second instance.

Goal visualization: an orange ground disc and flag mark the fixed world goal (initial pelvis + 5 m along its heading). These geoms have collisions disabled. The planner reads the same goal body through truth, then kick transforms it into pelvis frame. Ball velocity observation is R_root^T(v_ball_world - v_root_world), matching the supplied training function.
