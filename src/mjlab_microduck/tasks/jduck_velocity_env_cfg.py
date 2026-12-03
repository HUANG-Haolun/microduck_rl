"""jduck velocity (walking) environment.

Builds the microduck velocity recipe, which keeps the 61D obs, DR, noise, delays
and curricula, and then swaps in the jduck robot and fixes the names/values that
are microduck-specific:

  - robot entity → JDUCK_WALK_ROBOT_CFG (placeholder PD servo, see jduck_constants)
  - head-CoM DR body list → jduck head bodies
  - reset height → jduck HOME trunk height
  - velocity command ranges scaled down. jduck has ~0.59 N·m/kg of servo torque per
    kg of body mass vs microduck's ~1.2, and its servos are slower (3 rad/s
    placeholder vs ~10).
  - head-pose command caps clipped to jduck's (asymmetric) URDF head ranges

Everything else (rewards, curricula, obs layout) is unchanged on purpose, so a
run is directly comparable to Mjlab-Velocity-Flat-MicroDuck.
"""

import math
import os
from copy import deepcopy

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_microduck.tasks import mdp as microduck_mdp

from mjlab_microduck.robot.jduck_constants import (
    JDUCK_ACTUATOR,
    JDUCK_FW_TAG,
    JDUCK_HOME,
    JDUCK_HOME_TRUNK_Z,
    JDUCK_WALK_ROBOT_CFG,
)
from mjlab_microduck.tasks.microduck_velocity_env_cfg import (
    MicroduckRlCfg,
    make_microduck_velocity_env_cfg,
)

JDUCK_HEAD_BODY_NAMES = (
    "neck_pitch_link",
    "head_pitch_link",
    "head_yaw_link",
    "head_roll_link",
)

# Conservative first-try command ranges (microduck: lin x ±0.4, y ±0.3, ang ±1.0).
JDUCK_LIN_VEL_X = (-0.25, 0.25)
JDUCK_LIN_VEL_Y = (-0.15, 0.15)
JDUCK_ANG_VEL_Z = (-0.8, 0.8)
# Gaussian tracking widths, scaled ∝ command range: microduck's sqrt(0.1) at
# ±0.4 m/s → sqrt(0.1)·0.25/0.4, and sqrt(0.5) at ±1.0 rad/s → sqrt(0.5)·0.8.
JDUCK_LIN_STD = 0.198
JDUCK_ANG_STD = 0.566
# JDUCK_CMD=<vx>,<vy>,<wz>: symmetric command ranges (default 0.25,0.15,0.8). The robot runner's key
# limits are 0.08 / 0.05 / 0.25 (jduck_run.py --max-vx/--max-vy/--max-wz): at 0.08 m/s with std 0.198
# standing still still earns exp(-0.08²/0.198²) = 85 % of track_linear_velocity, and the 2026-11-10
# long run policies indeed did not step at 0.08 (0.00 m in 15 s). JDUCK_CMD rescales the tracking
# stds ∝ the range (same stand-still payoff fraction at the range's edge) unless JDUCK_LIN_STD /
# JDUCK_ANG_STD set them explicitly. Adds `_cmd<vx>-<vy>-<wz>` (and `_ls<std>` / `_as<std>`) to the name.
_cmd = os.environ.get("JDUCK_CMD", "")
if _cmd:
    _vx, _vy, _wz = (float(x) for x in _cmd.split(","))
    JDUCK_LIN_STD = 0.198 * _vx / 0.25
    JDUCK_ANG_STD = 0.566 * _wz / 0.8
    JDUCK_LIN_VEL_X, JDUCK_LIN_VEL_Y, JDUCK_ANG_VEL_Z = (-_vx, _vx), (-_vy, _vy), (-_wz, _wz)
if os.environ.get("JDUCK_LIN_STD"):
    JDUCK_LIN_STD = float(os.environ["JDUCK_LIN_STD"])
if os.environ.get("JDUCK_ANG_STD"):
    JDUCK_ANG_STD = float(os.environ["JDUCK_ANG_STD"])
# JDUCK_LIN_REL_W=<weight>: add track_lin_vel_rel_ema (relative error on a 0.5 s EMA of v_xy,
# rel_std 0.5, floor 0.04 m/s). Adds `_lrel<w>` to the name.
JDUCK_LIN_REL_W = float(os.environ.get("JDUCK_LIN_REL_W", "0"))
# JDUCK_YAW_REL_W=<weight>: add track_yaw_rel_ema (relative yaw-rate error, EMA 0.5 s, rel_std 0.25,
# floor 0.1 rad/s). Adds `_yrel<w>` to the name.
JDUCK_YAW_REL_W = float(os.environ.get("JDUCK_YAW_REL_W", "0"))
# Fraction of resamples with one linear axis and zero yaw, matching keyboard
# straight/sideways commands. The sampler keeps this disjoint from pure turns.
JDUCK_AXIS_FRACTION = float(os.environ.get("JDUCK_AXIS_FRACTION", "0"))
assert 0.0 <= JDUCK_AXIS_FRACTION <= 1.0, JDUCK_AXIS_FRACTION
JDUCK_WALK_STOP = float(os.environ.get("JDUCK_WALK_STOP", "0"))
assert 0.0 <= JDUCK_WALK_STOP <= 1.0, JDUCK_WALK_STOP
JDUCK_FAST_PULSE = float(os.environ.get("JDUCK_FAST_PULSE", "0"))
JDUCK_FAST_TRACK_W = float(os.environ.get("JDUCK_FAST_TRACK_W", "0"))
JDUCK_TRACK_ALL_PULSES = os.environ.get("JDUCK_TRACK_ALL_PULSES", "0") == "1"
JDUCK_MULTI_AXIS_W = float(os.environ.get("JDUCK_MULTI_AXIS_W", "0"))
JDUCK_MULTI_AXIS_CROSS = float(os.environ.get("JDUCK_MULTI_AXIS_CROSS", ".09"))
JDUCK_KEYBOARD_MIX = os.environ.get("JDUCK_KEYBOARD_MIX", "0") == "1"
JDUCK_ABRUPT_FRACTION = float(os.environ.get("JDUCK_ABRUPT_FRACTION", ".35"))
JDUCK_MULTI_AXIS_HOLD = tuple(map(float, os.environ.get("JDUCK_MULTI_AXIS_HOLD", "2.3,5.8").split(",")))
JDUCK_TARGET_LIMITS = os.environ.get("JDUCK_TARGET_LIMITS", "")
JDUCK_TRACKING_COST = float(os.environ.get("JDUCK_TRACKING_COST", "0"))
JDUCK_SLEW_COST = float(os.environ.get("JDUCK_SLEW_COST", "0"))
JDUCK_LIMIT_COST = float(os.environ.get("JDUCK_LIMIT_COST", "0"))
JDUCK_FOOT_LENGTH_MIN = float(os.environ.get("JDUCK_FOOT_LENGTH_MIN", "1"))
JDUCK_FOOT_WIDTH_MIN = float(os.environ.get("JDUCK_FOOT_WIDTH_MIN", "1"))
JDUCK_FOOT_SHIFT = float(os.environ.get("JDUCK_FOOT_SHIFT", "0"))
JDUCK_ENC_BIAS = float(os.environ.get("JDUCK_ENC_BIAS", "0"))
JDUCK_SHORT_PULSE = float(os.environ.get("JDUCK_SHORT_PULSE", "0"))
_ramp_rng = os.environ.get("JDUCK_RAMP_RANGE", "")
JDUCK_RAMP_RANGE = tuple(float(x) for x in _ramp_rng.split(",")) if _ramp_rng else None
JDUCK_BACK_GUARD_W = float(os.environ.get("JDUCK_BACK_GUARD_W", "0"))
JDUCK_STOP_SPLIT_W = float(os.environ.get("JDUCK_STOP_SPLIT_W", "0"))
JDUCK_HEAD_TRACKING_COST = float(os.environ.get("JDUCK_HEAD_TRACKING_COST", "0"))
_com_xb = os.environ.get("JDUCK_COM_X_BIAS", "")
JDUCK_COM_X_BIAS = tuple(float(x) for x in _com_xb.split(",")) if _com_xb else None
JDUCK_COM_MAX = float(os.environ.get("JDUCK_COM_MAX", "0"))
JDUCK_CLEARANCE_H = float(os.environ.get("JDUCK_CLEARANCE_H", "0"))
JDUCK_SWING_W = float(os.environ.get("JDUCK_SWING_W", "0"))
JDUCK_ANG_MOM_W = float(os.environ.get("JDUCK_ANG_MOM_W", "0"))
JDUCK_NECK_VEL_W = float(os.environ.get("JDUCK_NECK_VEL_W", "0"))
JDUCK_ACT_RATE_SCALE = float(os.environ.get("JDUCK_ACT_RATE_SCALE", "1"))
assert not JDUCK_MULTI_AXIS_W or JDUCK_WALK_STOP > 0
assert 0.0 <= JDUCK_FAST_PULSE <= 1.0
assert not JDUCK_FAST_PULSE or JDUCK_WALK_STOP > 0
assert not JDUCK_FAST_TRACK_W or JDUCK_FAST_PULSE > 0
# JDUCK_CMD_CURR=<iter>: train with the DEFAULT ranges/stds (0.25,0.15,0.8 / 0.198,0.566) until <iter>,
# then switch to JDUCK_CMD / JDUCK_LIN_STD (lin std via a midway step at <iter>+1000). O5a/O5b
# (narrow range + std 0.06 from step 0) never learned to step: air_time stayed 0.01 vs O1's 0.36
# at 1000 — a tight std gives no gradient before there is a gait. Adds `_cc<iter>` to the name.
JDUCK_CMD_CURR = int(os.environ.get("JDUCK_CMD_CURR", "0"))
# JDUCK_CMD_STAGED=1: do that switch in three steps (CURR, +500, +1000) instead of at once. `_st` in the name.
JDUCK_CMD_STAGED = os.environ.get("JDUCK_CMD_STAGED", "0") == "1"
# JDUCK_STANCE_W=<w>: add stance_product_when_standing (hip_pitch + knee, std JDUCK_STANCE_STD, default 0.07).
# Adds `_sp<w>` to the name.
JDUCK_STANCE_W = float(os.environ.get("JDUCK_STANCE_W", "0"))
# JDUCK_HEADING_W=<w>: add heading_hold (integrated yaw error since the last command change, std
# JDUCK_HEADING_STD rad, default 0.2). Adds `_hh<w>` to the name.
JDUCK_HEADING_W = float(os.environ.get("JDUCK_HEADING_W", "0"))
JDUCK_HEADING_STD = float(os.environ.get("JDUCK_HEADING_STD", "0.2"))
JDUCK_STANCE_STD = float(os.environ.get("JDUCK_STANCE_STD", "0.07"))
# JDUCK_STANCE_ALL=1: the stance product covers all 10 leg joints instead of hip pitch + knee only. `a` after
# `_sp<w>`. 2026-11-12: O15b stood with left hip roll −4~−10°, ankle +7°, right foot forward → fell on the robot.
JDUCK_STANCE_ALL = os.environ.get("JDUCK_STANCE_ALL", "0") == "1"
# JDUCK_SYMMETRY=<coef>: rsl_rl mirror loss (left↔right, symmetry.py; checked on jduck's MJCF: mirrored joint
# angles give exactly mirrored feet). `_sym<coef>` in the name.
JDUCK_SYMMETRY = float(os.environ.get("JDUCK_SYMMETRY", "0"))
# JDUCK_STANCE_L1=<w>: add −w · Σ|q − HOME| over the 10 leg joints at zero command (stance_l1_when_standing).
# `_sl<w>` in the name.
JDUCK_STANCE_L1 = float(os.environ.get("JDUCK_STANCE_L1", "0"))
# Optional delayed ramp in training iterations. Keep the legacy immediate weight when unset.
JDUCK_STANCE_L1_START = int(os.environ.get("JDUCK_STANCE_L1_START", "0"))
# JDUCK_STAND_TILT=<w>: add −w · (|pitch| + |roll|) of the trunk at zero command (stand_tilt_l1). `_tl<w>`.
JDUCK_STAND_TILT = float(os.environ.get("JDUCK_STAND_TILT", "0"))
# JDUCK_FOOT_MU=<lo>,<hi>: foot-pad friction range (stock microduck 0.7–1.3). 2026-11-19: the real feet are soft
# printed plastic and slip; on the robot N8s20c's trunk yawed at 69°/s std (sim 7–9°/s) with ±200°/s spikes at
# each foot strike, then pitched forward and fell. `_mu<lo>-<hi>` in the name.
_mu = os.environ.get("JDUCK_FOOT_MU", "")
JDUCK_FOOT_MU = tuple(float(x) for x in _mu.split(",")) if _mu else None
# JDUCK_YAW_KICK=<rad/s>: extra frequent trunk yaw-rate kicks (±value, every 0.5–1.5 s) on top of the stock pushes,
# standing in for the foot-strike twist above. `_yk<v>` in the name.
JDUCK_YAW_KICK = float(os.environ.get("JDUCK_YAW_KICK", "0"))
JDUCK_PITCH_KICK = float(os.environ.get("JDUCK_PITCH_KICK", "0"))
JDUCK_ROLL_KICK = float(os.environ.get("JDUCK_ROLL_KICK", "0"))
# JDUCK_POSE_STAND_STD=<rad>: zero-command pose-reward std for hip_pitch and knee (default 0.15, microduck's).
# O8d/O11a/O12a stood with hip pitch ±8–13° and bent knees (gate 5°): at 0.15 an 8° offset still keeps
# 42 % of the pose term; at 0.07 it keeps 2 %. Walking stds unchanged. Adds `_ps<std>` to the name.
JDUCK_POSE_STAND_STD = float(os.environ.get("JDUCK_POSE_STAND_STD", "0"))


def jduck_command_ranges_curriculum(env, env_ids, command_name: str, stages: list[dict]):
    """Per-axis command ranges by training step: stages = [{step, vx, vy, wz}, ...] (symmetric ±)."""
    import torch
    del env_ids
    cfg = env.command_manager.get_term(command_name).cfg
    cur = stages[0]
    for st in stages:
        if env.common_step_counter > st["step"]:
            cur = st
    cfg.ranges.lin_vel_x = (-cur["vx"], cur["vx"])
    cfg.ranges.lin_vel_y = (-cur["vy"], cur["vy"])
    cfg.ranges.ang_vel_z = (-cur["wz"], cur["wz"])
    return torch.tensor([cur["vx"]])

# Final head-pose command caps (deltas from HOME=0), kept ~10% inside the URDF
# limits. The limits are asymmetric, so take the smaller side to stay symmetric.
# neck_pitch [-1.53, 1.75], head_pitch [-1.63, 1.60], head_yaw [-0.85, 0.68],
# head_roll [-0.33, 0.29].
_hcaps = os.environ.get("JDUCK_HEAD_CAPS", "")
JDUCK_HEAD_CAPS = tuple(float(x) for x in _hcaps.split(",")) if _hcaps else (1.10, 1.10, 0.60, 0.26)
assert len(JDUCK_HEAD_CAPS) == 4, JDUCK_HEAD_CAPS

# UBT-12HC replica DR (per joint, per episode). Stall torque −20/+15 %: the
# settle test falls at −25 %, so this keeps training feasible while teaching
# tolerance. Re-centre on the bench-measured value once identified.
JDUCK_TORQUE_SCALE = (0.80, 1.15)
# JDUCK_TORQUE_DR=<lo>,<hi> overrides it (the face-down/up get-up needs ≥ ~0.96 N·m:
# ~/jduck_ops/getup_search.py finds none at 0.77). Adds `_tdr<lo>-<hi>` to the name.
_tdr = os.environ.get("JDUCK_TORQUE_DR", "")
if _tdr:
    JDUCK_TORQUE_SCALE = tuple(float(x) for x in _tdr.split(","))
# Gearbox friction spread (JDUCK_FRICTION_DR=<lo>,<hi> multiplier on JDUCK_FRICTION).
# The inherited microduck friction DR only scales the BAM actuator → no-op on jduck.
_fr = os.environ.get("JDUCK_FRICTION_DR", "")
JDUCK_FRICTION_SCALE = tuple(float(x) for x in _fr.split(",")) if _fr else None
JDUCK_SPEED_SCALE = (0.85, 1.15)
_supply = os.environ.get("JDUCK_SUPPLY_DR", "")
JDUCK_SUPPLY_SCALE = tuple(float(x) for x in _supply.split(",")) if _supply else None
_bsag = os.environ.get("JDUCK_BUS_SAG", "")
JDUCK_BUS_SAG = tuple(float(x) for x in _bsag.split(",")) if _bsag else None
# Firmware KP spread (JDUCK_KP_DR=<lo>,<hi> as a multiplier on K, default off).
# e.g. 0.75,1.25 → K=16 trains on K∈[12, 20]. Adds `_kpdr<lo>-<hi>` to the name.
_kp = os.environ.get("JDUCK_KP_DR", "")
JDUCK_KP_SCALE = tuple(float(x) for x in _kp.split(",")) if _kp else None

# Standing-still penalties (JDUCK_STAND_PENALTY=0 disables). The ubt12hc runs
# step in place at zero command (4–6 lift-offs/s in scripts/jduck_eval.py), while
# the PD run (v0) stands still. The firmware law (deadband + FF kick) makes it
# cheaper to balance by stepping than by holding. Same recipe as air_time but
# with the sign flipped: air_time pays for stepping while walking, these charge
# for stepping/jitter while standing. Both functions already exist in mdp.py.
#   foot_step_penalty_when_standing: 1 when standing, not pushed (body < 0.2 m/s)
#     and a foot just lifted. −1.0 ≈ the size of air_time (~1) for a robot that
#     keeps stepping, and it doesn't fire during push recovery.
#   joint_vel_l2_when_standing: Σ leg qd² while standing. Stepping in place is
#     O(10–50), so −0.01 is a noticeable but not dominant push.
#
# v1 got hacked: foot_step_penalty_when_standing only fires for an air phase
# > 50 ms. final4000 stood with ~20 lift-offs/s of ~15 ms each (5 mm high,
# unpenalized), which felt worse to drive than plain stepping.
#
# v2 (default) has no threshold to slip under:
#   feet_contact_when_standing: +per-step fraction of feet on the ground while
#     standing. Every 5 ms of air costs, however short.
#   stillness_at_zero_command: exp(-|v_xy|²/0.1²) while standing → don't drift.
#   leg_joint_vel_l2_when_standing: kept from v1 (continuous, no loophole).
# JDUCK_STAND=v1 reproduces the old runs (_standpen), 0 disables (also accepts the
# old JDUCK_STAND_PENALTY=0).
JDUCK_STAND = os.environ.get("JDUCK_STAND", "v2")
if os.environ.get("JDUCK_STAND_PENALTY") == "0":
    JDUCK_STAND = "0"
assert JDUCK_STAND in ("0", "v1", "v2"), JDUCK_STAND
JDUCK_STAND_PENALTY = JDUCK_STAND != "0"
JDUCK_STAND_STEP_W = -1.0
JDUCK_STAND_JOINT_VEL_W = -0.01
JDUCK_STAND_CONTACT_W = 1.0     # ≈ air_time's walking payoff, but for both feet down
JDUCK_STAND_STILL_W = 1.0

# Zero-command action-rate penalty (JDUCK_STAND_ACT_RATE=<w>, default 0 = off, so
# older runs rebuild unchanged). ff0db0 stood "still" by the stand2 metrics but
# kept moving its targets ~2–4°/step at zero command, even in its own training
# env (and the jitter is in the policy: the same policy on PD jitters too, v0 on
# the firmware law does not). stand2 pays for feet down and no drift, not for
# quiet targets. Σ_joints (a_t − a_{t−1})² at that jitter is ~0.05, so w=20
# costs ~1 per step, the size of one stand2 term; small balance corrections
# (quadratic) stay cheap. Adds `_sar<w>` to the experiment name.
JDUCK_STAND_ACT_RATE_W = float(os.environ.get("JDUCK_STAND_ACT_RATE", "0"))
# sar20 (w=20 from iteration 0) never learned to stand: episodes 18 → 238 steps
# vs ~970 without it. Taxing the early random actions blocks balance discovery
# (AGENTS.md: introduce smoothness after the skill exists). So the weight is
# staged: 0 until JDUCK_SAR_START (iterations), then 1/4, 1/2, full, spaced
# JDUCK_SAR_RAMP iterations apart.
JDUCK_SAR_START = int(os.environ.get("JDUCK_SAR_START", "1500"))
JDUCK_SAR_RAMP = int(os.environ.get("JDUCK_SAR_RAMP", "500"))

# Positive "quiet stand" reward (JDUCK_STAND_QUIET=<w>, default 0 = off):
# standing · exp(−Σ(a_t − a_{t−1})² / JDUCK_STAND_QUIET_S2). The action-rate
# PENALTY has a cliff: −5 stood still on seed 1 but jittered (1°/step) on seed 2,
# and −7.5/−10 made standing net-negative, so the policy learned to fall (no
# termination cost). A bounded positive term can't make dying attractive.
# S2 = 0.005: ff0db0's jitter (Σ ≈ 0.04) earns e^−8 ≈ 0, ~0.1°/step-level
# corrections (Σ ≈ 1e−4) keep ~98 %. Adds `_quiet<w>` to the experiment name.
JDUCK_STAND_QUIET_W = float(os.environ.get("JDUCK_STAND_QUIET", "0"))
JDUCK_STAND_QUIET_S2 = float(os.environ.get("JDUCK_STAND_QUIET_S2", "0.005"))

# Termination penalty (JDUCK_TERM=<w>, default 0 = off): −w per fall (×dt like
# every term). Without it a fall just ends the episode, so once the zero-command
# terms make standing net-negative (sar ≥ 7.5) the policy learns to fall (r1, r4).
# w=200 ≈ 2 s of the full positive stack. Adds `_term<w>` to the experiment name.
JDUCK_TERM_W = float(os.environ.get("JDUCK_TERM", "0"))

# Hardware-like joint observations (JDUCK_OBS_ADC=1, default 0 = off). On the
# robot, jduck_run.py only has the servo ADC: q is quantized to 2π/1024 rad and qd
# is (q_t − q_{t−1}) / 20 ms of those quantized readings (steps of ~0.31 rad/s).
# Training fed the true q and qd (+ ±0.25 noise), and every policy trained that
# way (r2, r7, r8) jittered at zero command once run through jduck_run.py +
# sim_robot.py: 0.4–1.0°/step vs 0.02° in training. Isolated: finite-difference
# qd is the main cause (0.016° → 3.1°), quantized q a small one (→ 0.17°).
# With this on, the ACTOR sees exactly that; the critic keeps true q/qd.
# Adds `_adcobs` to the experiment name.
JDUCK_OBS_ADC = os.environ.get("JDUCK_OBS_ADC", "0") == "1"
# qd low-pass for the ADC obs (JDUCK_QD_EMA=<alpha>, default 1 = raw Δq/dt): the
# actor sees qd_f += alpha·(Δq/dt − qd_f), and jduck_run.py must apply the same
# filter (it reads it from the ONNX metadata key "jduck_qd_ema"). Measured on r9 in
# the hw chain: holding qd constant at zero command drops the jitter 10.9 → 0.16°/step
# while freezing gyro, gravity or q makes it fall, so the oscillation runs through
# the quantized-velocity input. Adds `_qdema<alpha>` to the experiment name.
JDUCK_QD_EMA = float(os.environ.get("JDUCK_QD_EMA", "1"))
# 1-policy-step lag on the ADC joint obs (JDUCK_OBS_LAG=1). jduck_run.py builds the obs
# from the replies to LAST tick's CMD 0x01, so q (and qd from it) is ~20 ms old on the
# robot, while training fed this tick's reading. Through the hw chain, policies that walk
# straight with fresh obs (p10: dx +4.4 m, yaw ≈ 0) veer and spin with the stale ones
# (dx −0.4…+1.6 m, yaw −50…−240°). Adds `_lag1`.
JDUCK_OBS_LAG = int(os.environ.get("JDUCK_OBS_LAG", "0"))
# JDUCK_GYRO_NOISE=<rad/s>: uniform ± noise on the actor's gyro obs (default 0.03, microduck's).
# The robot's gyro swings 0.13–0.37 rad/s (std) while standing (2026-11-10 stand log).
JDUCK_GYRO_NOISE = float(os.environ.get("JDUCK_GYRO_NOISE", "0"))

# CAPS action-smoothness regularization in PPO (tasks/ppo_caps.py). With
# JDUCK_OBS_ADC=1 the policy still jitters ~2°/step at zero command in its own
# env (r9): reward terms cannot make the policy function insensitive to sensor
# noise, so regularize the function directly.
#   JDUCK_CAPS_S  spatial weight  (‖π(o) − π(o+ε)‖², ε ~ sensor noise), 0 = off
#   JDUCK_CAPS_T  temporal weight (‖π(o_t) − π(o_t+1)‖²), 0 = off
#   JDUCK_CAPS_STAND  extra weight on zero-command samples (default 4)
# Adds `_capsS<s>T<t>[b<boost>]` to the experiment name.
JDUCK_CAPS_S = float(os.environ.get("JDUCK_CAPS_S", "0"))
JDUCK_CAPS_T = float(os.environ.get("JDUCK_CAPS_T", "0"))
JDUCK_CAPS_STAND = float(os.environ.get("JDUCK_CAPS_STAND", "4"))
# Weight on walking (nonzero command) samples, default 1. c1 (S=1, T=0.1, weight 1
# everywhere) cut zero-speed jitter 10° → 0.46°/step but fell 3.4× more in training
# (fell_over 0.86 vs 0.25, air_time 0.84 vs 1.04): smoothing the walking policy costs
# balance. JDUCK_CAPS_WALK=0 regularizes only zero-command samples. Adds `w<val>`.
JDUCK_CAPS_WALK = float(os.environ.get("JDUCK_CAPS_WALK", "1"))
# Standing samples are smoothed only while the trunk is calm (|gyro| < JDUCK_CAPS_CALM
# rad/s; 0 = always). Standing-only CAPS still fell 3× more than no CAPS (L1 0.78, L2
# 0.64 vs p8 0.13): a pushed robot at zero command needs fast corrections. Adds `c<val>`.
JDUCK_CAPS_CALM = float(os.environ.get("JDUCK_CAPS_CALM", "0"))
# CAPS off until iteration JDUCK_CAPS_START (default 0 = from the start). Smoothing a
# policy that cannot walk yet may be why CAPS runs fall more. Adds `s<it>` to the name.
JDUCK_CAPS_START = int(os.environ.get("JDUCK_CAPS_START", "0"))

# Shift every iteration-staged curriculum (action-rate weight, standing-env share,
# head/COM ranges, head-pose weight) later by JDUCK_CURR_DELAY iterations. The stock
# firmware only starts stepping around iteration 800 (O1), but the action-rate penalty
# and the standing share start ramping at 500. Adds `_cd<it>` to the name.
JDUCK_CURR_DELAY = int(os.environ.get("JDUCK_CURR_DELAY", "0"))

# Yaw-rate tracking on a moving average (JDUCK_ANG_EMA=<tau s>, default 0 = the
# stock instantaneous term). Measured on ff0db0_homeold walking at 0.2 m/s: mean
# wz −0.15 rad/s but instantaneous (cmd − wz)² ≈ 7.7, because the trunk twists
# ±~2.7 rad/s every step; plus roll/pitch rate² ≈ 0.6–1.1 that the stock term
# also charges. exp(−(z+xy)/0.32) ≈ 0 whether the robot turns or not, so turning
# had no gradient (every jduck run, v0 included, turned 0–35 % of the command).
# Tracking an EMA of wz lets the step twist average out and prices only the
# mean turn rate. Adds `_angema<tau>` to the experiment name.
JDUCK_ANG_EMA = float(os.environ.get("JDUCK_ANG_EMA", "0"))


def randomize_ubt12hc(
    env,
    env_ids,
    torque_range: tuple[float, float],
    speed_range: tuple[float, float],
    kp_range: tuple[float, float] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    supply_range: tuple[float, float] | None = None,
    bus_sag_range: tuple[float, float] | None = None,
):
    """Per-episode stall-torque / no-load-speed scale + encoder phase for the
    UBT-12HC replica (non-accumulating: absolute scales are written every time).
    No-op on other actuators."""
    import torch

    from mjlab_microduck.actuator.ubt12hc import Ubt12hcActuator

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    env_ids = env_ids.to(env.device, dtype=torch.long)
    for act in env.scene[asset_cfg.name].actuators:
        if not isinstance(act, Ubt12hcActuator):
            continue
        n = act.torque_scale.shape[1]

        def u(lo, hi):
            # per-joint: servos differ from each other
            return torch.rand(len(env_ids), n, device=env.device) * (hi - lo) + lo

        supply = 1.0
        if supply_range:
            lo, hi = supply_range
            supply = lo + (hi - lo) * torch.rand((len(env_ids), 1), device=env.device)
        bsag = None
        if bus_sag_range:
            s_lo, s_hi = bus_sag_range
            bsag = s_lo + (s_hi - s_lo) * torch.rand((len(env_ids), 1), device=env.device)
        act.set_scales(env_ids, torque_scale=u(*torque_range) * supply, speed_scale=u(*speed_range) * supply,
                       kp_scale=u(*kp_range) if kp_range else None, bus_sag=bsag)
        act.reset_encoder_phase(env_ids)


def feet_contact_when_standing(
    env,
    command_name: str = "twist",
    command_threshold: float = 0.01,
    sensor_name: str = "feet_ground_contact",
):
    """Fraction of feet (0, 0.5, 1) on the ground, only while the twist command is ~0.

    Counted every step, so even a 5 ms hop off the ground costs. No air-time
    threshold to slip under (see the v1 note above).
    """
    import torch

    found = env.scene.sensors[sensor_name].data.found   # (N, 2) contact count per foot
    on_ground = (found > 0).float().mean(dim=-1)
    cmd = env.command_manager.get_command(command_name)
    standing = (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2]) < command_threshold).float()
    return standing * on_ground


def leg_joint_vel_l2_when_standing(
    env,
    command_name: str = "twist",
    command_threshold: float = 0.01,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Σ leg joint qd² while the twist command is ~0.

    Same as mdp.joint_vel_l2_when_standing, but it maps through _servo_joint_ids.
    That one hard-codes entity indices 0–4/9–13, and on jduck `passive_mouth` sits
    at index 9, so it would pick the mouth and drop the right ankle.
    """
    import torch

    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    standing = (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2]) < command_threshold).float()
    servo = microduck_mdp._servo_joint_ids(env, asset)
    legs = [servo[i] for i in (*range(0, 5), *range(9, 14))]   # 14-servo layout → entity ids
    return standing * torch.sum(asset.data.joint_vel[:, legs] ** 2, dim=-1)


def action_rate_l2_when_standing(
    env,
    command_name: str = "twist",
    command_threshold: float = 0.01,
):
    """Σ (a_t − a_{t−1})² over all actions, only while the twist command is ~0."""
    import torch

    cmd = env.command_manager.get_command(command_name)
    standing = (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2]) < command_threshold).float()
    da = env.action_manager.action - env.action_manager.prev_action
    return standing * torch.sum(da ** 2, dim=-1)


class track_yaw_rate_ema:
    """exp(−(cmd_wz − EMA(wz))² / std²): yaw-rate tracking on a moving average.

    EMA time constant `tau` (s). Reset to 0 at episode start; the command is
    held for several seconds, so the lag matters only right after a resample.
    """

    def __init__(self, cfg, env):
        import torch

        self.ema = torch.zeros(env.num_envs, device=env.device)
        self.alpha = min(1.0, env.step_dt / cfg.params["tau"])

    def reset(self, env_ids=None):
        if env_ids is None:
            self.ema[:] = 0.0
        else:
            self.ema[env_ids] = 0.0

    def __call__(self, env, std: float, tau: float, command_name: str = "twist",
                 asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
        import torch

        del tau
        wz = env.scene[asset_cfg.name].data.root_link_ang_vel_b[:, 2]
        self.ema += self.alpha * (wz - self.ema)
        cmd = env.command_manager.get_command(command_name)
        return torch.exp(-torch.square(cmd[:, 2] - self.ema) / std**2)


class track_yaw_rel_ema:
    """exp(−((cmd_wz − EMA(wz)) / max(|cmd_wz|, floor))² / rel_std²), only while |cmd_wz| > 0.01.

    Relative yaw-rate tracking. 2026-11-12: three runs in a row (O21a/b/c) turned 25–60 % too far at the
    board's 0.25 rad/s key; the absolute term (std 0.12) still pays 68 % at +30 % and 50 % at +40 %, and
    most training samples are larger commands. Relative error makes 40 % overshoot cost the same at any wz:
    rel_std 0.25 → +30 % keeps 24 %, +10 % keeps 85 %.
    """

    def __init__(self, cfg, env):
        import torch

        self.ema = torch.zeros(env.num_envs, device=env.device)
        self.alpha = min(1.0, env.step_dt / cfg.params["tau"])

    def reset(self, env_ids=None):
        if env_ids is None:
            self.ema[:] = 0.0
        else:
            self.ema[env_ids] = 0.0

    def __call__(self, env, rel_std: float, tau: float, floor: float = 0.1, command_name: str = "twist",
                 asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
        import torch

        del tau
        wz = env.scene[asset_cfg.name].data.root_link_ang_vel_b[:, 2]
        self.ema += self.alpha * (wz - self.ema)
        c = env.command_manager.get_command(command_name)[:, 2]
        rel = (c - self.ema) / torch.clamp(c.abs(), min=floor)
        return torch.where(c.abs() > 0.01, torch.exp(-torch.square(rel) / rel_std**2), torch.zeros_like(c))


class track_lin_vel_rel_ema:
    """exp(−(|cmd_xy − EMA(v_xy)| / max(|cmd_xy|, floor))² / rel_std²), only while |cmd_xy| > 0.01.

    Relative-error linear tracking on a moving-averaged body velocity (EMA `tau` s, like the yaw
    term). The Gaussian on the ABSOLUTE error cannot serve the board's 0.08 m/s keys: std 0.198
    pays 85 % for standing still (O1–O4: no steps at 0.08), std 0.045 has no gradient once the gait
    exists (O7a: track_linear_velocity fell 1.2 → 0.26 after the switch and stayed). With a relative
    error, standing still on any command costs the full term while 75 % of the speed keeps ~78 %.
    """

    def __init__(self, cfg, env):
        import torch

        self.ema = torch.zeros(env.num_envs, 2, device=env.device)
        self.alpha = min(1.0, env.step_dt / cfg.params["tau"])

    def reset(self, env_ids=None):
        if env_ids is None:
            self.ema[:] = 0.0
        else:
            self.ema[env_ids] = 0.0

    def __call__(self, env, rel_std: float, tau: float, floor: float = 0.04, command_name: str = "twist",
                 asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
        import torch

        del tau
        v = env.scene[asset_cfg.name].data.root_link_lin_vel_b[:, :2]
        self.ema += self.alpha * (v - self.ema)
        cmd = env.command_manager.get_command(command_name)[:, :2]
        mag = cmd.norm(dim=1)
        rel = (cmd - self.ema).norm(dim=1) / torch.clamp(mag, min=floor)
        return torch.where(mag > 0.01, torch.exp(-torch.square(rel) / rel_std**2), torch.zeros_like(mag))


class heading_hold:
    """exp(−e² / std²), e = ∫ (wz_cmd − wz) dt since the twist command last changed (reset on change/episode).

    The yaw-rate term cannot see a slow drift: walking 0.08 m/s with a steady 0.066 rad/s error (57° in the
    15 s eval) keeps exp(−0.066²/0.12²) = 74 % of track_angular_velocity every step. Five failures in a row
    on yaw (O14a–e: 30–74°). An integrated heading error grows until it costs the whole term: std 0.2 rad
    → 11° keeps 37 %, 30° keeps 6 %. Applies to every command, including zero and pure turns.
    """

    def __init__(self, cfg, env):
        import torch

        self.err = torch.zeros(env.num_envs, device=env.device)
        self.last = torch.zeros(env.num_envs, 3, device=env.device)
        self.dt = env.step_dt

    def reset(self, env_ids=None):
        if env_ids is None:
            self.err[:] = 0.0
        else:
            self.err[env_ids] = 0.0

    def __call__(self, env, std: float, command_name: str = "twist", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
        import torch

        cmd = env.command_manager.get_command(command_name)
        changed = (cmd - self.last).abs().sum(dim=1) > 1e-6
        self.last = cmd.clone()
        self.err = torch.where(changed, torch.zeros_like(self.err), self.err)
        wz = env.scene[asset_cfg.name].data.root_link_ang_vel_b[:, 2]
        self.err += (cmd[:, 2] - wz) * self.dt
        err = self.err
        term = env.command_manager.get_term(command_name)
        if isinstance(term, microduck_mdp.WalkStopVelocityCommand):
            goal = term.pulse_goal_heading if term.cfg.multi_axis else term.pulse_heading
            pulse_err = microduck_mdp.wrap_to_pi(term.robot.data.heading_w - goal)
            err = torch.where(term.pulse_mask, pulse_err, err)
        return torch.exp(-torch.square(err) / std**2)


def stance_l1_when_standing(
    env,
    command_name: str = "twist",
    command_threshold: float = 0.01,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(r".*hip_yaw.*", r".*hip_roll.*", r".*hip_pitch.*",
                                                                     r".*knee.*", r".*ankle.*")),
):
    """Σ_j |q_j − q_home,j| (rad) over the leg joints, only while the twist command is ~0 (use a negative weight).

    2026-11-12: the 10-joint Gaussian product (O17b, std 0.1) stood at 3.5° mean error per joint, where the
    product is exp(−Σe²/std²) = 0.005 — flat, no gradient back to HOME (stance_product stayed 0.04 all run).
    An L1 penalty has the same slope at every distance.
    """
    import torch

    cmd = env.command_manager.get_command(command_name)
    standing = (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2]) < command_threshold).float()
    asset = env.scene[asset_cfg.name]; ids = asset_cfg.joint_ids
    err = asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
    return standing * torch.sum(torch.abs(err), dim=-1)


def stand_tilt_l1(env, command_name: str = "twist", command_threshold: float = 0.01,
                  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """|pitch| + |roll| of the trunk (rad, from projected gravity), only while the twist command is ~0.

    2026-11-12: O18a stood leaning back 2.9° in the calibrated sim (O1: 0.2°) and 7.4° on the robot, where
    it fell backwards easily. `upright` (std² 0.05) still pays 95 % at 3° and 74 % at 7°: no pull back.
    """
    import torch

    cmd = env.command_manager.get_command(command_name)
    standing = (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2]) < command_threshold).float()
    g = env.scene[asset_cfg.name].data.projected_gravity_b
    tilt = torch.abs(torch.asin(torch.clamp(g[:, 0], -1, 1))) + torch.abs(torch.asin(torch.clamp(g[:, 1], -1, 1)))
    return standing * tilt


def quiet_actions_when_standing(
    env,
    s2: float,
    command_name: str = "twist",
    command_threshold: float = 0.01,
):
    """exp(−Σ (a_t − a_{t−1})² / s2), only while the twist command is ~0."""
    import torch

    cmd = env.command_manager.get_command(command_name)
    standing = (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2]) < command_threshold).float()
    da = env.action_manager.action - env.action_manager.prev_action
    return standing * torch.exp(-torch.sum(da ** 2, dim=-1) / s2)


def stance_product_when_standing(
    env,
    std: float,
    command_name: str = "twist",
    command_threshold: float = 0.01,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=(r".*hip_pitch.*", r".*knee.*")),
):
    """Π_j exp(−(q_j − q_home,j)² / std²) over hip_pitch and knee, only while the twist command is ~0.

    A PRODUCT over joints: the stock pose term averages the error over all 10 leg joints first, so one
    hip pitch 12° off with the rest at HOME still keeps 41 % of it at std 0.07 (O12a/O12b/O13a stood that
    way, gate 5°). Here that single joint takes the whole term to ~0.
    """
    import torch

    cmd = env.command_manager.get_command(command_name)
    standing = (torch.norm(cmd[:, :2], dim=1) + torch.abs(cmd[:, 2]) < command_threshold).float()
    asset = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    err = asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]
    return standing * torch.exp(-torch.sum(torch.square(err), dim=-1) / std**2)


class _AdcJointState:
    """Per-env ADC encoder model shared by the two actor obs terms below.

    Quantized q = floor(q_biased / k + phase) · k (phase: per-env per-joint random
    offset, resampled at reset, like the ADC's arbitrary zero), and qd = Δq / dt of
    those readings. Updated once per env step (cached by step counter).
    """

    K = 2 * math.pi / 1024

    def __init__(self, env, joint_ids):
        import torch

        n = len(joint_ids)
        self.ids = joint_ids
        self.phase = torch.rand(env.num_envs, n, device=env.device)
        self.prev = None
        self.q = None
        self.qd = torch.zeros(env.num_envs, n, device=env.device)
        self.step = -1
        self.fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def update(self, env):
        import torch

        step = env.common_step_counter
        if step == self.step and self.q is not None:
            return
        asset = env.scene["robot"]
        raw = asset.data.joint_pos_biased[:, self.ids]
        q = (torch.floor(raw / self.K + self.phase) - self.phase + 0.5) * self.K
        if self.prev is None:
            self.prev = q.clone()
        raw = (q - self.prev) / env.step_dt
        raw = torch.where(self.fresh[:, None], torch.zeros_like(raw), raw)
        qd_prev = torch.where(self.fresh[:, None], torch.zeros_like(raw), self.qd)
        qd = qd_prev + JDUCK_QD_EMA * (raw - qd_prev)
        self.fresh[:] = False
        self.prev, self.q, self.qd, self.step = q, q, qd, step

    def reset(self, env_ids):
        import torch

        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(self.phase.shape[0], device=self.phase.device)
        self.phase[env_ids] = torch.rand(len(env_ids), self.phase.shape[1], device=self.phase.device)
        self.fresh[env_ids] = True
        self.step = -1   # force a refresh so the reset envs get a new reading


_ADC_STATE = {}


def _adc_state(env, asset_cfg):
    key = id(env)
    if key not in _ADC_STATE:
        _ADC_STATE[key] = _AdcJointState(env, asset_cfg.joint_ids)
    return _ADC_STATE[key]


class joint_pos_adc:
    """Actor joint_pos as the robot reads it: ADC-quantized, relative to HOME."""

    def __init__(self, cfg, env):
        self.state = _adc_state(env, cfg.params["asset_cfg"])

    def reset(self, env_ids=None):
        self.state.reset(env_ids)

    def __call__(self, env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), biased: bool = True):
        del biased
        self.state.update(env)
        default = env.scene["robot"].data.default_joint_pos[:, asset_cfg.joint_ids]
        return self.state.q - default


class joint_vel_adc:
    """Actor joint_vel as jduck_run.py computes it: Δ(quantized q) / 20 ms."""

    def __init__(self, cfg, env):
        self.state = _adc_state(env, cfg.params["asset_cfg"])

    def reset(self, env_ids=None):
        self.state.reset(env_ids)

    def __call__(self, env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
        self.state.update(env)
        return self.state.qd


def _clip_ranges(ranges, caps):
    return tuple(
        (max(lo, -c), min(hi, c)) for (lo, hi), c in zip(ranges, caps)
    )


def make_jduck_velocity_env_cfg(
    play: bool = False,
    rough: bool = False,
) -> ManagerBasedRlEnvCfg:
    cfg = make_microduck_velocity_env_cfg(play=play, rough=rough)

    cfg.scene.entities = {"robot": JDUCK_WALK_ROBOT_CFG}

    if "randomize_head_com" in cfg.events:
        cfg.events["randomize_head_com"].params["asset_cfg"] = SceneEntityCfg(
            "robot", body_names=JDUCK_HEAD_BODY_NAMES
        )

    z = JDUCK_HOME_TRUNK_Z
    cfg.events["reset_base"].params["pose_range"]["z"] = (z + 0.002, z + 0.010)

    if JDUCK_ACTUATOR == "ubt12hc":
        # The replica has no kp/kd to randomize (the microduck KP/KD DR is off
        # anyway). Randomize what is actually uncertain: the stall torque (whether
        # the 48-PWM floor holds the stance hinges on it) and the motor speed.
        cfg.events["randomize_ubt12hc"] = EventTermCfg(
            func=randomize_ubt12hc,
            mode="reset",
            params={"torque_range": JDUCK_TORQUE_SCALE, "speed_range": JDUCK_SPEED_SCALE,
                    "kp_range": JDUCK_KP_SCALE, "supply_range": JDUCK_SUPPLY_SCALE,
                    "bus_sag_range": JDUCK_BUS_SAG},
        )

    if JDUCK_FRICTION_SCALE:
        cfg.events["randomize_jduck_friction"] = EventTermCfg(
            func=microduck_mdp.randomize_dof_field_scaled,   # field expanded per env by expand_bam_friction_fields
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",)),
                "field": "dof_frictionloss",
                "scale_range": JDUCK_FRICTION_SCALE,
            },
        )

    twist = deepcopy(cfg.commands["twist"])
    twist.ranges.lin_vel_x = JDUCK_LIN_VEL_X
    twist.ranges.lin_vel_y = JDUCK_LIN_VEL_Y
    twist.ranges.ang_vel_z = JDUCK_ANG_VEL_Z
    twist.rel_axis_envs = JDUCK_AXIS_FRACTION
    if JDUCK_WALK_STOP:
        twist = microduck_mdp.WalkStopVelocityCommandCfg(
            **vars(twist), pulse_fraction=JDUCK_WALK_STOP, fast_fraction=JDUCK_FAST_PULSE,
            multi_axis=JDUCK_MULTI_AXIS_W > 0,
            keyboard_mix=JDUCK_KEYBOARD_MIX,
            abrupt_fraction=JDUCK_ABRUPT_FRACTION,
            multi_axis_hold_range=JDUCK_MULTI_AXIS_HOLD,
            short_pulse_fraction=JDUCK_SHORT_PULSE,
            ramp_range_s=JDUCK_RAMP_RANGE,
        )
        twist.init_velocity_prob = 0.0
    cfg.commands["twist"] = twist
    if JDUCK_TARGET_LIMITS:
        import json

        target_limits = {
            name: tuple(bounds) for name, bounds in json.loads(JDUCK_TARGET_LIMITS).items()
        }
        cfg.actions["joint_pos"].clip = target_limits
        if JDUCK_LIMIT_COST > 0:
            cfg.rewards["target_limit_cost"] = RewardTermCfg(
                func=microduck_mdp.target_limit_cost, weight=-JDUCK_LIMIT_COST,
                params={"target_limits": target_limits},
            )
    if JDUCK_TRACKING_COST > 0:
        cfg.rewards["leg_tracking_cost"] = RewardTermCfg(
            func=microduck_mdp.leg_target_tracking_cost, weight=-JDUCK_TRACKING_COST,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=r"(left|right)_(hip_.*|knee|ankle)")},
        )
    if JDUCK_SLEW_COST > 0:
        cfg.rewards["leg_target_slew_cost"] = RewardTermCfg(
            func=microduck_mdp.leg_target_slew_cost, weight=-JDUCK_SLEW_COST,
        )

    # Tracking std must scale with the command range. With microduck's
    # std²=0.1 and jduck's ±0.25 m/s, STANDING STILL already earns ~83% of
    # track_linear_velocity. The first ubt12hc run (2026-11-03) found exactly
    # that: air_time ≈ 0, dx = 0 over 8 s at a 0.2 m/s command, while the logged
    # tracking reward looked healthy (1.46/2.0). Keep the stand-still payoff
    # near microduck's (~65% lin / ~60% ang) at jduck's smaller ranges.
    cfg.rewards["track_linear_velocity"].params["std"] = JDUCK_LIN_STD
    cfg.rewards["track_angular_velocity"].params["std"] = JDUCK_ANG_STD
    if JDUCK_ANG_EMA > 0:
        w = cfg.rewards["track_angular_velocity"].weight
        cfg.rewards["track_angular_velocity"] = RewardTermCfg(
            func=track_yaw_rate_ema,
            weight=w,
            params={"std": JDUCK_ANG_STD, "tau": JDUCK_ANG_EMA, "command_name": "twist"},
        )

    if JDUCK_STAND == "v1":
        cfg.rewards["stand_step_penalty"] = RewardTermCfg(
            func=microduck_mdp.foot_step_penalty_when_standing,
            weight=JDUCK_STAND_STEP_W,
            params={"command_threshold": 0.01, "body_vel_threshold": 0.2, "air_time_threshold": 0.05},
        )
    if JDUCK_STAND == "v2":
        cfg.rewards["stand_feet_contact"] = RewardTermCfg(
            func=feet_contact_when_standing,
            weight=JDUCK_STAND_CONTACT_W,
            params={"command_threshold": 0.01},
        )
        cfg.rewards["stand_still"] = RewardTermCfg(
            func=microduck_mdp.stillness_at_zero_command,
            weight=JDUCK_STAND_STILL_W,
            params={"command_threshold": 0.01, "vel_std": 0.1},
        )
    if JDUCK_STAND_PENALTY:
        cfg.rewards["stand_joint_vel"] = RewardTermCfg(
            func=leg_joint_vel_l2_when_standing,
            weight=JDUCK_STAND_JOINT_VEL_W,
            params={"command_threshold": 0.01},
        )

    if JDUCK_STAND_ACT_RATE_W > 0:
        cfg.rewards["stand_action_rate"] = RewardTermCfg(
            func=action_rate_l2_when_standing,
            weight=0.0 if JDUCK_SAR_START > 0 else -JDUCK_STAND_ACT_RATE_W,
            params={"command_threshold": 0.01},
        )
        if JDUCK_SAR_START > 0:
            steps = 24   # NUM_STEPS_PER_ENV: curriculum steps are env steps
            cfg.curriculum["stand_action_rate_weight"] = CurriculumTermCfg(
                func=microduck_mdp.reward_weight,
                params={
                    "reward_name": "stand_action_rate",
                    "weight_stages": [
                        {"step": 0, "weight": 0.0},
                        *({"step": (JDUCK_SAR_START + i * JDUCK_SAR_RAMP) * steps,
                           "weight": -JDUCK_STAND_ACT_RATE_W * f}
                          for i, f in enumerate((0.25, 0.5, 1.0))),
                    ],
                },
            )

    if JDUCK_TERM_W > 0:
        from mjlab.envs import mdp as mjlab_mdp

        cfg.rewards["termination"] = RewardTermCfg(func=mjlab_mdp.is_terminated, weight=-JDUCK_TERM_W)

    if JDUCK_STAND_QUIET_W > 0:
        cfg.rewards["stand_quiet"] = RewardTermCfg(
            func=quiet_actions_when_standing,
            weight=JDUCK_STAND_QUIET_W,
            params={"s2": JDUCK_STAND_QUIET_S2, "command_threshold": 0.01},
        )

    if JDUCK_OBS_ADC:
        a = cfg.observations["actor"].terms
        a["joint_pos"].func = joint_pos_adc
        a["joint_pos"].noise = None          # the quantization IS the noise
        a["joint_vel"].func = joint_vel_adc
        a["joint_vel"].noise = None
        a["joint_vel"].delay_min_lag = JDUCK_OBS_LAG   # Δq/dt is already the last 20 ms average
        a["joint_vel"].delay_max_lag = JDUCK_OBS_LAG
        a["joint_pos"].delay_min_lag = JDUCK_OBS_LAG
        a["joint_pos"].delay_max_lag = JDUCK_OBS_LAG

    if JDUCK_CURR_DELAY > 0:
        d = JDUCK_CURR_DELAY * 24     # env steps per iteration
        for name, term in cfg.curriculum.items():
            for key in ("weight_stages", "standing_stages", "range_stages", "stages"):
                st = term.params.get(key)
                if st:
                    term.params[key] = [{**s, "step": (s["step"] + d) if s["step"] > 0 else 0} for s in st]

    head = deepcopy(cfg.commands["head_pose"])
    head.ranges = _clip_ranges(head.ranges, JDUCK_HEAD_CAPS)
    cfg.commands["head_pose"] = head
    stages = cfg.curriculum["head_pose_range"].params["range_stages"]
    cfg.curriculum["head_pose_range"].params["range_stages"] = [
        {**s, "ranges": _clip_ranges(s["ranges"], JDUCK_HEAD_CAPS)} for s in stages
    ]
    if JDUCK_CMD_CURR > 0:
        from mjlab.managers import CurriculumTermCfg as _CT
        n = 24                                  # env steps per iteration
        t0, t1 = JDUCK_CMD_CURR * n, (JDUCK_CMD_CURR + 1000) * n
        d = dict(vx=0.25, vy=0.15, wz=0.8)
        tgt = dict(vx=JDUCK_LIN_VEL_X[1], vy=JDUCK_LIN_VEL_Y[1], wz=JDUCK_ANG_VEL_Z[1])
        cfg.commands["twist"].ranges.lin_vel_x = (-d["vx"], d["vx"])
        cfg.commands["twist"].ranges.lin_vel_y = (-d["vy"], d["vy"])
        cfg.commands["twist"].ranges.ang_vel_z = (-d["wz"], d["wz"])
        if JDUCK_CMD_STAGED:
            # three equal steps at CURR, CURR+500, CURR+1000 for ranges and both stds; yaw std via 0.25
            # (O11a: fell_over 0.38 → 2.5 right after the one-shot switch at 1500, ang std 0.566 → 0.12)
            ts = [t0, (JDUCK_CMD_CURR + 500) * n, t1]
            mix = lambda a, b, f: a + (b - a) * f  # noqa: E731
            rng_st = [{"step": 0, **d}] + [{"step": ts[i], **{k: mix(d[k], tgt[k], (i + 1) / 3) for k in d}} for i in range(3)]
            lin_st = [{"step": 0, "std": 0.198}] + [{"step": ts[i], "std": mix(0.198, JDUCK_LIN_STD, (i + 1) / 3)} for i in range(3)]
            ang_mid = max(JDUCK_ANG_STD, 0.25)
            ang_st = [{"step": 0, "std": 0.566}, {"step": ts[0], "std": mix(0.566, ang_mid, 0.5)},
                      {"step": ts[1], "std": ang_mid}, {"step": ts[2], "std": JDUCK_ANG_STD}]
        else:
            rng_st = [{"step": 0, **d}, {"step": t0, **tgt}]
            lin_st = [{"step": 0, "std": 0.198}, {"step": t0, "std": (0.198 + JDUCK_LIN_STD) / 2}, {"step": t1, "std": JDUCK_LIN_STD}]
            ang_st = [{"step": 0, "std": 0.566}, {"step": t0, "std": JDUCK_ANG_STD}]
        cfg.curriculum["jduck_cmd_ranges"] = _CT(
            func=jduck_command_ranges_curriculum, params={"command_name": "twist", "stages": rng_st})
        cfg.rewards["track_linear_velocity"].params["std"] = 0.198
        cfg.curriculum["jduck_lin_std"] = _CT(
            func=microduck_mdp.velocity_tracking_std_curriculum,
            params={"reward_name": "track_linear_velocity", "std_stages": lin_st})
        cfg.rewards["track_angular_velocity"].params["std"] = 0.566
        cfg.curriculum["jduck_ang_std"] = _CT(
            func=microduck_mdp.velocity_tracking_std_curriculum,
            params={"reward_name": "track_angular_velocity", "std_stages": ang_st})
    if JDUCK_STANCE_W > 0:
        cfg.rewards["stance_product"] = RewardTermCfg(
            func=stance_product_when_standing, weight=JDUCK_STANCE_W,
            params={"std": JDUCK_STANCE_STD, "command_threshold": 0.01,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*hip_yaw.*", r".*hip_roll.*", r".*hip_pitch.*",
                                                                     r".*knee.*", r".*ankle.*") if JDUCK_STANCE_ALL
                                                else (r".*hip_pitch.*", r".*knee.*"))})
    if JDUCK_FOOT_MU:
        # MuJoCo uses max(geom1, geom2) friction per contact and mjlab's ground plane is 1.0, so the stock
        # foot_friction DR (0.7–1.3, or any range ≤ 1) never changed the foot–floor contact. Put the floor at
        # the bottom of the range so the foot's sampled value is the one that counts.
        cfg.events["foot_friction"].params["ranges"] = JDUCK_FOOT_MU
        _prev_spec_fn = cfg.scene.spec_fn

        def _low_friction_floor(spec, _lo=JDUCK_FOOT_MU[0], _prev=_prev_spec_fn):
            if _prev is not None:
                _prev(spec)
            for g in spec.body("terrain").geoms:
                g.friction = [_lo, g.friction[1], g.friction[2]]

        cfg.scene.spec_fn = _low_friction_floor
    if JDUCK_ENC_BIAS > 0 and "encoder_bias" in cfg.events:
        cfg.events["encoder_bias"].mode = "reset"
        cfg.events["encoder_bias"].params["bias_range"] = (-JDUCK_ENC_BIAS, JDUCK_ENC_BIAS)
    if JDUCK_FOOT_LENGTH_MIN < 1 or JDUCK_FOOT_SHIFT:
        from mjlab.envs.mdp import dr

        soles = SceneEntityCfg("robot", geom_names=r"(left|right)_foot_collision")
        if JDUCK_FOOT_LENGTH_MIN < 1:
            cfg.events["foot_length"] = EventTermCfg(
                func=dr.geom_size, mode="reset",
                params={"ranges": (JDUCK_FOOT_LENGTH_MIN, 1.0), "axes": [0],
                        "operation": "scale", "asset_cfg": soles},
            )
        if JDUCK_FOOT_SHIFT:
            cfg.events["foot_shift"] = EventTermCfg(
                func=dr.geom_pos, mode="reset",
                params={"ranges": (-JDUCK_FOOT_SHIFT, JDUCK_FOOT_SHIFT), "axes": [0],
                        "operation": "add", "asset_cfg": deepcopy(soles)},
            )
    if JDUCK_FOOT_WIDTH_MIN < 1:
        from mjlab.envs.mdp import dr

        soles_y = SceneEntityCfg("robot", geom_names=r"(left|right)_foot_collision")
        cfg.events["foot_width"] = EventTermCfg(
            func=dr.geom_size, mode="reset",
            params={"ranges": (JDUCK_FOOT_WIDTH_MIN, 1.0), "axes": [1],
                    "operation": "scale", "asset_cfg": soles_y},
        )
    if JDUCK_YAW_KICK > 0:
        from mjlab.envs import mdp as _mjmdp
        cfg.events["yaw_kick"] = EventTermCfg(
            func=_mjmdp.push_by_setting_velocity, mode="interval", interval_range_s=(0.5, 1.5),
            params={"velocity_range": {"yaw": (-JDUCK_YAW_KICK, JDUCK_YAW_KICK), "roll": (-0.3 * JDUCK_YAW_KICK, 0.3 * JDUCK_YAW_KICK)},
                    "asset_cfg": SceneEntityCfg("robot")})
    if JDUCK_PITCH_KICK > 0:
        from mjlab.envs import mdp as _mjmdp

        cfg.events["pitch_kick"] = EventTermCfg(
            func=_mjmdp.push_by_setting_velocity, mode="interval", interval_range_s=(0.7, 2.3),
            params={"velocity_range": {"pitch": (-JDUCK_PITCH_KICK, JDUCK_PITCH_KICK)},
                    "asset_cfg": SceneEntityCfg("robot")},
        )
    if JDUCK_ROLL_KICK > 0:
        from mjlab.envs import mdp as _mjmdp

        cfg.events["roll_kick"] = EventTermCfg(
            func=_mjmdp.push_by_setting_velocity, mode="interval", interval_range_s=(0.6, 2.0),
            params={"velocity_range": {"roll": (-JDUCK_ROLL_KICK, JDUCK_ROLL_KICK)},
                    "asset_cfg": SceneEntityCfg("robot")},
        )
    if JDUCK_STAND_TILT > 0:
        cfg.rewards["stand_tilt"] = RewardTermCfg(func=stand_tilt_l1, weight=-JDUCK_STAND_TILT,
                                                  params={"command_threshold": 0.01})
    if JDUCK_STANCE_L1 > 0:
        cfg.rewards["stance_l1"] = RewardTermCfg(func=stance_l1_when_standing,
                                                 weight=0.0 if JDUCK_STANCE_L1_START > 0 else -JDUCK_STANCE_L1,
                                                 params={"command_threshold": 0.01})
        if JDUCK_STANCE_L1_START > 0:
            cfg.curriculum["stance_l1_weight"] = CurriculumTermCfg(
                func=microduck_mdp.reward_weight,
                params={"reward_name": "stance_l1", "weight_stages": [
                    {"step": 0, "weight": 0.0},
                    {"step": JDUCK_STANCE_L1_START * 24, "weight": -JDUCK_STANCE_L1 * 0.25},
                    {"step": (JDUCK_STANCE_L1_START + 500) * 24, "weight": -JDUCK_STANCE_L1 * 0.5},
                    {"step": (JDUCK_STANCE_L1_START + 1000) * 24, "weight": -JDUCK_STANCE_L1},
                ]},
            )
    if JDUCK_POSE_STAND_STD > 0:
        sd = dict(cfg.rewards["pose"].params["std_standing"])
        for k in list(sd):
            if "hip_pitch" in k or "knee" in k:
                sd[k] = JDUCK_POSE_STAND_STD
        cfg.rewards["pose"].params["std_standing"] = sd
    if JDUCK_LIN_REL_W > 0:
        cfg.rewards["track_lin_vel_rel"] = RewardTermCfg(
            func=track_lin_vel_rel_ema, weight=JDUCK_LIN_REL_W,
            params={"rel_std": 0.5, "tau": 0.5, "floor": 0.04, "command_name": "twist"})
    if JDUCK_YAW_REL_W > 0:
        cfg.rewards["track_yaw_rel"] = RewardTermCfg(
            func=track_yaw_rel_ema, weight=JDUCK_YAW_REL_W,
            params={"rel_std": 0.25, "tau": 0.5, "floor": 0.1, "command_name": "twist"})
    if JDUCK_HEADING_W > 0:
        cfg.rewards["heading_hold"] = RewardTermCfg(
            func=heading_hold, weight=JDUCK_HEADING_W, params={"std": JDUCK_HEADING_STD, "command_name": "twist"})
    if JDUCK_FAST_TRACK_W > 0:
        cfg.rewards["fast_pulse_tracking"] = RewardTermCfg(
            func=microduck_mdp.fast_pulse_tracking, weight=JDUCK_FAST_TRACK_W,
            params={"speed_std": 0.04, "lateral_std": 0.06, "command_name": "twist",
                    "all_pulses": JDUCK_TRACK_ALL_PULSES},
        )
    if JDUCK_MULTI_AXIS_W > 0:
        cfg.rewards["multi_axis_pulse_tracking"] = RewardTermCfg(
            func=microduck_mdp.multi_axis_pulse_tracking, weight=JDUCK_MULTI_AXIS_W,
            params={"cross_std": JDUCK_MULTI_AXIS_CROSS},
        )
    if JDUCK_BACK_GUARD_W > 0:
        cfg.rewards["backward_pitch_guard"] = RewardTermCfg(
            func=microduck_mdp.backward_pitch_guard, weight=-JDUCK_BACK_GUARD_W,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
    if JDUCK_STOP_SPLIT_W > 0:
        cfg.rewards["stop_split_slew_cost"] = RewardTermCfg(
            func=microduck_mdp.stop_split_slew_cost, weight=-JDUCK_STOP_SPLIT_W,
        )
    if JDUCK_HEAD_TRACKING_COST > 0:
        cfg.rewards["head_tracking_cost"] = RewardTermCfg(
            func=microduck_mdp.leg_target_tracking_cost, weight=-JDUCK_HEAD_TRACKING_COST,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=r"(neck_pitch|head_.*)"),
                    "tolerance": 0.22},
        )
    if JDUCK_COM_X_BIAS:
        from mjlab.envs.mdp import dr

        cfg.events["randomize_com_x_bias"] = EventTermCfg(
            func=dr.body_ipos, mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)),
                    "operation": "add", "axes": [0], "ranges": JDUCK_COM_X_BIAS},
        )
    if JDUCK_COM_MAX > 0 and 'com_range' in cfg.curriculum:
        cfg.curriculum['com_range'].params['range_stages'][-1]['range'] = JDUCK_COM_MAX
    if JDUCK_CLEARANCE_H > 0:
        cfg.rewards["foot_clearance"].params["target_height"] = JDUCK_CLEARANCE_H
        cfg.rewards["foot_swing_height"].params["target_height"] = JDUCK_CLEARANCE_H
    if JDUCK_SWING_W > 0:
        cfg.rewards["foot_swing_height"].weight = -JDUCK_SWING_W
    if JDUCK_ANG_MOM_W > 0 and "angular_momentum" in cfg.rewards:
        cfg.rewards["angular_momentum"].weight = -JDUCK_ANG_MOM_W
    if JDUCK_NECK_VEL_W > 0:
        cfg.rewards["neck_joint_vel_l2"] = RewardTermCfg(
            func=microduck_mdp.neck_joint_vel_l2,
            weight=-JDUCK_NECK_VEL_W,
        )
    if JDUCK_ACT_RATE_SCALE != 1.0:
        cfg.rewards["action_rate_l2"].weight *= JDUCK_ACT_RATE_SCALE
        if "action_rate_weight" in cfg.curriculum:
            st = cfg.curriculum["action_rate_weight"].params["weight_stages"]
            cfg.curriculum["action_rate_weight"].params["weight_stages"] = [
                {**s, "weight": s["weight"] * JDUCK_ACT_RATE_SCALE} for s in st
            ]
    if JDUCK_GYRO_NOISE > 0:
        from mjlab.utils.noise import UniformNoiseCfg as _Un
        cfg.observations["actor"].terms["base_ang_vel"].noise = _Un(n_min=-JDUCK_GYRO_NOISE, n_max=JDUCK_GYRO_NOISE)

    return cfg


JduckRlCfg = deepcopy(MicroduckRlCfg)
JduckRlCfg.experiment_name = f"jduck_velocity_{JDUCK_ACTUATOR}"
if JDUCK_ACTUATOR == "ubt12hc":
    JduckRlCfg.experiment_name += f"_{JDUCK_FW_TAG}"
JduckRlCfg.experiment_name += f"_home{JDUCK_HOME}"
if JDUCK_WALK_STOP:
    JduckRlCfg.experiment_name += f"_pulse{JDUCK_WALK_STOP:g}"
if JDUCK_SUPPLY_SCALE:
    JduckRlCfg.experiment_name += f"_supply{JDUCK_SUPPLY_SCALE[0]:g}-{JDUCK_SUPPLY_SCALE[1]:g}"
if JDUCK_STAND == "v1":
    JduckRlCfg.experiment_name += "_standpen"
elif JDUCK_STAND == "v2":
    JduckRlCfg.experiment_name += "_stand2"
if JDUCK_STAND_ACT_RATE_W > 0:
    JduckRlCfg.experiment_name += f"_sar{JDUCK_STAND_ACT_RATE_W:g}"
    if JDUCK_SAR_START > 0:
        JduckRlCfg.experiment_name += f"from{JDUCK_SAR_START}"
if JDUCK_STAND_QUIET_W > 0:
    JduckRlCfg.experiment_name += f"_quiet{JDUCK_STAND_QUIET_W:g}"
if JDUCK_STAND_QUIET_W > 0 and JDUCK_STAND_QUIET_S2 != 0.005:
    JduckRlCfg.experiment_name += f"s{JDUCK_STAND_QUIET_S2:g}"
if JDUCK_TERM_W > 0:
    JduckRlCfg.experiment_name += f"_term{JDUCK_TERM_W:g}"
if JDUCK_ANG_EMA > 0:
    JduckRlCfg.experiment_name += f"_angema{JDUCK_ANG_EMA:g}"
if JDUCK_OBS_ADC:
    JduckRlCfg.experiment_name += "_adcobs"
    if JDUCK_QD_EMA != 1:
        JduckRlCfg.experiment_name += f"_qdema{JDUCK_QD_EMA:g}"
    if JDUCK_OBS_LAG:
        JduckRlCfg.experiment_name += f"_lag{JDUCK_OBS_LAG}"
if os.environ.get("JDUCK_FRICTION"):
    JduckRlCfg.experiment_name += f"_fr{float(os.environ['JDUCK_FRICTION']):g}"
if JDUCK_FRICTION_SCALE:
    JduckRlCfg.experiment_name += f"_frdr{JDUCK_FRICTION_SCALE[0]:g}-{JDUCK_FRICTION_SCALE[1]:g}"
if JDUCK_KP_SCALE:
    JduckRlCfg.experiment_name += f"_kpdr{JDUCK_KP_SCALE[0]:g}-{JDUCK_KP_SCALE[1]:g}"
if os.environ.get("JDUCK_TORQUE_DR"):
    JduckRlCfg.experiment_name += f"_tdr{JDUCK_TORQUE_SCALE[0]:g}-{JDUCK_TORQUE_SCALE[1]:g}"
if JDUCK_GYRO_NOISE > 0:
    JduckRlCfg.experiment_name += f"_gn{JDUCK_GYRO_NOISE:g}"
if os.environ.get("JDUCK_CMD"):
    JduckRlCfg.experiment_name += "_cmd" + "-".join(f"{float(x):g}" for x in os.environ["JDUCK_CMD"].split(","))
if os.environ.get("JDUCK_LIN_STD"):
    JduckRlCfg.experiment_name += f"_ls{float(os.environ['JDUCK_LIN_STD']):g}"
if os.environ.get("JDUCK_ANG_STD"):
    JduckRlCfg.experiment_name += f"_as{float(os.environ['JDUCK_ANG_STD']):g}"
if JDUCK_CMD_CURR > 0:
    JduckRlCfg.experiment_name += f"_cc{JDUCK_CMD_CURR}" + ("st" if JDUCK_CMD_STAGED else "")
if JDUCK_LIN_REL_W > 0:
    JduckRlCfg.experiment_name += f"_lrel{JDUCK_LIN_REL_W:g}"
if JDUCK_YAW_REL_W > 0:
    JduckRlCfg.experiment_name += f"_yrel{JDUCK_YAW_REL_W:g}"
if JDUCK_AXIS_FRACTION > 0:
    JduckRlCfg.experiment_name += f"_axis{JDUCK_AXIS_FRACTION:g}"
if JDUCK_POSE_STAND_STD > 0:
    JduckRlCfg.experiment_name += f"_ps{JDUCK_POSE_STAND_STD:g}"
if JDUCK_STANCE_W > 0:
    JduckRlCfg.experiment_name += (f"_sp{JDUCK_STANCE_W:g}" + (f"s{JDUCK_STANCE_STD:g}" if JDUCK_STANCE_STD != 0.07 else "")
                                   + ("a" if JDUCK_STANCE_ALL else ""))
if JDUCK_HEADING_W > 0:
    JduckRlCfg.experiment_name += f"_hh{JDUCK_HEADING_W:g}" + (f"s{JDUCK_HEADING_STD:g}" if JDUCK_HEADING_STD != 0.2 else "")
if JDUCK_CAPS_S > 0 or JDUCK_CAPS_T > 0:
    from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg as _PpoCfg
    from dataclasses import dataclass as _dc

    @_dc
    class _PpoCapsCfg(_PpoCfg):
        caps_spatial: float = 0.0
        caps_temporal: float = 0.0
        caps_stand_boost: float = 4.0
        caps_walk_weight: float = 1.0
        caps_calm: float = 0.0
        caps_start_iter: int = 0

    _a = JduckRlCfg.algorithm
    JduckRlCfg.algorithm = _PpoCapsCfg(**{**vars(_a), "class_name": "mjlab_microduck.tasks.ppo_caps:PPOCaps",
                                         "caps_spatial": JDUCK_CAPS_S, "caps_temporal": JDUCK_CAPS_T,
                                         "caps_stand_boost": JDUCK_CAPS_STAND, "caps_walk_weight": JDUCK_CAPS_WALK,
                                         "caps_calm": JDUCK_CAPS_CALM, "caps_start_iter": JDUCK_CAPS_START})
    JduckRlCfg.experiment_name += f"_capsS{JDUCK_CAPS_S:g}T{JDUCK_CAPS_T:g}"
    if JDUCK_CAPS_STAND != 4:
        JduckRlCfg.experiment_name += f"b{JDUCK_CAPS_STAND:g}"
    if JDUCK_CAPS_WALK != 1:
        JduckRlCfg.experiment_name += f"w{JDUCK_CAPS_WALK:g}"
    if JDUCK_CAPS_CALM > 0:
        JduckRlCfg.experiment_name += f"c{JDUCK_CAPS_CALM:g}"
    if JDUCK_CAPS_START > 0:
        JduckRlCfg.experiment_name += f"s{JDUCK_CAPS_START}"
if JDUCK_STAND_TILT > 0:
    JduckRlCfg.experiment_name += f"_tl{JDUCK_STAND_TILT:g}"
if JDUCK_FOOT_MU:
    JduckRlCfg.experiment_name += f"_mu{JDUCK_FOOT_MU[0]:g}-{JDUCK_FOOT_MU[1]:g}"
if JDUCK_YAW_KICK > 0:
    JduckRlCfg.experiment_name += f"_yk{JDUCK_YAW_KICK:g}"
if JDUCK_STANCE_L1 > 0:
    JduckRlCfg.experiment_name += f"_sl{JDUCK_STANCE_L1:g}"
    if JDUCK_STANCE_L1_START > 0:
        JduckRlCfg.experiment_name += f"s{JDUCK_STANCE_L1_START}"
if JDUCK_SYMMETRY > 0:
    from mjlab_microduck.tasks.symmetry import PpoWithSymmetryCfg as _SymCfg, SYMMETRY_CFG as _SYM

    _a = JduckRlCfg.algorithm
    if not hasattr(_a, "symmetry_cfg"):
        JduckRlCfg.algorithm = _a = _SymCfg(**vars(_a))
    _a.symmetry_cfg = {**_SYM, "use_mirror_loss": True, "mirror_loss_coeff": JDUCK_SYMMETRY}
    JduckRlCfg.experiment_name += f"_sym{JDUCK_SYMMETRY:g}"
if JDUCK_CURR_DELAY > 0:
    JduckRlCfg.experiment_name += f"_cd{JDUCK_CURR_DELAY}"
JduckRlCfg.run_name = JduckRlCfg.experiment_name
