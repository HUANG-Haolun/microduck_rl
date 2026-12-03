"""jduck cfg invariants: model resolves, 14 servos in microduck order, mouth passive."""

import mujoco
import pytest

from mjlab_microduck.robot.jduck_constants import JDUCK_WALK_XML, get_jduck_walk_spec

pytestmark = pytest.mark.skipif(
    not JDUCK_WALK_XML.exists(), reason="jduck MJCF not built (jduck_mjcf/build_mjcf.py)"
)

SERVOS = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]


def _model():
    return get_jduck_walk_spec().compile()


def test_joint_layout_matches_microduck():
    m = _model()
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]
    assert names[0] == "trunk_base_freejoint"
    servo_names = [n for n in names[1:] if not n.startswith("passive_")]
    assert servo_names == SERVOS
    assert "passive_mouth" in names


def test_names_the_velocity_recipe_hardcodes():
    m = _model()
    for body in ("trunk_base", "neck_pitch_link", "head_pitch_link", "head_yaw_link", "head_roll_link"):
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body) >= 0, body
    for site in ("left_foot", "right_foot", "imu"):
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, site) >= 0, site
    for geom in ("left_foot_collision", "right_foot_collision"):
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, geom) >= 0, geom


def test_no_xml_actuators_and_measured_mass():
    m = _model()
    assert m.nu == 0  # mjlab's actuator cfg adds them; duplicates fail to compile
    assert m.body_subtreemass[1] == pytest.approx(1.366, abs=0.01)


def test_left_right_symmetric_at_zero_pose():
    m = _model()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    for b in ("hip_yaw_link", "hip_pitch_link", "knee_link", "ankle_link"):
        left, right = d.body(f"left_{b}").xpos, d.body(f"right_{b}").xpos
        assert left[0] == pytest.approx(right[0], abs=1e-4)
        assert left[1] == pytest.approx(-right[1], abs=1e-4)
        assert left[2] == pytest.approx(right[2], abs=1e-4)


def test_walk_stop_command_covers_stand_ramp_walk_and_stop():
    from types import SimpleNamespace

    import torch

    from mjlab_microduck.tasks.mdp import WalkStopVelocityCommandCfg

    cfg = WalkStopVelocityCommandCfg(
        entity_name="robot", resampling_time_range=(3.0, 5.0), pulse_fraction=1.0,
        ranges=WalkStopVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.12, 0.12), lin_vel_y=(-0.08, 0.08), ang_vel_z=(-0.4, 0.4),
        ),
    )
    env = SimpleNamespace(
        num_envs=8, device="cpu",
        scene={"robot": SimpleNamespace(data=SimpleNamespace(heading_w=torch.ones(8)))},
    )
    term = cfg.build(env)
    term._resample(torch.arange(8))
    term._update_command()
    assert torch.count_nonzero(term.command) == 0
    assert torch.allclose(term.pulse_heading, torch.ones(8))

    for elapsed, fraction in ((0.25, 0.5), (0.6, 1.0)):
        term.time_left[:] = term.pulse_tail + term.pulse_duration - elapsed
        term._update_command()
        assert torch.allclose(term.command[:, 0], term.pulse_peak * fraction)
        assert torch.count_nonzero(term.command[:, 1:]) == 0
    term.time_left[:] = term.pulse_tail - 0.2
    term._update_command()
    assert torch.count_nonzero(term.command) == 0


@pytest.mark.parametrize("keyboard_mix", [False, True])
def test_multi_axis_pulses_cover_both_directions_and_integrate_turn_heading(keyboard_mix):
    from types import SimpleNamespace

    import torch

    from mjlab_microduck.tasks.mdp import WalkStopVelocityCommandCfg

    cfg = WalkStopVelocityCommandCfg(
        entity_name="robot", resampling_time_range=(3.0, 5.0),
        pulse_fraction=1.0, multi_axis=True, keyboard_mix=keyboard_mix,
        ranges=WalkStopVelocityCommandCfg.Ranges(
            lin_vel_x=(-.15, .15), lin_vel_y=(-.08, .08), ang_vel_z=(-.4, .4),
        ),
    )
    robot = SimpleNamespace(data=SimpleNamespace(
        heading_w=torch.ones(128), root_link_pos_w=torch.zeros(128, 3),
    ))
    env = SimpleNamespace(num_envs=128, device="cpu", step_dt=.02, scene={"robot": robot})
    term = cfg.build(env)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(57)
        term._resample(torch.arange(env.num_envs))
    term.time_left[:] = term.pulse_duration + term.pulse_tail + .3
    term._update_command()
    assert torch.count_nonzero(term.command) == 0

    term.time_left[:] = term.pulse_duration + term.pulse_tail - .6
    term._update_command()
    for axis in range(3):
        pure_axis = torch.count_nonzero(term.command, dim=1) == 1
        commands = term.command[pure_axis, axis]
        assert (commands > 0).any()
        assert (commands < 0).any()
    assert (term.command[:, 0] > .112).any()
    if keyboard_mix:
        diagonal = (term.command[:, 0] > .095) & (term.command[:, 1].abs() > .035)
        assert (term.command[diagonal, 1] > 0).any()
        assert (term.command[diagonal, 1] < 0).any()
    assert torch.allclose(term.pulse_goal_heading, 1.0 + .02 * term.command[:, 2])

    last_heading = term.pulse_goal_heading.clone()
    term.time_left[:] = term.pulse_tail - .2
    term._update_command()
    assert torch.count_nonzero(term.command) == 0
    assert torch.equal(term.pulse_goal_heading, last_heading)


def test_fast_pulse_reward_prefers_straight_forward_progress():
    from types import SimpleNamespace

    import torch

    from mjlab_microduck.tasks.mdp import fast_pulse_tracking

    robot = SimpleNamespace(
        root_link_lin_vel_w=torch.tensor([[.12, 0., 0.], [.12, 0., 0.], [0., 0., 0.], [.12, 0., 0.]]),
        root_link_pos_w=torch.tensor([[.36, 0., 0.], [.36, .10, 0.], [0., 0., 0.], [.36, 0., 0.]]),
        heading_w=torch.zeros(4),
    )
    term = SimpleNamespace(
        robot=SimpleNamespace(data=robot), pulse_heading=torch.zeros(4),
        pulse_origin=torch.zeros(4, 2), fast_pulse=torch.tensor([True, True, True, False]),
        command=torch.tensor([[.12, 0., 0.]] * 4),
    )
    env = SimpleNamespace(
        num_envs=4, device="cpu", step_dt=.02,
        command_manager=SimpleNamespace(get_term=lambda _: term),
    )
    reward = fast_pulse_tracking(None, env)
    for _ in range(80):
        values = reward(env, speed_std=.04, lateral_std=.06)
    assert values[0] > .99
    assert values[1] < .1
    assert values[2] < .01
    assert values[3] == 0


def test_leg_target_tracking_cost_allows_small_compliance_and_ignores_other_joints():
    from types import SimpleNamespace

    import torch

    from mjlab_microduck.tasks.mdp import leg_target_tracking_cost

    target = torch.tensor([[.17, 2.0, -.12], [.38, 0., -.18]])
    data = SimpleNamespace(joint_pos=torch.zeros_like(target), joint_pos_target=target)
    env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)})
    asset = SimpleNamespace(name="robot", joint_ids=[0, 2])
    assert torch.allclose(leg_target_tracking_cost(env, asset), torch.tensor([0., .02]))


def test_leg_target_slew_cost_uses_the_scaled_change_in_leg_commands():
    from types import SimpleNamespace

    import torch

    from mjlab_microduck.tasks.mdp import leg_target_slew_cost

    action_term = SimpleNamespace(target_names=["neck_pitch", "left_knee", "right_knee"],
                                  scale=torch.tensor([1., 1., 2.]))
    manager = SimpleNamespace(
        action=torch.tensor([[10., .10, -.06], [10., .24, -.17]]),
        prev_action=torch.zeros(2, 3),
        get_term=lambda _: action_term,
    )
    env = SimpleNamespace(action_manager=manager, step_dt=.02)
    reward = leg_target_slew_cost(None, env)
    assert torch.allclose(reward(env), torch.tensor([0., .05]))


def test_jduck_stand_action_rate_penalty():
    """JDUCK_STAND_ACT_RATE adds a negative-weight zero-command action-rate term.

    Runs in a subprocess: this file imports jduck_constants first, so the task
    package's import-time registration is already half done in this process.
    """
    import os
    import subprocess
    import sys

    code = (
        "import mjlab_microduck.tasks.jduck_velocity_env_cfg as m\n"
        "c = m.make_jduck_velocity_env_cfg()\n"
        "t = c.rewards.get('stand_action_rate')\n"
        "print(None if t is None else t.weight, m.JduckRlCfg.experiment_name)\n"
    )
    def run(w):
        env = {k: v for k, v in os.environ.items() if not k.startswith("JDUCK_")}
        if w is not None:
            env["JDUCK_STAND_ACT_RATE"] = w
            env["JDUCK_SAR_START"] = "0"     # weight from iteration 0 (the staged default starts at 0)
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        return out.stdout.strip().splitlines()[-1].split()

    weight, name = run(None)
    assert weight == "None" and "_sar" not in name          # default off: old runs rebuild unchanged
    weight, name = run("20")
    assert float(weight) == -20.0 and name.endswith("_sar20")


def test_jduck_staged_action_rate_and_yaw_ema():
    """Staged stand_action_rate (0 → ¼ → ½ → full) and the EMA yaw-rate term."""
    import os
    import subprocess
    import sys

    code = (
        "import mjlab_microduck.tasks.jduck_velocity_env_cfg as m\n"
        "c = m.make_jduck_velocity_env_cfg()\n"
        "print(c.rewards['stand_action_rate'].weight)\n"
        "print([s['weight'] for s in c.curriculum['stand_action_rate_weight'].params['weight_stages']])\n"
        "print(c.rewards['track_angular_velocity'].func.__name__, c.rewards['track_angular_velocity'].weight)\n"
        "print(m.JduckRlCfg.experiment_name)\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("JDUCK_")}
    env.update(JDUCK_STAND_ACT_RATE="10", JDUCK_ANG_EMA="0.5")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    w0, stages, ang, name = out.stdout.strip().splitlines()[-4:]
    assert float(w0) == 0.0
    assert stages == "[0.0, -2.5, -5.0, -10.0]"
    assert ang == "track_yaw_rate_ema 2.0"
    assert name.endswith("_sar10from1500_angema0.5")


def test_groundcontact_model_matches_walk_model():
    """robot_groundcontact.xml = robot_walk.xml + floor-colliding body meshes; same joints and mass."""
    from mjlab_microduck.robot.jduck_constants import get_jduck_groundcontact_spec

    w = _model()
    g = get_jduck_groundcontact_spec().compile()
    names = lambda m, t, n: [mujoco.mj_id2name(m, t, i) for i in range(n)]
    assert names(w, mujoco.mjtObj.mjOBJ_JOINT, w.njnt) == names(g, mujoco.mjtObj.mjOBJ_JOINT, g.njnt)
    assert abs(w.body_subtreemass[1] - g.body_subtreemass[1]) < 1e-9
    floor_geoms = {mujoco.mj_id2name(g, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(g.ngeom) if g.geom_contype[i] & 1}
    assert "trunk_base_ground_collision" in floor_geoms
    assert {"left_foot_collision", "right_foot_collision"} <= floor_geoms
    walk_floor = {mujoco.mj_id2name(w, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(w.ngeom) if w.geom_contype[i] & 1}
    assert walk_floor == {"left_foot_collision", "right_foot_collision"}   # walking model unchanged


def test_jduck_sitstand_cfg():
    """jduck sitstand: groundcontact robot, jduck sit pose/heights, no BAM-only events."""
    import os
    import subprocess
    import sys

    code = (
        "import mjlab_microduck.tasks\n"
        "from mjlab.tasks.registry import load_env_cfg\n"
        "c = load_env_cfg('Mjlab-SitStand-Flat-JDuck')\n"
        "print(c.scene.entities['robot'].spec_fn.__name__)\n"
        "print(c.commands['twist'].sit_z, c.commands['twist'].stand_z)\n"
        "print(c.rewards['posture_pose_legs'].params['sit_overrides'][3])\n"
        "print('randomize_joint_friction' in c.events, 'randomize_ubt12hc' in c.events)\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("JDUCK_")}
    env.update(JDUCK_FW="8,0,0", JDUCK_HOME="old")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    spec, heights, knee, events = out.stdout.strip().splitlines()[-4:]
    assert spec == "get_jduck_groundcontact_spec"
    assert heights == "0.108 0.133"
    assert float(knee) == -1.2
    assert events == "False True"


def test_flat_sole_collision_box_and_coupled_pot_bias():
    from types import SimpleNamespace
    import os
    import subprocess
    import sys
    import torch

    from mjlab_microduck.actuator.ubt12hc import Ubt12hcActuator, Ubt12hcActuatorCfg

    m = _model()
    for gname in ("left_foot_collision", "right_foot_collision"):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, gname)
        assert list(m.geom_size[gid]) == pytest.approx([0.0364, 0.0174, 0.004], abs=1e-5)

    entity = SimpleNamespace(data=SimpleNamespace(encoder_bias=torch.tensor([[0.05, -0.03]])))
    cfg = Ubt12hcActuatorCfg(
        target_names_expr=(".*",), stiffness=0.0, damping=0.0,
        pwm_per_count=16.0, pwm_ff=15.0, pwm_min=0.0, deadband_counts=1.0,
        quantize=False, use_encoder_bias=True,
    )
    act = Ubt12hcActuator(cfg, entity, [0, 1], ["j0", "j1"])
    act._target_ids = torch.tensor([0, 1])
    act.torque_scale = torch.ones((1, 2))
    act.speed_scale = torch.ones((1, 2))
    act.kp_scale = torch.ones((1, 2))
    act.adc_phase = torch.zeros((1, 2))
    # At q = -encoder_bias and target = 0, internal pot reads q + bias == 0 -> zero torque.
    cmd_eq = SimpleNamespace(
        pos=torch.tensor([[-0.05, 0.03]]),
        position_target=torch.zeros((1, 2)),
        vel=torch.zeros((1, 2)),
    )
    assert torch.allclose(act.compute(cmd_eq), torch.zeros((1, 2)))

    code = (
        "import mjlab_microduck.tasks.jduck_velocity_env_cfg as m\n"
        "c = m.make_jduck_velocity_env_cfg()\n"
        "act = c.scene.entities['robot'].articulation.actuators[0]\n"
        "eb = c.events['encoder_bias']\n"
        "print(act.use_encoder_bias, eb.mode, eb.params['bias_range'], "
        "'foot_width' in c.events, 'roll_kick' in c.events)\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("JDUCK_")}
    env.update(
        JDUCK_ACTUATOR_BIAS="1",
        JDUCK_ENC_BIAS="0.04",
        JDUCK_FOOT_WIDTH_MIN="0.82",
        JDUCK_ROLL_KICK="0.9",
    )
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True reset (-0.04, 0.04) True True"



def test_n16_bus_sag_short_pulse_and_backward_guards():
    from types import SimpleNamespace
    import math
    import os
    import subprocess
    import sys
    import torch

    from mjlab_microduck.actuator.ubt12hc import Ubt12hcActuator, Ubt12hcActuatorCfg
    from mjlab_microduck.tasks.mdp import (
        WalkStopVelocityCommandCfg,
        backward_pitch_guard,
        stop_split_slew_cost,
    )

    # 1. Dynamic bus sag reduces stall torque when multiple servos saturate PWM.
    entity = SimpleNamespace(data=SimpleNamespace(encoder_bias=torch.zeros((1, 4))))
    cfg = Ubt12hcActuatorCfg(
        target_names_expr=(".*",), stiffness=0.0, damping=0.0,
        stall_torque=1.0, no_load_speed=5.0,
        pwm_per_count=4.0, pwm_ff=0.0, pwm_min=0.0, deadband_counts=0.0,
        quantize=False,
    )
    act = Ubt12hcActuator(cfg, entity, [0, 1, 2, 3], ["j0", "j1", "j2", "j3"])
    act._target_ids = torch.tensor([0, 1, 2, 3])
    act.torque_scale = torch.ones((1, 4))
    act.speed_scale = torch.ones((1, 4))
    act.kp_scale = torch.ones((1, 4))
    act.adc_phase = torch.zeros((1, 4))
    act.bus_sag = torch.tensor([[0.05]])  # 4 full-PWM servos -> sag_mult = 1 - 0.20 = 0.80
    cmd_full = SimpleNamespace(
        pos=torch.zeros((1, 4)),
        position_target=torch.ones((1, 4)),
        vel=torch.zeros((1, 4)),
    )
    tau = act.compute(cmd_full)
    assert torch.allclose(tau, torch.full((1, 4), 0.80), atol=1e-5)

    # 2. Short-burst pulses and variable ramp durations in WalkStopVelocityCommand.
    wcfg = WalkStopVelocityCommandCfg(
        entity_name="robot", resampling_time_range=(3.0, 5.0),
        pulse_fraction=1.0, multi_axis=True, abrupt_fraction=0.0,
        short_pulse_fraction=0.5, short_hold_range=(0.55, 1.20),
        ramp_range_s=(0.25, 0.85),
        ranges=WalkStopVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.15, 0.15), lin_vel_y=(-0.08, 0.08), ang_vel_z=(-0.4, 0.4),
        ),
    )
    robot = SimpleNamespace(data=SimpleNamespace(
        heading_w=torch.zeros(64), root_link_pos_w=torch.zeros(64, 3),
    ))
    env = SimpleNamespace(num_envs=64, device="cpu", step_dt=0.02, scene={"robot": robot})
    term = wcfg.build(env)
    torch.manual_seed(99)
    term._resample(torch.arange(64))
    holds = term.pulse_duration - 2.0 * term.pulse_ramp
    assert (holds < 1.25).any() and (holds > 2.25).any()
    assert (term.pulse_ramp >= 0.25).all() and (term.pulse_ramp <= 0.85).all()

    # 3. backward_pitch_guard is zero during forward lean and positive on backward lean/whip.
    g_fwd = math.sin(math.radians(8.0))
    g_back = math.sin(math.radians(-10.0))
    rdata = SimpleNamespace(
        projected_gravity_b=torch.tensor([[g_fwd, 0.0, -0.99], [g_back, 0.0, -0.98], [0.0, 0.0, -1.0]]),
        root_link_ang_vel_b=torch.tensor([[0.0, -2.0, 0.0], [0.0, 0.0, 0.0], [0.0, -2.5, 0.0]]),
    )
    e_guard = SimpleNamespace(scene={"robot": SimpleNamespace(data=rdata)})
    vals = backward_pitch_guard(e_guard)
    assert float(vals[0]) == 0.0
    assert float(vals[1]) > 0.015
    assert float(vals[2]) > 0.20

    # 4. stop_split_slew_cost fires only when legs are split AND command is near zero.
    act_term = SimpleNamespace(
        target_names=["left_hip_pitch", "right_hip_pitch"],
        scale=torch.tensor([1.0, 1.0]),
    )
    mgr = SimpleNamespace(
        action=torch.tensor([[0.30, 0.0], [0.30, 0.0], [0.30, 0.0]]),
        prev_action=torch.zeros((3, 2)),
        get_term=lambda _: act_term,
    )
    # Row 0: split legs (lhp=-0.20, rhp=-0.25 -> sum=-0.45), zero cmd -> positive cost
    # Row 1: HOME legs (lhp=+0.25, rhp=-0.25 -> sum=0.0), zero cmd -> zero cost
    # Row 2: split legs, walking cmd (0.10) -> zero cost
    e_split = SimpleNamespace(
        step_dt=0.02,
        action_manager=mgr,
        command_manager=SimpleNamespace(
            get_command=lambda _: torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.10, 0.0, 0.0]])
        ),
        scene={"robot": SimpleNamespace(
            joint_names=["left_hip_pitch", "right_hip_pitch"],
            data=SimpleNamespace(joint_pos=torch.tensor([[-0.20, -0.25], [0.25, -0.25], [-0.20, -0.25]])),
        )},
    )
    sc = stop_split_slew_cost(None, e_split)(e_split)
    assert float(sc[0]) > 0.03 and float(sc[1]) == 0.0 and float(sc[2]) == 0.0

    # 5. Env wiring check.
    code = """
import mjlab_microduck.tasks.jduck_velocity_env_cfg as m
c = m.make_jduck_velocity_env_cfg()
print('backward_pitch_guard' in c.rewards, 'stop_split_slew_cost' in c.rewards,
      'head_tracking_cost' in c.rewards, 'randomize_com_x_bias' in c.events,
      c.rewards['foot_clearance'].params['target_height'], c.rewards['foot_swing_height'].weight)
"""
    sub_env = {k: v for k, v in os.environ.items() if not k.startswith("JDUCK_")}
    sub_env.update(
        JDUCK_WALK_STOP="0.88",
        JDUCK_MULTI_AXIS_W="5",
        JDUCK_SHORT_PULSE="0.35",
        JDUCK_RAMP_RANGE="0.25,0.90",
        JDUCK_BUS_SAG="0.006,0.015",
        JDUCK_BACK_GUARD_W="16",
        JDUCK_STOP_SPLIT_W="20",
        JDUCK_HEAD_TRACKING_COST="4",
        JDUCK_COM_X_BIAS="-0.012,0.022",
        JDUCK_CLEARANCE_H="0.026",
        JDUCK_SWING_W="0.75",
    )
    out = subprocess.run([sys.executable, "-c", code], env=sub_env, capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-1] == "True True True True 0.026 -0.75"


def test_oldankle3_home_changes_only_ankles_and_spawn_height():
    """The new HOME must stay symmetric and preserve the N3 leg geometry."""
    import math
    import os
    import subprocess
    import sys

    code = (
        "from mjlab_microduck.robot.jduck_constants import JDUCK_HOME_FRAME as h\n"
        "print(h.pos[2], h.joint_pos['left_ankle'], h.joint_pos['right_ankle'], "
        "h.joint_pos['left_hip_pitch'], h.joint_pos['right_hip_pitch'])\n"
    )
    values = {}
    for home in ("old", "oldankle3"):
        env = {k: v for k, v in os.environ.items() if not k.startswith("JDUCK_")}
        env["JDUCK_HOME"] = home
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
        values[home] = [float(x) for x in out.stdout.strip().splitlines()[-1].split()]
    old, new = values["old"], values["oldankle3"]
    assert old[1:] == pytest.approx([0.05, -0.05, 0.25, -0.25])
    assert new[0] - old[0] == pytest.approx(0.001)
    assert new[1] - old[1] == pytest.approx(3 * math.pi / 180)
    assert new[2] - old[2] == pytest.approx(-3 * math.pi / 180)
    assert new[3:] == old[3:]


def _model():
    return get_jduck_walk_spec().compile()


def test_jduck_stance_l1_delayed_weight():
    """A mild HOME penalty starts after the walking policy has learned to balance."""
    import os
    import subprocess
    import sys

    code = (
        "import mjlab_microduck.tasks.jduck_velocity_env_cfg as m\n"
        "c = m.make_jduck_velocity_env_cfg()\n"
        "print(c.rewards['stance_l1'].weight)\n"
        "print(c.curriculum['stance_l1_weight'].params['weight_stages'])\n"
        "print(m.JduckRlCfg.experiment_name)\n"
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("JDUCK_")}
    env.update(JDUCK_STANCE_L1="0.2", JDUCK_STANCE_L1_START="1000")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    initial, stages, name = out.stdout.strip().splitlines()[-3:]
    assert float(initial) == 0.0
    assert stages == "[{'step': 0, 'weight': 0.0}, {'step': 24000, 'weight': -0.05}, {'step': 36000, 'weight': -0.1}, {'step': 48000, 'weight': -0.2}]"
    assert name.endswith("_sl0.2s1000")
