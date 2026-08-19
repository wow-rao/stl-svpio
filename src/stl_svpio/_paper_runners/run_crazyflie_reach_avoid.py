"""Crazyflie reach-avoid-land experiment (STL-SVPIO, simulation only).

The Crazyflie starts on the ground, must climb to a cruise altitude, fly
around a vertical cylindrical obstacle placed midway between the start and
the goal, and land inside a circular goal region. The trajectory is planned
in one shot by the STL-SVPIO optimizer over the linearized quadrotor model
(state ``[vx, vy, vz, x, y, z]``, control ``[pitch, roll, delta-thrust]``),
rolled out open loop, and exported as a Crazyflie HighLevelCommander-style
command schedule.

This module never imports cflib. The exported schedule maps 1:1 onto the
cflib HighLevelCommander API for later hardware replay:

    {"command": "takeoff", "height": h, "duration": d}
        -> HighLevelCommander.takeoff(h, d)
    {"command": "go_to", "x": x, "y": y, "z": z, "yaw": 0.0, "duration": d,
     "relative": false}
        -> HighLevelCommander.go_to(x, y, z, yaw, d, relative=False)
    {"command": "land", "height": h, "duration": d}
        -> HighLevelCommander.land(h, d)

    Replay loop: send each command, then time.sleep(duration).

Usage:
    python -m stl_svpio._paper_runners.run_crazyflie_reach_avoid
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np

from stl_svpio import STLSVPIOConfig, STLSVPIOOptimizer, make_negative_robustness_cost
from stl_svpio.specifications import _inside_landing_disk_trace, crazyflie_reach_avoid_land_spec


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    scene = parser.add_argument_group("scene")
    scene.add_argument("--start-xy", type=float, nargs=2, default=[0.0, 0.0])
    scene.add_argument("--goal-center", type=float, nargs=2, default=[4.0, 4.0])
    scene.add_argument("--goal-radius", type=float, default=0.5)
    scene.add_argument("--obstacle-center", type=float, nargs=2, default=[2.0, 2.0])
    scene.add_argument("--obstacle-radius", type=float, default=0.6)
    scene.add_argument("--obstacle-height", type=float, default=2.0)

    spec = parser.add_argument_group("specification")
    spec.add_argument("--horizon", type=int, default=40)
    spec.add_argument("--dt", type=float, default=0.1)
    spec.add_argument("--cruise-altitude", type=float, default=0.8)
    spec.add_argument("--climb-deadline", type=int, default=None)
    spec.add_argument("--landing-altitude", type=float, default=0.1)
    spec.add_argument("--stay-steps", type=int, default=3)
    spec.add_argument("--ground-margin", type=float, default=0.05)
    spec.add_argument("--obstacle-margin", type=float, default=0.0)
    spec.add_argument("--goal-margin", type=float, default=0.0)
    spec.add_argument("--stl-approx-method", type=str, default="logsumexp")
    spec.add_argument("--stl-temperature", type=float, default=20.0)

    solver = parser.add_argument_group("solver")
    solver.add_argument("--num-particles", type=int, default=128)
    solver.add_argument("--num-stein-steps", type=int, default=500)
    solver.add_argument("--stein-step-size", type=float, default=1.0)
    solver.add_argument("--stein-step-anneal", type=str, default="exp")
    solver.add_argument("--stein-step-final", type=float, default=0.01)
    solver.add_argument("--temperature", type=float, default=0.8)
    solver.add_argument("--sampling-distribution", type=str, default="truncated_gaussian")
    solver.add_argument("--particle-selection", type=str, default="best")
    solver.add_argument("--control-low", type=float, nargs=3, default=[-0.35, -0.35, -0.15])
    solver.add_argument("--control-high", type=float, nargs=3, default=[0.35, 0.35, 0.15])
    solver.add_argument("--noise-sigma", type=float, nargs=3, default=[0.12, 0.12, 0.06])
    solver.add_argument("--seed", type=int, default=0)
    solver.add_argument("--no-jit", action="store_true")

    export = parser.add_argument_group("export")
    export.add_argument("--waypoint-stride", type=int, default=5)
    export.add_argument("--min-goto-altitude", type=float, default=0.3)
    export.add_argument("--takeoff-min-duration", type=float, default=1.0)
    export.add_argument("--land-duration", type=float, default=2.0)
    export.add_argument("--artifact-dir", type=Path, default=Path("artifacts"))
    export.add_argument("--no-artifacts", action="store_true")
    return parser.parse_args(argv)


def build_spec(args: argparse.Namespace):
    return crazyflie_reach_avoid_land_spec(
        horizon=args.horizon,
        goal_center=jnp.asarray(args.goal_center, dtype=jnp.float32),
        goal_radius=args.goal_radius,
        obstacle_center=jnp.asarray(args.obstacle_center, dtype=jnp.float32),
        obstacle_radius=args.obstacle_radius,
        cruise_altitude=args.cruise_altitude,
        climb_deadline=args.climb_deadline,
        landing_altitude=args.landing_altitude,
        stay_steps=args.stay_steps,
        ground_margin=args.ground_margin,
        obstacle_margin=args.obstacle_margin,
        goal_margin=args.goal_margin,
    )


def initial_state(args: argparse.Namespace) -> jnp.ndarray:
    x0 = jnp.zeros((6,), dtype=jnp.float32)
    return x0.at[3:5].set(jnp.asarray(args.start_xy, dtype=jnp.float32))


def plan(args: argparse.Namespace, spec) -> tuple[jnp.ndarray, Callable, jnp.ndarray, float]:
    config = STLSVPIOConfig(
        horizon=args.horizon,
        num_particles=args.num_particles,
        control_dim=3,
        path_integral_temperature=args.temperature,
        sampling_distribution=args.sampling_distribution,
        control_low=jnp.asarray(args.control_low, dtype=jnp.float32),
        control_high=jnp.asarray(args.control_high, dtype=jnp.float32),
        control_noise_sigma=jnp.asarray(args.noise_sigma, dtype=jnp.float32),
        stein_step_size=args.stein_step_size,
        num_stein_steps=args.num_stein_steps,
        stein_step_size_anneal=args.stein_step_anneal,
        stein_step_size_final=args.stein_step_final,
        particle_selection=args.particle_selection,
    )
    dynamics_fn = STLSVPIOOptimizer.quadrotor_dynamics(args.dt)
    cost_fn = make_negative_robustness_cost(
        spec,
        approx_method=args.stl_approx_method,
        temperature=args.stl_temperature,
    )
    optimizer = STLSVPIOOptimizer(config, dynamics_fn=dynamics_fn, cost_fn=cost_fn)
    state = optimizer.init_state(jax.random.PRNGKey(args.seed + 1000))
    x0 = initial_state(args)
    command = optimizer.optimize if args.no_jit else jax.jit(optimizer.optimize)
    start = time.perf_counter()
    _, _, info = command(state, x0)
    jax.block_until_ready(info["selected_controls"])
    runtime_s = time.perf_counter() - start
    return info["selected_controls"], dynamics_fn, x0, runtime_s


def rollout_trace(
    dynamics_fn: Callable,
    x0: jnp.ndarray,
    controls: jnp.ndarray,
    horizon: int,
) -> jnp.ndarray:
    def step_fn(x, u):
        x_next = dynamics_fn(x, u)
        return x_next, x_next

    _, state_hist = jax.lax.scan(step_fn, x0, controls)
    # Evaluation trace is [x0 .. x_{H-1}]; the planner's internal cost sees
    # [x1 .. x_H] (repo-wide one-step shift, same as the pointmass tasks).
    states = jnp.concatenate([x0[None, :], state_hist], axis=0)
    if states.shape[0] >= horizon:
        return states[:horizon]
    pad = jnp.repeat(states[-1][None, :], horizon - states.shape[0], axis=0)
    return jnp.concatenate([states, pad], axis=0)


def landing_trim_index(
    trace: np.ndarray,
    goal_center: np.ndarray,
    goal_radius: float,
    landing_altitude: float,
    stay_steps: int,
) -> Optional[int]:
    """Index just past the best landing dwell window, or None if the plan never lands.

    The STL spec leaves the trace unconstrained after the landing dwell, so the
    planner's tail past this index is not part of the mission and is trimmed
    from the plot and the exported schedule.
    """

    disk = np.asarray(
        _inside_landing_disk_trace(
            jnp.asarray(trace, dtype=jnp.float32),
            jnp.asarray(goal_center, dtype=jnp.float32),
            float(goal_radius),
            0.0,
            float(landing_altitude),
        )
    )
    if disk.shape[0] < stay_steps:
        return None
    window_mins = np.array(
        [disk[t : t + stay_steps].min() for t in range(disk.shape[0] - stay_steps + 1)]
    )
    best = int(np.argmax(window_mins))
    if window_mins[best] <= 0.0:
        return None
    return best + stay_steps


def export_hlc_schedule(
    trace: np.ndarray,
    dt: float,
    goal_center: np.ndarray,
    goal_radius: float,
    cruise_altitude: float,
    waypoint_stride: int = 5,
    min_goto_altitude: float = 0.3,
    takeoff_min_duration: float = 1.0,
    land_duration: float = 2.0,
    meta: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Convert a (T, 6) state trace into a HighLevelCommander command schedule.

    ``takeoff`` covers the climb up to the first step at >= 90% cruise altitude,
    ``go_to`` waypoints (every ``waypoint_stride`` steps, durations preserving the
    plan's dt spacing) cover the traverse until the goal disk is first entered,
    and ``land`` covers the descent. go_to altitudes are clamped to
    ``min_goto_altitude`` so near-ground flight is left to the land command.
    """

    trace = np.asarray(trace, dtype=np.float64)
    xy = trace[:, 3:5]
    z = trace[:, 5]
    goal_center = np.asarray(goal_center, dtype=np.float64)

    above = np.nonzero(z >= 0.9 * cruise_altitude)[0]
    t_up = int(above[0]) if above.size else int(np.argmax(z))
    inside = np.nonzero(np.linalg.norm(xy - goal_center, axis=-1) <= goal_radius)[0]
    inside = inside[inside >= t_up]
    t_arrive = int(inside[0]) if inside.size else trace.shape[0] - 1
    t_arrive = max(t_arrive, t_up)

    commands: list[dict[str, Any]] = [
        {
            "command": "takeoff",
            "height": float(cruise_altitude),
            "duration": float(max(t_up * dt, takeoff_min_duration)),
        }
    ]
    indices = list(range(t_up, t_arrive, max(int(waypoint_stride), 1)))
    if not indices or indices[-1] != t_arrive:
        indices.append(t_arrive)
    previous = t_up
    for idx in indices:
        commands.append(
            {
                "command": "go_to",
                "x": float(xy[idx, 0]),
                "y": float(xy[idx, 1]),
                "z": float(max(z[idx], min_goto_altitude)),
                "yaw": 0.0,
                "duration": float(max((idx - previous) * dt, dt)),
                "relative": False,
            }
        )
        previous = idx
    commands.append({"command": "land", "height": 0.0, "duration": float(land_duration)})
    return {
        "format": "crazyflie_hlc_schedule_v1",
        "meta": dict(meta or {}),
        "commands": commands,
    }


def save_plot(trace: np.ndarray, args: argparse.Namespace, path: Path) -> Optional[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - matplotlib is a declared dep
        print(f"[warn] matplotlib unavailable ({exc}); skipping plot")
        return None

    trace = np.asarray(trace)
    xs, ys, zs = trace[:, 3], trace[:, 4], trace[:, 5]
    cx, cy = args.obstacle_center
    gx, gy = args.goal_center

    fig = plt.figure(figsize=(16, 5))

    ax3d = fig.add_subplot(1, 3, 1, projection="3d")
    theta = np.linspace(0.0, 2.0 * np.pi, 48)
    theta_grid, z_grid = np.meshgrid(theta, np.linspace(0.0, args.obstacle_height, 2))
    ax3d.plot_surface(
        cx + args.obstacle_radius * np.cos(theta_grid),
        cy + args.obstacle_radius * np.sin(theta_grid),
        z_grid,
        color="tab:red",
        alpha=0.3,
        linewidth=0,
    )
    radius_grid, theta_grid_disk = np.meshgrid(np.linspace(0.0, args.goal_radius, 8), theta)
    ax3d.plot_surface(
        gx + radius_grid * np.cos(theta_grid_disk),
        gy + radius_grid * np.sin(theta_grid_disk),
        np.zeros_like(radius_grid),
        color="tab:green",
        alpha=0.4,
        linewidth=0,
    )
    ax3d.plot(xs, ys, zs, color="tab:blue", label="trajectory")
    ax3d.scatter([xs[0]], [ys[0]], [zs[0]], color="tab:blue", marker="o", label="start")
    ax3d.scatter([xs[-1]], [ys[-1]], [zs[-1]], color="tab:blue", marker="x", label="end")
    ax3d.set_xlabel("x [m]")
    ax3d.set_ylabel("y [m]")
    ax3d.set_zlabel("z [m]")
    ax3d.set_zlim(0.0, max(args.obstacle_height, 1.5 * args.cruise_altitude))
    ax3d.set_title("3D trajectory")
    ax3d.legend(loc="upper left", fontsize=8)

    ax_top = fig.add_subplot(1, 3, 2)
    ax_top.add_patch(plt.Circle((cx, cy), args.obstacle_radius, color="tab:red", alpha=0.25))
    ax_top.annotate(f"h={args.obstacle_height:.1f} m", (cx, cy), ha="center", fontsize=8)
    ax_top.add_patch(plt.Circle((gx, gy), args.goal_radius, color="tab:green", alpha=0.2))
    ax_top.plot(xs, ys, color="tab:blue")
    ax_top.plot(xs[0], ys[0], marker="o", color="tab:blue")
    ax_top.plot(xs[-1], ys[-1], marker="x", color="tab:blue")
    pad = 1.0
    ax_top.set_xlim(min(xs.min(), cx - args.obstacle_radius, gx - args.goal_radius) - pad,
                    max(xs.max(), cx + args.obstacle_radius, gx + args.goal_radius) + pad)
    ax_top.set_ylim(min(ys.min(), cy - args.obstacle_radius, gy - args.goal_radius) - pad,
                    max(ys.max(), cy + args.obstacle_radius, gy + args.goal_radius) + pad)
    ax_top.set_aspect("equal", adjustable="box")
    ax_top.grid(alpha=0.2)
    ax_top.set_xlabel("x [m]")
    ax_top.set_ylabel("y [m]")
    ax_top.set_title("Top-down view")

    ax_alt = fig.add_subplot(1, 3, 3)
    ax_alt.plot(np.arange(trace.shape[0]) * args.dt, zs, color="tab:blue")
    ax_alt.axhline(args.cruise_altitude, color="tab:gray", linestyle="--", label="cruise")
    ax_alt.axhline(args.landing_altitude, color="tab:olive", linestyle="--", label="landing")
    ax_alt.grid(alpha=0.2)
    ax_alt.set_xlabel("time [s]")
    ax_alt.set_ylabel("z [m]")
    ax_alt.set_title("Altitude profile")
    ax_alt.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    spec = build_spec(args)
    controls, dynamics_fn, x0, runtime_s = plan(args, spec)
    trace = rollout_trace(dynamics_fn, x0, controls, args.horizon)

    smoothed_robustness = float(
        spec.robustness(trace, approx_method=args.stl_approx_method, temperature=args.stl_temperature)
    )
    true_robustness = float(spec.robustness(trace, approx_method="true"))
    satisfied = bool(spec.eval(trace))

    print("Crazyflie reach-avoid-land (STL-SVPIO)")
    print(f"  horizon={args.horizon} dt={args.dt} particles={args.num_particles} "
          f"stein_steps={args.num_stein_steps} seed={args.seed}")
    print(f"  planning runtime: {runtime_s:.2f} s")
    print(f"  robustness (true): {true_robustness:.4f}")
    print(f"  robustness ({args.stl_approx_method}): {smoothed_robustness:.4f}")
    print(f"  satisfied: {satisfied}")

    if args.no_artifacts:
        return 0

    # The spec is evaluated on the full trace above; the plot and the exported
    # schedule stop at touchdown (the drone has landed - the planner's tail
    # past the dwell window is unconstrained by the spec and not flown).
    trim = landing_trim_index(
        np.asarray(trace),
        goal_center=np.asarray(args.goal_center),
        goal_radius=args.goal_radius,
        landing_altitude=args.landing_altitude,
        stay_steps=args.stay_steps,
    )
    mission_trace = np.asarray(trace)[:trim] if trim is not None else np.asarray(trace)

    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    schedule = export_hlc_schedule(
        mission_trace,
        dt=args.dt,
        goal_center=np.asarray(args.goal_center),
        goal_radius=args.goal_radius,
        cruise_altitude=args.cruise_altitude,
        waypoint_stride=args.waypoint_stride,
        min_goto_altitude=args.min_goto_altitude,
        takeoff_min_duration=args.takeoff_min_duration,
        land_duration=args.land_duration,
        meta={
            "dt": args.dt,
            "seed": args.seed,
            "start": [float(args.start_xy[0]), float(args.start_xy[1]), 0.0],
            "goal_center": [float(v) for v in args.goal_center],
            "goal_radius": args.goal_radius,
            "obstacle": {
                "center": [float(v) for v in args.obstacle_center],
                "radius": args.obstacle_radius,
                "height": args.obstacle_height,
            },
            "cruise_altitude": args.cruise_altitude,
            "landing_altitude": args.landing_altitude,
            "robustness": true_robustness,
            "satisfied": satisfied,
        },
    )
    schedule_path = args.artifact_dir / "crazyflie_reach_avoid_hlc_schedule.json"
    schedule_path.write_text(json.dumps(schedule, indent=2))
    print(f"  wrote {schedule_path}")

    results = {
        "task": "crazyflie_reach_avoid_land",
        "method": "stl_svpio",
        "seed": args.seed,
        "runtime_s": runtime_s,
        "true_robustness": true_robustness,
        "robustness": smoothed_robustness,
        "stl_approx_method": args.stl_approx_method,
        "stl_temperature": args.stl_temperature,
        "satisfied": satisfied,
        "landing_step": trim,
        "config": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in vars(args).items()
        },
    }
    results_path = args.artifact_dir / "crazyflie_reach_avoid_results.json"
    results_path.write_text(json.dumps(results, indent=2))
    print(f"  wrote {results_path}")

    plot_path = save_plot(mission_trace, args, args.artifact_dir / "crazyflie_reach_avoid_trajectory.png")
    if plot_path is not None:
        print(f"  wrote {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
