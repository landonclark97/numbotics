import argparse
import contextlib
import os

import numpy as np

import numbotics.control as ctrl
import numbotics.physics as phys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vis", action="store_true")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--record-fps", type=int, default=None)
    args = parser.parse_args()

    world = phys.World(visualize=args.vis or args.record, grid=False)
    world.gravity = np.array([0.0, 0.0, -9.81])

    urdf_path = os.path.join(os.path.dirname(__file__), "models", "2r_cart_pendulum.urdf")
    chain = phys.GraphChain.from_urdf(urdf_path)
    q0 = np.array([0.0, 0.3, -0.5])
    qd0 = np.zeros(3)
    base_pose0 = np.eye(4)
    base_velocity0 = np.zeros(6)

    if (args.vis or args.record) and not args.no_trace:
        world.add_trace(
            "ee_trace",
            lambda: chain._links[-1].position,
            color=(1.0, 0.0, 0.0),
            linewidth=4.0,
        )

    n = chain.dof
    q_des = np.array([0.0, np.pi, 0.0])
    qd_des = np.zeros(n)
    ref = np.concatenate([q_des, qd_des])

    def reset_chain():
        chain.base_pose = base_pose0
        chain.base_velocity = base_velocity0
        chain.configuration = q0
        chain.velocity = qd0
        chain.effort = np.zeros(n)
        for trace in world._traces.values():
            trace["buffer"].clear()
        world.update_visualizer()

    reset_chain()
    M0 = chain.mass_matrix
    A = np.block([
        [np.zeros((n, n)), np.eye(n)],
        [np.zeros((n, n)), np.zeros((n, n))],
    ])
    B = np.block([
        [np.zeros((n, n))],
        [np.linalg.inv(M0)],
    ])
    Q = np.diag([100.0, 200.0, 100.0, 10.0, 20.0, 10.0])
    R = np.diag([0.01, 0.01, 0.01])
    lqr = ctrl.LQR(A, B, Q, R)

    A_d = np.eye(2 * n) + A * world.dt
    B_d = B * world.dt
    mpc = ctrl.LinearMPC(
        A_d,
        B_d,
        Q=Q,
        R=R,
        N=20,
        u_min=np.array([-200.0, -100.0, -100.0]),
        u_max=np.array([200.0, 100.0, 100.0]),
    )

    print(f"LQR/MPC cart-pole upright demo: DOF={n}, world dt={world.dt}")
    print(f"initial q={chain.configuration}, target q={q_des}")

    def run_controller(name, controller, play, keep_alive):
        reset_chain()
        print(f"\nRunning {name}")

        recording = (
            world.recording(
                fps=args.record_fps,
                play=play,
                keep_alive=keep_alive,
            )
            if args.record
            else contextlib.nullcontext()
        )
        with recording:
            for step in range(args.steps):
                world.step(sleep=args.vis)

                state = np.concatenate([chain.configuration, chain.velocity])
                tau = controller.compute(state, reference=ref)
                chain.effort = tau + chain.noninertial_dynamics

                if step % 100 == 0:
                    q_error = q_des - chain.configuration
                    print(f"[{name} {step:>5}] q={chain.configuration}, q_error={q_error}, effort={chain.effort}")

        print(f"{name} final q={chain.configuration}, final qd={chain.velocity}")

    if args.record:
        run_controller("lqr", lqr, play=False, keep_alive=False)
        run_controller("mpc", mpc, play=True, keep_alive=True)
        print("recorded MeshCat animation: mpc")
    else:
        run_controller("lqr", lqr, play=False, keep_alive=False)

    if args.vis and not args.record:
        try:
            input("Press Enter to close MeshCat...")
        except EOFError:
            pass


if __name__ == "__main__":
    main()
