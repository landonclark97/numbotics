import argparse
import os

import numpy as np

import numbotics.physics as phys
import numbotics.control as ctrl
from numbotics.robots import Arm


parser = argparse.ArgumentParser()
parser.add_argument('--vis', action='store_true')
parser.add_argument('--steps', type=int, default=None)
parser.add_argument('--controller', type=str, default='stable_pd',
                    choices=['pid', 'stable_pd', 'impedance', 'lqr', 'linear_mpc', 'nonlinear_mpc', 'nonlinear_mpc_ss', 'ilqr', 'clf_cbf'])
args = parser.parse_args()


# --- Load 2R inverted pendulum ---

world = phys.World(visualize=args.vis, grid=False)
world.gravity = np.array([0, 0, -9.81])

urdf_path = os.path.join(os.path.dirname(__file__), 'models', '2r_cart_pendulum.urdf')
chain = phys.GraphChain.from_urdf(urdf_path)

obstacle = phys.object.Cube(0, 0.5, static=True)
obstacle.pose = np.eye(4)
obstacle.position = np.array([-1.5, 0.0, 0.0])

chain.configuration = np.array([0.0, 0.3, -0.5])

if args.vis:
    world.add_trace('ee_trace', lambda: chain._links[-1].position, color=(1.0, 0.0, 0.0))

q_des = np.array([0.0, np.pi, 0.0])
qd_des = np.array([0.0, 0.0, 0.0])
n = chain.dof
dt = world.dt

print(f'Controller: {args.controller}')
print(f'DOF: {n}, dt: {dt}')


# --- Set up controller ---

if args.controller == 'pid':
    controller = ctrl.PID(
        kp=np.array([300.0, 200.0, 100.0]),
        kd=np.array([60.0, 50.0, 25.0]),
        ki=np.array([5.0, 0.5, 0.5]),
        integral_limit=50.0,
    )

elif args.controller == 'stable_pd':
    controller = ctrl.StablePD(
        kp=np.array([300.0, 200.0, 100.0]),
        kd=np.array([60.0, 50.0, 25.0]),
    )

elif args.controller == 'impedance':
    controller = ctrl.Impedance(
        M_d=np.diag([10.0, 5.0, 2.5]),
        D_d=np.diag([60.0, 50.0, 25.0]),
        K_d=np.diag([300.0, 200.0, 100.0]),
    )

elif args.controller == 'lqr':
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
    R_cost = np.diag([0.01, 0.01, 0.01])
    controller = ctrl.LQR(A, B, Q, R_cost)

elif args.controller == 'linear_mpc':
    M0 = chain.mass_matrix
    M0_inv = np.linalg.inv(M0)
    A_c = np.block([
        [np.zeros((n, n)), np.eye(n)],
        [np.zeros((n, n)), np.zeros((n, n))],
    ])
    B_c = np.block([
        [np.zeros((n, n))],
        [M0_inv],
    ])
    A_d = np.eye(2 * n) + A_c * dt
    B_d = B_c * dt
    controller = ctrl.LinearMPC(
        A_d, B_d,
        Q=np.diag([100.0, 200.0, 100.0, 10.0, 20.0, 10.0]),
        R=np.diag([0.01, 0.01, 0.01]),
        N=20,
        u_min=np.array([-200.0, -100.0, -100.0]),
        u_max=np.array([200.0, 100.0, 100.0]),
    )

elif args.controller == 'nonlinear_mpc' or args.controller == 'nonlinear_mpc_ss':
    import autograd.numpy as anp

    mpc_dt = 1.0 / 60.0
    grav = 9.81
    l1, l2 = 1.0, 1.0
    m_cart, m1, m2 = 5.0, 2.0, 2.0

    def pendulum_dynamics(x, u):
        xc, q1, q2, xcd, qd1, qd2 = x[0], x[1], x[2], x[3], x[4], x[5]
        s1 = anp.sin(q1)
        s2 = anp.sin(q2)
        s12 = anp.sin(q1 + q2)
        c2 = anp.cos(q2)
        c1 = anp.cos(q1)
        c12 = anp.cos(q1 + q2)

        M = anp.array([
            [m_cart + m1 + m2, (m1 + m2) * l1 * c1, m2 * l2 * c12],
            [(m1 + m2) * l1 * c1, (m1 + m2) * l1**2 + m2 * l2**2 + 2 * m2 * l1 * l2 * c2, m2 * l2**2 + m2 * l1 * l2 * c2],
            [m2 * l2 * c12, m2 * l2**2 + m2 * l1 * l2 * c2, m2 * l2**2],
        ])

        h = m2 * l1 * l2 * s2
        C = anp.array([
            [0, -(m1 + m2) * l1 * s1 * qd1, -m2 * l2 * s12 * qd2],
            [0, -h * qd2, -h * (qd1 + qd2)],
            [0, h * qd1, 0],
        ])

        G = anp.array([
            0,
            (m1 + m2) * grav * l1 * s1 + m2 * grav * l2 * s12,
            m2 * grav * l2 * s12,
        ])

        qd = anp.array([xcd, qd1, qd2])
        qdd = anp.linalg.solve(M, u - C @ qd - G)

        return anp.array([
            xc + xcd * mpc_dt,
            q1 + qd1 * mpc_dt,
            q2 + qd2 * mpc_dt,
            xcd + qdd[0] * mpc_dt,
            qd1 + qdd[1] * mpc_dt,
            qd2 + qdd[2] * mpc_dt,
        ])

    if args.controller == 'nonlinear_mpc':
        controller = ctrl.NonlinearMPC(
            f=pendulum_dynamics, n=2*n, m=n,
            Q=np.diag([100.0, 200.0, 100.0, 10.0, 20.0, 10.0]),
            R=np.diag([0.01, 0.01, 0.01]),
            N=20,
            u_min=np.array([-200.0, -100.0, -100.0]),
            u_max=np.array([200.0, 100.0, 100.0]),
        )
    else:
        controller = ctrl.NonlinearMPCSingleShoot(
            f=pendulum_dynamics, n=2*n, m=n,
            Q=np.diag([100.0, 200.0, 100.0, 10.0, 20.0, 10.0]),
            R=np.diag([0.01, 0.01, 0.01]),
            N=20,
            u_min=np.array([-200.0, -100.0, -100.0]),
            u_max=np.array([200.0, 100.0, 100.0]),
        )

elif args.controller == 'ilqr':
    ilqr_dt = 1.0 / 60.0
    grav = 9.81
    l1, l2 = 1.0, 1.0
    m_cart, m1, m2 = 5.0, 2.0, 2.0

    def ilqr_dynamics(x, u):
        xc, q1, q2, xcd, qd1, qd2 = x[0], x[1], x[2], x[3], x[4], x[5]
        s1, s2 = np.sin(q1), np.sin(q2)
        s12 = np.sin(q1 + q2)
        c1, c2 = np.cos(q1), np.cos(q2)
        c12 = np.cos(q1 + q2)

        M = np.array([
            [m_cart + m1 + m2, (m1 + m2) * l1 * c1, m2 * l2 * c12],
            [(m1 + m2) * l1 * c1, (m1 + m2) * l1**2 + m2 * l2**2 + 2 * m2 * l1 * l2 * c2, m2 * l2**2 + m2 * l1 * l2 * c2],
            [m2 * l2 * c12, m2 * l2**2 + m2 * l1 * l2 * c2, m2 * l2**2],
        ])

        h = m2 * l1 * l2 * s2
        C = np.array([
            [0, -(m1 + m2) * l1 * s1 * qd1, -m2 * l2 * s12 * qd2],
            [0, -h * qd2, -h * (qd1 + qd2)],
            [0, h * qd1, 0],
        ])

        G = np.array([
            0,
            (m1 + m2) * grav * l1 * s1 + m2 * grav * l2 * s12,
            m2 * grav * l2 * s12,
        ])

        qd = np.array([xcd, qd1, qd2])
        qdd = np.linalg.solve(M, u - C @ qd - G)

        return np.array([
            xc + xcd * ilqr_dt,
            q1 + qd1 * ilqr_dt,
            q2 + qd2 * ilqr_dt,
            xcd + qdd[0] * ilqr_dt,
            qd1 + qdd[1] * ilqr_dt,
            qd2 + qdd[2] * ilqr_dt,
        ])

    controller = ctrl.iLQR(
        f=ilqr_dynamics, n=2*n, m=n,
        Q=np.diag([100.0, 200.0, 100.0, 10.0, 20.0, 10.0]),
        R=np.diag([0.01, 0.01, 0.01]),
        N=20,
    )

elif args.controller == 'clf_cbf':
    arm = Arm(chain)
    safety_margin = 0.01
    swing_cart_offset = 2.5
    swing_blend_start = 2.0
    swing_blend_width = 0.6

    def f_affine(x):
        q, qd = x[:n], x[n:]
        M_inv = np.linalg.inv(np.array(chain._pyb_client.calculateMassMatrix(chain._pyb_id, q.tolist())))
        N_dyn = np.array(chain._pyb_client.calculateInverseDynamics(chain._pyb_id, q.tolist(), qd.tolist(), [0.0]*n))
        return np.concatenate([qd, -M_inv @ N_dyn])

    def g_affine(x):
        q = x[:n]
        M_inv = np.linalg.inv(np.array(chain._pyb_client.calculateMassMatrix(chain._pyb_id, q.tolist())))
        return np.block([[np.zeros((n, n))], [M_inv]])

    softmin_k = 10.0
    def collision_cbf(x):
        proximities = arm.distance_to(x[:n], obstacle)
        if len(proximities) == 0:
            return 5.0 - safety_margin
        d = np.array([p.distance for p in proximities])
        smooth_min = -np.log(np.sum(np.exp(-softmin_k * d))) / softmin_k
        return smooth_min - safety_margin

    qd_max_sq = 9.0**2
    def vel_cbf(x):
        return qd_max_sq - np.dot(x[n:], x[n:])
    def vel_cbf_gradient(x):
        return np.concatenate([np.zeros(n), -2.0 * x[n:]])

    u_lim = np.array([200.0, 100.0, 100.0])

    spd_nom = ctrl.StablePD(
        kp=np.array([250.0, 180.0, 90.0]),
        kd=np.array([55.0, 45.0, 22.0]),
    )

    def q_reference(x):
        blend = np.clip((x[1] - swing_blend_start) / swing_blend_width, 0.0, 1.0)
        q_ref = q_des.copy()
        q_ref[0] = swing_cart_offset * (1.0 - blend)
        return q_ref

    def u_nominal(x):
        q_ref = q_reference(x[:n])
        u = spd_nom.compute(
            q_error=q_ref - x[:n],
            qd_error=qd_des - x[n:],
            M=np.array(chain._pyb_client.calculateMassMatrix(chain._pyb_id, x[:n].tolist())),
            noninertial=np.array(chain._pyb_client.calculateInverseDynamics(chain._pyb_id, x[:n].tolist(), x[n:].tolist(), [0.0]*n)),
            damping_force=chain.joint_damping * x[n:],
            dt=dt,
        )
        return np.clip(u, -u_lim, u_lim)

    controller = ctrl.CLFCBF(
        f=f_affine, g=g_affine, n=2*n, m=n,
        cbfs=[vel_cbf],
        cbf_grads=[vel_cbf_gradient],
        cbf_relative_degrees=[1],
        cbf_gains=[[2.0]],
        cbf_relax=1e8,
        u_nom=u_nominal,
        u_min=-u_lim,
        u_max=u_lim,
    )


# --- Simulation loop ---

for step in range(args.steps if args.steps is not None else 1000000):

    world.step(sleep=args.vis)

    q_err = q_des - chain.configuration
    qd_err = qd_des - chain.velocity

    if args.controller == 'pid':
        u = controller.compute(q_err, dt)
        chain.effort = chain.inverse_dynamics(u)

    elif args.controller == 'stable_pd':
        chain.effort = controller.compute(
            q_error=q_err,
            qd_error=qd_err,
            M=chain.mass_matrix,
            noninertial=chain.noninertial_dynamics,
            damping_force=chain.joint_damping * chain.velocity,
            dt=dt,
        )

    elif args.controller == 'impedance':
        chain.effort = controller.compute(
            x_error=q_err,
            xd_error=qd_err,
            M=chain.mass_matrix,
            noninertial=chain.noninertial_dynamics,
        )

    elif args.controller == 'lqr':
        state = np.concatenate([chain.configuration, chain.velocity])
        ref = np.concatenate([q_des, qd_des])
        tau = controller.compute(state, reference=ref)
        chain.effort = tau + chain.noninertial_dynamics

    elif args.controller == 'linear_mpc':
        state = np.concatenate([chain.configuration, chain.velocity])
        ref = np.concatenate([q_des, qd_des])
        tau = controller.compute(state, reference=ref)
        chain.effort = tau + chain.noninertial_dynamics

    elif args.controller in ('nonlinear_mpc', 'nonlinear_mpc_ss', 'ilqr'):
        state = np.concatenate([chain.configuration, chain.velocity])
        ref = np.concatenate([q_des, qd_des])
        tau = controller.compute(state, reference=ref)
        chain.effort = tau

    elif args.controller == 'clf_cbf':
        state = np.concatenate([chain.configuration, chain.velocity])
        h = collision_cbf(state)
        tau = controller.compute(state)
        chain.effort = tau
        if step % 25 == 0:
            q_ref = q_reference(chain.configuration)
            print(f'[{step:>6}] q: {chain.configuration}, q_ref: {q_ref}, h: {h:.4f}, vel_margin: {vel_cbf(state):.4f}, effort: {chain.effort}')

    if step % 500 == 0 and args.controller != 'clf_cbf':
        print(f'[{step:>6}] q: {chain.configuration}, effort: {chain.effort}')
