/* The whole-body balance and walking controller of FormaMech, in C99.
 *
 * It takes the robot's state every FMC_DT_S seconds and gives each motor a torque. It is the
 * controller that control.humanoid_stand and control.humanoid_walk run in simulation, written with
 * the same method, for the robot and the gait in robot_config.h and robot_data.h.
 *
 * No heap, no files, no operating system calls, no other library than the C maths library. The
 * work of a step is bounded: the solver stops after FMC_MAX_NEWTON_STEPS linear solves.
 *
 *     static fmc_controller controller;
 *     static fmc_command command;
 *
 *     fmc_init(&controller);
 *     for (;;) {                                    every FMC_DT_S seconds
 *         ... fill q and qd from the encoders and the base estimate ...
 *         fmc_step(&controller, q, qd, &command);
 *         ... send torque, velocity and damping of every joint to its drive ...
 *     }
 *
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 PI-GINOT contributors
 */
#ifndef FORMAMECH_CONTROLLER_H
#define FORMAMECH_CONTROLLER_H

#include "robot_config.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Coordinates: the free base's six, then the joints in the order of fmc_joint_names.
 *
 *   q[0..2]   base link position in the world, m (z up, the floor is z = 0)
 *   q[3..5]   base link yaw, pitch, roll, rad: R = Rz(yaw) Ry(pitch) Rx(roll)
 *   q[6..]    joint positions, rad (m for a sliding joint)
 *
 * and qd their time derivatives. fmc_base_state fills the first six from a pose estimate. */
#define FMC_N (6 + FMC_JOINTS)

/* A part mounted on the robot (FMC_PART_NODES > 0) has its stress limit in the controller: rows for
 * its most loaded nodes, FMC_PART_PLANES in the first solve of a step and as many in the second,
 * and one more unknown, how far over the limit it goes. Without a part there is nothing of it. */
#define FMC_PART_PLANES 4
#if FMC_PART_NODES > 0
#define FMC_PART_ROWS (2 * FMC_PART_PLANES + 1)
#define FMC_PART_UNKNOWNS 1
#else
#define FMC_PART_ROWS 0
#define FMC_PART_UNKNOWNS 0
#endif
#define FMC_ROWS (FMC_N + 5 * FMC_POINTS + FMC_PART_ROWS)
#define FMC_UNKNOWNS (FMC_N + 3 * FMC_POINTS + FMC_PART_UNKNOWNS)

typedef enum {
    FMC_STANDING = 0, /* both feet carry the robot: before, between and after the steps */
    FMC_STEPPING = 1, /* one foot is in the air */
    FMC_STOPPED = 2,  /* the step gate kept a foot down: it stands where it is for good */
    FMC_OFF = 3       /* a fault: no torque, the drives only damp; stays until fmc_init */
} fmc_mode;

/* Why the step gate ended the walk. */
typedef enum {
    FMC_STOP_NONE = 0,
    FMC_STOP_BALANCE = 1,    /* the stance foot alone could not have kept the balance */
    FMC_STOP_STANCE_FOOT = 2 /* the stance foot was not flat on the floor */
} fmc_stop;

/* Why the controller switched itself off. */
typedef enum {
    FMC_FAULT_NONE = 0,
    FMC_FAULT_INPUT = 1,     /* a coordinate or a rate was not a finite number */
    FMC_FAULT_START = 2,     /* the first state was not at rest near fmc_start_position */
    FMC_FAULT_HEIGHT = 3,    /* the base dropped too low */
    FMC_FAULT_TILT = 4,      /* the base tilted too far */
    FMC_FAULT_FOOT_TILT = 5, /* a foot rolled onto its edge (standing only) */
    FMC_FAULT_SLIP = 6,      /* a foot on the floor slid too far */
    FMC_FAULT_SOLVER = 7     /* the torques could not be computed */
} fmc_fault;

/* What each joint's drive should do until the next step:
 *
 *   motor torque = torque + damping * (velocity - measured velocity)
 *
 * at the drive's own rate, which is a drive's usual law with a position gain of zero. */
typedef struct {
    double torque[FMC_JOINTS];   /* N m (N for a sliding joint) */
    double velocity[FMC_JOINTS]; /* rad/s (m/s) */
    double damping[FMC_JOINTS];  /* N m s/rad (N s/m) */
    fmc_mode mode;
    fmc_stop stop;
    fmc_fault fault;
    int swing_foot;       /* index of the foot in the air, -1 when there is none */
    int steps_landed;     /* steps finished so far */
    int solver_steps;     /* linear solves this step took */
    int solver_converged; /* 0 when it stopped at the limit and used its last answer */
    /* The part mounted on the robot, as shares of its stress limit (0 without one): the stress this
     * step's motion puts in it, and what the controller keeps that below. It is above only when the
     * robot could not keep its balance otherwise. */
    double part_stress;
    double part_allowed;
} fmc_command;

/* Everything the controller remembers and works in. Make it static: it is too large for most
 * stacks. Its fields are the controller's own. */
typedef struct {
    /* The robot at this step, world axes. */
    double rotation[FMC_N][3][3];
    double position[FMC_N][3];
    double motion[FMC_N][6];
    double mass_matrix[FMC_N][FMC_N];
    double bias[FMC_N];
    double points[FMC_POINTS][3];
    double points_velocity[3 * FMC_POINTS];
    double points_jacobian[3 * FMC_POINTS][FMC_N];
    double points_drift[3 * FMC_POINTS];
    double com[3];
    double com_velocity[3];
    double com_jacobian[3][FMC_N];
    double com_drift[3];
    /* What the feet should do. */
    long step;
    int started;
    int stopped;
    int off;
    int landed_count;
    int passed[FMC_STEP_SLOTS];
    int landed[FMC_STEP_SLOTS];
    double landed_at[FMC_STEP_SLOTS];
    double frame_from[3]; /* where the feet stood at the first step */
    double frame_to[3];   /* where the plan has them then */
    double frame_turn;
    double footholds[FMC_POINTS][3];
    double stand_com[2];
    double foot_yaw[FMC_FEET];
    double foot_up[FMC_FEET][3];
    double intended[FMC_N];
    double com_pull[3];
    double points_pull[3 * FMC_POINTS];
    double base_yaw;
    double force_cap[FMC_POINTS];
    int support[FMC_POINTS];
    /* The quadratic programme and its solver. */
    double hessian[FMC_UNKNOWNS][FMC_UNKNOWNS];
    double linear[FMC_UNKNOWNS];
    double rows[FMC_ROWS][FMC_UNKNOWNS];
    double lower[FMC_ROWS];
    double upper[FMC_ROWS];
    double x[FMC_UNKNOWNS];
    double y[FMC_ROWS];
    double newton[FMC_UNKNOWNS][FMC_UNKNOWNS];
    int pivot[FMC_UNKNOWNS];
    int pushing[FMC_ROWS];
    double rho[FMC_ROWS];
    double ax[FMC_ROWS];
    double px[FMC_UNKNOWNS];
    double at[FMC_ROWS];
    double inside[FMC_ROWS];
    double push[FMC_ROWS];
    double gradient[FMC_UNKNOWNS];
    double dx[FMC_UNKNOWNS];
    double dax[FMC_ROWS];
    double dpx[FMC_UNKNOWNS];
    double meets[2 * FMC_ROWS + 2];
    double wrench[6][3 * FMC_POINTS];
    double balanced[6][3 * FMC_POINTS];
#if FMC_PART_NODES > 0
    /* The mounted part: five numbers per node, whose length is the stress over the limit. */
    double part_base[5 * FMC_PART_NODES]; /* with the joints' accelerations at zero */
    double part_stress[5 * FMC_PART_NODES];
    double part_slopes[6][FMC_N]; /* its own acceleration for each joint's */
    double part_rest;             /* the stress in this pose at rest */
#endif
} fmc_controller;

/* Joint names in the order of q[6..] and of a command, and the feet in the order of swing_foot. */
extern const char *const fmc_joint_names[FMC_JOINTS];
extern const char *const fmc_foot_names[FMC_FEET];

/* The state the controller starts from: bring the robot's joints there, at rest and with both
 * soles flat on the floor, before the first step. Where on the floor it stands and which way it
 * faces does not matter: the controller works from where the feet are at the first step. */
extern const double fmc_start_position[FMC_N];

/* Forget everything: the next fmc_step is the first one of a new run. */
void fmc_init(fmc_controller *controller);

/* One control step. Call it every FMC_DT_S seconds, also after the walk: it goes on standing.
 * Returns command->mode. */
fmc_mode fmc_step(fmc_controller *controller, const double q[FMC_N], const double qd[FMC_N],
                  fmc_command *command);

/* The base's six coordinates and rates from what an estimator gives: the base link's position and
 * velocity in the world (m, m/s), its orientation as a unit quaternion (w, x, y, z; base to world)
 * and the gyro's angular velocity in the base link's own axes (rad/s). */
void fmc_base_state(const double position[3], const double quaternion[4], const double velocity[3],
                    const double gyro[3], double q[FMC_N], double qd[FMC_N]);

#ifdef __cplusplus
}
#endif

#endif
