/* The controller of controller.h: the robot's state, the balance QP and the walk, step by step.
 *
 * Every function mirrors the Python one of FormaMech that ran in simulation (named above it), so
 * the two can be read side by side and give the same torques to rounding.
 *
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 PI-GINOT contributors
 */
#include "controller.h"

#include <float.h>
#include <math.h>
#include <string.h>

#include "robot_data.h"

#ifdef __FAST_MATH__
#error "Build without -ffast-math: the solver works with infinite bounds and checks for NaN."
#endif

#define N FMC_N
#define P FMC_POINTS
#define NX FMC_UNKNOWNS
#define NR FMC_ROWS
#define NW FMC_STEPS

static const double TWO_PI = 6.283185307179586;
static const double GRAVITY = 9.80665;      /* m/s^2, downwards */
static const double CONTACT_GAP = 2.0e-3;   /* a point higher than this carries nothing, m */
static const double TOUCH = 5.0e-4;         /* a point at most this high touches the floor, m */
static const double LANDING_PRESS = 5.0e-4; /* how far into the floor a landing sole aims, m */
static const double DCM_GAIN = 2.0;         /* ZMP feedback on the capture point */
static const double SUPPORT_MARGIN = 5.0e-3; /* how far inside the soles the ZMP stays, m */
static const double FRICTION_SPEED = 0.02;  /* all of a joint's friction is overcome from here on */
static const double INTENT_TIME = 0.05;     /* s over which the intended joint speed is summed */

/* The solver's settings (piginot.robotics.dense_qp). */
static const double PENALTY = 1.0e3;
static const double PENALTY_STEP = 10.0;
static const int PENALTY_STEPS = 4;
static const double CLOSING = 0.1;
static const double SIGMA = 1.0e-12;
static const double EPS_ABS = 1.0e-6;
static const double EPS_REL = 1.0e-9;

static double clamp(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* Not isfinite: some compilers' macro for it converts to float and warns about that. */
static int is_finite(double v) { return fabs(v) <= DBL_MAX; }

static double largest(const double *v, int n) {
    double most = 0.0;
    for (int i = 0; i < n; ++i) most = fmax(most, fabs(v[i]));
    return most;
}

static double dot(const double *a, const double *b, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

static void cross(const double a[3], const double b[3], double out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static void turn(const double r[3][3], const double v[3], double out[3]) {
    for (int i = 0; i < 3; ++i) out[i] = r[i][0] * v[0] + r[i][1] * v[1] + r[i][2] * v[2];
}

static void product(const double a[3][3], const double b[3][3], double out[3][3]) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
}

/* ---- The robot's state (piginot.robotics.tree_state) ------------------------------------- */

/* A rigid body's inertia about the common origin, world axes: mass, mass times centre, inertia. */
typedef struct {
    double mass;
    double first[3];
    double second[3][3];
} inertia;

/* Momentum (or force) of the body moving with v: [angular; linear]. */
static void apply_inertia(const inertia *body, const double v[6], double out[6]) {
    double a[3], b[3];
    turn(body->second, v, a);
    cross(body->first, v + 3, b);
    for (int i = 0; i < 3; ++i) out[i] = a[i] + b[i];
    cross(v, body->first, a);
    for (int i = 0; i < 3; ++i) out[3 + i] = body->mass * v[3 + i] + a[i];
}

/* Rotation and position of every body; a parent always comes before its children. */
static void find_poses(fmc_controller *c, const double q[N]) {
    static const double identity[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    static const double nowhere[3] = {0, 0, 0};
    for (int k = 0; k < N; ++k) {
        const int up = fmc_parent[k];
        const double(*above)[3] = up < 0 ? identity : (const double(*)[3])c->rotation[up];
        const double *from = up < 0 ? nowhere : c->position[up];
        const double *axis = fmc_joint_axis[k];
        double fixed[3][3], move[3];
        product(above, fmc_joint_rotation[k], fixed);
        turn(above, fmc_joint_position[k], move);
        for (int i = 0; i < 3; ++i) c->position[k][i] = from[i] + move[i];
        if (fmc_joint_slides[k]) {
            turn((const double(*)[3])fixed, axis, move);
            for (int i = 0; i < 3; ++i) c->position[k][i] += q[k] * move[i];
            memcpy(c->rotation[k], fixed, sizeof fixed);
        } else {
            /* Rodrigues: 1 + sin K + (1 - cos) K^2 for the unit axis. */
            const double s = sin(q[k]), v = 1.0 - cos(q[k]);
            const double x = axis[0], y = axis[1], z = axis[2];
            const double r[3][3] = {
                {1.0 - v * (y * y + z * z), v * x * y - s * z, v * x * z + s * y},
                {v * x * y + s * z, 1.0 - v * (x * x + z * z), v * y * z - s * x},
                {v * x * z - s * y, v * y * z + s * x, 1.0 - v * (x * x + y * y)}};
            product((const double(*)[3])fixed, r, c->rotation[k]);
        }
    }
}

#if FMC_PART_NODES > 0
/* ---- The part mounted on the robot (piginot.robotics.part_bound) --------------------------- */

#define PN FMC_PART_NODES
#define PLANES FMC_PART_PLANES
#define SLACK (N + 3 * P) /* the unknown that says how far over its limit the part goes */
#define PART_ROW (N + 5 * P)

/* The largest length of a node's five numbers: the part's stress as a share of its limit. */
static double most_loaded(const double stress[5 * PN]) {
    double most = 0.0;
    for (int k = 0; k < PN; ++k) most = fmax(most, dot(stress + 5 * k, stress + 5 * k, 5));
    return sqrt(most);
}

/* The stress in the part at rest and at accelerations of zero, and how the part moves with each
 * joint. arm, velocity and drift are its body's: from the common point, and about it. */
static void load_part(fmc_controller *c, const double arm[3], const double velocity[6],
                      const double drift[6]) {
    const double(*r)[3] = (const double(*)[3])c->rotation[FMC_PART_BODY];
    const double down[3] = {0.0, 0.0, -GRAVITY};
    double axes[3][3], place[3], a[3], b[3], speed[3], force[3];
    double w[3], e[3], loads[12] = {0.0}, weight[3];
    product(r, fmc_part_rotation, axes);
    turn(r, fmc_part_position, place);
    for (int i = 0; i < 3; ++i) place[i] += arm[i];
    memset(c->part_slopes, 0, sizeof c->part_slopes);
    for (int k = FMC_PART_BODY; k >= 0; k = fmc_parent[k]) {
        const double *s = c->motion[k];
        cross(s, place, a);
        for (int i = 0; i < 3; ++i) a[i] += s[3 + i];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                c->part_slopes[i][k] += axes[j][i] * s[j];
                c->part_slopes[3 + i][k] += axes[j][i] * a[j];
            }
    }
    cross(velocity, place, speed);
    for (int i = 0; i < 3; ++i) speed[i] += velocity[3 + i];
    cross(drift, place, a);
    cross(velocity, speed, b);
    for (int i = 0; i < 3; ++i) force[i] = drift[3 + i] + a[i] + b[i] - down[i];
    for (int i = 0; i < 3; ++i) {
        w[i] = e[i] = weight[i] = 0.0;
        for (int j = 0; j < 3; ++j) {
            w[i] += axes[j][i] * velocity[j];
            e[i] += axes[j][i] * drift[j];
            loads[i] += axes[j][i] * force[j];
            weight[i] -= axes[j][i] * down[j];
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) loads[3 + 3 * i + j] = w[i] * w[j];
        loads[3 + 4 * i] -= dot(w, w, 3);
    }
    loads[4] -= e[2];
    loads[5] += e[1];
    loads[6] += e[2];
    loads[8] -= e[0];
    loads[9] -= e[1];
    loads[10] += e[0];
    for (int m = 0; m < 5 * PN; ++m) {
        c->part_base[m] = c->part_stress[m] = 0.0;
        for (int i = 0; i < 12; ++i) c->part_base[m] += loads[i] * fmc_part_load[i][m];
        for (int i = 0; i < 3; ++i) c->part_stress[m] += weight[i] * fmc_part_load[i][m];
    }
    c->part_rest = most_loaded(c->part_stress);
}

/* What a unit of the part's own acceleration adds: three angular directions, then three linear. */
static double part_per_motion(int way, int m) {
    if (way == 0) return fmc_part_load[10][m] - fmc_part_load[8][m];
    if (way == 1) return fmc_part_load[5][m] - fmc_part_load[9][m];
    if (way == 2) return fmc_part_load[6][m] - fmc_part_load[4][m];
    return fmc_part_load[way - 3][m];
}

/* The stress in the part for the accelerations of the last solution. */
static void stress_part(fmc_controller *c) {
    double moves[6];
    for (int i = 0; i < 6; ++i) moves[i] = dot(c->part_slopes[i], c->x, N);
    for (int m = 0; m < 5 * PN; ++m) {
        c->part_stress[m] = c->part_base[m];
        for (int i = 0; i < 6; ++i) c->part_stress[m] += moves[i] * part_per_motion(i, m);
    }
}

/* Rows from `first` on: planes that touch what the part may take at its most loaded nodes, in the
 * direction of the stress there. */
static void add_planes(fmc_controller *c, int first, double allowed) {
    int picked[PN] = {0};
    for (int count = 0; count < PLANES && count < PN; ++count) {
        int best = -1;
        double most = -1.0;
        for (int k = 0; k < PN; ++k) {
            const double *s = c->part_stress + 5 * k;
            /* Equal to a billionth counts as equal: the first of them. */
            const double size = rint(1.0e9 * sqrt(dot(s, s, 5)));
            if (!picked[k] && size > most) best = k, most = size;
        }
        if (best < 0) break;
        picked[best] = 1;
    }
    for (int k = 0, r = first; k < PN && r < first + PLANES; ++k) {
        const double *s = c->part_stress + 5 * k, size = sqrt(dot(s, s, 5));
        double lean[6] = {0.0};
        if (!picked[k]) continue;
        if (size > 0.0) {
            for (int i = 0; i < 6; ++i)
                for (int d = 0; d < 5; ++d) lean[i] += part_per_motion(i, 5 * k + d) * s[d] / size;
            for (int j = 0; j < N; ++j) {
                c->rows[r][j] = 0.0;
                for (int i = 0; i < 6; ++i) c->rows[r][j] += lean[i] * c->part_slopes[i][j];
            }
            c->upper[r] = allowed - dot(c->part_base + 5 * k, s, 5) / size;
        }
        ++r;
    }
}

/* Take the last step's planes out, so that their rows hold for anything. */
static void clear_planes(fmc_controller *c) {
    for (int r = PART_ROW; r < PART_ROW + 2 * PLANES; ++r) {
        memset(c->rows[r], 0, N * sizeof c->rows[r][0]);
        c->upper[r] = INFINITY;
    }
}
#endif

static void evaluate_robot(fmc_controller *c, const double q[N], const double qd[N]) {
    double arm[N][3], velocity[N][6], drift[N][6], force[N][6];
    inertia composite[N];
    double first[3] = {0, 0, 0}, total[3] = {0, 0, 0};
    find_poses(c, q);
    /* Everything is written about one point, the origin of the heaviest body, so the numbers stay
     * well scaled wherever the robot has walked to. */
    const double *origin = c->position[FMC_HEAVIEST_BODY];
    for (int k = 0; k < N; ++k) {
        const int up = fmc_parent[k];
        const double(*r)[3] = (const double(*)[3])c->rotation[k];
        double *s = c->motion[k];
        double axis[3], step[6], a[3], b[3];
        for (int i = 0; i < 3; ++i) arm[k][i] = c->position[k][i] - origin[i];
        turn(r, fmc_joint_axis[k], axis);
        if (fmc_joint_slides[k]) {
            for (int i = 0; i < 3; ++i) s[i] = 0.0, s[3 + i] = axis[i];
        } else {
            for (int i = 0; i < 3; ++i) s[i] = axis[i];
            cross(arm[k], axis, s + 3);
        }
        for (int i = 0; i < 6; ++i) {
            step[i] = s[i] * qd[k];
            velocity[k][i] = (up < 0 ? 0.0 : velocity[up][i]) + step[i];
        }
        /* The joint's own velocity turns with the body: v x (s qd). */
        cross(velocity[k], step, a);
        for (int i = 0; i < 3; ++i) drift[k][i] = (up < 0 ? 0.0 : drift[up][i]) + a[i];
        cross(velocity[k] + 3, step, a);
        cross(velocity[k], step + 3, b);
        for (int i = 0; i < 3; ++i)
            drift[k][3 + i] = (up < 0 ? 0.0 : drift[up][3 + i]) + a[i] + b[i];
        /* The body's own inertia, moved to the common point. */
        inertia *body = &composite[k];
        const double m = fmc_body_mass[k];
        double com[3], half[3][3];
        turn(r, fmc_body_com[k], com);
        for (int i = 0; i < 3; ++i) com[i] += arm[k][i];
        product(r, fmc_body_inertia[k], half);
        const double square = dot(com, com, 3);
        body->mass = m;
        for (int i = 0; i < 3; ++i) {
            body->first[i] = m * com[i];
            first[i] += body->first[i];
            for (int j = 0; j < 3; ++j)
                body->second[i][j] = dot(half[i], r[j], 3) - m * com[i] * com[j];
            body->second[i][i] += m * square;
        }
        /* The force that sustains the motion, less the weight. */
        double momentum[6], pull[6], weight[3];
        const double down[3] = {0.0, 0.0, -GRAVITY};
        apply_inertia(body, velocity[k], momentum);
        apply_inertia(body, drift[k], pull);
        cross(velocity[k], momentum, a);
        cross(velocity[k] + 3, momentum + 3, b);
        cross(body->first, down, weight);
        for (int i = 0; i < 3; ++i) force[k][i] = pull[i] + a[i] + b[i] - weight[i];
        cross(velocity[k], momentum + 3, a);
        for (int i = 0; i < 3; ++i) {
            total[i] += pull[3 + i] + a[i];
            force[k][3 + i] = pull[3 + i] + a[i] - m * down[i];
        }
    }
    /* From the hands and feet inwards: what each subtree weighs and takes, on the joints above. */
    memset(c->mass_matrix, 0, sizeof c->mass_matrix);
    for (int k = N - 1; k >= 0; --k) {
        const int up = fmc_parent[k];
        double momentum[6];
        apply_inertia(&composite[k], c->motion[k], momentum);
        for (int i = k; i >= 0; i = fmc_parent[i])
            c->mass_matrix[k][i] = c->mass_matrix[i][k] = dot(momentum, c->motion[i], 6);
        c->mass_matrix[k][k] += fmc_joint_armature[k];
        c->bias[k] = dot(force[k], c->motion[k], 6);
        for (int i = 0; i < 3; ++i) c->com_jacobian[i][k] = momentum[3 + i] / FMC_MASS_KG;
        if (up < 0) continue;
        for (int i = 0; i < 6; ++i) force[up][i] += force[k][i];
        composite[up].mass += composite[k].mass;
        for (int i = 0; i < 3; ++i) {
            composite[up].first[i] += composite[k].first[i];
            for (int j = 0; j < 3; ++j) composite[up].second[i][j] += composite[k].second[i][j];
        }
    }
    for (int i = 0; i < 3; ++i) {
        c->com[i] = first[i] / FMC_MASS_KG + origin[i];
        c->com_velocity[i] = dot(c->com_jacobian[i], qd, N);
        c->com_drift[i] = total[i] / FMC_MASS_KG;
    }
    memset(c->points_jacobian, 0, sizeof c->points_jacobian);
    for (int p = 0; p < P; ++p) {
        const int body = fmc_point_body[p];
        double local[3], a[3], b[3];
        turn((const double(*)[3])c->rotation[body], fmc_point_offset[p], local);
        for (int i = 0; i < 3; ++i) {
            local[i] += arm[body][i];
            c->points[p][i] = local[i] + origin[i];
        }
        for (int k = body; k >= 0; k = fmc_parent[k]) {
            cross(c->motion[k], local, a);
            for (int i = 0; i < 3; ++i)
                c->points_jacobian[3 * p + i][k] = c->motion[k][3 + i] + a[i];
        }
        double *speed = c->points_velocity + 3 * p;
        for (int i = 0; i < 3; ++i) speed[i] = dot(c->points_jacobian[3 * p + i], qd, N);
        cross(drift[body], local, a);
        cross(velocity[body], speed, b);
        for (int i = 0; i < 3; ++i) c->points_drift[3 * p + i] = drift[body][3 + i] + a[i] + b[i];
    }
#if FMC_PART_NODES > 0
    load_part(c, arm[FMC_PART_BODY], velocity[FMC_PART_BODY], drift[FMC_PART_BODY]);
#endif
}

/* ---- Linear equations -------------------------------------------------------------------- */

/* Factorise the n x n matrix a in place (rows are `stride` apart), with partial pivoting.
 * Returns 0 when it is singular or not finite. */
static int factorise(double *a, int stride, int n, int *pivot) {
    for (int k = 0; k < n; ++k) {
        int best = k;
        for (int i = k + 1; i < n; ++i)
            if (fabs(a[i * stride + k]) > fabs(a[best * stride + k])) best = i;
        pivot[k] = best;
        double *top = a + k * stride;
        if (best != k) {
            double *other = a + best * stride;
            for (int j = 0; j < n; ++j) {
                const double kept = top[j];
                top[j] = other[j];
                other[j] = kept;
            }
        }
        if (!(fabs(top[k]) > 0.0) || !is_finite(top[k])) return 0;
        for (int i = k + 1; i < n; ++i) {
            double *row = a + i * stride;
            const double share = row[k] /= top[k];
            if (share == 0.0) continue;
            for (int j = k + 1; j < n; ++j) row[j] -= share * top[j];
        }
    }
    return 1;
}

/* Solve a x = b for one right-hand side with the factors above; b becomes x. */
static void back_substitute(const double *a, int stride, int n, const int *pivot, double *b) {
    for (int k = 0; k < n; ++k) {
        const double kept = b[pivot[k]];
        b[pivot[k]] = b[k];
        b[k] = kept - dot(a + k * stride, b, k);
    }
    for (int k = n - 1; k >= 0; --k)
        b[k] = (b[k] - dot(a + k * stride + k + 1, b + k + 1, n - 1 - k)) / a[k * stride + k];
}

/* ---- The quadratic programme (piginot.robotics.dense_qp.solve_qp) -------------------------- */

/* Where each row stands for the multipliers y, and the pull of the rows that push. */
static void push_rows(fmc_controller *c) {
    memcpy(c->gradient, c->px, sizeof c->gradient);
    for (int j = 0; j < NX; ++j) c->gradient[j] += c->linear[j];
    for (int r = 0; r < NR; ++r) {
        c->at[r] = c->ax[r] + c->y[r] / c->rho[r];
        c->inside[r] = clamp(c->at[r], c->lower[r], c->upper[r]);
        c->push[r] = c->rho[r] * (c->at[r] - c->inside[r]);
        if (c->push[r] == 0.0) continue;
        for (int j = 0; j < NX; ++j) c->gradient[j] += c->rows[r][j] * c->push[r];
    }
}

static int same_rows_push(const fmc_controller *c) {
    for (int r = 0; r < NR; ++r)
        if ((c->at[r] != c->inside[r]) != c->pushing[r]) return 0;
    return 1;
}

/* The slope of the objective at step t along dx: linear between the bounds that rows meet. */
static double slope_at(const fmc_controller *c, double t, double slope, double curvature) {
    double sum = slope + t * curvature;
    for (int r = 0; r < NR; ++r) {
        const double w = c->at[r] + t * c->dax[r];
        sum += (w - clamp(w, c->lower[r], c->upper[r])) * c->rho[r] * c->dax[r];
    }
    return sum;
}

/* The step in (0, 1] at which that slope is zero (_line_search). */
static double line_search(fmc_controller *c, double slope, double curvature) {
    double *t = c->meets;
    int count = 1;
    t[0] = 0.0;
    for (int r = 0; r < NR; ++r) {
        if (c->dax[r] == 0.0) continue;
        const double bounds[2] = {c->lower[r], c->upper[r]};
        for (int side = 0; side < 2; ++side) {
            const double meets = (bounds[side] - c->at[r]) / c->dax[r];
            if (!(meets > 0.0 && meets < 1.0)) continue;
            int i = count++;
            for (; i > 1 && t[i - 1] > meets; --i) t[i] = t[i - 1];
            t[i] = meets;
        }
    }
    t[count++] = 1.0;
    double before = slope_at(c, t[0], slope, curvature);
    int k = 1;
    double here = slope_at(c, t[1], slope, curvature);
    while (here < 0.0 && k < count - 1) {
        before = here;
        here = slope_at(c, t[++k], slope, curvature);
    }
    const double rise = here - before;
    if (rise <= 0.0) return t[k];
    return t[k - 1] + clamp(-before / rise, 0.0, 1.0) * (t[k] - t[k - 1]);
}

/* min 0.5 x'Hx + linear'x with lower <= rows x <= upper, from the last solution's x and y, with at
 * most `budget` linear solves. Returns those it took, or -1 when the numbers broke down. */
static int solve_qp(fmc_controller *c, int budget, int *converged) {
    double trace = 0.0, before = INFINITY;
    int stepped = 0, boosts = 0, solves = 0;
    for (int j = 0; j < NX; ++j) trace += c->hessian[j][j];
    const double mean = fmax(trace / NX, 1.0e-300);
    const double most_linear = largest(c->linear, NX);
    for (int r = 0; r < NR; ++r) {
        const double length = dot(c->rows[r], c->rows[r], NX);
        c->rho[r] = PENALTY * mean / (length == 0.0 ? 1.0 : length);
        c->ax[r] = dot(c->rows[r], c->x, NX);
        c->pushing[r] = 0;
    }
    for (int j = 0; j < NX; ++j) c->px[j] = dot(c->hessian[j], c->x, NX);
    *converged = 0;
    for (;;) {
        push_rows(c);
        int same = stepped && same_rows_push(c);
        if (same) {
            /* The rows that push are those the last solve was made for: x is the minimiser for
             * this y, to rounding. */
            double pulled = 0.0, open = 0.0;
            for (int j = 0; j < NX; ++j)
                pulled = fmax(pulled, fabs(c->gradient[j] - c->px[j] - c->linear[j]));
            const double size = fmax(most_linear, fmax(largest(c->px, NX), pulled));
            if (largest(c->gradient, NX) <= EPS_ABS + EPS_REL * size) {
                for (int r = 0; r < NR; ++r) open = fmax(open, fabs(c->ax[r] - c->inside[r]));
                memcpy(c->y, c->push, sizeof c->y);
                if (open <= EPS_ABS + EPS_REL * largest(c->ax, NR)) {
                    *converged = 1;
                    break;
                }
                if (open > CLOSING * before && boosts < PENALTY_STEPS) {
                    for (int r = 0; r < NR; ++r) c->rho[r] *= PENALTY_STEP;
                    ++boosts;
                    same = 0;
                }
                before = open;
                push_rows(c);
                same = same && same_rows_push(c);
            }
        }
        if (solves == budget) break;
        ++solves;
        if (!same) {
            memcpy(c->newton, c->hessian, sizeof c->newton);
            for (int j = 0; j < NX; ++j) c->newton[j][j] += SIGMA * mean;
            for (int r = 0; r < NR; ++r) {
                c->pushing[r] = c->at[r] != c->inside[r];
                if (!c->pushing[r]) continue;
                const double *row = c->rows[r];
                for (int i = 0; i < NX; ++i) {
                    if (row[i] == 0.0) continue;
                    const double weight = c->rho[r] * row[i];
                    for (int j = 0; j < NX; ++j) c->newton[i][j] += weight * row[j];
                }
            }
            if (!factorise(&c->newton[0][0], NX, NX, c->pivot)) return -1;
            stepped = 1;
        }
        for (int j = 0; j < NX; ++j) c->dx[j] = -c->gradient[j];
        back_substitute(&c->newton[0][0], NX, NX, c->pivot, c->dx);
        for (int r = 0; r < NR; ++r) c->dax[r] = dot(c->rows[r], c->dx, NX);
        for (int j = 0; j < NX; ++j) c->dpx[j] = dot(c->hessian[j], c->dx, NX);
        const double slope = dot(c->dx, c->px, NX) + dot(c->dx, c->linear, NX);
        const double curvature = dot(c->dx, c->dpx, NX);
        double t = 1.0;
        if (slope_at(c, 1.0, slope, curvature) >
            CLOSING * fabs(slope_at(c, 0.0, slope, curvature)))
            t = line_search(c, slope, curvature);
        for (int j = 0; j < NX; ++j) {
            c->x[j] += t * c->dx[j];
            c->px[j] += t * c->dpx[j];
        }
        for (int r = 0; r < NR; ++r) c->ax[r] += t * c->dax[r];
    }
    return solves;
}

/* ---- The support under the feet (piginot.robotics.humanoid_balance and humanoid_walk) ------- */

static int before_in_order(const double a[2], const double b[2]) {
    return a[0] < b[0] || (a[0] == b[0] && a[1] < b[1]);
}

/* One side of the convex hull of sorted points, without its last point. */
static int hull_side(const double pts[P][2], int count, int backwards, double out[][2]) {
    int size = 0;
    for (int i = 0; i < count; ++i) {
        const double *at = pts[backwards ? count - 1 - i : i];
        while (size >= 2) {
            const double *o = out[size - 2], *a = out[size - 1];
            if ((a[0] - o[0]) * (at[1] - o[1]) - (a[1] - o[1]) * (at[0] - o[0]) > 0.0) break;
            --size;
        }
        out[size][0] = at[0];
        out[size++][1] = at[1];
    }
    return size - 1;
}

/* Counter-clockwise convex hull of the points marked in `use`; returns its number of corners. */
static int convex_hull(const double points[P][3], const int use[P], double hull[2 * P + 2][2]) {
    double pts[P][2];
    int count = 0;
    for (int p = 0; p < P; ++p) {
        if (!use[p]) continue;
        const double at[2] = {rint(points[p][0] * 1.0e9) / 1.0e9,
                              rint(points[p][1] * 1.0e9) / 1.0e9};
        int i = count;
        while (i > 0 && before_in_order(at, pts[i - 1])) --i;
        if (i > 0 && pts[i - 1][0] == at[0] && pts[i - 1][1] == at[1]) continue;
        memmove(pts + i + 1, pts + i, (size_t)(count - i) * sizeof pts[0]);
        pts[i][0] = at[0];
        pts[i][1] = at[1];
        ++count;
    }
    if (count < 3) {
        memcpy(hull, pts, (size_t)count * sizeof pts[0]);
        return count;
    }
    const int lower = hull_side((const double(*)[2])pts, count, 0, hull);
    return lower + hull_side((const double(*)[2])pts, count, 1, hull + lower);
}

/* The nearest point to `at` on the edge from a to b. */
static void nearest_on_edge(const double a[2], const double b[2], const double at[2],
                            double out[2]) {
    const double e[2] = {b[0] - a[0], b[1] - a[1]};
    const double square = e[0] * e[0] + e[1] * e[1];
    double u = 0.0;
    if (square > 0.0)
        u = clamp(((at[0] - a[0]) * e[0] + (at[1] - a[1]) * e[1]) / square, 0.0, 1.0);
    out[0] = a[0] + u * e[0];
    out[1] = a[1] + u * e[1];
}

/* `point` moved onto the support shrunk by the margin; returns how far it was outside of that. */
static double clamp_to_support(const double points[P][3], const int use[P], double point[2]) {
    double hull[2 * P + 2][2], near[2], best[2] = {0, 0}, centre[2] = {0, 0};
    const int count = convex_hull(points, use, hull);
    double inside = INFINITY, distance = INFINITY;
    if (count < 3) {
        nearest_on_edge(hull[0], hull[count - 1], point, near);
        inside = -hypot(point[0] - near[0], point[1] - near[1]);
    } else {
        for (int i = 0; i < count; ++i) {
            /* Counter-clockwise: the inside is to the left of each edge. */
            const double *a = hull[i], *b = hull[(i + 1) % count];
            const double e[2] = {b[0] - a[0], b[1] - a[1]};
            const double area = e[0] * (point[1] - a[1]) - e[1] * (point[0] - a[0]);
            inside = fmin(inside, area / hypot(e[0], e[1]));
        }
    }
    if (inside >= SUPPORT_MARGIN) return 0.0;
    for (int i = 0; i < count; ++i) {
        nearest_on_edge(hull[i], hull[(i + 1) % count], point, near);
        const double d = hypot(point[0] - near[0], point[1] - near[1]);
        if (d < distance) {
            distance = d;
            best[0] = near[0];
            best[1] = near[1];
        }
        centre[0] += hull[i][0] / count;
        centre[1] += hull[i][1] / count;
    }
    const double inwards[2] = {centre[0] - best[0], centre[1] - best[1]};
    const double length = hypot(inwards[0], inwards[1]);
    const double share = length > 0.0 ? fmin(SUPPORT_MARGIN, length) / length : 0.0;
    point[0] = best[0] + share * inwards[0];
    point[1] = best[1] + share * inwards[1];
    return SUPPORT_MARGIN - inside;
}

/* ---- What the feet and the centre of mass should do ---------------------------------------- */

/* A quintic smooth step over the fraction [from, to] of a swing of `period` s, with its rates. */
static void window(double at, double period, double from, double to, double out[3]) {
    const double length = (to - from) * period;
    const double x = clamp((at - from) / (to - from), 0.0, 1.0);
    const double x2 = x * x, x3 = x2 * x;
    out[0] = 10.0 * x3 - 15.0 * x3 * x + 6.0 * x3 * x2;
    out[1] = (30.0 * x2 - 60.0 * x3 + 30.0 * x3 * x) / length;
    out[2] = (60.0 * x - 180.0 * x2 + 120.0 * x3) / (length * length);
}

/* The planned centre of mass at time t, x and y: position, velocity, acceleration (com_at). */
static void planned_com(double t, double x[2], double v[2], double a[2]) {
    const double last = FMC_PLAN_SAMPLES - 1;
    const int k = (int)fmin(floor(fmax(t, 0.0) / FMC_PLAN_DT_S), last);
    const double s = clamp(t - k * FMC_PLAN_DT_S, 0.0, FMC_PLAN_DT_S);
    for (int i = 0; i < 2; ++i) {
        const double *at = fmc_plan[k] + 4 * i; /* position, velocity, acceleration, jerk */
        x[i] = at[0] + at[1] * s + at[2] * s * s / 2.0 + at[3] * s * s * s / 6.0;
        v[i] = at[1] + at[2] * s + at[3] * s * s / 2.0;
        a[i] = at[2] + at[3] * s;
    }
}

/* The ZMP that steers the measured capture point back onto the plan, kept on the soles in `use`,
 * as the CoM acceleration it gives; returns how far the wanted ZMP was outside the soles. */
static double steer(const fmc_controller *c, const double x[2], const double v[2],
                    const double a[2], const int use[P], double acceleration[2]) {
    const double omega = FMC_OMEGA_1_S, omega2 = omega * omega;
    double zmp[2];
    for (int i = 0; i < 2; ++i) {
        const double off = (c->com[i] + c->com_velocity[i] / omega) - (x[i] + v[i] / omega);
        zmp[i] = x[i] - a[i] / omega2 + DCM_GAIN * off;
    }
    const double outside = clamp_to_support((const double(*)[3])c->points, use, zmp);
    for (int i = 0; i < 2; ++i) acceleration[i] = omega2 * (c->com[i] - zmp[i]);
    return outside;
}

/* The sole points on the floor, without those of the foot `lifted` (-1: neither foot). */
static void on_soles(const fmc_controller *c, int lifted, int use[P]) {
    int any = 0;
    for (int p = 0; p < P; ++p) {
        use[p] = fmc_point_foot[p] != lifted && c->points[p][2] <= TOUCH;
        any |= use[p];
    }
    for (int p = 0; !any && p < P; ++p) use[p] = fmc_point_foot[p] != lifted;
}

static int points_below(const fmc_controller *c, int foot, double height) {
    int count = 0;
    for (int p = 0; p < P; ++p) count += fmc_point_foot[p] == foot && c->points[p][2] <= height;
    return count;
}

static void middle(const double points[P][3], double out[3]) {
    for (int i = 0; i < 3; ++i) {
        out[i] = 0.0;
        for (int p = 0; p < P; ++p) out[i] += points[p][i] / P;
    }
}

/* The task of a point or of the CoM: a PD toward its reference, less what the motion does. */
static double toward(double accel, double kp, double dx, double kd, double dv, double drift) {
    return accel + kp * dx + kd * dv - (FMC_VELOCITY_TERMS ? drift : 0.0);
}

static void hold_points(fmc_controller *c) {
    for (int p = 0; p < P; ++p) {
        c->support[p] = 1;
        c->force_cap[p] = 1.0;
        for (int i = 0; i < 3; ++i) {
            const int k = 3 * p + i;
            c->points_pull[k] = toward(0.0, FMC_FEET_KP, c->footholds[p][i] - c->points[p][i],
                                       FMC_FEET_KD, -c->points_velocity[k], c->points_drift[k]);
        }
    }
}

/* The CoM follows an acceleration in x and y and stays at its height. */
static void pull_com(fmc_controller *c, const double acceleration[2]) {
    for (int i = 0; i < 2; ++i)
        c->com_pull[i] = toward(acceleration[i], 0.0, 0.0, 0.0, 0.0, c->com_drift[i]);
    c->com_pull[2] = toward(0.0, FMC_COM_KP, FMC_COM_HEIGHT_M - c->com[2], FMC_COM_KD,
                            -c->com_velocity[2], c->com_drift[2]);
}

/* Standing without a plan (BalanceController._stand): the CoM over the middle of the feet. */
static void stand(fmc_controller *c) {
    hold_points(c);
    for (int i = 0; i < 2; ++i)
        c->com_pull[i] = toward(0.0, FMC_COM_KP, c->stand_com[i] - c->com[i], FMC_COM_KD,
                                -c->com_velocity[i], c->com_drift[i]);
    c->com_pull[2] = toward(0.0, FMC_COM_KP, FMC_COM_HEIGHT_M - c->com[2], FMC_COM_KD,
                            -c->com_velocity[2], c->com_drift[2]);
}

/* Before a lift-off: may the foot leave the floor? If not, the walk ends here, standing. */
static void check_gate(fmc_controller *c, double t, int w, fmc_command *out) {
    double x[2], v[2], a[2], acceleration[2], centre[3];
    int use[P];
    planned_com(t, x, v, a);
    on_soles(c, fmc_step_foot[w], use);
    if (steer(c, x, v, a, use, acceleration) > FMC_GATE_M)
        out->stop = FMC_STOP_BALANCE;
    else if (points_below(c, 1 - fmc_step_foot[w], CONTACT_GAP) < 3)
        out->stop = FMC_STOP_STANCE_FOOT;
    if (out->stop == FMC_STOP_NONE) {
        c->passed[w] = 1;
        return;
    }
    c->stopped = (int)out->stop;
    memcpy(c->footholds, c->points, sizeof c->footholds);
    middle((const double(*)[3])c->points, centre);
    memcpy(c->stand_com, centre, sizeof c->stand_com);
}

/* Plant a swinging foot once its sole meets the floor, or at its planned touch-down. */
static void touch_down(fmc_controller *c, double t) {
    for (int w = 0; w < NW; ++w) {
        if (!c->passed[w] || c->landed[w] || t < fmc_step_liftoff[w]) continue;
        const double at =
            (t - fmc_step_liftoff[w]) / (fmc_step_touchdown[w] - fmc_step_liftoff[w]);
        const int met = at >= 0.6 && points_below(c, fmc_step_foot[w], TOUCH) >= 2;
        if (t < fmc_step_touchdown[w] - 1.0e-9 && !met) continue;
        c->landed[w] = 1;
        c->landed_at[w] = t;
        ++c->landed_count;
        for (int p = 0; p < P; ++p)
            for (int i = 0; i < 2 && fmc_point_foot[p] == fmc_step_foot[w]; ++i)
                c->footholds[p][i] = c->points[p][i];
    }
}

/* The walk's targets at time t (WalkTracker.reference). */
static void walk(fmc_controller *c, double t, fmc_command *out) {
    double x[2], v[2], a[2], acceleration[2];
    int use[P], swinging = -1;
    if (!c->stopped) {
        for (int w = 0; w < NW; ++w)
            if (fmc_step_liftoff[w] <= t && t < fmc_step_touchdown[w]) swinging = w;
        if (swinging >= 0 && !c->passed[swinging]) check_gate(c, t, swinging, out);
        touch_down(c, t);
    }
    if (swinging >= 0 && (c->stopped || c->landed[swinging])) swinging = -1;
    hold_points(c);
    if (c->stopped) {
        const double still[2] = {0.0, 0.0};
        for (int p = 0; p < P; ++p) use[p] = 1;
        steer(c, c->stand_com, still, still, use, acceleration);
        pull_com(c, acceleration);
        return;
    }
    const int foot = swinging < 0 ? -1 : fmc_step_foot[swinging];
    out->swing_foot = foot;
    planned_com(t, x, v, a);
    on_soles(c, foot, use);
    steer(c, x, v, a, use, acceleration);
    pull_com(c, acceleration);
    for (int w = 0; w < NW; ++w) {
        /* Unload a foot over the double support before it lifts, load it over the one after it
         * lands, the way the planned ZMP moves between the soles. */
        double ramp;
        if (fmc_step_liftoff[w] - FMC_DOUBLE_SUPPORT_S <= t && t < fmc_step_liftoff[w])
            ramp = (fmc_step_liftoff[w] - t) / FMC_DOUBLE_SUPPORT_S;
        else if (c->landed[w] && c->landed_at[w] <= t && t < c->landed_at[w] + FMC_DOUBLE_SUPPORT_S)
            ramp = (t - c->landed_at[w]) / FMC_DOUBLE_SUPPORT_S;
        else
            continue;
        for (int p = 0; p < P; ++p) {
            if (fmc_point_foot[p] != fmc_step_foot[w]) continue;
            c->force_cap[p] = fmin(c->force_cap[p], fmax(ramp, 0.02));
            /* A point of a landed sole that has not reached the floor cannot push on it. */
            if (c->landed[w] && c->points[p][2] > TOUCH) c->support[p] = 0;
        }
    }
    if (swinging < 0) return;
    double along[3], up[3], down[3], press[3];
    const double period = fmc_step_touchdown[swinging] - fmc_step_liftoff[swinging];
    const double at = clamp((t - fmc_step_liftoff[swinging]) / period, 0.0, 1.0);
    window(at, period, 0.1, 0.8, along); /* forward only once it is clear of the floor */
    window(at, period, 0.0, 0.35, up);
    window(at, period, 0.6, 1.0, down);
    window(at, period, 0.9, 1.0, press);
    for (int p = 0; p < P; ++p) {
        if (fmc_point_foot[p] != foot) continue;
        c->support[p] = 0;
        for (int i = 0; i < 3; ++i) {
            const int k = 3 * p + i;
            double want[3]; /* position, velocity, acceleration */
            for (int d = 0; d < 3; ++d)
                want[d] = i < 2 ? along[d] * fmc_step_displacement[swinging][i]
                                : FMC_SWING_HEIGHT_M * (up[d] - down[d]) - LANDING_PRESS * press[d];
            c->points_pull[k] = toward(want[2], FMC_FEET_KP,
                                       c->footholds[p][i] + want[0] - c->points[p][i], FMC_FEET_KD,
                                       want[1] - c->points_velocity[k], c->points_drift[k]);
        }
    }
}

/* ---- The balance QP (piginot.robotics.humanoid_balance.BalanceController) ------------------- */

/* Add the weight on the floor forces that cancel out: no other task sees them (_internal_forces). */
static int add_internal_forces(fmc_controller *c, const int on_floor[P]) {
    double gram[6][6];
    int pivot[6], any = 0;
    memset(c->wrench, 0, sizeof c->wrench);
    for (int p = 0; p < P; ++p) {
        if (!on_floor[p]) continue;
        double arm[3];
        any = 1;
        /* Moments about the CoM over 0.1 m, which makes them comparable with the forces. */
        for (int i = 0; i < 3; ++i) {
            arm[i] = (c->points[p][i] - c->com[i]) / 0.1;
            c->wrench[i][3 * p + i] = 1.0;
        }
        c->wrench[3][3 * p + 1] = -arm[2];
        c->wrench[3][3 * p + 2] = arm[1];
        c->wrench[4][3 * p] = arm[2];
        c->wrench[4][3 * p + 2] = -arm[0];
        c->wrench[5][3 * p] = -arm[1];
        c->wrench[5][3 * p + 1] = arm[0];
    }
    if (!any) return 1;
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j)
            gram[i][j] = dot(c->wrench[i], c->wrench[j], 3 * P) + (i == j ? 1.0e-6 : 0.0);
    if (!factorise(&gram[0][0], 6, 6, pivot)) return 0;
    for (int k = 0; k < 3 * P; ++k) {
        double column[6];
        for (int i = 0; i < 6; ++i) column[i] = c->wrench[i][k];
        back_substitute(&gram[0][0], 6, 6, pivot, column);
        for (int i = 0; i < 6; ++i) c->balanced[i][k] = column[i];
    }
    const double weight = 2.0 * FMC_INTERNAL_FORCE_WEIGHT;
    for (int i = 0; i < 3 * P; ++i) {
        if (on_floor[i / 3]) c->hessian[N + i][N + i] += weight;
        for (int j = 0; j < 3 * P; ++j)
            for (int k = 0; k < 6; ++k)
                c->hessian[N + i][N + j] -= weight * c->wrench[k][i] * c->balanced[k][j];
    }
    return 1;
}

/* Set up this step's QP over the accelerations and the floor forces over FMC_FORCE_SCALE_N. */
static int build_problem(fmc_controller *c, const double q[N], const double qd[N],
                         const double h[N]) {
    int on_floor[P];
    memset(c->hessian, 0, sizeof c->hessian);
    for (int i = 0; i < N; ++i) {
        const double weight = i < 3 ? 0.0 : (i == 3 ? FMC_YAW_WEIGHT
                                                    : (i < 6 ? FMC_BASE_WEIGHT : FMC_POSTURE_WEIGHT));
        double want = 0.0;
        if (i >= 6)
            want = FMC_POSTURE_KP * (fmc_start_position[i] - q[i]) - FMC_POSTURE_KD * qd[i];
        else if (i >= 3)
            want = FMC_BASE_KP * ((i == 3 ? c->base_yaw : fmc_start_position[i]) - q[i]) -
                   FMC_BASE_KD * qd[i];
        double pull = weight * want;
        for (int j = 0; j < 3; ++j) pull += FMC_COM_WEIGHT * c->com_jacobian[j][i] * c->com_pull[j];
        for (int k = 0; k < 3 * P; ++k)
            pull += FMC_FEET_WEIGHT * c->points_jacobian[k][i] * c->points_pull[k];
        c->linear[i] = -2.0 * pull;
        c->hessian[i][i] = 2.0 * (weight + FMC_ACCEL_WEIGHT);
    }
    for (int j = 0; j < 3 * P + 3; ++j) {
        const double *row = j < 3 * P ? c->points_jacobian[j] : c->com_jacobian[j - 3 * P];
        const double weight = 2.0 * (j < 3 * P ? FMC_FEET_WEIGHT : FMC_COM_WEIGHT);
        for (int i = 0; i < N; ++i) {
            if (row[i] == 0.0) continue;
            for (int k = 0; k < N; ++k) c->hessian[i][k] += weight * row[i] * row[k];
        }
    }
    for (int k = 0; k < 3 * P; ++k) {
        c->hessian[N + k][N + k] = 2.0 * FMC_FORCE_WEIGHT;
        c->linear[N + k] = k % 3 == 2 ? -2.0 * FMC_FORCE_WEIGHT : 0.0;
    }
    /* The equations of motion: no motor on the base, each motor inside its effort limit. */
    for (int i = 0; i < N; ++i) {
        memcpy(c->rows[i], c->mass_matrix[i], sizeof c->mass_matrix[i]);
        for (int k = 0; k < 3 * P; ++k)
            c->rows[i][N + k] = -FMC_FORCE_SCALE_N * c->points_jacobian[k][i];
        c->lower[i] = -fmc_effort_limit[i] - h[i];
        c->upper[i] = fmc_effort_limit[i] - h[i];
    }
    for (int p = 0; p < P; ++p) {
        on_floor[p] = c->points[p][2] <= CONTACT_GAP && c->support[p];
        c->upper[N + 5 * p + 4] =
            on_floor[p] ? 3.0 * P * clamp(c->force_cap[p], 0.0, 1.0) : 0.0;
    }
#if FMC_PART_NODES > 0
    c->hessian[SLACK][SLACK] = FMC_PART_SLACK_CURVATURE;
    c->linear[SLACK] = FMC_PART_SLACK_PRICE;
    clear_planes(c);
#endif
    return FMC_INTERNAL_FORCE_WEIGHT > 0.0 ? add_internal_forces(c, on_floor) : 1;
}

/* Solve this step's QP. With a mounted part, the planes on its stress stand where the last solution
 * puts it; if the new one still loads the part more than that allowed, the step is solved once more
 * with planes there too. Returns the linear solves, or -1 when the numbers broke down. */
static int solve_step(fmc_controller *c, fmc_command *out) {
#if FMC_PART_NODES > 0
    int solves = 0;
    const double allowed = fmax(FMC_PART_HELD, (1.0 + FMC_PART_REST_ROOM) * c->part_rest);
    out->part_allowed = allowed;
    stress_part(c);
    for (int pass = 0; pass < 2; ++pass) {
        add_planes(c, PART_ROW + pass * PLANES, allowed);
        const int took = solve_qp(c, FMC_MAX_NEWTON_STEPS - solves, &out->solver_converged);
        if (took < 0) return -1;
        solves += took;
        stress_part(c);
        out->part_stress = most_loaded(c->part_stress);
        const double over = fmax(c->x[SLACK], 0.0);
        if (out->part_stress <= allowed + over + FMC_PART_SECOND_SOLVE || !out->solver_converged)
            break;
    }
    return solves;
#else
    return solve_qp(c, FMC_MAX_NEWTON_STEPS, &out->solver_converged);
#endif
}

/* The torque that overcomes a joint's known dry friction in the direction it is meant to move
 * (piginot.robotics.joint_friction.FrictionCompensator). */
static double friction_torque(const fmc_controller *c, int i) {
    return fmc_joint_friction[i] * clamp(c->intended[i] / FRICTION_SPEED, -1.0, 1.0);
}

static fmc_fault balance(fmc_controller *c, const double q[N], const double qd[N],
                         fmc_command *out) {
    double h[N];
    const double leak = exp(-FMC_DT_S / INTENT_TIME);
    if (c->step == 0) memcpy(c->intended, qd, sizeof c->intended);
    for (int i = 0; i < N; ++i)
        h[i] = c->bias[i] + fmc_joint_damping[i] * qd[i] + friction_torque(c, i);
    if (!build_problem(c, q, qd, h)) return FMC_FAULT_SOLVER;
    out->solver_steps = solve_step(c, out);
    if (out->solver_steps < 0) return FMC_FAULT_SOLVER;
    for (int j = 0; j < NX; ++j)
        if (!is_finite(c->x[j])) return FMC_FAULT_SOLVER;
    for (int i = 6; i < N; ++i) {
        const double limit = fmc_effort_limit[i];
        double torque = dot(c->mass_matrix[i], c->x, N) + h[i];
        for (int k = 0; k < 3 * P; ++k)
            torque -= c->points_jacobian[k][i] * FMC_FORCE_SCALE_N * c->x[N + k];
        torque = clamp(torque, -limit, limit);
        /* The drive damps toward the velocity planned for the end of the step; in a walk only
         * with the effort that the torque leaves free. */
        double change = FMC_DT_S * c->x[i];
        if (FMC_DRIVE_WITHIN_EFFORT) {
            const double reach = fmax(limit - fabs(torque), 0.0) / FMC_DRIVE_DAMPING;
            change = clamp(change, -reach, reach);
        }
        out->torque[i - 6] = torque;
        out->velocity[i - 6] = qd[i] + change;
    }
    for (int i = 0; i < N; ++i)
        c->intended[i] = leak * (c->intended[i] + FMC_DT_S * c->x[i]) + (1.0 - leak) * qd[i];
    return FMC_FAULT_NONE;
}

/* ---- One control step --------------------------------------------------------------------- */

/* Is the robot at rest where the plan starts, with both soles flat on the floor? */
static int at_start(const fmc_controller *c, const double q[N], const double qd[N]) {
    for (int i = 0; i < N; ++i) {
        const int slides = fmc_joint_slides[i];
        const double off = slides ? FMC_START_TOLERANCE_M : FMC_START_TOLERANCE_RAD;
        const double speed = slides ? FMC_START_SPEED_M_S : FMC_START_SPEED_RAD_S;
        if (fabs(q[i] - fmc_start_position[i]) > off || fabs(qd[i]) > speed) return 0;
    }
    for (int p = 0; p < P; ++p)
        if (fabs(c->points[p][2] - c->footholds[p][2]) > FMC_START_FLATNESS_M) return 0;
    return 1;
}

static void foot_rotation(const fmc_controller *c, int foot, double out[3][3]) {
    product((const double(*)[3])c->rotation[fmc_foot_body[foot]], fmc_foot_offset[foot], out);
}

/* How far the feet have turned from the start, on average. */
static double heading(const fmc_controller *c) {
    double turned = 0.0;
    for (int f = 0; f < FMC_FEET; ++f) {
        double r[3][3];
        foot_rotation(c, f, r);
        turned += remainder(atan2(r[1][0], r[0][0]) - c->foot_yaw[f], TWO_PI) / FMC_FEET;
    }
    return turned;
}

/* The robot may start anywhere on the floor and face any way, and an estimate may have its zero
 * at any height: the controller works in the frame of its plan, which this lays under the feet. */
static void find_frame(fmc_controller *c) {
    middle((const double(*)[3])c->points, c->frame_from);
    middle((const double(*)[3])c->footholds, c->frame_to);
    c->frame_turn = heading(c);
}

static void into_frame(const fmc_controller *c, const double q[N], const double qd[N],
                       double q_out[N], double qd_out[N]) {
    const double cosine = cos(c->frame_turn), sine = sin(c->frame_turn);
    const double x = q[0] - c->frame_from[0], y = q[1] - c->frame_from[1];
    memcpy(q_out, q, N * sizeof *q);
    memcpy(qd_out, qd, N * sizeof *qd);
    q_out[0] = c->frame_to[0] + cosine * x + sine * y;
    q_out[1] = c->frame_to[1] + cosine * y - sine * x;
    q_out[2] = q[2] - (c->frame_from[2] - c->frame_to[2]);
    q_out[3] = remainder(q[3] - c->frame_turn, TWO_PI);
    qd_out[0] = cosine * qd[0] + sine * qd[1];
    qd_out[1] = cosine * qd[1] - sine * qd[0];
}

/* The feet stay where they stand, with their soles flat on the floor. */
static void start(fmc_controller *c) {
    double centre[3];
    for (int p = 0; p < P; ++p)
        for (int i = 0; i < 2; ++i) c->footholds[p][i] = c->points[p][i];
    middle((const double(*)[3])c->points, centre);
    memcpy(c->stand_com, centre, sizeof c->stand_com);
    c->started = 1;
}

/* Has the robot fallen, or a foot on the floor slid away (FallLimits)? */
static fmc_fault check_fall(const fmc_controller *c, const double q[N], int swing_foot) {
    const double lean = cos(q[4]) * cos(q[5]);
    if (q[2] < FMC_MIN_HEIGHT_M) return FMC_FAULT_HEIGHT;
    if (lean < cos(FMC_MAX_TILT_RAD)) return FMC_FAULT_TILT;
    for (int f = 0; f < FMC_FEET && NW == 0; ++f) {
        double r[3][3];
        foot_rotation(c, f, r);
        if (dot(r[2], c->foot_up[f], 3) < cos(FMC_MAX_FOOT_TILT_RAD)) return FMC_FAULT_FOOT_TILT;
    }
    for (int p = 0; p < P; ++p) {
        const double moved[2] = {c->points[p][0] - c->footholds[p][0],
                                 c->points[p][1] - c->footholds[p][1]};
        if (fmc_point_foot[p] != swing_foot && hypot(moved[0], moved[1]) > FMC_MAX_SLIP_M)
            return FMC_FAULT_SLIP;
    }
    return FMC_FAULT_NONE;
}

static fmc_fault control(fmc_controller *c, const double q_in[N], const double qd_in[N],
                         fmc_command *out) {
    double q[N], qd[N];
    if (c->off) return (fmc_fault)c->off;
    for (int i = 0; i < N; ++i)
        if (!is_finite(q_in[i]) || !is_finite(qd_in[i])) return FMC_FAULT_INPUT;
    if (!c->started) {
        evaluate_robot(c, q_in, qd_in);
        find_frame(c);
    }
    into_frame(c, q_in, qd_in, q, qd);
    evaluate_robot(c, q, qd);
    if (!c->started) {
        if (!at_start(c, q, qd)) return FMC_FAULT_START;
        start(c);
    }
    c->base_yaw = fmc_start_position[3];
    if (NW == 0) {
        stand(c);
    } else {
        c->base_yaw += heading(c); /* so the base does not twist against the soles' friction */
        walk(c, (double)c->step * FMC_DT_S, out);
    }
    const fmc_fault fallen = check_fall(c, q, out->swing_foot);
    return fallen != FMC_FAULT_NONE ? fallen : balance(c, q, qd, out);
}

void fmc_init(fmc_controller *controller) {
    fmc_controller *c = controller;
    const double mu = FMC_FRICTION_MU / sqrt(2.0); /* the pyramid inside the friction cone */
    const double sides[5][3] = {{1, 0, -mu}, {1, 0, mu}, {0, 1, -mu}, {0, 1, mu}, {0, 0, 1}};
    const double still[N] = {0.0};
    memset(c, 0, sizeof *c);
    for (int p = 0; p < P; ++p)
        for (int s = 0; s < 5; ++s) {
            const int r = N + 5 * p + s;
            for (int i = 0; i < 3; ++i) c->rows[r][N + 3 * p + i] = sides[s][i];
            c->lower[r] = s == 0 || s == 2 ? -INFINITY : 0.0;
            c->upper[r] = s == 1 || s == 3 ? INFINITY : 0.0;
        }
#if FMC_PART_NODES > 0
    for (int k = 0; k <= 2 * PLANES; ++k) {
        const int r = PART_ROW + k;
        c->rows[r][SLACK] = k < 2 * PLANES ? -1.0 : 1.0; /* the last: the slack is not negative */
        c->lower[r] = k < 2 * PLANES ? -INFINITY : 0.0;
        c->upper[r] = INFINITY;
    }
#endif
    /* How the feet stand where the plan starts. */
    evaluate_robot(c, fmc_start_position, still);
    memcpy(c->footholds, c->points, sizeof c->footholds);
    for (int f = 0; f < FMC_FEET; ++f) {
        double r[3][3];
        foot_rotation(c, f, r);
        c->foot_yaw[f] = atan2(r[1][0], r[0][0]);
        memcpy(c->foot_up[f], r[2], sizeof c->foot_up[f]);
    }
}

fmc_mode fmc_step(fmc_controller *controller, const double q[FMC_N], const double qd[FMC_N],
                  fmc_command *command) {
    fmc_controller *c = controller;
    memset(command, 0, sizeof *command);
    command->swing_foot = -1;
    const fmc_fault fault = control(c, q, qd, command);
    for (int j = 0; j < FMC_JOINTS; ++j) {
        command->damping[j] = FMC_DRIVE_DAMPING;
        if (fault != FMC_FAULT_NONE) command->torque[j] = command->velocity[j] = 0.0;
    }
    if (fault != FMC_FAULT_NONE) command->swing_foot = -1;
    c->off = (int)fault;
    ++c->step;
    command->fault = fault;
    command->stop = (fmc_stop)c->stopped;
    command->steps_landed = c->landed_count;
    command->mode = fault != FMC_FAULT_NONE     ? FMC_OFF
                    : c->stopped                ? FMC_STOPPED
                    : command->swing_foot >= 0 ? FMC_STEPPING
                                               : FMC_STANDING;
    return command->mode;
}

void fmc_base_state(const double position[3], const double quaternion[4], const double velocity[3],
                    const double gyro[3], double q[FMC_N], double qd[FMC_N]) {
    const double w = quaternion[0], x = quaternion[1], y = quaternion[2], z = quaternion[3];
    const double yaw = atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z));
    const double pitch = asin(clamp(2.0 * (w * y - z * x), -1.0, 1.0));
    const double roll = atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y));
    const double spin = sin(roll) * gyro[1] + cos(roll) * gyro[2];
    for (int i = 0; i < 3; ++i) {
        q[i] = position[i];
        qd[i] = velocity[i];
    }
    q[3] = yaw;
    q[4] = pitch;
    q[5] = roll;
    qd[3] = spin / cos(pitch);
    qd[4] = cos(roll) * gyro[1] - sin(roll) * gyro[2];
    qd[5] = gyro[0] + spin * tan(pitch);
}
