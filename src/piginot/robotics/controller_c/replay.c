/* Runs the controller on a recorded run and compares its commands with the recorded ones.
 *
 *     replay recording.bin
 *
 * The recording is the simulated run that this controller was exported from: 64-bit
 * little-endian floating-point numbers, for every control step q[FMC_N], qd[FMC_N], then the
 * torque and the velocity command of every joint. Run it on the robot's own computer: it says
 * whether the build there gives the same commands, and how long a step takes. Returns 0 when it
 * does.
 *
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 PI-GINOT contributors
 */
#include <math.h>
#include <stdio.h>
#include <time.h>

#include "controller.h"

#define WIDTH (2 * FMC_N + 2 * FMC_JOINTS)

/* How far a command may be from the recorded one: N m and rad/s. Compilers and processors round
 * differently, and the solver stops within its own tolerance. */
static const double TOLERANCE = 1.0e-4;

static fmc_controller controller;
static fmc_command command;

int main(int argc, char **argv) {
    static double row[WIDTH];
    double torque_gap = 0.0, velocity_gap = 0.0, total = 0.0, longest = 0.0;
    long steps = 0;
    int most_solves = 0;
    FILE *file = argc == 2 ? fopen(argv[1], "rb") : NULL;
    if (file == NULL) {
        fprintf(stderr, "usage: replay recording.bin\n");
        return 2;
    }
    fmc_init(&controller);
    while (fread(row, sizeof row[0], WIDTH, file) == WIDTH) {
        const clock_t began = clock();
        fmc_step(&controller, row, row + FMC_N, &command);
        const double took = (double)(clock() - began) / CLOCKS_PER_SEC;
        total += took;
        longest = fmax(longest, took);
        ++steps;
        if (command.fault != FMC_FAULT_NONE) {
            printf("FAILED: the controller switched off at step %ld, fault %d\n", steps,
                   (int)command.fault);
            fclose(file);
            return 1;
        }
        if (command.solver_steps > most_solves) most_solves = command.solver_steps;
        for (int j = 0; j < FMC_JOINTS; ++j) {
            const double *want = row + 2 * FMC_N;
            torque_gap = fmax(torque_gap, fabs(command.torque[j] - want[j]));
            velocity_gap = fmax(velocity_gap, fabs(command.velocity[j] - want[FMC_JOINTS + j]));
        }
    }
    fclose(file);
    const int good = steps > 0 && torque_gap <= TOLERANCE && velocity_gap <= TOLERANCE;
    printf("%s: %ld steps, largest difference %.3g N m and %.3g rad/s\n",
           good ? "PASSED" : "FAILED", steps, torque_gap, velocity_gap);
    if (steps > 0)
        printf("time per step: mean %.1f us, longest %.1f us, of the %.0f us there are; "
               "at most %d linear solves\n",
               1.0e6 * total / (double)steps, 1.0e6 * longest, 1.0e6 * FMC_DT_S, most_solves);
    return good ? 0 : 1;
}
