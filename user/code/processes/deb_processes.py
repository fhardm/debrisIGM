#!/usr/bin/env python3

# Copyright (C) 2021-2025 IGM authors 
# Published under the GNU GPL (Version 3), check at the LICENSE file

import tensorflow as tf
import numpy as np

from math_utils.compute_gradient_tf import compute_gradient_tf
from math_utils.interpolate_bilinear_tf import interpolate_bilinear_tf
from debrisIGM_utils import interpolate_2d_cuda

def initial_rockfall(cfg, state):
    moving_particles = tf.ones_like(state.nparticle["x"], dtype=tf.bool)
    iteration_count = 0
    max_iterations = tf.cast(1000.0 / state.dx, tf.int32)  # Maximum number of iterations to prevent infinite loop

    # Initial positions of the particles
    initx = state.nparticle["x"]
    inity = state.nparticle["y"]

    moving_particles_any = tf.reduce_any(moving_particles)
    while moving_particles_any and iteration_count < max_iterations:
        i = state.nparticle["x"] / state.dx
        j = state.nparticle["y"] / state.dx
        indices = tf.expand_dims(
            tf.concat(
                [tf.expand_dims(j, axis=-1), tf.expand_dims(i, axis=-1)], axis=-1
            ),
            axis=0,
        )

        # Interpolate slope and aspect at particle positions
        if cfg.processes.debris_cover.tracking.library == "cuda":
            particle_slope = interpolate_2d_cuda(state.slope_rad, indices)
            particle_aspect = interpolate_2d_cuda(state.aspect_rad, indices)
        else:
            particle_slope = interpolate_bilinear_tf(
                tf.expand_dims(tf.expand_dims(state.slope_rad, axis=0), axis=-1),
                indices,
                indexing="ij",
            )[0, :, 0]

            particle_aspect = interpolate_bilinear_tf(
                tf.expand_dims(tf.expand_dims(state.aspect_rad, axis=0), axis=-1),
                indices,
                indexing="ij",
            )[0, :, 0]

        # Update moving_particles mask (remove particles that have reached a slope lower than the threshold in the previous iteration)
        moving_particles = moving_particles & tf.math.greater_equal(particle_slope, cfg.processes.debris_cover.seeding.slope_threshold / 180 * np.pi)

        # Move only the particles that are still moving
        if tf.reduce_any(moving_particles):
            # Move particles along the aspect direction
            state.nparticle["x"] = tf.where(moving_particles, state.nparticle["x"] + tf.math.sin(particle_aspect) * state.dx, state.nparticle["x"])
            state.nparticle["y"] = tf.where(moving_particles, state.nparticle["y"] + tf.math.cos(particle_aspect) * state.dx, state.nparticle["y"])

        moving_particles_any = tf.reduce_any(moving_particles)
        iteration_count += 1

    # Calculate the difference between the final and initial positions
    diff_x = state.nparticle["x"] - initx
    diff_y = state.nparticle["y"] - inity
    if cfg.processes.debris_cover.seeding.max_runout > 0:
        # Apply an additional runout factor to the differences and add to the positions
        runout_factor = tf.random.uniform(tf.shape(diff_x), minval=0, maxval=cfg.processes.debris_cover.seeding.max_runout, dtype=diff_x.dtype)
        state.nparticle["x"] += diff_x * runout_factor
        state.nparticle["y"] += diff_y * runout_factor

    # Ensure particles remain within the domain
    state.nparticle["x"] = tf.clip_by_value(state.nparticle["x"], 0, state.x[-1] - state.x[0])
    state.nparticle["y"] = tf.clip_by_value(state.nparticle["y"], 0, state.y[-1] - state.y[0])
    
    # Calculate indices for z interpolation
    i = state.nparticle["x"] / state.dx
    j = state.nparticle["y"] / state.dx
    indices = tf.expand_dims(
        tf.concat(
            [tf.expand_dims(j, axis=-1), tf.expand_dims(i, axis=-1)], axis=-1
        ),
        axis=0,
    )
    state.nparticle["z"] = interpolate_bilinear_tf(
                tf.expand_dims(tf.expand_dims(state.usurf, axis=0), axis=-1),
                indices,
                indexing="ij",
            )[0, :, 0]
    state.nparticle["thk"] = interpolate_bilinear_tf(
                tf.expand_dims(tf.expand_dims(state.thk, axis=0), axis=-1),
                indices,
                indexing="ij",
            )[0, :, 0]
    
    return state


def initial_rockfall_simple(cfg, state):
    moving_particles = tf.ones_like(state.nparticle["x"], dtype=tf.bool)
    iteration_count = 0
    max_iterations = tf.cast(1000.0 / state.dx, tf.int32)  # Maximum number of iterations to prevent infinite loop

    # Track each particle's cell and preserve its offset from that cell center.
    cell_i = tf.cast(tf.round(state.nparticle["x"] / state.dx), tf.int32)
    cell_j = tf.cast(tf.round(state.nparticle["y"] / state.dx), tf.int32)
    offset_x = state.nparticle["x"] - tf.cast(cell_i, state.nparticle["x"].dtype) * state.dx
    offset_y = state.nparticle["y"] - tf.cast(cell_j, state.nparticle["y"].dtype) * state.dx
    initx = state.nparticle["x"]
    inity = state.nparticle["y"]
    
    # Round state.aspect_rad to the nearest 45° (in radians)
    aspect_rounded = tf.round(state.aspect_rad / (np.pi / 4)) * (np.pi / 4)
    slope_threshold = cfg.processes.debris_cover.seeding.slope_threshold / 180 * np.pi

    moving_particles_any = tf.reduce_any(moving_particles)

    while moving_particles_any and iteration_count < max_iterations:
        i = tf.clip_by_value(cell_i, 0, tf.shape(state.slope_rad)[1] - 1)
        j = tf.clip_by_value(cell_j, 0, tf.shape(state.slope_rad)[0] - 1)

        # Update moving_particles mask (remove particles that have reached a slope lower than the threshold in the previous iteration)
        slope_values = tf.gather_nd(state.slope_rad, tf.stack([j, i], axis=-1))
        moving_particles = moving_particles & tf.math.greater_equal(slope_values, slope_threshold)
        # Move only the particles that are still moving
        if tf.reduce_any(moving_particles):
            # Move particles along the aspect direction
            aspect_values = tf.gather_nd(aspect_rounded, tf.stack([j, i], axis=-1))
            step_i = tf.cast(tf.round(tf.math.sin(aspect_values)), tf.int32)
            step_j = tf.cast(tf.round(tf.math.cos(aspect_values)), tf.int32)
            cell_i = tf.where(
                moving_particles,
                tf.clip_by_value(cell_i + step_i, 0, tf.shape(state.slope_rad)[1] - 1),
                cell_i,
            )
            cell_j = tf.where(
                moving_particles,
                tf.clip_by_value(cell_j + step_j, 0, tf.shape(state.slope_rad)[0] - 1),
                cell_j,
            )
            state.nparticle["x"] = tf.cast(cell_i, state.nparticle["x"].dtype) * state.dx + offset_x
            state.nparticle["y"] = tf.cast(cell_j, state.nparticle["y"].dtype) * state.dx + offset_y
            # Ensure particles remain within the domain
            state.nparticle["x"] = tf.clip_by_value(state.nparticle["x"], 0, state.x[-1] - state.x[0])
            state.nparticle["y"] = tf.clip_by_value(state.nparticle["y"], 0, state.y[-1] - state.y[0])
            offset_x = state.nparticle["x"] - tf.cast(cell_i, state.nparticle["x"].dtype) * state.dx
            offset_y = state.nparticle["y"] - tf.cast(cell_j, state.nparticle["y"].dtype) * state.dx
        moving_particles_any = tf.reduce_any(moving_particles)
        iteration_count += 1

    # Calculate the difference between the final and initial positions
    diff_x = state.nparticle["x"] - initx
    diff_y = state.nparticle["y"] - inity

    if cfg.processes.debris_cover.seeding.max_runout > 0:
        # Apply an additional runout factor to the differences and add to the positions
        runout_factor = tf.random.uniform(tf.shape(diff_x), minval=0, maxval=cfg.processes.debris_cover.seeding.max_runout, dtype=diff_x.dtype)
        state.nparticle["x"] += diff_x * runout_factor
        state.nparticle["y"] += diff_y * runout_factor

    # Ensure particles remain within the domain
    state.nparticle["x"] = tf.clip_by_value(state.nparticle["x"], 0, state.x[-1] - state.x[0])
    state.nparticle["y"] = tf.clip_by_value(state.nparticle["y"], 0, state.y[-1] - state.y[0])
    
    # Calculate indices for z interpolation
    i = state.nparticle["x"] / state.dx
    j = state.nparticle["y"] / state.dx
    indices = tf.expand_dims(
        tf.concat(
            [tf.expand_dims(j, axis=-1), tf.expand_dims(i, axis=-1)], axis=-1
        ),
        axis=0,
    )
    state.nparticle["z"] = interpolate_bilinear_tf(
                tf.expand_dims(tf.expand_dims(state.usurf, axis=0), axis=-1),
                indices,
                indexing="ij",
            )[0, :, 0]
    state.nparticle["thk"] = interpolate_bilinear_tf(
            tf.expand_dims(tf.expand_dims(state.thk, axis=0), axis=-1),
            indices,
            indexing="ij",
        )[0, :, 0]
    state.nparticle["topg"] = interpolate_bilinear_tf(
            tf.expand_dims(tf.expand_dims(state.topg, axis=0), axis=-1),
            indices,
            indexing="ij",
        )[0, :, 0]
    
    return state

def lateral_diffusion(cfg, state):
    particle_age_mask = tf.logical_and(state.particle["t"] != 0, (state.t - state.particle["t"]) > 50)  # Calculate particle age, filter out recently (<50yrs) seeded particles
    mask = tf.logical_and(tf.logical_and(state.particle["r"] >= 0.99, state.particle["thk"] > 0), particle_age_mask)  # Only consider on-glacier particles at the surface (that have not been seeded in the current time step)
    filtered_particle_x = tf.boolean_mask(state.particle["x"], mask)
    filtered_particle_y = tf.boolean_mask(state.particle["y"], mask)
    
    # Resample the ice and debris surface to double the resolution
    high_res_surface = tf.image.resize(
        tf.expand_dims(tf.expand_dims(state.usurf + state.debthick, axis=0), axis=-1),
        size=(tf.shape(state.usurf)[0] * 2, tf.shape(state.usurf)[1] * 2),
        method="bilinear",
    )[0, :, :, 0]

    dzdx, dzdy = compute_gradient_tf(high_res_surface, state.dx/2, state.dx/2)
    
    high_res_slope = tf.atan(tf.sqrt(dzdx**2 + dzdy**2))
    high_res_aspect = -tf.atan2(dzdx, -dzdy)
    
    # Interpolate slope and aspect at the filtered positions
    i = filtered_particle_x / (state.dx / 2)
    j = filtered_particle_y / (state.dx / 2)
    indices = tf.expand_dims(
        tf.concat(
            [tf.expand_dims(j, axis=-1), tf.expand_dims(i, axis=-1)], axis=-1
        ),
        axis=0,
    )
    
    if cfg.processes.debris_cover.tracking.library == "cuda":
        filtered_slope = interpolate_2d_cuda(high_res_slope, indices)
        filtered_aspect = interpolate_2d_cuda(high_res_aspect, indices)
    else:
        filtered_slope = interpolate_bilinear_tf(
            tf.expand_dims(tf.expand_dims(high_res_slope, axis=0), axis=-1),
            indices,
            indexing="ij",
        )[0, :, 0]

        filtered_aspect = interpolate_bilinear_tf(
            tf.expand_dims(tf.expand_dims(high_res_aspect, axis=0), axis=-1),
            indices,
            indexing="ij",
        )[0, :, 0]
    
    # Move the filtered particles in the aspect direction, scaled by slope and a custom factor beta
    beta = cfg.processes.debris_cover.tracking.latdiff_beta  # Custom scaling factor
    displacement_x = tf.clip_by_value(beta * tf.math.sin(filtered_aspect) * tf.math.tan(filtered_slope)**2 * state.dt, -beta, beta) # displacement in x direction (limited to beta at 45° and above)
    displacement_y = tf.clip_by_value(beta * tf.math.cos(filtered_aspect) * tf.math.tan(filtered_slope)**2 * state.dt, -beta, beta) # displacement in y direction (limited to beta at 45° and above)

    filtered_particle_x += displacement_x
    filtered_particle_y += displacement_y

    # Ensure the new positions remain within the domain
    filtered_particle_x = tf.clip_by_value(filtered_particle_x, 0, state.x[-1] - state.x[0])
    filtered_particle_y = tf.clip_by_value(filtered_particle_y, 0, state.y[-1] - state.y[0])
    
    # Update the particle positions in the state
    state.particle["x"] = tf.tensor_scatter_nd_update(state.particle["x"], tf.where(mask), filtered_particle_x)
    state.particle["y"] = tf.tensor_scatter_nd_update(state.particle["y"], tf.where(mask), filtered_particle_y)
    return state


def lateral_diffusion_fixed(cfg, state):
    particle_age_mask = tf.logical_and(state.particle["t"] != 0, (state.t - state.particle["t"]) > 50)  # Calculate particle age, filter out recently (<50yrs) seeded particles
    mask = tf.logical_and(tf.logical_and(state.particle["r"] >= 0.99, state.particle["thk"] > 0), particle_age_mask)  # Only consider on-glacier particles at the surface (that have not been seeded in the current time step)
    filtered_particle_x = tf.boolean_mask(state.particle["x"], mask)
    filtered_particle_y = tf.boolean_mask(state.particle["y"], mask)
    
    fixed_res = 50  # Fixed resolution in meters
    
    x_size = tf.cast(tf.math.round(tf.cast(tf.shape(state.usurf)[0], tf.float32) * state.dx / fixed_res), tf.int32)
    y_size = tf.cast(tf.math.round(tf.cast(tf.shape(state.usurf)[1], tf.float32) * state.dx / fixed_res), tf.int32)    
    # Resample the ice and debris surface to fixed resolution
    surface_fixed = tf.image.resize(
        tf.expand_dims(tf.expand_dims(state.usurf + state.debthick, axis=0), axis=-1),
        size=(x_size, y_size),
        method="bilinear",
    )[0, :, :, 0]

    dzdx, dzdy = compute_gradient_tf(surface_fixed, fixed_res, fixed_res)
    
    slope_fixed = tf.atan(tf.sqrt(dzdx**2 + dzdy**2))
    aspect_fixed = -tf.atan2(dzdx, -dzdy)
    
    # Interpolate slope and aspect at the filtered positions
    i = filtered_particle_x / fixed_res
    j = filtered_particle_y / fixed_res
    indices = tf.expand_dims(
        tf.concat(
            [tf.expand_dims(j, axis=-1), tf.expand_dims(i, axis=-1)], axis=-1
        ),
        axis=0,
    )
    
    if cfg.processes.debris_cover.tracking.library == "cuda":
        filtered_slope = interpolate_2d_cuda(slope_fixed, indices)
        filtered_aspect = interpolate_2d_cuda(aspect_fixed, indices)
    else:
        filtered_slope = interpolate_bilinear_tf(
            tf.expand_dims(tf.expand_dims(slope_fixed, axis=0), axis=-1),
            indices,
            indexing="ij",
        )[0, :, 0]

        filtered_aspect = interpolate_bilinear_tf(
            tf.expand_dims(tf.expand_dims(aspect_fixed, axis=0), axis=-1),
            indices,
            indexing="ij",
        )[0, :, 0]
    
    # Move the filtered particles in the aspect direction, scaled by slope and a custom factor beta
    beta = cfg.processes.debris_cover.tracking.latdiff_beta  # Custom scaling factor
    displacement_x = tf.clip_by_value(beta * tf.math.sin(filtered_aspect) * tf.math.tan(filtered_slope)**2 * state.dt, -beta, beta) # displacement in x direction (limited to beta at 45° and above)
    displacement_y = tf.clip_by_value(beta * tf.math.cos(filtered_aspect) * tf.math.tan(filtered_slope)**2 * state.dt, -beta, beta) # displacement in y direction (limited to beta at 45° and above)

    filtered_particle_x += displacement_x
    filtered_particle_y += displacement_y

    # Ensure the new positions remain within the domain
    filtered_particle_x = tf.clip_by_value(filtered_particle_x, 0, state.x[-1] - state.x[0])
    filtered_particle_y = tf.clip_by_value(filtered_particle_y, 0, state.y[-1] - state.y[0])
    
    # Update the particle positions in the state
    state.particle["x"] = tf.tensor_scatter_nd_update(state.particle["x"], tf.where(mask), filtered_particle_x)
    state.particle["y"] = tf.tensor_scatter_nd_update(state.particle["y"], tf.where(mask), filtered_particle_y)
    
    # Update displacement velocities for output
    # Assign computed values for particles inside mask and zeros for all particles outside the mask
    zeros_x = tf.zeros_like(state.particle["latdiff_x"])
    zeros_y = tf.zeros_like(state.particle["latdiff_y"])
    filled_latdiff_x = tf.tensor_scatter_nd_update(zeros_x, tf.where(mask), displacement_x / state.dt)
    filled_latdiff_y = tf.tensor_scatter_nd_update(zeros_y, tf.where(mask), displacement_y / state.dt)
    state.particle["latdiff_x"] = filled_latdiff_x
    state.particle["latdiff_y"] = filled_latdiff_y
    
    return state