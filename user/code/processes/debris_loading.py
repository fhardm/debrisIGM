import math

import tensorflow as tf

from igm.common.runner.modules.utils import get_orders
from igm.processes.iceflow.utils.velocities import get_velbase, get_velbar, get_velsurf
from igm.processes.iceflow.utils.vertical_discretization import compute_levels
from igm.processes.iceflow.vertical_velocity.vertical_velocity import update as update_vertical_velocity


def _loaded_deformation_velocity(velocity, basal_velocity, thickness, debris_thickness,
                                 levels, ice_density, debris_density, min_ice_thickness):
    thickness = tf.cast(thickness, velocity.dtype)
    debris_thickness = tf.cast(debris_thickness, velocity.dtype)
    levels = tf.cast(levels[:, None, None], velocity.dtype)
    eligible = (thickness >= min_ice_thickness) & (debris_thickness > 0)
    load = tf.where(
        eligible,
        tf.math.divide_no_nan(debris_density * tf.maximum(debris_thickness, 0), ice_density * thickness),
        tf.zeros_like(thickness),
    )[None, :, :]
    depth = 1 - levels
    original = 1 - depth ** 4
    loaded = (1 + load) ** 4 - (depth + load) ** 4
    ratio = tf.where(original > 0, tf.math.divide_no_nan(loaded, original), tf.ones_like(loaded))
    return basal_velocity[None, :, :] + (velocity - basal_velocity[None, :, :]) * ratio


def initialize(cfg, state):
    settings = cfg.processes.debris_loading
    process_order = get_orders()[1]
    required = ("iceflow", "debris_loading", "time", "debris_cover", "thk")
    if any(name not in process_order for name in required):
        raise ValueError("debris_loading requires iceflow, time, debris_cover, and thk processes")
    if not (process_order.index("debris_loading") == process_order.index("iceflow") + 1
            and process_order.index("debris_loading") < process_order.index("time")
            and process_order.index("time") < process_order.index("debris_cover")
            and process_order.index("debris_cover") < process_order.index("thk")):
        raise ValueError("debris_loading must run immediately after iceflow and before time, debris_cover, and thk")
    if cfg.processes.iceflow.method.lower() not in ("emulated", "unified"):
        raise ValueError("debris_loading supports only emulated or unified iceflow")
    if float(getattr(cfg.processes.iceflow, "force_max_velbar", 0.0)) > 0:
        raise ValueError("debris_loading requires iceflow.force_max_velbar to be disabled")
    numerics = cfg.processes.iceflow.numerics
    if numerics.basis_vertical.lower() != "lagrange" or numerics.Nz < 2:
        raise ValueError("debris_loading requires a Lagrange vertical basis with at least two levels")
    if float(cfg.processes.iceflow.physics.viscosity.exponent) != 3.0:
        raise ValueError("debris_loading requires a Glen exponent of 3")
    porosity = float(cfg.processes.debris_cover.smb.debris_porosity)
    if not math.isfinite(porosity) or not 0 <= porosity < 1:
        raise ValueError("debris_porosity must be in [0, 1)")
    for name in ("rock_density", "min_ice_thickness"):
        value = float(getattr(settings, name))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"debris_loading.{name} must be finite and positive")
    ice_density = float(cfg.processes.iceflow.physics.ice_density)
    if not math.isfinite(ice_density) or ice_density <= 0:
        raise ValueError("iceflow.physics.ice_density must be finite and positive")
    state.debris_loading_levels = compute_levels(numerics.Nz, numerics.vert_spacing)
    state.debload_velsurf_eff = tf.zeros_like(state.thk)


def update(cfg, state):
    settings = cfg.processes.debris_loading
    ice_density = float(cfg.processes.iceflow.physics.ice_density)
    debris_density = float(settings.rock_density) * (1 - float(cfg.processes.debris_cover.smb.debris_porosity))
    discretization = state.iceflow.discr_v
    original_u, original_v = get_velsurf(state.U, state.V, discretization.V_s)
    state.U = _loaded_deformation_velocity(
        state.U, state.uvelbase, state.thk, state.debthick, state.debris_loading_levels,
        ice_density, debris_density, float(settings.min_ice_thickness),
    )
    state.V = _loaded_deformation_velocity(
        state.V, state.vvelbase, state.thk, state.debthick, state.debris_loading_levels,
        ice_density, debris_density, float(settings.min_ice_thickness),
    )
    state.uvelbase, state.vvelbase = get_velbase(state.U, state.V, discretization.V_b)
    state.uvelsurf, state.vvelsurf = get_velsurf(state.U, state.V, discretization.V_s)
    state.debload_velsurf_eff = (
        tf.sqrt(state.uvelsurf ** 2 + state.vvelsurf ** 2)
        - tf.sqrt(original_u ** 2 + original_v ** 2)
    )
    state.ubar, state.vbar = get_velbar(state.U, state.V, discretization.V_bar)
    if cfg.processes.iceflow.vertical_velocity.enabled:
        update_vertical_velocity(cfg, state)


def finalize(cfg, state):
    pass