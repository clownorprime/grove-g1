"""Football constants."""

from functools import partial

import mujoco

from mjlab.entity import EntityCfg

BALL_RADIUS = 0.11
"""Soccer ball radius in meters."""

BALL_MASS = 0.43
"""Approximate regulation soccer ball mass in kilograms."""

BALL_RGBA = (0.95, 0.95, 0.95, 1.0)
BALL_FRICTION = (0.8, 0.005, 0.0001)


def get_spec(
    radius: float = BALL_RADIUS,
    mass: float = BALL_MASS,
    rgba: tuple[float, float, float, float] = BALL_RGBA,
    friction: tuple[float, float, float] = BALL_FRICTION,
) -> mujoco.MjSpec:
    """Create a floating soccer ball MuJoCo spec."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="ball")
    body.add_freejoint(name="ball_joint")
    body.add_geom(
        name="ball_collision",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=(radius,),
        mass=mass,
        rgba=rgba,
        friction=friction,
        condim=6,
        priority=1,
    )
    return spec


def get_ball_cfg(
    radius: float = BALL_RADIUS,
    mass: float = BALL_MASS,
    pos: tuple[float, float, float] | None = None,
    rgba: tuple[float, float, float, float] = BALL_RGBA,
    friction: tuple[float, float, float] = BALL_FRICTION,
) -> EntityCfg:
    """Get a fresh soccer ball configuration instance."""
    if pos is None:
        pos = (0.0, 0.0, radius)

    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(pos=pos),
        spec_fn=partial(
            get_spec, radius=radius, mass=mass, rgba=rgba, friction=friction
        ),
    )
