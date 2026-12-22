"""Keeps the follower from hitting itself: a goal is followed only as far as the arm stays clear of its own parts.

The joint limits do not do that: well inside them, the gripper can reach the turret and the base.
Not checked: the table, the cables, neighbouring links, and the gripper's own parts.
"""

import logging
import math
from importlib.resources import files

import mujoco
import numpy as np

from .twin import JAW_M_PER_RAD, lerobot_to_ticks, ticks_to_radians

MARGIN = 0.002  # m. The folded arm rests with this little between its hulls (about 6 mm between the real parts)
STEP = 1.0  # degrees (gripper: %) between the poses checked on the way to a goal
STL = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attribute", "<u2")])


def _solids(stl: bytes) -> list[np.ndarray]:
    """The corner points of each separate solid in a mesh. One hull around a whole link would fill the space it folds into."""
    points, corner = np.unique(np.frombuffer(stl, STL, offset=84)["corners"].reshape(-1, 3), axis=0, return_inverse=True)
    parent = list(range(len(points)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = i = parent[parent[i]]
        return i

    for a, b, c in corner.reshape(-1, 3).tolist():
        parent[root(b)] = parent[root(c)] = root(a)
    roots = np.array([root(i) for i in range(len(points))])
    solids = [points[roots == r].astype(float) for r in np.unique(roots)]
    return [solid for solid in solids if np.ptp(solid, axis=0).min() > 1e-4]  # a flat sliver has no hull


def _model() -> mujoco.MjModel:
    root = files("elbo_description")
    spec = mujoco.MjSpec.from_file(str(root / "urdf/elbo.sim.urdf"))
    for body in spec.bodies:
        for link in list(body.geoms):
            for i, solid in enumerate(_solids((root / f"meshes/{link.meshname}.stl").read_bytes())):
                mesh = spec.add_mesh(name=f"{link.meshname}_{i}", uservert=solid.ravel())
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name, pos=link.pos, quat=link.quat)
            spec.delete(link)
    return spec.compile()


class SelfCollisionGuard:
    """Poses are LeRobot's: degrees from the middle of a joint's range, and % for the gripper."""

    def __init__(self, calibration: dict, record: dict):
        self.calibration, self.record = calibration, record
        self.model = _model()
        self.data = mujoco.MjData(self.model)
        body, parent = self.model.geom_bodyid, self.model.body_parentid
        gripper = self.model.body("gripper_carriage").id  # its own parts, all numbered after it, touch by design
        self.pairs = [(a, b) for b in range(self.model.ngeom) for a in range(b)
                      if body[a] != body[b] and parent[body[b]] != body[a] and body[a] < gripper]
        self.blocked = False

    def clearance(self, pose: dict[str, float]) -> tuple[float, str]:
        """The smallest gap in metres (negative: overlap; MARGIN: that or more) and the two links it is between."""
        ticks = {name: min(max(tick, self.calibration[name].range_min), self.calibration[name].range_max)  # as the servo does
                 for name, tick in lerobot_to_ticks(pose, self.calibration).items()}
        radians = ticks_to_radians(ticks, self.record)
        jaw = radians["gripper"] * JAW_M_PER_RAD
        for name, value in {**radians, "jaw_a_slide": jaw, "jaw_b_slide": -jaw}.items():
            self.data.joint(name).qpos = value
        mujoco.mj_kinematics(self.model, self.data)
        gap, a, b = min((mujoco.mj_geomDistance(self.model, self.data, a, b, MARGIN, None), a, b) for a, b in self.pairs)
        links = [self.model.body(self.model.geom_bodyid[geom]).name for geom in (a, b)]
        return gap, " and ".join(links)

    def limit(self, start: dict[str, float], goal: dict[str, float]) -> dict[str, float]:
        """`goal`, or the last clear pose on the straight way to it from `start`."""
        steps = max(1, math.ceil(max(abs(goal[name] - start[name]) for name in goal) / STEP))
        reached, (gap, _) = start, self.clearance(start)
        for i in range(1, steps + 1):
            pose = goal if i == steps else {name: start[name] + (goal[name] - start[name]) * i / steps for name in goal}
            next_gap, links = self.clearance(pose)
            if next_gap < MARGIN and next_gap < gap - 1e-6:  # an arm that starts too close may move, but not closer
                if not self.blocked:
                    logging.warning("Self-collision guard: the follower waits, its %s would touch.", links)
                self.blocked = True
                return reached
            reached, gap = pose, next_gap
        self.blocked = False
        return goal
