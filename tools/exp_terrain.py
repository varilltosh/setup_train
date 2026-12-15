"""Committee-style floor bumps for training (kit/runner.py scene(): 7x7 boxes, 6.6 cm square, 7 cm pitch, centred under the robot).

One terrain patch = flat floor + 49 tall boxes ("bump_<i>_<j>") sunk into it so that their tops are flush with the floor.
A reset event raises every box top by an independent random height in [0, max_height], per environment (each env is its
own physics world in mujoco_warp, so all envs share the patch origin and each gets its own bump layout every episode).
The reference pelvis stays at x=y=0 for the whole R1 clip, so the robot always dances over the grid, like in the evaluator.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput
from mjlab.terrains.utils import make_plane

CELL_HALF = 0.033      # evaluator: size .033 .033 (half extents)
PITCH = 0.07           # evaluator: pos x*.07, y*.07 for x,y in -3..3
HALF_HEIGHT = 0.05     # boxes are 10 cm tall; pos z = -HALF_HEIGHT + bump  ->  top at z = bump


@dataclass(kw_only=True)
class CommitteeBumpsTerrainCfg(SubTerrainCfg):
    bump_priority: int = 0             # 2 = bump friction overrides foot friction (patchy-friction DR)
    spawn_height: float = 0.0          # added to the robot's start height (evaluator adds +roughness at pose starts)

    def function(self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator) -> TerrainOutput:
        del difficulty, rng
        body = spec.body("terrain")
        cx, cy = self.size[0] / 2, self.size[1] / 2
        floor = make_plane(body, self.size, 0.0, center_zero=False)[0]; floor.name = "floor_plane"
        geoms = [TerrainGeometry(geom=floor, color=(0.24, 0.32, 0.40, 1.0))]
        for i in range(-3, 4):
            for j in range(-3, 4):
                g = body.add_geom(name=f"bump_{i + 3}_{j + 3}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                  size=(CELL_HALF, CELL_HALF, HALF_HEIGHT), pos=(cx + i * PITCH, cy + j * PITCH, -HALF_HEIGHT))
                g.priority = self.bump_priority
                geoms.append(TerrainGeometry(geom=g, color=(0.55, 0.55, 0.60, 1.0)))
        return TerrainOutput(origin=np.array([cx, cy, self.spawn_height]), geometries=geoms)


def terrain_cfg(spawn_height: float, bump_priority: int = 0):
    from mjlab.terrains import TerrainEntityCfg
    from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
    gen = TerrainGeneratorCfg(size=(8.0, 8.0), num_rows=1, num_cols=1, curriculum=False, border_width=0.0, color_scheme="none",
                              sub_terrains={"bumps": CommitteeBumpsTerrainCfg(size=(8.0, 8.0), spawn_height=spawn_height, bump_priority=bump_priority)})
    return TerrainEntityCfg(terrain_type="generator", terrain_generator=gen)
