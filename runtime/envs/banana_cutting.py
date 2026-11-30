"""Releasable physical welds between presegmented banana rigid bodies.

The source banana's tree FixedJoints must be disabled in its runtime USD.
Every piece then retains its own free joint; these MuJoCo equality welds hold
the pieces together until the task verifies a blade/contact cutting event.
This module never decides when a cut occurred and never writes body state.
"""

from __future__ import annotations

from numbers import Integral
from pathlib import PurePosixPath
import re
from typing import Callable


class BananaSeams:
    """Manage one banana's named equality constraints in a single environment.

    Args:
        seams: ``asset_spec.json['seams']`` records, with unique ``id`` and a
            pair of source body paths ending in ``Piece_<integer>``.
        body_prefix: Runtime scene actor names, for example ``banana_piece_``.

    Register :meth:`builder_hook` during scene construction, then call
    :meth:`reset` after simulation reset. Only the task's verified cutting
    trigger should call :meth:`release`.
    """

    def __init__(self, seams, body_prefix: str = "banana_piece_", *, solref=None, solimp=None):
        self.seams = tuple(dict(record) for record in seams)
        if not self.seams:
            raise ValueError("At least one banana seam is required")
        if not body_prefix or "/" in body_prefix:
            raise ValueError("body_prefix must be a nonempty scene actor name prefix")
        self.body_prefix = body_prefix
        self.solref = solref
        self.solimp = solimp
        ids = [record["id"] for record in self.seams]
        if len(ids) != len(set(ids)):
            raise ValueError("Banana seam ids must be unique")
        self._pairs = tuple(self._piece_pair(record) for record in self.seams)
        self._labels = tuple(f"newtonbench:{body_prefix}:{name}" for name in ids)
        self.equality_indices: tuple[int, ...] = ()
        self._model = None
        self._notify: Callable | None = None
        self._released: set[int] = set()
        self._built = False

    @staticmethod
    def _piece_pair(record):
        bodies = record.get("bodies", ())
        if len(bodies) != 2:
            raise ValueError(f"Seam {record['id']} requires two body paths")
        result = []
        for body in bodies:
            match = re.fullmatch(r"Piece_(\d+)", PurePosixPath(body).name)
            if match is None:
                raise ValueError(f"Not a banana piece body path: {body}")
            result.append(int(match.group(1)))
        if result[0] == result[1]:
            raise ValueError("A seam must connect two different pieces")
        return tuple(result)

    def _body_index(self, builder, piece, world):
        name = f"{self.body_prefix}{piece}"
        matches = []
        for index, label in enumerate(builder.body_label):
            components = PurePosixPath(label).parts
            if name not in components:
                continue
            # The hook runs after adding this world. Do not accidentally bind
            # an identically named piece from a previously imported world.
            if builder.body_world[index] != builder.current_world:
                continue
            matches.append(index)
        if len(matches) != 1:
            raise ValueError(
                f"Expected one rigid body below {name} in world {world}; "
                f"found {[builder.body_label[i] for i in matches]}"
            )
        return matches[0]

    def builder_hook(self, builder, world, position, orientation):
        """Add equality welds after importing all pieces, before finalize."""
        import warp as wp
        from newton.solvers import SolverMuJoCo

        if world != 0:
            raise ValueError("BananaSeams currently supports num_envs=1")
        if self._built:
            raise RuntimeError("Banana seam builder hook was invoked more than once")
        SolverMuJoCo.register_custom_attributes(builder)
        indices = []
        for label, (piece_a, piece_b) in zip(self._labels, self._pairs):
            body_a = self._body_index(builder, piece_a, world)
            body_b = self._body_index(builder, piece_b, world)
            relative_pose = wp.transform_multiply(
                wp.transform_inverse(builder.body_q[body_a]), builder.body_q[body_b]
            )
            parameters = {}
            if self.solref is not None:
                parameters["mujoco:eq_solref"] = self.solref
            if self.solimp is not None:
                parameters["mujoco:eq_solimp"] = self.solimp
            added = builder.add_custom_values(**parameters, **{
                "mujoco:equality_constraint_type": int(SolverMuJoCo.EqType.WELD),
                "mujoco:equality_constraint_objtype": 1,  # MuJoCo body object
                "mujoco:equality_constraint_body1": body_a,
                "mujoco:equality_constraint_body2": body_b,
                "mujoco:equality_constraint_relpose": relative_pose,
                "mujoco:equality_constraint_torquescale": 1.0,
                "mujoco:equality_constraint_label": label,
                "mujoco:equality_constraint_enabled": True,
                "mujoco:equality_constraint_world": builder.current_world,
            })
            indices.append(int(added["mujoco:equality_constraint_type"]))
        self.equality_indices = tuple(indices)
        self._built = True

    def reset(self, model=None, notify: Callable | None = None):
        """Re-enable this banana's welds without changing any body state.

        Normally this uses Isaac Lab's NewtonManager. Explicit model/notify
        arguments allow standalone physics verification with the same code.
        """
        import newton

        if model is None:
            from isaaclab_newton.physics import NewtonManager

            model = NewtonManager.get_model()
            notify = NewtonManager.add_model_change
        if notify is None:
            raise ValueError("A model-change notification callback is required")
        if not self._built:
            raise RuntimeError("Build the seam constraints before reset")
        namespace = getattr(model, "mujoco", None)
        labels = getattr(namespace, "equality_constraint_label", ())
        indices = []
        for label in self._labels:
            matches = [index for index, value in enumerate(labels) if value == label]
            if len(matches) != 1:
                raise RuntimeError(f"Expected one finalized equality named {label}, found {matches}")
            indices.append(matches[0])
        self.equality_indices = tuple(indices)
        self._model, self._notify = model, notify
        enabled = namespace.equality_constraint_enabled.numpy()
        enabled[list(self.equality_indices)] = True
        namespace.equality_constraint_enabled.assign(enabled)
        notify(newton.ModelFlags.CONSTRAINT_PROPERTIES)
        self._released.clear()

    @property
    def released_indices(self) -> tuple[int, ...]:
        return tuple(sorted(self._released))

    @property
    def released(self) -> tuple[bool, ...]:
        return tuple(index in self._released for index in range(len(self.seams)))

    def release(self, index: int) -> bool:
        """Disable exactly one weld; return False when already released."""
        import newton

        if isinstance(index, bool) or not isinstance(index, Integral):
            raise TypeError("A seam index must be an integer")
        index = int(index)
        if not 0 <= index < len(self.seams):
            raise IndexError(index)
        if self._model is None or self._notify is None:
            raise RuntimeError("Reset the seam manager before releasing a seam")
        if index in self._released:
            return False
        enabled = self._model.mujoco.equality_constraint_enabled.numpy()
        enabled[self.equality_indices[index]] = False
        self._model.mujoco.equality_constraint_enabled.assign(enabled)
        self._notify(newton.ModelFlags.CONSTRAINT_PROPERTIES)
        self._released.add(index)
        return True
