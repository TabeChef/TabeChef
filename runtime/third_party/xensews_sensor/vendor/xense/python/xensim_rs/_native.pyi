from os import PathLike
from typing import Optional, Union

import numpy as np
import numpy.typing as npt

_Path = Union[str, PathLike[str]]
_Size = tuple[int, int]


class SensorRuntime:
    def __init__(self) -> None: ...

    @property
    def adapter_name(self) -> str: ...


class SensorProfile:
    @staticmethod
    def from_file(
        profile_file: _Path,
        runtime: Optional[SensorRuntime] = ...,
    ) -> "SensorProfile": ...

    def create_sensor(
        self,
        depth_size: Optional[_Size] = ...,
        mesh_size: Optional[_Size] = ...,
        render_size: Optional[_Size] = ...,
    ) -> "FemSensor": ...

    @property
    def adapter_name(self) -> str: ...


class FemSensor:
    def step(
        self,
        depth: npt.ArrayLike,
        obj_pose: Optional[npt.ArrayLike] = ...,
        sensor_pose: Optional[npt.ArrayLike] = ...,
        nstep: int = ...,
    ) -> None: ...

    def get_image(self) -> npt.NDArray[np.uint8]: ...
    def get_diff_image(self) -> npt.NDArray[np.uint8]: ...
    def get_depth(self) -> npt.NDArray[np.float32]: ...
    def get_force(self) -> npt.NDArray[np.float32]: ...
    def get_flow(self) -> npt.NDArray[np.float32]: ...
    def get_distance(self) -> float: ...
    def reset(self) -> None: ...
    def get_friction(self) -> float: ...
    def set_friction(self, value: float) -> None: ...

    def set_sim(
        self,
        *,
        show_marker: Optional[bool] = ...,
        smooth_level: Optional[int] = ...,
        rgb_gain: Optional[float] = ...,
        bg_color: Optional[bool] = ...,
    ) -> None: ...

    @property
    def adapter_name(self) -> str: ...

    @property
    def gel_w_mm(self) -> float: ...

    @property
    def gel_h_mm(self) -> float: ...

    @property
    def max_penetration_mm(self) -> float: ...

    @property
    def depth_size(self) -> _Size: ...

    @property
    def mesh_size(self) -> _Size: ...

    @property
    def render_size(self) -> _Size: ...

    @property
    def flow_size(self) -> _Size: ...
