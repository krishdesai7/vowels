from typing import Any, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

class Formant:
    def xs(self) -> NDArray[np.double]: ...
    def get_value_at_time(
        self, formant_number: int, time: float, unit: FormantUnit = ...
    ) -> float: ...
    def get_bandwidth_at_time(
        self, formant_number: int, time: float, unit: FormantUnit = ...
    ) -> float: ...

class Pitch:
    def get_value_at_time(
        self, time: float, unit: Any = ..., interpolation: Any = ...
    ) -> float: ...

class Sound:
    @overload
    def __init__(self, path: str) -> None: ...
    @overload
    def __init__(
        self,
        values: ArrayLike,
        sampling_frequency: float = ...,
        start_time: float = ...,
    ) -> None: ...
    def extract_part(
        self,
        from_time: float | None = ...,
        to_time: float | None = ...,
        window_shape: Any = ...,
        relative_width: float = ...,
        preserve_times: bool = ...,
    ) -> Sound: ...
    def to_formant_burg(
        self,
        time_step: float | None = ...,
        max_number_of_formants: float = ...,
        maximum_formant: float = ...,
        window_length: float = ...,
        pre_emphasis_from: float = ...,
    ) -> Formant: ...
    def to_pitch(
        self,
        time_step: float | None = ...,
        pitch_floor: float = ...,
        pitch_ceiling: float = ...,
    ) -> Pitch: ...
    def save(self, file_path: str, format: str) -> None: ...

class TextGrid: ...
class PraatError(Exception): ...
class FormantUnit: ...

def read(path: str) -> TextGrid: ...

class _PraatModule:
    def call(self, *args: Any) -> Any: ...

praat: _PraatModule
