"""
This module provides all the functions for processing the data from the
impedance tube measurements. The functions are divided into following submodules:
- files
- filters
- signal_proc
"""
from .files import (
    EnvironmentalConditions,
    BoundaryConditions,
    MeasurementResults,
)

from .filters import (
    harmonic_distortion_filter,
    spectral_filtering,
    noise_filtering,
)

from .signal_proc import (
    calc_rms_pressure_level,
    stereo_to_spectra,
    transfer_function,
    calibration_factor,
    frequencies,
    tf_i_r,
    reflection_factor,
    absorption_coefficient,
    surface_impedance
)

from .calibration import (
    MicPositionFitResult,
    PhaseDelayFitResult,
    LoopbackDelayResult,
    fit_mic_positions_rigid,
    fit_phase_delay_rigid,
    loopback_delay_test,
)