"""Fitting helpers for impedance-tube calibration workflows.

This module keeps calibration routines outside notebooks so they can be reused
from scripts and applications.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, minimize_scalar

from .signal_proc import calc_speed_sound, calc_wavenumber, tf_i_r


@dataclass
class MicPositionFitResult:
    """Result of rigid-termination microphone position fitting."""

    x1: float
    x2: float
    spacing: float
    objective: float
    success: bool
    n_iter: int
    h_theory: np.ndarray
    h_exp_fit: np.ndarray
    freqs_fit: np.ndarray


@dataclass
class TubeAttenuationFitResult:
    """Result of tube attenuation fitting for rigid termination."""

    freqs: np.ndarray
    k0_pp_formula: np.ndarray
    k0_pp_per_freq: np.ndarray
    k0_pp_smooth: np.ndarray
    smooth_coeffs: tuple[float, float]
    r_per_freq: np.ndarray
    r_smooth: np.ndarray
    alpha_per_freq: np.ndarray
    alpha_smooth: np.ndarray


def _validate_sample_for_fit(sample) -> None:
    if getattr(sample, "tf_corrected", None) is None:
        raise ValueError("Sample has no tf_corrected. Run sample.single_measurement(...) first.")
    if getattr(sample, "freqs", None) is None:
        raise ValueError("Sample has no frequency axis. Run sample.single_measurement(...) first.")


def _rigid_tf_theoretical(freqs: np.ndarray, temp_c: float, x1: float, x2: float, diameter: float) -> np.ndarray:
    """Theoretical transfer function for a rigid termination (R = 1)."""
    s = x1 - x2
    tf_i, tf_r = tf_i_r(temp_c, freqs, s, diameter)
    k = calc_wavenumber(calc_speed_sound(temp_c), freqs)
    g = np.exp(-2j * k * x1)
    return (tf_i + g * tf_r) / (1.0 + g + 1e-15)


def fit_mic_positions_rigid(
    sample,
    fit_band: tuple[float, float] = (80.0, 4000.0),
    x0: tuple[float, float] | None = None,
    min_spacing: float = 0.01,
) -> MicPositionFitResult:
    """Fit microphone positions x1/x2 from rigid-termination transfer function.

    Parameters
    ----------
    sample
        Instance of :class:`imptube.tube.Sample` with measured TF.
    fit_band
        Frequency band in Hz used for fitting.
    x0
        Optional initial guess (x1, x2) in meters.
    min_spacing
        Minimum allowed spacing x1 - x2 in meters.
    """
    _validate_sample_for_fit(sample)

    h_exp = np.asarray(sample.tf_corrected)
    freqs = np.asarray(sample.freqs)

    if h_exp.shape != freqs.shape:
        raise ValueError("sample.tf_corrected and sample.freqs must have the same shape.")

    low, high = fit_band
    band = (freqs > 0) & (freqs >= low) & (freqs <= high)
    freqs_fit = freqs[band]
    h_exp_fit = h_exp[band]

    if freqs_fit.size < 20:
        raise ValueError("Too few frequency points in fit band.")

    if x0 is None:
        x0_arr = np.array([sample.tube.further_mic_dist, sample.tube.closer_mic_dist], dtype=float)
    else:
        x0_arr = np.array(x0, dtype=float)

    def objective(x: np.ndarray) -> float:
        x1, x2 = float(x[0]), float(x[1])

        if not (0.01 <= x2 <= 0.20 and 0.01 <= x1 <= 0.25 and x1 > x2 + min_spacing):
            return 1e9

        h_th = _rigid_tf_theoretical(
            freqs_fit,
            sample.temperature,
            x1,
            x2,
            sample.tube.diameter,
        )
        mag_err = np.log(np.abs(h_exp_fit) + 1e-15) - np.log(np.abs(h_th) + 1e-15)
        ph_err = np.unwrap(np.angle(h_exp_fit)) - np.unwrap(np.angle(h_th))
        return float(np.mean(mag_err**2) + 0.5 * np.mean(ph_err**2))

    res = minimize(
        objective,
        x0=x0_arr,
        method="Nelder-Mead",
        options={"maxiter": 1500, "xatol": 1e-8, "fatol": 1e-11},
    )

    x1_fit, x2_fit = float(res.x[0]), float(res.x[1])
    h_theory = _rigid_tf_theoretical(
        freqs_fit,
        sample.temperature,
        x1_fit,
        x2_fit,
        sample.tube.diameter,
    )

    return MicPositionFitResult(
        x1=x1_fit,
        x2=x2_fit,
        spacing=x1_fit - x2_fit,
        objective=float(res.fun),
        success=bool(res.success),
        n_iter=int(getattr(res, "nit", -1)),
        h_theory=h_theory,
        h_exp_fit=h_exp_fit,
        freqs_fit=freqs_fit,
    )


@dataclass
class PhaseDelayFitResult:
    """Fitted interchannel time delay and corrected quantities for rigid termination."""

    delay_s: float
    """Fitted interchannel delay in seconds: H_corrected = H_measured * exp(+j*2π*f*delay_s)."""
    gain: float
    """Fitted amplitude correction factor: H_corrected = gain * H_measured * exp(+j*2π*f*delay_s)."""
    tf_corrected: np.ndarray
    """Delay-corrected transfer function over the full measured frequency axis."""
    r: np.ndarray
    """Reflection factor computed from the corrected TF (fit band)."""
    alpha: np.ndarray
    """Absorption coefficient from the corrected TF (fit band)."""
    r_uncorrected: np.ndarray
    """Reflection factor without correction (fit band), for comparison."""
    alpha_uncorrected: np.ndarray
    """Absorption coefficient without correction (fit band), for comparison."""
    freqs: np.ndarray
    """Frequencies used for R and alpha (fit band, positive)."""
    objective: float
    success: bool


def _rigid_tf_geometric(freqs: np.ndarray, temp_c: float, x1: float, x2: float) -> np.ndarray:
    """Theoretical rigid-termination TF using real (lossless) wavenumber.

    Used internally for phase delay fitting where a consistent real-k model
    is needed.  For mic-position fitting the full model (with attenuation) is
    used instead.
    """
    c0 = calc_speed_sound(temp_c)
    k = calc_wavenumber(c0, freqs)
    s = x1 - x2
    tf_i = np.exp(-1j * k * s)
    tf_r = np.exp(1j * k * s)
    g = np.exp(-2j * k * x1)
    return (tf_i + g * tf_r) / (1.0 + g + 1e-15)


def fit_phase_delay_rigid(
    sample,
    fit_band: tuple[float, float] = (80.0, 4000.0),
) -> PhaseDelayFitResult:
    """Fit a fractional interchannel time delay from rigid-termination data.

    A linear phase ramp in H₁₂ relative to the theoretical rigid TF corresponds
    to a small interchannel delay τ. This is the correct correction for an α curve
    that appears linear on a log-frequency axis.

    The delay is extracted by linear regression on the unwrapped phase residual:
        phase(H_meas) - phase(H_theory) ≈ -2π f τ
        ⟹  τ = -slope / (2π)   (no iteration required)

    The gain correction (amplitude) is the mean ratio |H_meas| / |H_theory| in the fit band.

    The corrected TF is:
        H_corrected(f) = gain * H_measured(f) * exp(+j * 2π * f * delay_s)

    Parameters
    ----------
    sample
        :class:`imptube.tube.Sample` instance with measured TF.
    fit_band
        Frequency band (Hz) used for the fit.
    """
    _validate_sample_for_fit(sample)

    h12 = np.asarray(sample.tf_corrected)
    freqs = np.asarray(sample.freqs)

    if h12.shape != freqs.shape:
        raise ValueError("sample.tf_corrected and sample.freqs must have the same shape.")

    low, high = fit_band
    band = (freqs > 0) & (freqs >= low) & (freqs <= high)
    f_fit = freqs[band]
    h_fit = h12[band]

    if f_fit.size < 20:
        raise ValueError("Too few frequency points in fit band.")

    x1 = sample.tube.further_mic_dist
    x2 = sample.tube.closer_mic_dist
    diameter = sample.tube.diameter
    temp_c = sample.temperature
    c0 = calc_speed_sound(temp_c)
    s = x1 - x2

    h_theory = _rigid_tf_geometric(f_fit, temp_c, x1, x2)

    def _r_from_h(h: np.ndarray) -> np.ndarray:
        k_ = calc_wavenumber(c0, f_fit)
        tf_i_ = np.exp(-1j * k_ * s)
        tf_r_ = np.exp(1j * k_ * s)
        denom = tf_r_ - h
        denom = np.where(np.abs(denom) < 1e-30, 1e-30, denom)
        return (h - tf_i_) / denom * np.exp(2j * k_ * x1)

    r_unc = _r_from_h(h_fit)
    alpha_unc = 1.0 - np.abs(r_unc) ** 2

    # Time delay: linear regression on the unwrapped phase of H_meas/H_theory
    # If H_meas = H_theory * exp(-j2πfτ), then angle(H_meas/H_theory) = -2πfτ
    # polyfit on angular freq ω = 2πf gives slope = -τ
    ratio = h_fit / (h_theory + 1e-30)
    phase_residual = np.unwrap(np.angle(ratio))
    coeffs = np.polyfit(2.0 * np.pi * f_fit, phase_residual, 1)
    # coeffs[0] = slope = -τ, coeffs[1] = constant (unwrap offset, ignored)
    delay_fit = float(-coeffs[0])

    # Residual slope after delay correction (quality check)
    phase_corrected_residual = phase_residual + 2.0 * np.pi * f_fit * delay_fit
    residual_rms = float(np.std(phase_corrected_residual))

    # Gain: mean magnitude ratio
    gain_fit = float(np.mean(np.abs(h_fit) / (np.abs(h_theory) + 1e-30)))

    # Apply corrections
    phase_full = np.exp(1j * 2.0 * np.pi * freqs * delay_fit)
    tf_corrected_full = gain_fit * h12 * phase_full

    h_corr_fit = gain_fit * h_fit * np.exp(1j * 2.0 * np.pi * f_fit * delay_fit)
    r_corr = _r_from_h(h_corr_fit)
    alpha_corr = 1.0 - np.abs(r_corr) ** 2

    return PhaseDelayFitResult(
        delay_s=delay_fit,
        gain=gain_fit,
        tf_corrected=tf_corrected_full,
        r=r_corr,
        alpha=alpha_corr,
        r_uncorrected=r_unc,
        alpha_uncorrected=alpha_unc,
        freqs=f_fit,
        objective=residual_rms,
        success=True,
    )


@dataclass
class LoopbackDelayResult:
    """Result of a loopback interchannel delay test."""

    delay_s: float
    """Fitted delay τ in seconds: channel 2 lags channel 1 by τ."""
    gain: float
    """Mean |H12| in the fit band (should be ~1.0 for a true loopback)."""
    freqs: np.ndarray
    """Frequency axis (positive frequencies only, fit band)."""
    tf: np.ndarray
    """Measured loopback transfer function H12 = P2/P1 (full axis)."""
    phase_residual: np.ndarray
    """Unwrapped phase of H12 minus the fitted linear ramp (fit band), in rad."""
    objective: float
    """RMS of phase_residual after delay removal (rad)."""


def loopback_delay_test(
    measurement,
    fit_band: tuple[float, float] = (100.0, 10000.0),
    n_avg: int = 1,
) -> LoopbackDelayResult:
    """Measure and fit the interchannel time delay via a loopback recording.

    Connect the audio interface output to **both** input channels (Y-splitter)
    and call this function.  Both channels record the same signal simultaneously;
    the transfer function H₁₂ = P₂/P₁ should ideally be 1 at all frequencies.
    Any residual phase slope corresponds to a fractional-sample timing offset
    between the two ADC channels.

    The delay is extracted by linear regression:
        phase(H₁₂) ≈ -2π f τ  ⟹  τ = -slope / (2π)

    Parameters
    ----------
    measurement
        :class:`imptube.tube.Measurement` instance (already configured with
        correct device and sample rate).
    fit_band
        Frequency band in Hz used for fitting the phase slope.
        Use a range where the loopback SNR is high (avoid subsonic / extreme HF).
    n_avg
        Number of repeated play/record cycles to average before computing H₁₂.
        Defaults to 1 (the internally configured ``sub_measurements`` averaging
        already runs inside ``measure()``).

    Returns
    -------
    LoopbackDelayResult
    """
    from .signal_proc import frequencies, stereo_to_spectra, transfer_function

    # Play the sweep and record both channels simultaneously
    data_sum = None
    for _ in range(n_avg):
        data, fs = measurement.measure(1)
        data_arr = np.asarray(data)  # shape (n_samples, 2)
        if data_sum is None:
            data_sum = data_arr.astype(np.float64)
        else:
            data_sum += data_arr

    data_avg = data_sum / n_avg

    p1, p2 = stereo_to_spectra(data_avg.T)
    freqs_full = frequencies(p1, measurement.fs)

    # H12 = P2 / P1 (cross-spectrum estimator, same as transfer_function)
    h12 = transfer_function(p1, p2)

    # Restrict to positive-frequency fit band
    low, high = fit_band
    band = (freqs_full > 0) & (freqs_full >= low) & (freqs_full <= high)
    f_fit = freqs_full[band]
    h_fit = h12[band]

    if f_fit.size < 20:
        raise ValueError(
            f"Too few frequency points in fit band {fit_band}. "
            "Widen the band or check the recording."
        )

    # Linear regression: phase(H12) = -2π f τ  =>  slope = -τ
    phase = np.unwrap(np.angle(h_fit))
    coeffs = np.polyfit(2.0 * np.pi * f_fit, phase, 1)
    delay = float(-coeffs[0])

    phase_residual = phase + 2.0 * np.pi * f_fit * delay
    residual_rms = float(np.std(phase_residual))
    gain = float(np.mean(np.abs(h_fit)))

    return LoopbackDelayResult(
        delay_s=delay,
        gain=gain,
        freqs=f_fit,
        tf=h12,
        phase_residual=phase_residual,
        objective=residual_rms,
    )
