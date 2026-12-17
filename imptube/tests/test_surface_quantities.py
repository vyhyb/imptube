"""Sound field in the tube: sign convention and the check using both microphones."""
import numpy as np
import pytest

from imptube.processing.signal_proc import (
    att_correction,
    calc_incident_pressure_at_surface,
    calc_pressure_at_surface,
    calc_speed_sound,
    calc_velocity_at_surface,
    calc_wavenumber,
    reflection_factor,
    tf_i_r,
    wave_sum,
)

TEMP, DIAMETER, Z0 = 20.0, 0.1, 412.0
X1, X2 = 0.55, 0.15
FREQS = np.linspace(50, 400, 200)
SPEED = calc_speed_sound(TEMP)
INCIDENT = 2.0 * np.exp(0.3j)


def synthetic_field(delay=0.4):
    """Spectra at both microphones, built from the travel times and not from `wave_sum`."""
    r_true = 0.8 * np.exp(1j * (delay - FREQS / 80))
    k = calc_wavenumber(SPEED, FREQS) * att_correction(FREQS, DIAMETER)
    p1, p2 = (
        INCIDENT * np.exp(1j * k * x)               # passes the microphone before the sample
        + INCIDENT * r_true * np.exp(-1j * k * x)   # returns to the microphone later
        for x in (X1, X2)
    )
    return p1, p2, r_true


def measured_reflection_factor(p1, p2):
    tf_i, tf_r = tf_i_r(TEMP, FREQS, X1 - X2, DIAMETER)
    return reflection_factor(tf_i, tf_r, p2 / p1, TEMP, FREQS, X1, DIAMETER)


def test_reflection_factor_and_surface_quantities_share_one_convention():
    p1, p2, r_true = synthetic_field()
    r = measured_reflection_factor(p1, p2)
    args = (p1, p2, X1, X2, r, FREQS)
    np.testing.assert_allclose(r, r_true)
    np.testing.assert_allclose(
        calc_incident_pressure_at_surface(*args, SPEED, DIAMETER), INCIDENT)
    np.testing.assert_allclose(
        calc_velocity_at_surface(*args, Z0, SPEED, DIAMETER), INCIDENT * (1 - r_true) / Z0)
    np.testing.assert_allclose(
        calc_pressure_at_surface(*args, SPEED, DIAMETER), INCIDENT * (1 + r_true))


def test_opposite_sign_is_detected():
    """Conjugated r has the same effect on the magnitude as the wrong sign of x."""
    p1, p2, r_true = synthetic_field()
    with pytest.raises(ValueError, match="two microphones"):
        calc_velocity_at_surface(p1, p2, X1, X2, np.conj(r_true), FREQS, Z0, SPEED, DIAMETER)


def test_swapped_microphones_and_wrong_distance_are_detected():
    p1, p2, r = synthetic_field()
    with pytest.raises(ValueError, match="two microphones"):
        calc_velocity_at_surface(p2, p1, X1, X2, r, FREQS, Z0, SPEED, DIAMETER)
    with pytest.raises(ValueError, match="two microphones"):
        calc_velocity_at_surface(p1, p2, X1 + 0.1, X2, r, FREQS, Z0, SPEED, DIAMETER)


@pytest.mark.parametrize("x", [-0.55, 0.0, float("nan")])
def test_distance_has_to_be_positive(x):
    with pytest.raises(ValueError, match="positive"):
        wave_sum(x, np.array([0.5j]), np.array([1.0]))


def test_real_reflection_factor_hides_the_sign():
    """Why a rigid wall or a resonance cannot be used for checking the sign."""
    k = calc_wavenumber(SPEED, FREQS)
    for r in (0.0, 1.0, -0.6):
        wrong = np.exp(-1j * k * X1) + r * np.exp(1j * k * X1)
        np.testing.assert_allclose(np.abs(wave_sum(X1, r, k)), np.abs(wrong))
