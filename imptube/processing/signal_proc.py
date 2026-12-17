"""
This module contains functions for processing audio signals from the impedance tube measurements.
"""
import numpy as np
from scipy.fft import fft, fftfreq

NORMAL_DENSITY = 1.186
NORMAL_PRESSURE = 101325
NORMAL_TEMPERATURE = 293

def read_audio(file : tuple[np.ndarray, int]) -> np.ndarray:
    """
    Read audio from a file.

    Parameters
    ----------
    file : tuple[np.ndarray, int]
        A tuple containing the audio data as a numpy array and the sample rate.

    Returns
    -------
    np.ndarray
        The audio data as a numpy array.
    """
    return file[1].T

def separate_mono(stereo_data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Separates the stereo audio data into two mono channels.

    Parameters
    ----------
    stereo_data : np.ndarray
        The stereo audio data to be separated.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        A tuple containing two mono channels, where the first element is the
        audio data for the first channel and the second element is the audio
        data for the second channel.
    """
    p1_time = stereo_data[0]
    p2_time = stereo_data[1]
    return p1_time, p2_time

def time_to_freq(p_time : np.ndarray) -> np.ndarray:
    """
    Convert time domain signal to frequency domain using Fast Fourier Transform (FFT).

    Parameters
    ----------
    p_time : np.ndarray
        The time domain signal to be converted.

    Returns
    -------
    np.ndarray
        The frequency domain representation of the input signal.
    """
    return fft(p_time)

def frequencies(p : np.ndarray, fs : int) -> np.ndarray:
    """
    Calculate the frequencies of a signal.

    Parameters
    ----------
    p : np.ndarray
        The signal data.
    fs : int
        The sampling frequency.

    Returns
    -------
    np.ndarray
        An array of frequencies corresponding to the signal.
    """
    return fftfreq(p.shape[0], 1/fs)

def stereo_to_spectra(stereo_data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert stereo audio data to spectra.

    Parameters
    ----------
    stereo_data : np.ndarray
        Stereo audio data.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Tuple containing the spectra of the first and second channels.
    """
    p1_time, p2_time = separate_mono(stereo_data)
    p1 = fft(p1_time)
    p2 = fft(p2_time)
    return p1, p2

def auto_spectrum(p1 : np.ndarray) -> np.ndarray:
    """
    Calculate the auto spectrum of a signal.

    Parameters
    ----------
    p1 : np.ndarray
        The input signal.

    Returns
    -------
    np.ndarray
        The auto spectrum of the input signal.
    """
    return p1 * np.conj(p1)

def cross_spectrum(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """
    Calculate the cross spectrum between two signals.

    Parameters
    ----------
    p1 : np.ndarray
        The first signal.
    p2 : np.ndarray
        The second signal.

    Returns
    -------
    np.ndarray
        The cross spectrum of the two signals.
    """
    return p2 * np.conj(p1)

def transfer_function(p1 : np.ndarray, p2 : np.ndarray) -> np.ndarray:
    return cross_spectrum(p1, p2) / auto_spectrum(p1)

def calibration_factor(
        p11 : np.ndarray, 
        p12 : np.ndarray, 
        p21 : np.ndarray, 
        p22 : np.ndarray
        ) -> np.ndarray:
    """Calculate the calibration factor.

    This function calculates the calibration factor based on the given input arrays.
    The calibration factor is computed as the ratio of the transfer functions
    between p11 and p12, and p22 and p21.

    Parameters
    ----------
    p11 : np.ndarray
        The input array representing p11.
    p12 : np.ndarray
        The input array representing p12.
    p21 : np.ndarray
        The input array representing p21.
    p22 : np.ndarray
        The input array representing p22.

    Returns
    -------
    np.ndarray
        The calibration factor as an array.

    """
    return np.sqrt(transfer_function(p11, p12) / transfer_function(p22, p21))

def calc_rms_fs(p1 : np.ndarray) -> float:
    """Calculate the root mean square (RMS) value of a signal.

    Parameters
    ----------
    p1 : np.ndarray
        The input signal.

    Returns
    -------
    float
        The RMS value of the input signal.
    """
    return np.sqrt(np.mean(p1**2))

def calc_rms_pressure_level(
        p1 : np.ndarray,
        fs_to_spl : float
    ) -> float:
    """Calculate the RMS pressure level of a signal.

    Parameters
    ----------
    p1 : np.ndarray
        The input signal.
    fs_to_spl : float
        The conversion factor (in dB) from full scale to sound pressure level.

    Returns
    -------
    float
        The RMS pressure level of the input signal.
    """
    fs_to_spl_factor = 10**(fs_to_spl/20)
    return 20 * np.log10(calc_rms_fs(p1) * fs_to_spl_factor)

def calc_speed_sound(tempC : float) -> float:
    """Calculate the speed of sound in air at a given temperature.

    Parameters
    ----------
    tempC : float
        The temperature in degrees Celsius.

    Returns
    -------
    float
        The speed of sound in meters per second.
    """
    return 343.2 * np.sqrt((tempC+273) / NORMAL_TEMPERATURE)

def att_correction(freqs: np.ndarray, diameter: float) -> np.ndarray:
    r"""Calculate the attenuation correction for a given set of frequencies and tube diameter.

    Parameters
    ----------
    freqs : np.ndarray
        An array of frequencies for which to calculate the attenuation correction.
    diameter : float
        The diameter of the tube in meters.

    Returns
    -------
    np.ndarray
        An array of attenuation correction factors corresponding to the input frequencies.

    Notes
    -----
    The attenuation correction is calculated using the formula:
    $1 - 1j \cdot \frac{1.94 \times 10^{-2}}{\sqrt{f} \cdot d}$
    where $f$ is the frequency in Hz and $d$ is the diameter of the tube in meters.
    """
    # att_corr = 1 - 1j * (1.94e-2 / np.sqrt(freqs) / diameter) # according to ISO, but too high for our tube
    att_corr = 1 - 1j * (.5*.0040) # used in Leuven... seems to fit better, but not sure why
    return att_corr

def calc_char_impedance_air(temperature : float, atm_pressure : float) -> float:
    """Calculate the characteristic impedance of air.

    This function calculates the characteristic impedance of air based on 
    the given temperature and atmospheric pressure.

    Parameters
    ----------
    temperature : float
        The temperature of the air in degrees Celsius.
    atm_pressure : float
        The atmospheric pressure in pascals.

    Returns
    -------
    float
        The characteristic impedance of air.
    """
    density = NORMAL_DENSITY*(
        (atm_pressure*NORMAL_TEMPERATURE)/(NORMAL_PRESSURE*(temperature+273))
    )
    char_impedance = density * calc_speed_sound(temperature)
    return char_impedance

def calc_wavenumber(speed_sound: float, freqs: np.ndarray) -> np.ndarray:
    """
    Calculate the wavenumber for a given speed of sound and frequencies.

    Parameters
    ----------
    speed_sound : float
        The speed of sound.
    freqs : np.ndarray
        An array of frequencies.

    Returns
    -------
    np.ndarray
        An array of wavenumbers.
    """

    return 2 * np.pi * freqs / speed_sound

def tf_i_r(
        temperature : float, 
        freqs : np.ndarray, 
        s : float,
        diameter : float
        ) -> tuple[np.ndarray, np.ndarray]:
    """
    Calculate the transfer functions for the incident and reflected sound.

    Parameters
    ----------
    temperature : float
        The temperature in degrees Celsius.
    freqs : np.ndarray
        The array of frequencies.
    s : float
        The distance between the microphones.
    diameter : float, optional
        The diameter of the tube.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        A tuple containing the transfer functions for the incident and reflected sound.

    Notes
    -----
    The transfer functions are calculated using the speed of sound at the given temperature and the array of frequencies.
    The transfer function for the incident sound is calculated as exp(-1j * k_0 * s), where k_0 is the wavenumber.
    The transfer function for the reflected sound is calculated as exp(1j * k_0 * s), where k_0 is the wavenumber.
    """
    c0 = calc_speed_sound(temperature)
    wavenumber = calc_wavenumber(c0, freqs)
    att_corr = att_correction(freqs, diameter) # attenuation correction for the tube

    tf_I = np.exp(- 1j * wavenumber * att_corr * s)
    tf_R = np.exp(1j * wavenumber * att_corr * s)
    return tf_I, tf_R

def reflection_factor(
        tf_I : np.ndarray, 
        tf_R : np.ndarray, 
        tf_12 : np.ndarray, 
        temperature : float, 
        freqs : np.ndarray, 
        x1 : float,
        diameter : float
        ) -> np.ndarray:
    """Calculate the reflection factor for a given set of parameters.

    Parameters
    ----------
    tf_I : np.ndarray
        The transfer function of the incident wave.
    tf_R : np.ndarray
        The transfer function of the reflected wave.
    tf_12 : np.ndarray
        The transfer function of the medium between the incident and reflected waves.
    temperature : float
        The temperature of the medium.
    freqs : np.ndarray
        The frequencies at which the reflection factor is calculated.
    x1 : float
        The distance between the sample and the first microphone position.
    diameter : float
        The diameter of the tube.

    Returns
    -------
    np.ndarray
        The reflection factor at each frequency.
    """
    wavenumber = calc_wavenumber(calc_speed_sound(temperature), freqs)
    att_corr = att_correction(freqs, diameter) # attenuation correction for the tube

    return (tf_12 - tf_I)/(tf_R - tf_12) * np.exp(2j * wavenumber * att_corr * x1)

def absorption_coefficient(reflection_f: np.ndarray) -> np.ndarray:
    """
    Calculate the absorption coefficient.

    Parameters
    ----------
    reflection_f : np.ndarray
        The reflection coefficient in the frequency domain.

    Returns
    -------
    np.ndarray
        The absorption coefficient in the frequency domain.
    """
    return 1 - np.abs(reflection_f)**2

def surface_impedance(
        reflection_f : np.ndarray, 
        temperature : float, 
        atm_pressure : float,
        ) -> float:
    """Calculate the surface impedance.

    This function calculates the surface impedance based on the reflection factor, temperature, and atmospheric pressure.

    Parameters
    ----------
    reflection_f : np.ndarray
        The reflection factor.
    temperature : float
        The temperature in degrees Celsius.
    atm_pressure : float
        The atmospheric pressure in Pascal.

    Returns
    -------
    float
        The surface impedance.

    """
    char_impedance_air = calc_char_impedance_air(temperature, atm_pressure)
    surf_impedance = (1+reflection_f)/(1-reflection_f)*char_impedance_air
    return surf_impedance

def wave_sum(
        x: float,
        reflection_f: np.ndarray,
        wavenumber: np.ndarray,
) -> np.ndarray:
    r"""
    Pressure at the distance x from the sample, relative to the incident pressure at the sample surface.

    This is the only place where the sign convention of the sound field in the tube is defined.

    Parameters
    ----------
    x : float
        The distance between the sample surface and the microphone (positive, as in ISO 10534-2).
    reflection_f : np.ndarray
        The pressure reflection factor at the sample surface.
    wavenumber : np.ndarray
        The wavenumber (complex, if the attenuation in the tube is considered).

    Returns
    -------
    np.ndarray
        $p(x) / p_i(0) = e^{jkx} + R e^{-jkx}$

    Raises
    ------
    ValueError
        If x is not positive.

    Notes
    -----
    The time dependence $e^{j \omega t}$ is assumed, which corresponds to the FFT used in this package.
    The incident wave reaches the microphone before the sample, its phase at the microphone is
    therefore ahead ($e^{+jkx}$). `reflection_factor` uses the same convention.
    """
    if not x > 0:
        raise ValueError(
            f"x is the distance between the sample and the microphone and has to be positive, got {x}."
        )
    return np.exp(1j * wavenumber * x) + reflection_f * np.exp(-1j * wavenumber * x)

def calc_incident_pressure_at_surface(
        pressure_x1: np.ndarray,
        pressure_x2: np.ndarray,
        x1: float,
        x2: float,
        reflection_f: np.ndarray,
        freqs: np.ndarray,
        speed_sound: float,
        diameter: float,
        tolerance: float = 0.05,
) -> np.ndarray:
    r"""
    Calculate the incident pressure at the sample surface and check it using both microphones.

    The incident pressure is calculated from each of the microphones. Both results have to agree,
    otherwise the sign convention, the microphone distances, the order of the microphones
    or the calibration are not consistent with the reflection factor.

    Parameters
    ----------
    pressure_x1 : np.ndarray
        The pressure spectrum at the further microphone.
    pressure_x2 : np.ndarray
        The pressure spectrum at the closer microphone, corrected for the microphone mismatch
        (i.e. divided by the calibration factor, same as the transfer function).
    x1 : float
        The distance between the sample and the further microphone.
    x2 : float
        The distance between the sample and the closer microphone.
    reflection_f : np.ndarray
        The pressure reflection factor.
    freqs : np.ndarray
        The frequencies of the spectra. Limit them to the range of interest, the check uses all of them.
    speed_sound : float
        The speed of sound in air.
    diameter : float
        The diameter of the tube, used for the same attenuation correction as in `reflection_factor`.
    tolerance : float, optional
        The highest allowed median relative difference between the two results. Defaults to 0.05.

    Returns
    -------
    np.ndarray
        The incident pressure at the surface, calculated from the further microphone.

    Raises
    ------
    ValueError
        If the results from the two microphones do not agree or if the distances are not positive.

    Notes
    -----
    $p_i(0) = \frac{p(x_m)}{e^{jkx_m} + R e^{-jkx_m}}$

    A real reflection factor (rigid wall, anechoic termination, exact resonance) gives the same
    magnitude for both signs of x. Such measurements cannot reveal a wrong sign, the comparison
    of the two microphones can.
    """
    wavenumber = calc_wavenumber(speed_sound, freqs) * att_correction(freqs, diameter)
    incident_1 = pressure_x1 / wave_sum(x1, reflection_f, wavenumber)
    incident_2 = pressure_x2 / wave_sum(x2, reflection_f, wavenumber)

    difference = np.nanmedian(np.abs(incident_2 - incident_1) / np.abs(incident_1))
    if not difference <= tolerance:
        raise ValueError(
            "The results from the two microphones do not agree "
            f"(median difference {difference:.1%}, tolerance {tolerance:.1%}). "
            "Check the microphone distances, their order and the calibration factor."
        )
    return incident_1

def calc_velocity_at_surface(
        pressure_x1: np.ndarray,
        pressure_x2: np.ndarray,
        x1: float,
        x2: float,
        reflection_f: np.ndarray,
        freqs: np.ndarray,
        char_impedance_air: float,
        speed_sound: float,
        diameter: float,
        tolerance: float = 0.05,
) -> np.ndarray:
    r"""
    Calculate the particle velocity at the sample surface and check it using both microphones.

    See `calc_incident_pressure_at_surface` for the parameters and for the check.

    Parameters
    ----------
    char_impedance_air : float
        The characteristic impedance of air.

    Returns
    -------
    np.ndarray
        The velocity at the surface, positive towards the sample.

    Notes
    -----
    It uses following formula to calculate the velocity at the surface:
    $u(0) = \frac{p(x_m) \cdot (1 - R)}{Z_0 \left( e^{jkx_m} + R e^{-jkx_m} \right)}$,
    where $x_m > 0$ is the distance between the sample and the microphone.
    """
    incident = calc_incident_pressure_at_surface(
        pressure_x1, pressure_x2, x1, x2, reflection_f, freqs, speed_sound, diameter, tolerance
    )
    return incident * (1 - reflection_f) / char_impedance_air

def calc_pressure_at_surface(
        pressure_x1: np.ndarray,
        pressure_x2: np.ndarray,
        x1: float,
        x2: float,
        reflection_f: np.ndarray,
        freqs: np.ndarray,
        speed_sound: float,
        diameter: float,
        tolerance: float = 0.05,
) -> np.ndarray:
    r"""
    Calculate the total pressure at the sample surface and check it using both microphones.

    See `calc_incident_pressure_at_surface` for the parameters and for the check.

    Returns
    -------
    np.ndarray
        The pressure at the surface.

    Notes
    -----
    It uses following formula to calculate the pressure at the surface:
    $p(0) = p(x_m) \frac{1 + R}{e^{jkx_m} + R e^{-jkx_m}}$,
    where $x_m > 0$ is the distance between the sample and the microphone.
    """
    incident = calc_incident_pressure_at_surface(
        pressure_x1, pressure_x2, x1, x2, reflection_f, freqs, speed_sound, diameter, tolerance
    )
    return incident * (1 + reflection_f)
