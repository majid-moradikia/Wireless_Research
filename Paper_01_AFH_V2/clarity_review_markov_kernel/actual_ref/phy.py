"""Notebook 01. Link budget with two receiver windows and the frozen GFSK curves.

The table generating experiment used ideal synchronization and Gaussian-equivalent
disturbance. This module consumes the calibrated simulation grid without rerunning
the historical bit experiments. Internally powers are in watts and frequency in MHz
except the receiver FIR design, whose rates and bandwidth are in Hz.
"""

from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.signal import freqz, firwin
from scipy.special import expit, logit

FS = 8e6
BANDWIDTH = 1e6


def ble_frequencies_mhz() -> np.ndarray:
    """Map channel indices 0..36 to MHz, omitting the advertising frequencies."""
    k = np.arange(37)
    return np.where(k <= 10, 2404 + 2 * k, 2406 + 2 * k).astype(float)


def dbm_to_w(x):
    """Convert dBm to linear watts before adding noise and interference."""
    return 1e-3 * 10 ** (np.asarray(x, dtype=float) / 10)


def watts_to_dbm(x):
    """Return dBm, allowing zero watts to map to negative infinity."""
    with np.errstate(divide="ignore"):
        return 10 * np.log10(np.asarray(x, dtype=float) / 1e-3)


def wifi_psd_shape(f_mhz, center_mhz=2437.0, width_mhz=20.0, roll_mhz=4.0):
    """Raised-cosine illustrative template, NOT an IEEE spectral mask.

    Width is measured between half-height points, roll is full width of each
    transition. Vanishes outside width/2 + roll/2. Not an exact OFDM waveform.
    """
    x = np.abs(np.asarray(f_mhz, dtype=float) - center_mhz)
    assert 0 < roll_mhz <= width_mhz
    lo = (width_mhz - roll_mhz) / 2
    hi = (width_mhz + roll_mhz) / 2
    u = np.clip((x - lo) / (hi - lo), 0, 1)
    return 0.5 * (1 + np.cos(np.pi * u))


def receive_filter() -> np.ndarray:
    """Return the 81-tap unit-gain receiver FIR constrained to 1 MHz ENBW."""

    # Linear-phase baseband FIR with equivalent noise bandwidth 1 MHz
    # (two-sided complex baseband), i.e. integral |H(f)|^2 df.
    def taps(cutoff):
        return firwin(81, cutoff, fs=FS, window=("kaiser", 7.0))

    cutoff = brentq(lambda c: FS * np.sum(taps(c) ** 2) - BANDWIDTH, 0.35e6, 0.75e6)
    return taps(cutoff)


def filter_response() -> tuple[np.ndarray, np.ndarray]:
    """Sample frequency (MHz) and squared gain over the complex baseband."""
    h = receive_filter()
    f, H = freqz(h, worN=16385, fs=FS, include_nyquist=True)
    f = np.r_[-f[:0:-1], f]
    gain = np.r_[abs(H[:0:-1]) ** 2, abs(H) ** 2]
    np.testing.assert_allclose(np.trapezoid(gain, f), BANDWIDTH, rtol=1e-10)
    return f / 1e6, gain


def filter_coupling(f_ble, center: float) -> np.ndarray:
    """Integrate original illustrative PSD through the actual receive FIR.
    Set gain zero beyond modeled baseband Nyquist (ideal anti-alias front end).
    """
    f, g = filter_response()
    grid = np.linspace(center - 12, center + 12, 4001)
    norm = np.trapezoid(wifi_psd_shape(grid, center), grid)
    return np.trapezoid(wifi_psd_shape(np.asarray(f_ble)[:, None] + f, center) * g, f, axis=1) / norm


def per(sinr_db, table: pd.DataFrame, column: str):
    """Evaluate the nominal smoothed PER in log-odds, holding the outermost nodes.

    Input SINR may be scalar or any shape. 'table' contains one packet length,
    sorted by increasing dB. Each returned element is a probability in (0, 1).
    """
    y = np.clip(table[column].to_numpy(), 1e-12, 1 - 1e-12)
    return expit(np.interp(sinr_db, table.sinr_db.to_numpy(), logit(y)))


class Radio:
    """Potential subevent link budget. Inputs are fractions of receiver windows."""

    def __init__(self, cfg: dict, fixtures: Path):
        link = cfg["link"]
        ext, loc = (cfg["traffic"][s] for s in ("external", "collocated"))
        if (link["wifi_psd_width_mhz"], link["wifi_psd_roll_mhz"]) != (20, 4):
            raise ValueError("Legacy filter_coupling assumes 20 MHz with 4 MHz roll")
        if cfg["traffic"]["local_radiation_to_earbud_enabled"]:
            raise ValueError("Pilot local source affects only phone")
        if link["per_variant"] != "nominal":
            raise ValueError("Only the nominal table is enabled in this pilot")
        # Keep the Stage 20 binary64 conversions, including the historical
        # pandas ACK parser. The DATA lookup originally used Python float().
        folder = Path(fixtures)
        data = pd.read_csv(folder / Path(link["data_per_csv"]).name, float_precision="round_trip")
        self.data_table = data[data.bit_block_length == cfg["ble"]["data_bits"]].copy()
        self.ack_table = pd.read_csv(folder / Path(link["ack_per_csv"]).name)
        for rows, col in [(self.data_table, "per_jeffreys"), (self.ack_table, "per_jeffreys_monotone")]:
            if (
                not np.array_equal(rows.sinr_db, np.arange(-8, 33, 2))
                or not (rows.n_packets == 8000).all()
                or not rows[col].is_monotonic_decreasing
                or not rows[col].between(0, 1, inclusive="neither").all()
            ):
                raise ValueError("Invalid reference PER table")
        self.freq = ble_frequencies_mhz()
        phase = (
            link["second_path_phase_rad"]
            - 2 * np.pi * (self.freq - link["reference_frequency_mhz"]) * link["second_path_delay_ns"] * 1e-3
        )
        rho = link["second_path_relative_amplitude"]
        gain = abs(1 + rho * np.exp(1j * phase)) ** 2 / (1 + rho**2)
        self.data = dbm_to_w(link["desired_data_ref_dbm"]) * gain
        self.ack = dbm_to_w(link["desired_ack_ref_dbm"]) * gain
        thermal = 1.380649e-23 * link["thermal_temperature_kelvin"] * link["rx_enbw_hz"]
        self.ne = thermal * 10 ** (link["earbud_noise_figure_db"] / 10)
        self.noise_phone = thermal * 10 ** (link["phone_noise_figure_db"] / 10)

        self.eta = filter_coupling(self.freq, ext["center_mhz"])
        self.eta_local = filter_coupling(self.freq, loc["center_mhz"])
        self.ext_e = self.eta * dbm_to_w(ext["on_total_rx_power_earbud_dbm"])
        self.ext_p = self.eta * dbm_to_w(ext["on_total_rx_power_phone_dbm"])
        peak_power = dbm_to_w(loc["effective_peak_in_channel_leakage_phone_dbm"])
        self.leak = (self.eta_local / self.eta_local.max()) * peak_power
        self.busy_gain = 10 ** (-loc["full_busy_desensitization_phone_db"] / 10)

    def lookup(self, sinr_db, direction: str):
        """Map SINR in dB to 560-bit DATA or 80-bit ACK error probability."""
        if direction == "DATA":
            return per(sinr_db, self.data_table, "per_jeffreys")
        if direction == "ACK":
            return per(sinr_db, self.ack_table, "per_jeffreys_monotone")
        raise ValueError("Expected DATA or ACK")

    def eval(self, k, xd, xa, ya) -> tuple:
        """Same hop in both directions, distinct external fractions xd and xa.

        Each input can be scalar or broadcastable to the common output shape.
        ya is the collocated ACK fraction and changes both gain and leakage.
        Return DATA SINR and ACK SINR (dB), then the two error probabilities.
        For example eval(14, 1., 1., 1.) describes both sources fully active.
        """
        k, xd, xa, ya = np.broadcast_arrays(k, xd, xa, ya)
        if k.dtype.kind not in "iu" or np.any((k < 0) | (k >= len(self.freq))):
            raise ValueError("Invalid BLE channel")
        for fraction in (xd, xa, ya):
            if not np.all((fraction >= 0) & (fraction <= 1)):
                raise ValueError("Invalid busy fraction")
        gain = (1 - ya) + ya * self.busy_gain
        sd = 10 * np.log10(self.data[k] / (self.ne + self.ext_e[k] * xd))
        sa = 10 * np.log10(self.ack[k] * gain / (self.noise_phone + self.ext_p[k] * xa + self.leak[k] * ya))
        return sd, sa, self.lookup(sd, "DATA"), self.lookup(sa, "ACK")

    def channel_rows(self, scenario):
        """Conditional, full-window OFF/ON states. Zero watts gives -inf dBm."""
        rows = []
        ext, loc = scenario["external_enabled"], scenario["collocated_enabled"]
        for x, y in product(range(1 + ext), range(1 + loc)):
            state = f"ext_{'on' if x else 'off'}_local_{'on' if y else 'off'}"
            sd, sa, qd, qa = self.eval(np.arange(len(self.freq)), x, x, y)
            for k, mhz in enumerate(self.freq):
                rows.append(
                    dict(
                        scenario=scenario["id"],
                        channel=k,
                        center_mhz=mhz,
                        desired_data_dbm=watts_to_dbm(self.data[k]),
                        desired_ack_dbm=watts_to_dbm(self.ack[k]),
                        noise_earbud_dbm=watts_to_dbm(self.ne),
                        noise_phone_dbm=watts_to_dbm(self.noise_phone),
                        external_earbud_on_dbm=watts_to_dbm(ext * self.ext_e[k]),
                        external_phone_on_dbm=watts_to_dbm(ext * self.ext_p[k]),
                        local_phone_on_dbm=watts_to_dbm(loc * self.leak[k]),
                        eta_external=self.eta[k],
                        eta_local=self.eta_local[k],
                        local_normalized_coupling=self.eta_local[k] / self.eta_local.max(),
                        activity_state=state,
                        external_on=x,
                        local_on=y,
                        sinr_data_db=sd[k],
                        sinr_ack_db=sa[k],
                        per_data=qd[k],
                        per_ack=qa[k],
                    )
                )
        return rows
