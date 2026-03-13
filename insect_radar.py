"""
insect_radar.py — AWR6843AOPEVM Insect Micro-Doppler Radar
===========================================================
Connects to the TI AWR6843AOPEVM over USB (two virtual COM ports), sends the
custom radar profile, then continuously parses the binary TLV stream and feeds
a real-time matplotlib dashboard.

Micro-Doppler principle
-----------------------
When a radar illuminates a body whose parts vibrate (insect wings), the
time-varying Doppler shift of the wings wraps around the body's mean radial
velocity and creates spectral sidebands at multiples of the wingbeat frequency:

    f_D(t) = (2/λ) · [v_body + A_wing · ω_wb · cos(ω_wb · t + φ)]

Taking the STFT of the Doppler-time signal at the insect's range bin reveals
the wingbeat frequency and its harmonics, enabling species identification.

Usage
-----
    python insect_radar.py --cmd COM3 --data COM4 --cfg insect_radar_profile.cfg

Dependencies
------------
    pip install pyserial numpy matplotlib scipy
"""

from __future__ import annotations

import argparse
import logging
import queue
import struct
import threading
import time
from collections import deque
from pathlib import Path

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import serial
from scipy.signal import stft as scipy_stft

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("insect_radar")

# ---------------------------------------------------------------------------
# Radar frame header constants  (mmWave SDK 3.x / Out-of-Box Demo format)
# ---------------------------------------------------------------------------

# The sync word the sensor prepends to every frame.
# In the byte stream: 02 01 04 03 06 05 08 07
MAGIC_WORD = b"\x02\x01\x04\x03\x06\x05\x08\x07"
MAGIC_WORD_LEN = 8

# Header is parsed as a sequence of uint32 / uint16 fields (little-endian).
# Layout (bytes 0..39 after the magic word):
#   version            uint32   4
#   totalPacketLen     uint32   4
#   platform           uint32   4
#   frameNumber        uint32   4
#   timeCpuCycles      uint32   4
#   numDetectedObj     uint32   4
#   numTLVs            uint32   4
#   subFrameNumber     uint32   4
#   ── total after magic word:  32 bytes ──
HEADER_FORMAT = "<IIIIIIII"  # 8 × uint32 = 32 bytes
HEADER_LEN = struct.calcsize(HEADER_FORMAT)  # 32
FRAME_HEADER_TOTAL = MAGIC_WORD_LEN + HEADER_LEN  # 40 bytes

# TLV (Type-Length-Value) sub-header: two uint32 fields
TLV_HEADER_FORMAT = "<II"  # type, length
TLV_HEADER_LEN = struct.calcsize(TLV_HEADER_FORMAT)  # 8 bytes

# TLV type codes (from mmWave SDK mmw_output.h)
TLV_DETECTED_POINTS    = 1   # CFAR point cloud (x,y,z,doppler as float32)
TLV_RANGE_PROFILE      = 2   # Log-magnitude range profile (uint16 per bin)
TLV_NOISE_PROFILE      = 3   # Noise floor (uint16 per range bin)
TLV_RANGE_DOPPLER_MAP  = 5   # Range-Doppler heat map (uint16, log scale)
TLV_STATS              = 6   # Frame timing statistics

# Detected-point TLV descriptor (prepended before the point array)
# uint16 numDetectedObj, uint16 xyzQFormat
POINT_CLOUD_DESCRIPTOR_FORMAT = "<HH"
POINT_CLOUD_DESCRIPTOR_LEN = struct.calcsize(POINT_CLOUD_DESCRIPTOR_FORMAT)

# Each CFAR-detected point: x, y, z (metres), doppler (m/s) as float32
POINT_FORMAT = "<ffff"
POINT_LEN = struct.calcsize(POINT_FORMAT)  # 16 bytes

# ---------------------------------------------------------------------------
# Radar parameter derivations from the .cfg file
# (kept as named constants so the parser can convert raw bin indices to SI)
# ---------------------------------------------------------------------------

START_FREQ_GHZ   = 60.25           # GHz
SLOPE_MHZ_US     = 70.0            # MHz/µs  → 70e12 Hz/s
IDLE_TIME_US     = 7.0             # µs
ADC_START_US     = 6.0            # µs
RAMP_END_US      = 58.0           # µs
NUM_ADC_SAMPLES  = 256
ADC_SAMPLE_RATE  = 5.0e6          # sps  (5000 ksps)
NUM_TX           = 2               # TDM-MIMO TX antennas
NUM_LOOPS        = 128             # loops per frame
FRAME_PERIOD_MS  = 33.33          # ms

# Derived
LAMBDA_M         = 3e8 / (START_FREQ_GHZ * 1e9)     # ≈ 4.975 mm
SLOPE_HZ_S       = SLOPE_MHZ_US * 1e12               # Hz/s
ADC_WINDOW_S     = (RAMP_END_US - ADC_START_US) * 1e-6
BANDWIDTH_HZ     = SLOPE_HZ_S * ADC_WINDOW_S         # ≈ 3.64 GHz
RANGE_RES_M      = 3e8 / (2 * BANDWIDTH_HZ)          # ≈ 4.12 cm
MAX_RANGE_M      = (3e8 * ADC_SAMPLE_RATE) / (2 * SLOPE_HZ_S)  # ≈ 10.71 m

CHIRP_PERIOD_S   = (IDLE_TIME_US + RAMP_END_US) * 1e-6  # 65 µs
# In TDM-MIMO the slow-time step is N_TX × Tc (one full TX cycle)
SLOW_TIME_S      = NUM_TX * CHIRP_PERIOD_S           # 130 µs
NUM_DOPPLER_BINS = NUM_LOOPS                          # 128

VEL_RES_M_S      = LAMBDA_M / (2 * NUM_DOPPLER_BINS * SLOW_TIME_S)  # ≈ 0.149 m/s
MAX_VEL_M_S      = LAMBDA_M / (4 * SLOW_TIME_S)                      # ≈ 9.57 m/s

# Axis vectors used by the visualiser
RANGE_AXIS   = np.linspace(0, MAX_RANGE_M, NUM_ADC_SAMPLES)          # metres
DOPPLER_AXIS = np.linspace(-MAX_VEL_M_S, MAX_VEL_M_S, NUM_DOPPLER_BINS)  # m/s


def print_radar_params() -> None:
    """Print the derived radar parameters for verification."""
    log.info("=" * 60)
    log.info("  AWR6843AOPEVM — Insect micro-Doppler radar parameters")
    log.info("=" * 60)
    log.info(f"  Wavelength         λ = {LAMBDA_M*1e3:.3f} mm")
    log.info(f"  Bandwidth          B = {BANDWIDTH_HZ/1e9:.3f} GHz")
    log.info(f"  Range resolution  ΔR = {RANGE_RES_M*100:.2f} cm")
    log.info(f"  Max range       R_max = {MAX_RANGE_M:.2f} m")
    log.info(f"  Chirp period      Tc  = {CHIRP_PERIOD_S*1e6:.1f} µs")
    log.info(f"  Slow-time step         = {SLOW_TIME_S*1e6:.1f} µs  (2 TX TDM)")
    log.info(f"  Doppler bins           = {NUM_DOPPLER_BINS}")
    log.info(f"  Velocity resolution Δv = {VEL_RES_M_S:.3f} m/s")
    log.info(f"  Max velocity    v_max  = ±{MAX_VEL_M_S:.2f} m/s")
    log.info(f"  Frame period           = {FRAME_PERIOD_MS:.2f} ms  (~{1000/FRAME_PERIOD_MS:.1f} fps)")
    log.info("=" * 60)


# ---------------------------------------------------------------------------
# Serial port helpers
# ---------------------------------------------------------------------------

def open_serial_ports(
    cmd_port: str,
    data_port: str,
    cmd_baud: int = 115200,
    data_baud: int = 921600,
    timeout: float = 1.0,
) -> tuple[serial.Serial, serial.Serial]:
    """
    Open both USB virtual COM ports exposed by the AWR6843AOPEVM.

    The sensor presents two ports over a single USB cable:
      • Enhanced COM Port (Command / CLI port) — default 115200 baud
        Used to send the .cfg file and receive text acknowledgements.
      • Standard COM Port (Data port) — default 921600 baud
        Carries the binary TLV data stream produced by the firmware.
    """
    log.info(f"Opening command port  : {cmd_port}  @ {cmd_baud} baud")
    cmd = serial.Serial(cmd_port, baudrate=cmd_baud, timeout=timeout)

    log.info(f"Opening data port     : {data_port} @ {data_baud} baud")
    data = serial.Serial(data_port, baudrate=data_baud, timeout=timeout)

    return cmd, data


def send_config(cmd_port: serial.Serial, cfg_path: str | Path) -> bool:
    """
    Send every non-comment, non-blank line of the .cfg file to the command
    port exactly as TI's mmWave Sensing Estimator / UniFlash would do it.

    Protocol:
      1. Send a line terminated with '\\n'
      2. Wait for the CLI to echo 'Done' (or 'mmwDemo:/>') before proceeding.
      3. If an error response is received, log it and return False.

    Returns True on success, False if any command was rejected.
    """
    cfg_path = Path(cfg_path)
    if not cfg_path.exists():
        log.error(f"Config file not found: {cfg_path}")
        return False

    lines = cfg_path.read_text().splitlines()

    # Strip comments (lines starting with '%') and blank lines.
    commands = [ln.strip() for ln in lines
                if ln.strip() and not ln.strip().startswith("%")]

    log.info(f"Sending {len(commands)} commands from {cfg_path.name} …")

    for cmd_str in commands:
        log.debug(f"  → {cmd_str}")
        cmd_port.write((cmd_str + "\n").encode("ascii"))

        # Read back the sensor's acknowledgement text.
        # The AWR6843 CLI echoes the command and then prints 'Done\r\n'
        # (or an error string) before returning to the prompt.
        ack = ""
        deadline = time.time() + 3.0          # 3-second timeout per command
        while time.time() < deadline:
            chunk = cmd_port.read(cmd_port.in_waiting or 1)
            if chunk:
                ack += chunk.decode("ascii", errors="replace")
            # Check for terminal tokens
            if "Done" in ack or "mmwDemo:/>" in ack:
                break
            if "Error" in ack or "Ignored" in ack:
                log.error(f"Sensor rejected command '{cmd_str}': {ack.strip()}")
                return False
            time.sleep(0.01)

        log.debug(f"  ← {ack.strip()[:80]}")

    log.info("Configuration sent successfully.")
    return True


# ---------------------------------------------------------------------------
# Frame reader — runs in a background thread
# ---------------------------------------------------------------------------

class FrameReader(threading.Thread):
    """
    Continuously reads raw bytes from the data port, locates magic-word sync
    boundaries, assembles complete binary frames, and puts them into a Queue
    for the parser thread.

    Why a separate thread?
    ----------------------
    The AWR6843 streams at up to 921600 baud. At 256 range bins × 128
    Doppler bins × 2 bytes = 65 536 bytes per range-Doppler TLV, plus
    overhead, each frame can be 70–100 kB.  Reading and parsing in the same
    thread as matplotlib would cause dropped frames, so we decouple them.
    """

    SYNC_BUFFER_MAX = 1024 * 512  # 512 kB rolling buffer before frame parse

    def __init__(self, data_port: serial.Serial, frame_queue: queue.Queue) -> None:
        super().__init__(daemon=True, name="FrameReader")
        self._port  = data_port
        self._queue = frame_queue
        self._running = threading.Event()
        self._running.set()

    def stop(self) -> None:
        self._running.clear()

    def run(self) -> None:
        buf = bytearray()
        log.info("FrameReader started — waiting for data …")

        while self._running.is_set():
            # ── 1. Drain whatever bytes are available in the UART buffer ──
            waiting = self._port.in_waiting
            if waiting:
                buf.extend(self._port.read(waiting))
            else:
                # Nothing yet — yield CPU briefly
                time.sleep(0.001)
                continue

            # ── 2. Find the start of the next frame (magic-word search) ──
            #
            # The firmware always begins a frame with the 8-byte magic word.
            # We scan forward in the accumulation buffer until we find it.
            # Any bytes before the magic word are silently discarded; they are
            # either a partial frame from a previous iteration or UART noise.
            magic_pos = buf.find(MAGIC_WORD)

            if magic_pos < 0:
                # Magic word not yet arrived — keep the last 7 bytes (they
                # could be the start of a split magic word) and discard the rest.
                buf = buf[-7:]
                continue

            if magic_pos > 0:
                # Discard everything before the sync word
                buf = buf[magic_pos:]

            # ── 3. Wait until we have enough bytes for the full frame header ──
            if len(buf) < FRAME_HEADER_TOTAL:
                continue  # accumulate more bytes

            # ── 4. Parse the frame header to learn totalPacketLen ──
            #
            # The header immediately follows the 8-byte magic word.
            hdr_raw = buf[MAGIC_WORD_LEN: MAGIC_WORD_LEN + HEADER_LEN]
            (version, total_len, platform, frame_num,
             cpu_cycles, num_obj, num_tlvs, subframe) = struct.unpack(
                HEADER_FORMAT, hdr_raw
            )

            # Sanity-check: totalPacketLen includes the magic word itself.
            # Reject obviously corrupt values (e.g. bit-flip in the header).
            if total_len < FRAME_HEADER_TOTAL or total_len > 1_000_000:
                log.warning(f"Implausible totalPacketLen={total_len} — resyncing")
                buf = buf[1:]   # shift by 1 byte and re-search
                continue

            # ── 5. Wait until we have the entire frame ──
            if len(buf) < total_len:
                continue  # keep accumulating

            # ── 6. Extract the complete frame and push it to the queue ──
            frame_bytes = bytes(buf[:total_len])
            buf = buf[total_len:]   # advance buffer past this frame

            header = {
                "version"    : version,
                "totalLen"   : total_len,
                "platform"   : platform,
                "frameNumber": frame_num,
                "cpuCycles"  : cpu_cycles,
                "numObj"     : num_obj,
                "numTLVs"    : num_tlvs,
                "subFrame"   : subframe,
            }

            try:
                # Non-blocking put; drop frames if the parser can't keep up.
                self._queue.put_nowait((header, frame_bytes))
            except queue.Full:
                log.warning("Frame queue full — dropping frame")

        log.info("FrameReader stopped.")


# ---------------------------------------------------------------------------
# TLV Parser
# ---------------------------------------------------------------------------

def parse_tlvs(
    header: dict,
    frame_bytes: bytes,
) -> dict:
    """
    Walk the TLV list that follows the frame header and decode each payload.

    Frame memory map
    ─────────────────────────────────────────────
    Offset 0                 : magic word  (8 B)
    Offset 8                 : frame header fields (32 B)
    Offset 40                : TLV #0 header (8 B)  type | length
    Offset 48                : TLV #0 payload (length B)
    Offset 48+length         : TLV #1 header …
    …
    ─────────────────────────────────────────────

    Returns a dict with keys:
        points      : np.ndarray  shape (N,4)  [x,y,z,doppler]  or empty
        range_profile: np.ndarray shape (NUM_ADC_SAMPLES,)      or empty
        range_doppler: np.ndarray shape (NUM_DOPPLER_BINS, NUM_ADC_SAMPLES) or empty
        frame_num   : int
    """
    result = {
        "points"       : np.zeros((0, 4), dtype=np.float32),
        "range_profile": np.zeros(NUM_ADC_SAMPLES, dtype=np.float32),
        "range_doppler": np.zeros((NUM_DOPPLER_BINS, NUM_ADC_SAMPLES), dtype=np.float32),
        "frame_num"    : header["frameNumber"],
    }

    num_tlvs = header["numTLVs"]
    offset   = FRAME_HEADER_TOTAL   # skip magic word + header

    for tlv_idx in range(num_tlvs):
        # ── Read TLV sub-header ──────────────────────────────────────────
        if offset + TLV_HEADER_LEN > len(frame_bytes):
            log.warning(f"TLV #{tlv_idx}: not enough bytes for sub-header")
            break

        tlv_type, tlv_len = struct.unpack_from(TLV_HEADER_FORMAT, frame_bytes, offset)
        offset += TLV_HEADER_LEN

        if offset + tlv_len > len(frame_bytes):
            log.warning(f"TLV type={tlv_type}: payload truncated (want {tlv_len} B)")
            break

        payload = frame_bytes[offset: offset + tlv_len]
        offset += tlv_len

        # ── Decode each TLV type ─────────────────────────────────────────

        if tlv_type == TLV_DETECTED_POINTS:
            result["points"] = _parse_detected_points(payload, header["numObj"])

        elif tlv_type == TLV_RANGE_PROFILE:
            result["range_profile"] = _parse_range_profile(payload)

        elif tlv_type == TLV_RANGE_DOPPLER_MAP:
            result["range_doppler"] = _parse_range_doppler(payload)

        # TLV_STATS and others are silently ignored (not needed for display)

    return result


def _parse_detected_points(payload: bytes, num_obj: int) -> np.ndarray:
    """
    TLV type 1 — CFAR-detected point cloud.

    Layout (mmWave SDK 3.x OOB demo, floating-point output):
        uint16  numDetectedObj
        uint16  xyzQFormat         (Q-factor; 0 when float output is used)
        [then num_obj records of:]
        float32 x        (metres,  positive = radar boresight)
        float32 y        (metres,  positive = away from radar)
        float32 z        (metres,  positive = upward)
        float32 doppler  (m/s,     positive = moving away)

    Returns np.ndarray of shape (N, 4): columns [x, y, z, doppler].
    """
    if len(payload) < POINT_CLOUD_DESCRIPTOR_LEN:
        return np.zeros((0, 4), dtype=np.float32)

    n_det, q_fmt = struct.unpack_from(POINT_CLOUD_DESCRIPTOR_FORMAT, payload, 0)
    payload_body = payload[POINT_CLOUD_DESCRIPTOR_LEN:]

    # The num_obj from the frame header and n_det in the descriptor should
    # agree; take the minimum to be safe.
    n = min(n_det, num_obj, len(payload_body) // POINT_LEN)

    if n == 0:
        return np.zeros((0, 4), dtype=np.float32)

    pts = np.frombuffer(payload_body[: n * POINT_LEN], dtype=np.float32)
    pts = pts.reshape(n, 4)   # (x, y, z, doppler)
    return pts


def _parse_range_profile(payload: bytes) -> np.ndarray:
    """
    TLV type 2 — Log-magnitude range profile.

    One uint16 per range bin (linear index 0 … NUM_ADC_SAMPLES-1).
    Values are in log scale (arbitrary dB units from the DSP chain).
    We convert to float32 for display.
    """
    n_bins = len(payload) // 2    # each bin is uint16
    if n_bins == 0:
        return np.zeros(NUM_ADC_SAMPLES, dtype=np.float32)

    rp = np.frombuffer(payload[: n_bins * 2], dtype=np.uint16).astype(np.float32)
    # Pad or truncate to the expected number of bins
    out = np.zeros(NUM_ADC_SAMPLES, dtype=np.float32)
    n = min(n_bins, NUM_ADC_SAMPLES)
    out[:n] = rp[:n]
    return out


def _parse_range_doppler(payload: bytes) -> np.ndarray:
    """
    TLV type 5 — Range-Doppler heat map.

    Layout: a 2-D array of uint16 values in log scale.
    Row order = Doppler bins (0 … N_D-1, FFT-ordered / zero-DC at centre
                after fftshift).
    Column order = Range bins (0 … N_R-1).

    Total bytes = NUM_DOPPLER_BINS × NUM_ADC_SAMPLES × 2.

    The SDK outputs Doppler in natural FFT order (DC at bin 0), so we apply
    fftshift along the Doppler axis to put DC (zero velocity) in the middle,
    matching the DOPPLER_AXIS vector defined at module level.
    """
    expected_bytes = NUM_DOPPLER_BINS * NUM_ADC_SAMPLES * 2
    if len(payload) < expected_bytes:
        # Can happen on the first frame if sensor is still initialising
        return np.zeros((NUM_DOPPLER_BINS, NUM_ADC_SAMPLES), dtype=np.float32)

    rd = np.frombuffer(payload[:expected_bytes], dtype=np.uint16).astype(np.float32)
    rd = rd.reshape(NUM_DOPPLER_BINS, NUM_ADC_SAMPLES)

    # fftshift: move the zero-Doppler bin from index 0 to the centre row.
    rd = np.fft.fftshift(rd, axes=0)
    return rd


# ---------------------------------------------------------------------------
# Micro-Doppler spectrogram helper
# ---------------------------------------------------------------------------

class WingbeatTracker:
    """
    Maintains a rolling buffer of Doppler-at-range-of-interest samples,
    computes a Short-Time Fourier Transform (STFT) across them, and returns
    a spectrogram whose x-axis is time and y-axis is modulation frequency
    (= candidate wingbeat frequency).

    Why STFT on the Doppler time series?
    ─────────────────────────────────────
    The range-Doppler map gives us the velocity distribution at each range.
    If we pick the range bin containing an insect and track the peak Doppler
    bin value (or the entire Doppler slice) across successive frames, we get
    a time series that is amplitude-modulated at the wingbeat frequency.
    The STFT of that series decomposes it into its constituent modulation
    frequencies — the wingbeat and its harmonics appear as bright horizontal
    stripes.
    """

    def __init__(
        self,
        history_frames: int = 128,
        frame_rate_hz: float = 1000.0 / FRAME_PERIOD_MS,
    ) -> None:
        """
        history_frames : how many frames to keep in the rolling buffer.
                         128 frames × 33 ms ≈ 4.2 s of history.
        frame_rate_hz  : temporal sample rate of the buffer (= radar frame rate).
        """
        self.n_hist   = history_frames
        self.fs       = frame_rate_hz           # ≈ 30 Hz
        # For wingbeat frequencies up to fs/2 ≈ 15 Hz (butterflies to fast fliers)
        # we need many frames.  For mosquitoes at 700 Hz we'd need fs > 1400 Hz
        # i.e. much faster frames; at 30 fps this tracker detects up to 15 Hz
        # (body / gross motion) plus amplitude envelope detection.
        #
        # NOTE: to detect 200–800 Hz wingbeats you need frame rate ≥ 2×800 = 1600 fps.
        # At 30 fps we can detect the ENVELOPE of the micro-Doppler power, which
        # modulates at the wingbeat frequency but aliased to < 15 Hz.  For true
        # wingbeat frequency recovery use the range-Doppler heatmap approach in
        # which the intra-frame Doppler FFT already resolves the sidebands (see
        # comments in the visualiser).

        # Rolling buffer: one value per frame — mean Doppler power in the
        # velocity band |v| > 0.5 m/s (excludes static clutter)
        self._buffer  = deque(maxlen=history_frames)

    def update(self, rd_map: np.ndarray) -> None:
        """
        Extract a single scalar from the range-Doppler map and append to buffer.

        Strategy: sum the R-D power over range bins 2..30 (0.08–1.2 m, near-field
        insect zone) and Doppler bins corresponding to |v| > 0.5 m/s.  This
        collapses the 2-D map to a scalar that rises and falls with wing motion.
        """
        # Velocity magnitude mask: exclude ±2 bins around zero Doppler
        half   = NUM_DOPPLER_BINS // 2
        mask   = np.ones(NUM_DOPPLER_BINS, dtype=bool)
        mask[half - 2: half + 3] = False    # zero-Doppler clutter guard

        # Near-field range slice (adjust to your deployment distance)
        r_slice = slice(2, min(30, NUM_ADC_SAMPLES))

        power = rd_map[mask, :][:, r_slice].mean()
        self._buffer.append(float(power))

    def spectrogram(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns (frequencies_hz, times_s, Sxx_dB) from scipy.signal.stft.
        The y-axis (frequencies) goes up to fs/2 ≈ 15 Hz for a 30-fps radar.
        """
        if len(self._buffer) < 16:
            dummy = np.zeros((9, 8))
            return (np.linspace(0, self.fs / 2, 9),
                    np.linspace(0, 1, 8),
                    dummy)

        sig  = np.array(self._buffer, dtype=np.float64)
        # Subtract mean to remove DC (static scene)
        sig -= sig.mean()

        nperseg = min(32, len(sig) // 2)
        f, t, Zxx = scipy_stft(sig, fs=self.fs, nperseg=nperseg, noverlap=nperseg - 1)
        Sxx = np.abs(Zxx) ** 2
        Sxx_dB = 10 * np.log10(Sxx + 1e-12)
        return f, t, Sxx_dB


# ---------------------------------------------------------------------------
# Real-time visualiser
# ---------------------------------------------------------------------------

class RadarVisualiser:
    """
    Four-panel matplotlib dashboard updated via FuncAnimation:

    ┌─────────────────────────┬──────────────────────────┐
    │  Range-Doppler Heatmap  │  Range Profile (log mag) │
    │   (2-D, R vs v)         │  (1-D, power vs range)   │
    ├─────────────────────────┼──────────────────────────┤
    │  Point Cloud            │  Wingbeat Spectrogram    │
    │  (range vs velocity)    │  (power vs time vs freq) │
    └─────────────────────────┴──────────────────────────┘
    """

    CMAP_RD      = "inferno"    # Range-Doppler — high contrast for hot spots
    CMAP_SPEC    = "plasma"     # Wingbeat spectrogram

    def __init__(self, frame_queue: queue.Queue, tracker: WingbeatTracker) -> None:
        self._queue   = frame_queue
        self._tracker = tracker

        # ── Build the figure ──────────────────────────────────────────────
        self.fig, axes = plt.subplots(2, 2, figsize=(14, 8))
        self.fig.patch.set_facecolor("#0d0d0d")
        for ax in axes.flat:
            ax.set_facecolor("#1a1a2e")
            ax.tick_params(colors="#cccccc")
            for spine in ax.spines.values():
                spine.set_edgecolor("#444444")

        self.ax_rd, self.ax_rp, self.ax_pc, self.ax_spec = axes.flat

        self.fig.suptitle(
            "AWR6843AOPEVM — Insect Micro-Doppler Radar",
            color="#e0e0e0", fontsize=13, fontweight="bold"
        )

        # ── Panel 0 : Range-Doppler heatmap ──────────────────────────────
        init_rd = np.zeros((NUM_DOPPLER_BINS, NUM_ADC_SAMPLES))
        self.im_rd = self.ax_rd.imshow(
            init_rd,
            aspect="auto",
            origin="lower",
            cmap=self.CMAP_RD,
            extent=[0, MAX_RANGE_M, -MAX_VEL_M_S, MAX_VEL_M_S],
        )
        self.ax_rd.set_xlabel("Range (m)", color="#aaaaaa")
        self.ax_rd.set_ylabel("Velocity (m/s)", color="#aaaaaa")
        self.ax_rd.set_title("Range-Doppler Heatmap", color="#cccccc")
        self.ax_rd.axhline(0, color="#555555", linewidth=0.8, linestyle="--")
        self.cb_rd = self.fig.colorbar(self.im_rd, ax=self.ax_rd, fraction=0.046)
        self.cb_rd.ax.tick_params(colors="#aaaaaa")

        # ── Panel 1 : Range profile ───────────────────────────────────────
        (self.line_rp,) = self.ax_rp.plot(
            RANGE_AXIS, np.zeros(NUM_ADC_SAMPLES), color="#00d4ff", linewidth=1.2
        )
        self.ax_rp.set_xlabel("Range (m)", color="#aaaaaa")
        self.ax_rp.set_ylabel("Log magnitude (arb. dB)", color="#aaaaaa")
        self.ax_rp.set_title("Range Profile", color="#cccccc")
        self.ax_rp.set_xlim(0, MAX_RANGE_M)
        self.ax_rp.set_ylim(0, 65535)

        # ── Panel 2 : Point cloud ─────────────────────────────────────────
        self.sc_pc = self.ax_pc.scatter(
            [], [], c=[], cmap="RdYlGn", vmin=-MAX_VEL_M_S, vmax=MAX_VEL_M_S,
            s=60, edgecolors="none"
        )
        self.ax_pc.set_xlabel("Range (m)", color="#aaaaaa")
        self.ax_pc.set_ylabel("Radial Velocity (m/s)", color="#aaaaaa")
        self.ax_pc.set_title("CFAR Point Cloud", color="#cccccc")
        self.ax_pc.set_xlim(0, MAX_RANGE_M)
        self.ax_pc.set_ylim(-MAX_VEL_M_S, MAX_VEL_M_S)
        self.ax_pc.axhline(0, color="#555555", linewidth=0.8, linestyle="--")
        self.txt_frame = self.ax_pc.text(
            0.02, 0.97, "Frame: 0", transform=self.ax_pc.transAxes,
            color="#88ff88", fontsize=9, va="top"
        )

        # ── Panel 3 : Wingbeat spectrogram ────────────────────────────────
        self.im_spec = self.ax_spec.imshow(
            np.zeros((9, 8)), aspect="auto", origin="lower",
            cmap=self.CMAP_SPEC,
            extent=[0, 1, 0, self._tracker.fs / 2],
        )
        self.ax_spec.set_xlabel("Time (s)", color="#aaaaaa")
        self.ax_spec.set_ylabel("Modulation freq (Hz)", color="#aaaaaa")
        self.ax_spec.set_title(
            "Micro-Doppler Spectrogram\n(wingbeat envelope)", color="#cccccc"
        )
        self.cb_spec = self.fig.colorbar(self.im_spec, ax=self.ax_spec, fraction=0.046)
        self.cb_spec.ax.tick_params(colors="#aaaaaa")

        plt.tight_layout(rect=[0, 0, 1, 0.95])

    # ── Animation callback ─────────────────────────────────────────────────

    def _update(self, _frame_idx: int) -> list:
        """
        Called by FuncAnimation for every display tick.  Drains ALL frames
        currently waiting in the queue (so we don't fall behind), then
        redraws with the latest data.
        """
        parsed = None
        try:
            while True:
                header, raw = self._queue.get_nowait()
                parsed = parse_tlvs(header, raw)
                self._tracker.update(parsed["range_doppler"])
        except queue.Empty:
            pass

        if parsed is None:
            return []

        artists = []

        # ── Range-Doppler heatmap ─────────────────────────────────────────
        rd = parsed["range_doppler"]
        self.im_rd.set_data(rd)
        clim_lo = np.percentile(rd, 20)
        clim_hi = np.percentile(rd, 99)
        self.im_rd.set_clim(clim_lo, clim_hi)
        artists.append(self.im_rd)

        # ── Range profile ─────────────────────────────────────────────────
        rp = parsed["range_profile"]
        self.line_rp.set_ydata(rp)
        artists.append(self.line_rp)

        # ── Point cloud ───────────────────────────────────────────────────
        pts = parsed["points"]
        if len(pts) > 0:
            # pts columns: [x, y, z, doppler]
            # Map (x, y) → range = sqrt(x²+y²); colour by doppler velocity
            ranges = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2)
            dopplers = pts[:, 3]
            self.sc_pc.set_offsets(np.column_stack([ranges, dopplers]))
            self.sc_pc.set_array(dopplers)
        else:
            self.sc_pc.set_offsets(np.empty((0, 2)))
        artists.append(self.sc_pc)

        self.txt_frame.set_text(f"Frame: {parsed['frame_num']}  |  Pts: {len(pts)}")
        artists.append(self.txt_frame)

        # ── Wingbeat spectrogram ──────────────────────────────────────────
        f, t, Sxx_dB = self._tracker.spectrogram()
        if Sxx_dB.shape[1] >= 2:
            self.im_spec.set_data(Sxx_dB)
            self.im_spec.set_extent([t[0], t[-1], f[0], f[-1]])
            self.im_spec.set_clim(Sxx_dB.min(), Sxx_dB.max())
        artists.append(self.im_spec)

        return artists

    def start(self, interval_ms: int = 100) -> None:
        """Start the FuncAnimation loop (blocks until window is closed)."""
        self._anim = animation.FuncAnimation(
            self.fig, self._update,
            interval=interval_ms,
            blit=False,        # blit=True can cause artefacts with colorbars
            cache_frame_data=False,
        )
        plt.show()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="AWR6843AOPEVM insect micro-Doppler radar data capture & display."
    )
    p.add_argument(
        "--cmd", required=True,
        help="Command (CLI) COM port, e.g. COM3 or /dev/ttyUSB0"
    )
    p.add_argument(
        "--data", required=True,
        help="Data COM port, e.g. COM4 or /dev/ttyUSB1"
    )
    p.add_argument(
        "--cfg", default="insect_radar_profile.cfg",
        help="Path to the .cfg radar profile file"
    )
    p.add_argument(
        "--cmd-baud", type=int, default=115200,
        help="Baud rate for the command port (default: 115200)"
    )
    p.add_argument(
        "--data-baud", type=int, default=921600,
        help="Baud rate for the data port (default: 921600)"
    )
    p.add_argument(
        "--queue-depth", type=int, default=20,
        help="Max frames to buffer between reader and visualiser threads"
    )
    p.add_argument(
        "--history", type=int, default=128,
        help="Number of frames to keep in the wingbeat spectrogram history"
    )
    p.add_argument(
        "--no-gui", action="store_true",
        help="Run in headless mode (parse and log to stdout, no plot)"
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    print_radar_params()

    # ── Open serial ports ─────────────────────────────────────────────────
    try:
        cmd_port, data_port = open_serial_ports(
            args.cmd, args.data, args.cmd_baud, args.data_baud
        )
    except serial.SerialException as exc:
        log.error(f"Could not open COM port: {exc}")
        raise SystemExit(1) from exc

    # ── Send configuration ────────────────────────────────────────────────
    ok = send_config(cmd_port, args.cfg)
    if not ok:
        log.error("Configuration rejected by sensor — aborting.")
        cmd_port.close()
        data_port.close()
        raise SystemExit(1)

    # ── Start the reader thread ───────────────────────────────────────────
    frame_q: queue.Queue = queue.Queue(maxsize=args.queue_depth)
    reader = FrameReader(data_port, frame_q)
    reader.start()

    # ── Headless mode: just print statistics ─────────────────────────────
    if args.no_gui:
        log.info("Running in headless mode — press Ctrl-C to stop.")
        try:
            while True:
                header, raw = frame_q.get(timeout=5.0)
                result = parse_tlvs(header, raw)
                pts = result["points"]
                log.info(
                    f"Frame {result['frame_num']:6d} | "
                    f"Pts: {len(pts):3d} | "
                    f"RD max: {result['range_doppler'].max():.1f}"
                )
                if len(pts) > 0:
                    for i, (x, y, z, dop) in enumerate(pts[:5]):
                        r = np.sqrt(x**2 + y**2)
                        log.info(f"   Point {i}: range={r:.2f}m  v={dop:+.2f}m/s")
        except KeyboardInterrupt:
            log.info("Stopping …")
        finally:
            reader.stop()
            reader.join(timeout=2.0)
            data_port.close()
            cmd_port.close()
        return

    # ── GUI mode ──────────────────────────────────────────────────────────
    tracker = WingbeatTracker(history_frames=args.history)
    vis = RadarVisualiser(frame_q, tracker)

    try:
        vis.start()
    except KeyboardInterrupt:
        log.info("Window closed — shutting down.")
    finally:
        reader.stop()
        reader.join(timeout=2.0)
        data_port.close()
        cmd_port.close()
        log.info("Done.")


if __name__ == "__main__":
    main()
