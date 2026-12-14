"""
ENPH 454 - CAPSTONE - TEAM ORANGE

Main control script for prosthetic arm

"""


import argparse
import json
import multiprocessing as mp
import os
import queue
import signal
import sys
import time
from collections import deque

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

# ---------------- signal settings ----------------
FS = 1000            # Hz, sample rate
MAINS_HZ = 60        # 60
BAND = (20, 450)     # Hz, band-pass
STEP_MS = 50         # how often a new decision is made
TRANSIENT = 500      # samples to ignore while the filters settle
# -------------------------------------------------


class Envelope:
    """Causal linear envelope: rectify, then a Butterworth low-pass."""

    def __init__(self, fs=FS, cutoff=3.0):
        self.sos = butter(2, cutoff, btype="low", fs=fs, output="sos")
        self.zi = None

    def process(self, x):
        r = np.abs(np.asarray(x, dtype=float))
        if self.zi is None:
            self.zi = sosfilt_zi(self.sos)[:, :, None] * r[0][None, None, :]
        y, self.zi = sosfilt(self.sos, r, axis=0, zi=self.zi)
        return y


# ------- reading the ADS1263 HAT --------
DEFAULT_SOURCE = "ads1263"

class _Pacer: # Holds a steady sample clock: sleep for most of the wait, spin for the last millisecond

    def __init__(self, fs=FS, speed=1.0):
        self.period = 1.0 / (fs * speed) if speed > 0 else 0.0   # speed <= 0: no pacing (as fast as possible)
        self.next = None

    def wait(self):
        if self.period == 0.0:
            return
        now = time.perf_counter()
        if self.next is None or now - self.next > 0.05:         # first call, or we fell badly behind: resync
            self.next = now
        self.next += self.period
        remaining = self.next - time.perf_counter()
        if remaining > 0.0015:
            time.sleep(remaining - 0.001)
        while time.perf_counter() < self.next:
            pass

    def reset(self):
        self.next = None


class ADS1263Source:
    

    def __init__(self, channels=(0, 1, 2, 3), fs=FS, rate="ADS1263_14400SPS", ref=5.0, discard=0, benchmark=True):
        try:
            import ADS1263 as waveshare
        except ImportError as e:
            sys.exit(f"Could not import Waveshare's ADS1263 driver ({e}).\n"
                     "Put ADS1263.py and config.py (from Waveshare's High-Precision AD HAT demo) in the same folder as this script.")
        self.adc = waveshare.ADS1263()
        if self.adc.ADS1263_init_ADC1(rate) == -1:
            sys.exit("The ADS1263 did not initialise. Check that SPI is enabled and the HAT is seated.")
        self.adc.ADS1263_SetMode(0)            # 0 = single-ended inputs (AINx against AINCOM)
        self.channels = tuple(channels)
        self.ref = ref                         # volts: the HAT's analog supply / reference (about 5 V)
        self.discard = discard
        self.pacer = _Pacer(fs)
        if benchmark:
            self._benchmark(fs, rate)

    def _volts(self, code):
        if code >> 31:                         # 32-bit two's complement
            code -= 1 << 32
        return code * self.ref / 0x7FFFFFFF

    def _read_all(self):
        out = []
        for ch in self.channels:
            for _ in range(self.discard):
                self.adc.ADS1263_GetChannalValue(ch)
            out.append(self._volts(self.adc.ADS1263_GetChannalValue(ch)))
        return tuple(out)

    def _benchmark(self, fs, rate, n=200):
        t0 = time.perf_counter()
        for _ in range(n):
            self._read_all()
        achievable = n / (time.perf_counter() - t0)
        print(f"ADS1263 ({rate}): can read {len(self.channels)} channels at up to {achievable:.0f} samples/s each (need {fs}).")
        if achievable < 1.2 * fs:
            print("WARNING: not enough margin for a steady sample clock. Recordings will be at the wrong rate and the\n"
                  "         filters/features will be off. Options: a faster ADS1263 rate (e.g. ADS1263_38400SPS), removing\n"
                  "         delays in Waveshare's ADS1263.py (see the README).")

    def flush(self):
        self.pacer.reset()

    def read(self):
        self.pacer.wait()
        return self._read_all()

    def close(self):
        exit_fn = getattr(self.adc, "ADS1263_Exit", None)
        if exit_fn:
            exit_fn()


class ReplaySource:
    """Plays a recorded CSV (columns sig1_raw, sig2_raw, ...) back as if it were live."""

    def __init__(self, csv_path, fs=FS, speed=1.0, loop=False):
        import pandas as pd
        df = pd.read_csv(csv_path)
        cols = sorted(c for c in df.columns if c.startswith("sig") and c.endswith("_raw"))
        self.data = df[cols].values.astype(float)
        self.labels = df["label"].astype(str).values if "label" in df.columns else None
        self.i = 0
        self.loop = loop
        self.pacer = _Pacer(fs, speed)

    @property
    def n_channels(self):
        return self.data.shape[1]

    def flush(self):
        self.pacer.reset()

    def read(self):
        if self.i >= len(self.data):
            if not self.loop:
                raise EOFError("end of replay file")
            self.i = 0
        self.pacer.wait()
        row = self.data[self.i]
        self.i += 1
        return tuple(row)

    def close(self):
        pass


def _prioritise():
    """Best effort: give the sampler its own CPU core and a higher priority. Silently skipped if not allowed."""
    try:
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) >= 4:
            os.sched_setaffinity(0, {cpus[-1]})
    except (AttributeError, OSError):
        pass
    try:
        os.nice(-10)                       # needs root; ignored otherwise
    except (AttributeError, OSError):
        pass


def _sampler_process(factory, q, stop, chunk, dropped):
    """Body of the sampler process: read the hardware on a steady clock and ship the samples in small chunks."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)       # Ctrl+C is handled by the main program, which stops us
    _prioritise()
    try:
        src = factory()
    except BaseException as e:                         # includes SystemExit raised by sys.exit("message")
        msg = str(e.code) if isinstance(e, SystemExit) and e.code else repr(e)
        q.put(("error", msg))
        return
    q.put(("ready",))
    vals, stamps = [], []
    try:
        while not stop.is_set():
            vals.append(src.read())
            stamps.append(time.perf_counter())
            if len(vals) >= chunk:
                try:
                    q.put_nowait(("data", vals, stamps))
                except queue.Full:                      # main program is far behind: drop a chunk, never slow the clock
                    with dropped.get_lock():
                        dropped.value += 1
                vals, stamps = [], []
    except BaseException as e:
        try:
            q.put(("error", f"sampler stopped: {e!r}"), timeout=1.0)
        except Exception:
            pass
    finally:
        try:
            src.close()
        except Exception:
            pass


class BackgroundSource:
   

    def __init__(self, factory, chunk=20, timeout=3.0, startup_timeout=30.0):
        ctx = mp.get_context("fork")                    # Linux / Raspberry Pi
        self.timeout = timeout
        self._q = ctx.Queue(maxsize=500)
        self._stop = ctx.Event()
        self._dropped = ctx.Value("i", 0)
        self._buf, self._tbuf = deque(), deque()
        self._min_t = 0.0                               # samples captured before this moment are stale (see flush)
        self._proc = ctx.Process(target=_sampler_process, daemon=True,
                                 args=(factory, self._q, self._stop, chunk, self._dropped))
        self._proc.start()
        t0 = time.time()
        while True:                                     # wait for the sampler to finish starting up
            try:
                msg = self._q.get(timeout=1.0)
            except queue.Empty:
                if not self._proc.is_alive():
                    sys.exit("The sampler process died while starting.")
                if time.time() - t0 > startup_timeout:
                    self.close()
                    sys.exit("Timed out waiting for the sampler to start.")
                continue
            if msg[0] == "ready":
                break
            if msg[0] == "error":
                self._proc.join(1.0)
                sys.exit(msg[1])

    @property
    def dropped(self):
        return self._dropped.value

    def _pull(self, block):
        try:
            msg = self._q.get(timeout=self.timeout) if block else self._q.get_nowait()
        except queue.Empty:
            if block:
                raise TimeoutError("No samples from the sampler process. Is the sensor hardware connected?")
            return False
        if msg[0] == "data":
            vals, stamps = msg[1], msg[2]
            if stamps[0] < self._min_t:                 # chunk (partly) captured before the last flush(): discard that part
                keep = [i for i, t in enumerate(stamps) if t >= self._min_t]
                vals, stamps = [vals[i] for i in keep], [stamps[i] for i in keep]
            self._buf.extend(vals)
            self._tbuf.extend(stamps)
        elif msg[0] == "error":
            raise RuntimeError(msg[1])
        return True

    def read_timed(self):
        while not self._buf:
            self._pull(block=True)
        return self._tbuf.popleft(), self._buf.popleft()

    def read(self):
        return self.read_timed()[1]

    def drain(self):
        while self._pull(block=False):
            pass
        if not self._buf:
            return np.empty(0), np.empty((0, 0))
        ts = np.array(self._tbuf, dtype=float)
        xs = np.array(self._buf, dtype=float)
        self._buf.clear()
        self._tbuf.clear()
        return ts, xs

    def flush(self): # Forget everything captured before now. Uses the samples' own timestamps, so data still in transit
        # between the two processes is discarded too (a plain 'empty the queue' would miss it)
        
        self._min_t = time.perf_counter()
        self._buf.clear()
        self._tbuf.clear()
        with self._dropped.get_lock():
            self._dropped.value = 0
        while self._pull(block=False):
            pass

    def close(self):
        self._stop.set()
        self._proc.join(2.0)
        if self._proc.is_alive():
            self._proc.terminate()
        self._q.close()


def _in_background(factory): # Run `factory()` in a sampler process where possible (needs fork, i.e. Linux/Raspberry Pi)
    if "fork" in mp.get_all_start_methods():
        return BackgroundSource(factory)
    print("Note: this system can't fork a sampler process; sampling in the main program instead.")
    return factory()


def make_source(kind, replay_file=None, speed=1.0, loop=False, ads_rate="ADS1263_14400SPS", ads_discard=0):
    if kind == "ads1263":
        return _in_background(lambda: ADS1263Source(channels=ADS_CHANNELS, rate=ads_rate, discard=ads_discard))
    if kind == "replay":
        if not replay_file:
            sys.exit("--replay-file is required with --source replay")
        return ReplaySource(replay_file, speed=speed, loop=loop)
    sys.exit(f"Unknown source {kind!r}")


# ---------------- settings to edit if we need to ----------------
# servo name -> channel number on the PCA9685 board (0-15). =
# All of them open and close together.
SERVO_CHANNELS = {"thumb": 0, "index": 1, "middle": 2, "ring": 3, "pinky": 4}
PCA9685_ADDRESS = 0x40              # the board's I2C address
OPEN_ANGLE = {"thumb": 20, "index": 20, "middle": 20, "ring": 20, "pinky": 20}       # degrees, 0-180 servo
CLOSE_ANGLE = {"thumb": 160, "index": 160, "middle": 160, "ring": 160, "pinky": 160}  # swap the two for a mirrored servo
SERVO_PULSE_US = (500, 2500)        # pulse width for 0 and 180 degrees
SERVO_HZ = 50                       # servo pulse repeat rate 
MAX_SPEED_DPS = 240                 # slew limit, degrees per second (protects the mechanism)

# ---- the 4 EMG sensors: which HAT input (IN0-IN3, the yellow header) each one is plugged into ---
MUSCLE_ON_PIN = {0: "FDS", 1: "FCU", 2: "FCR", 3: "ED"}     # HAT input number -> muscle it is on
ADS_CHANNELS = (0, 1, 2, 3)         # the HAT inputs to read, in this order. Fewer inputs = faster reading, e.g. (0, 3)
# Rule: the 4 sensors' envelopes are averaged into ONE level in mV. Above the threshold = CLOSED, below it = OPEN.
# The threshold is found by the calibration (between user's resting level and clench level).
CLOSE_WHEN_ABOVE = True             # True: tensing closes the hand.  False: flip it (tensing opens the hand)
ENV_HZ = 4.0                        # low-pass cut-off of the envelope: higher = faster but twitchier
FRAC_ON, FRAC_OFF = 0.50, 0.30      # threshold position between rest (0) and the clench level (1); OFF < ON gives hysteresis
DEBOUNCE_TICKS = 3                  # a decision must hold for this many 50 ms steps before the hand moves
REST_S, CLOSE_S = 3, 3              # calibration lengths in seconds
# ------------------------------------------------------------------

N_CH = len(ADS_CHANNELS)
NAMES = [MUSCLE_ON_PIN[p] for p in ADS_CHANNELS]     # muscle name of each channel, in reading order

TICK_S = STEP_MS / 1000
script_dir = os.path.dirname(os.path.abspath(__file__))
CAL_FILE = os.path.join(script_dir, "emg_threshold_cal.json")


# -------- signal processing -------
class ButterFilter: # Butterworth band-pass + Butterworth 60 Hz band-stop. Keeps its state, so it works on a stream in chunks

    def __init__(self, fs=FS):
        bp = butter(4, BAND, btype="bandpass", fs=fs, output="sos")
        bs = butter(2, (MAINS_HZ - 2, MAINS_HZ + 2), btype="bandstop", fs=fs, output="sos")
        self.sos = np.vstack([bp, bs])
        self.zi = None

    def process(self, x):
        x = np.asarray(x, dtype=float)
        if self.zi is None:
            self.zi = sosfilt_zi(self.sos)[:, :, None] * x[0][None, None, :]
        y, self.zi = sosfilt(self.sos, x, axis=0, zi=self.zi)
        return y


def read_chunk(src, n):
    return np.array([src.read() for _ in range(n)], dtype=float)


# ------- calibration ------
def run_stage(src, text, seconds, auto):
    if auto:
        print(f"\n{text} ({seconds} s)")
    else:
        input(f"\n{text} for {seconds} s   [press Enter, then do it] ")
    src.flush()
    filt, env = ButterFilter(), Envelope(cutoff=ENV_HZ)
    e = env.process(filt.process(read_chunk(src, int(seconds * FS))))
    return e[TRANSIENT:]                       # drop the filter start-up and the reaction time


def calibrate(src, auto):
    rest = run_stage(src, "1/2  RELAX everything completely (no signal)", REST_S, auto).mean(axis=0)
    close = np.median(run_stage(src, "2/2  CLOSE your hand hard so ALL the muscles tense together", CLOSE_S, auto), axis=0)
    return {"rest": rest.tolist(), "close": close.tolist()}


class Thresholds: # One threshold on the average envelope of all sensors, in volts. ON is where it switches to 'tensed', OFF where it
     # switches back (OFF < ON so it doesn't flicker)

    def __init__(self, cal):
        self.rest = float(np.mean(cal["rest"]))
        self.clench = float(np.mean(cal["close"]))
        self.on = self.rest + FRAC_ON * (self.clench - self.rest)
        self.off = self.rest + FRAC_OFF * (self.clench - self.rest)

    def report(self, cal):
        print("\nCalibration result (envelope level, mV):")
        for i, name in enumerate(NAMES):
            print(f"  {name:4s}  relaxed {cal['rest'][i]*1000:7.2f}   clenched {cal['close'][i]*1000:7.2f}")
        print(f"  AVERAGE   relaxed {self.rest*1000:7.2f}   clenched {self.clench*1000:7.2f}")
        hi, lo = ("CLOSED", "OPEN") if CLOSE_WHEN_ABOVE else ("OPEN", "CLOSED")
        print(f"  -> {hi} when the average goes above {self.on*1000:.2f} mV, {lo} again below {self.off*1000:.2f} mV")
        ratio = self.clench / self.rest
        if ratio < 2:
            print(f"  PROBLEM: your clench is only {ratio:.1f}x the resting level, so it can't be told apart from noise.")
            return False
        if ratio < 3:
            print(f"  WARNING: your clench is only {ratio:.1f}x the resting level. Check the electrode placement and straps.")
        return True


# ------- the decision -------
class Detector:
    def __init__(self, th):
        self.th = th
        self.tensed = False
        self.state = "open"
        self.pending, self.count = None, 0

    def update(self, level, t):
        th = self.th
        self.tensed = level > (th.off if self.tensed else th.on)        # hysteresis
        want = ("closed" if self.tensed else "open") if CLOSE_WHEN_ABOVE else ("open" if self.tensed else "closed")
        if want == self.pending:
            self.count += 1
        else:
            self.pending, self.count = want, 1
        if self.count >= DEBOUNCE_TICKS:
            self.state = want
        return self.state


# ------ servo drivers ------
class DryRunServos:
    def __init__(self):
        self.angles = {}

    def set(self, name, angle):
        self.angles[name] = angle

    def release(self):
        pass


class Pca9685Servos:#PCA9685 servo board through Adafruit's ServoKit:  kit.servo[channel].angle = degrees.
   # The board makes the servo pulses itself in hardware, so they stay steady however busy the Pi is

    def __init__(self, channels, address=PCA9685_ADDRESS, hz=SERVO_HZ):
        try:
            from adafruit_servokit import ServoKit
        except ImportError:
            sys.exit("The adafruit_servokit package is missing. Install it with:\n"
                     "    pip3 install adafruit-circuitpython-servokit\n"
                     "(on newer Raspberry Pi OS add --break-system-packages)")
        try:
            self.kit = ServoKit(channels=16, address=address, frequency=hz)
        except Exception as e:
            sys.exit(f"Could not talk to the PCA9685 at address {address:#04x}: {e}\n"
                     "Check: I2C is enabled (raspi-config), SDA/SCL/VCC/GND are wired, and `i2cdetect -y 1` shows 40.")
        self.channels = channels
        for ch in channels.values():
            self.kit.servo[ch].set_pulse_width_range(*SERVO_PULSE_US)      # microseconds for 0 and 180 degrees

    def set(self, name, angle):
        self.kit.servo[self.channels[name]].angle = float(np.clip(angle, 0, 180))

    def release(self):
        for ch in self.channels.values():
            self.kit.servo[ch].angle = None      # stop sending pulses so the servo doesn't buzz or heat up


def make_servos(kind):
    if kind == "dry":
        return DryRunServos()
    return Pca9685Servos(SERVO_CHANNELS)


# ------- main ------
def main():
    ap = argparse.ArgumentParser(description="Threshold-based open/close hand control")
    ap.add_argument("--source", choices=["ads1263", "replay"], default=DEFAULT_SOURCE)
    ap.add_argument("--ads-rate", default="ADS1263_14400SPS", help="ADS1263 data rate name")
    ap.add_argument("--ads-discard", type=int, default=0, help="extra ADS1263 conversions to discard after each channel switch")
    ap.add_argument("--replay-file", default=None)
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed")
    ap.add_argument("--servo", choices=["dry", "pca9685"], default="dry", help="dry = nothing moves, angles are printed")
    ap.add_argument("--use-saved", action="store_true", help="reuse the last calibration instead of calibrating again")
    ap.add_argument("--auto", action="store_true", help="don't wait for Enter between calibration steps")
    ap.add_argument("--duration", type=float, default=None, help="stop after this many seconds (default: until Ctrl+C)")
    ap.add_argument("--log", default=None, help="save a CSV of the envelope level of every sensor, state and angle")
    args = ap.parse_args()

    src = make_source(args.source, args.replay_file, args.speed, loop=False,
                      ads_rate=args.ads_rate, ads_discard=args.ads_discard)
    if args.source == "replay" and src.n_channels != N_CH:
        sys.exit(f"The replay file has {src.n_channels} sensor columns but ADS_CHANNELS reads {N_CH}. "
                 "Use a recording with the same number of sensors.")
    servos = make_servos(args.servo)
    angles = {n: float(OPEN_ANGLE[n]) for n in SERVO_CHANNELS}
    log = []
    try:
        for n, a in angles.items():
            servos.set(n, a)

        if args.use_saved:
            if not os.path.exists(CAL_FILE):
                sys.exit("No saved calibration yet. Run once without --use-saved.")
            cal = json.load(open(CAL_FILE))
            if len(cal["rest"]) != N_CH:
                sys.exit("The saved calibration is from a different setup (other sensor count or an older method). "
                         "Run once without --use-saved.")
            print(f"Using the calibration saved in {CAL_FILE}")
        else:
            src.flush()
            cal = calibrate(src, args.auto)
            json.dump(cal, open(CAL_FILE, "w"), indent=2)
        th = Thresholds(cal)
        if not th.report(cal):
            sys.exit("\nCalibration failed - nothing was started. Check the sensors and straps, then run again.")

        input("\nReady. Press Enter to start (Ctrl+C to stop)... ") if not args.auto else print("\nStarting (Ctrl+C to stop).")
        src.flush()
        filt, env, det = ButterFilter(), Envelope(cutoff=ENV_HZ), Detector(th)
        max_step = MAX_SPEED_DPS * TICK_S
        n_step = int(STEP_MS * FS / 1000)
        settle = int(TRANSIENT / n_step)                 # first ticks only let the filters settle
        t0 = time.perf_counter()
        tick = 0
        while args.duration is None or time.perf_counter() - t0 < args.duration:
            e = env.process(filt.process(read_chunk(src, n_step)))[-1]       # volts, one per sensor
            level = float(e.mean())
            tick += 1
            t = tick * TICK_S
            state = det.update(level, t) if tick > settle else "open"
            for n in angles:
                goal = CLOSE_ANGLE[n] if state == "closed" else OPEN_ANGLE[n]
                angles[n] += float(np.clip(goal - angles[n], -max_step, max_step))
                servos.set(n, angles[n])
            first = next(iter(angles.values()))
            levels = "  ".join(f"{nm} {e[i]*1000:6.2f}" for i, nm in enumerate(NAMES)) + f"  AVG {level*1000:6.2f} mV (thr {th.on*1000:.2f})"
            print(f"\r{levels}   {state.upper():6s} servo angle {first:5.1f}   ", end="", flush=True)
            log.append((t, *(e * 1000), level * 1000, state, first))
    except (KeyboardInterrupt, EOFError) as ex:
        print(f"\nStopping ({type(ex).__name__}).")
    finally:
        try:
            for n in angles:
                servos.set(n, OPEN_ANGLE[n])               # open the hand, give it a moment, then stop the pulses
            time.sleep(0.6)
            servos.release()
        finally:
            src.close()
        if args.log and log:
            import pandas as pd
            out = args.log if os.path.isabs(args.log) else os.path.join(os.getcwd(), args.log)
            pd.DataFrame(log, columns=["t_sec"] + [n.lower() + "_mv" for n in NAMES] + ["avg_mv", "state", "servo_angle"]).to_csv(out, index=False)
            print(f"Saved log to {out}")
        print("Hand opened and servos released.")


if __name__ == "__main__":
    main()