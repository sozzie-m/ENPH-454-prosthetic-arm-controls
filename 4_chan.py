"""
gesture recorder for an Arduino running with 4chans
A0 = sensor 1, A1 = sensor 2, A2 = sensor 3, A3 = sensor 4, 230400 baud

It cues you through 6 sets of 15 finger gestures. Within a set there is a 5 s rest (hand open and relaxed) between
gestures, and a 20 s rest between sets. One set:

    TT  thumb down only             TL  thumb touches pinky         IR   index + ring down
    II  index down only             HC  hand fully closed           RL   ring + pinky down
    MM  middle down only            IM  index + middle down         IMR  index + middle + ring down
    RR  ring down only              TI  thumb touches index         MRL  middle + ring + pinky down
    LL  pinky down only             TM  thumb touches middle
                                    TR  thumb touches ring
(order in the set: TT II MM RR LL TI TM TR TL HC IM IR RL IMR MRL)


"""

import argparse
import os
import sys
import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import serial
import serial.tools.list_ports

FS = 1000               # Hz
BAUD = 230400           # must match Serial.begin() in the sketch
N_CH = 4                # sensors on A0..A3 
CHANNEL_NAMES = ["FDS", "FCU", "FCR", "ED"]    # which muscle each sensor is on: A0, A1, A2, A3

# gesture code -> what the prompt tells you to do (the order here is the order within the set)
GESTURES = {
    "TT":  "THUMB down only",
    "II":  "INDEX down only",
    "MM":  "MIDDLE down only",
    "RR":  "RING down only",
    "LL":  "PINKY down only",
    "TI":  "touch THUMB to INDEX",
    "TM":  "touch THUMB to MIDDLE",
    "TR":  "touch THUMB to RING",
    "TL":  "touch THUMB to PINKY",
    "HC":  "close the HAND FULLY (fist)",
    "IM":  "INDEX + MIDDLE down",
    "IR":  "INDEX + RING down",
    "RL":  "RING + PINKY down",
    "IMR": "INDEX + MIDDLE + RING down",
    "MRL": "MIDDLE + RING + PINKY down",
}
N_SETS = 6
HOLD_S = 5              # seconds to hold each gesture
REST_S = 5              # seconds of relaxed, open hand between gestures
SET_REST_S = 20         # seconds of rest between sets
INITIAL_REST_S = 6      # one rest at the very start to get ready

script_dir = os.path.dirname(os.path.abspath(__file__))


def find_port():
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        desc = f"{p.description} {p.manufacturer}".lower()
        if any(k in desc for k in ("arduino", "ch340", "usb serial", "usbmodem", "ttyacm")):
            return p.device
    if ports:
        return ports[0].device
    sys.exit("No serial ports found. Is the Arduino plugged in?")


class ArduinoLines: # Reads 'v1,v2,v3,v4' lines. Buffers bytes so a half-received line is never used

    def __init__(self, port, baud):
        try:
            self.ser = serial.Serial(port, baud, timeout=0.05)
        except serial.SerialException as e:
            sys.exit(f"Could not open {port}: {e}\nClose the Serial Monitor / other programs using it and try again.")
        time.sleep(2)                       # the Arduino resets when the port opens
        self.buf = b""
        self.flush()

    def flush(self):
        self.ser.reset_input_buffer()
        self.buf = b""

    def read(self, timeout=2.0):
        t_end = time.time() + timeout
        while True:
            while b"\n" in self.buf:
                line, self.buf = self.buf.split(b"\n", 1)
                parts = line.strip().split(b",")
                if len(parts) == N_CH:
                    try:
                        return [float(p) for p in parts]
                    except ValueError:
                        pass                # garbage line (e.g. at start-up): skip
            if time.time() > t_end:
                raise TimeoutError(f"no {N_CH}-value lines from the Arduino (baud rate {BAUD}? the 4-channel sketch "
                                   "uploaded? Serial Monitor closed?)")
            self.buf += self.ser.read(4096)

    def close(self):
        self.ser.close()


def build_schedule(gestures, n_sets, hold, rest, set_rest):
    """List of (label, seconds, set_number, kind). kind = start | gesture | gap | setrest."""
    sched = [("rest", INITIAL_REST_S, 0, "start")]
    for s in range(1, n_sets + 1):
        for k, g in enumerate(gestures):
            sched.append((g, hold, s, "gesture"))
            last_in_set = k == len(gestures) - 1
            if not last_in_set and rest > 0:
                sched.append(("rest", rest, s, "gap"))
            elif last_in_set and s < n_sets and set_rest > 0:
                sched.append(("rest", set_rest, s, "setrest"))
    return sched


def main():
    ap = argparse.ArgumentParser(description="Record labelled finger-gesture EMG from a 4-channel Arduino (test only)")
    ap.add_argument("--port", default=None)
    ap.add_argument("--baud", type=int, default=BAUD)
    ap.add_argument("--gestures", nargs="+", default=list(GESTURES), choices=list(GESTURES),
                    help="which gestures, in order (default: all 15)")
    ap.add_argument("--sets", type=int, default=N_SETS)
    ap.add_argument("--hold", type=float, default=HOLD_S, help="seconds to hold each gesture (default 5)")
    ap.add_argument("--rest", type=float, default=REST_S, help="seconds of rest between gestures (default 5)")
    ap.add_argument("--set-rest", type=float, default=SET_REST_S, help="seconds of rest between sets (default 20)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    out_file = args.out or os.path.join(script_dir, datetime.now().strftime("EMG_Gestures_%Y%m%d_%H%M%S.csv"))

    schedule = build_schedule(args.gestures, args.sets, args.hold, args.rest, args.set_rest)
    total = sum(s for _, s, _, _ in schedule)
    print(f"{args.sets} sets x {len(args.gestures)} gestures, total {total:.0f} s ({total / 60:.1f} min)")

    port = args.port or find_port()
    print(f"Opening {port} @ {args.baud}...")
    src = ArduinoLines(port, args.baud)
    print("Place electrodes, then get ready. Starting in...")
    for i in (3, 2, 1):
        print(f"  {i}")
        time.sleep(1)
    src.flush()

    chans = [[] for _ in range(N_CH)]
    labels, segments, sets = [], [], []
    stopped = None
    t_start = time.time()
    try:
        for seg, (label, seconds, set_no, kind) in enumerate(schedule):
            nxt = next((l for l, _, _, k in schedule[seg + 1:] if k == "gesture"), None)
            nxt_txt = f"   next: {nxt} - {GESTURES[nxt]}" if nxt else ""
            if kind == "start":
                print(f">>> RELAX with your hand OPEN, keep it still ({seconds:.0f} s){nxt_txt}")
            elif kind == "gap":
                print(f">>> REST, hand open and relaxed ({seconds:.0f} s){nxt_txt}")
            elif kind == "setrest":
                print(f">>> END OF SET {set_no} - rest, hand open and relaxed ({seconds:.0f} s)   "
                      f"next: set {set_no + 1}{nxt_txt}")
            else:
                k = args.gestures.index(label) + 1
                print(f">>> SET {set_no}/{args.sets}  gesture {k}/{len(args.gestures)}:  {label} - "
                      f"{GESTURES[label]}  - hold ({seconds:.0f} s)")
            for i in range(int(seconds * FS)):
                vals = src.read()
                for c in range(N_CH):
                    chans[c].append(vals[c])
                labels.append(label)
                # the opening rest is stored as 2-second pieces with their own segment numbers, so cross-validation
                segments.append(1000 + i // (2 * FS) if kind == "start" else seg)
                sets.append(set_no)
    except (TimeoutError, KeyboardInterrupt) as e:
        stopped = str(e) or "interrupted"
    elapsed = time.time() - t_start
    src.close()

    n = len(labels)
    if stopped:
        print(f"\nStopped: {stopped}.")
    if n == 0:
        sys.exit("Nothing recorded, nothing saved.")
    print("Done recording." if not stopped else f"Saving the {n} samples recorded so far (an incomplete recording).")

    data = {"t_sec": np.arange(n) / FS}
    for c in range(N_CH):
        data[f"sig{c + 1}_raw"] = chans[c]
    data.update({"label": labels, "segment": segments, "set": sets})
    df = pd.DataFrame(data)
    df.to_csv(out_file, index=False)
    print(f"Saved {n} samples to {out_file}")

    fs_meas = n / elapsed
    print(f"Measured sampling rate: {fs_meas:.1f} Hz (nominal {FS} Hz)")
    if abs(fs_meas - FS) / FS > 0.02:
        print("WARNING: measured rate is more than 2% off nominal - the filters will be slightly off.")

    if not args.no_plot:
        t, lab = df["t_sec"].values, df["label"].values
        fig, axes = plt.subplots(N_CH, 1, figsize=(14, 2.4 * N_CH), sharex=True)
        hold_mask = lab != "rest"
        # start and end of every gesture hold, to shade it and write its code above the top panel
        edges = np.flatnonzero(np.diff(np.concatenate([[0], hold_mask.astype(int), [0]])))
        holds = list(zip(edges[::2], edges[1::2]))
        for c, ax in enumerate(axes):
            col = f"sig{c + 1}_raw"
            sig = df[col].values - df[col].mean()
            ax.plot(t, sig, color="darkorchid", linewidth=0.5)
            lo, hi = float(sig.min()), float(sig.max())
            ax.fill_between(t, lo, hi, where=hold_mask, alpha=0.18, color="tab:blue")
            ax.set_ylim(lo, hi + 0.12 * (hi - lo) * (c == 0))
            ax.set_ylabel(f"{col}\n({CHANNEL_NAMES[c]})")
        # a new gesture starts each time the label changes between holds
        for a, b in holds:
            ymax = axes[0].get_ylim()[1]
            axes[0].text(t[a], ymax, lab[a], fontsize=6, rotation=90, va="top", ha="left")
        axes[-1].set_xlabel("Time (s)")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()