"""
ENPH 454 - CAPSTONE - TEAM ORANGE

MVC normalization testing code - records 6 trials, 3 biological, 3 prosthetic. 

"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import numpy as np

# ---------------- settings ----------------
TRIALS = 3            # how many times each condition is repeated
HOLD_S = 5            # seconds of each squeeze / hold
REST_S = 15           # seconds of rest between trials 
INITIAL_REST_S = 5    # relaxed recording at the start
FS = 1000             # Hz
# ------------------------------------------


CONTROL_SCRIPT_NAMES = ["emg_servo_new"] 

for _name in CONTROL_SCRIPT_NAMES:
    try:
        ctl = __import__(_name)
        make_source, NAMES = ctl.make_source, ctl.NAMES
        break
    except ImportError as e:
        if getattr(e, "name", None) != _name:      # the script exists but one of ITS imports failed: say so
            sys.exit(f"Found {_name}.py but it could not load: {e}")
else:
    sys.exit("Could not find your control script. Put emg_mvc_record.py in the same folder as emg_servo_new.py "
             "(or add its file name to CONTROL_SCRIPT_NAMES near the top of this file).")

script_dir = os.path.dirname(os.path.abspath(__file__))


def build_schedule(trials, hold, rest, prep, initial_rest):
    """List of (label, trial number, seconds, message, arm_live). The arm is live during the whole prosthetic block."""
    s = [("rest", 0, initial_rest, "RELAX completely - recording your resting level", False)]
    for label, msg in (("mvc", "SQUEEZE the object as hard as you can (no prosthetic)"),
                       ("prosthetic", "HOLD the object using the PROSTHETIC")):
        live = label == "prosthetic"
        for k in range(1, trials + 1):
            s.append(("prep", k, prep, f"Get ready: {label} trial {k} of {trials}", live))
            s.append((label, k, hold, msg, live))
            s.append(("rest", k, rest, "RELAX", live))
    return s


def main():
    ap = argparse.ArgumentParser(description="Record EMG for the MVC comparison")
    ap.add_argument("--trials", type=int, default=TRIALS)
    ap.add_argument("--hold", type=float, default=HOLD_S)
    ap.add_argument("--rest", type=float, default=REST_S)
    ap.add_argument("--out", default=None, help="output CSV (default: EMG_MVC_<date>_<time>.csv next to this script)")
    ap.add_argument("--source", choices=["ads1263", "replay"], default="ads1263")
    ap.add_argument("--replay-file", default=None)
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed")
    ap.add_argument("--servo", choices=["dry", "pca9685"], default="pca9685",
                    help="pca9685 = the arm moves (default). dry = nothing moves, for testing")
    ap.add_argument("--use-saved", action="store_true", help="reuse the last calibration instead of calibrating again")
    args = ap.parse_args()

    out = args.out or os.path.join(script_dir, datetime.now().strftime("EMG_MVC_%Y%m%d_%H%M%S.csv"))
    sched = build_schedule(args.trials, args.hold, args.rest, PREP_S, INITIAL_REST_S)
    total = sum(s[2] for s in sched)
    src = make_source(args.source, args.replay_file, args.speed)
    servos = ctl.make_servos(args.servo)
    angles = {n: float(ctl.OPEN_ANGLE[n]) for n in ctl.SERVO_CHANNELS}
    rows, labels, trials_col, states = [], [], [], []
    t_start = None
    print(f"\nThis takes about {(total + ctl.REST_S + ctl.CLOSE_S) / 60:.1f} minutes. Sensors on, object within reach.")
    print("Use the SAME object, the SAME grip and the SAME electrode positions for both conditions.")
    try:
        for n, a in angles.items():
            servos.set(n, a)
        # calibration: the arm needs it to follow the muscle signal in the prosthetic trials 
        if args.use_saved:
            if not os.path.exists(ctl.CAL_FILE):
                sys.exit("No saved calibration yet. Run once without --use-saved.")
            cal = json.load(open(ctl.CAL_FILE))
            if len(cal["rest"]) != ctl.N_CH:
                sys.exit("The saved calibration is from a different setup. Run once without --use-saved.")
        else:
            src.flush()
            cal = ctl.calibrate(src, auto=False)
            json.dump(cal, open(ctl.CAL_FILE, "w"), indent=2)
        th = ctl.Thresholds(cal)
        if not th.report(cal):
            sys.exit("\nCalibration failed - nothing was recorded. Check the sensors and straps, then run again.")
        input("\nCalibration done. Press Enter to start the recording (Ctrl+C stops and saves)... ")
        src.flush()
        filt, env, det = ctl.ButterFilter(), ctl.Envelope(cutoff=ctl.ENV_HZ), ctl.Detector(th)
        n_step = int(ctl.STEP_MS * FS / 1000)
        max_step = ctl.MAX_SPEED_DPS * ctl.TICK_S
        settle = int(ctl.TRANSIENT / n_step)             # first ticks only let the filters settle
        tick = 0
        t_start = time.perf_counter()
        for label, trial, secs, msg, live in sched:
            n = int(round(secs * FS))
            print(f"\n{msg}" + ("   [arm is LIVE]" if live else ""))
            if label in ("mvc", "prosthetic"):
                print("\a", end="")
            done = 0
            while done < n:
                m = min(n_step, n - done)
                chunk = np.array([src.read() for _ in range(m)], dtype=float)
                e = env.process(filt.process(chunk))[-1]          # the filters run all the time, so they are settled
                level = float(e.mean())
                if m == n_step:
                    tick += 1
                    state = det.update(level, tick * ctl.TICK_S) if tick > settle else "open"
                else:
                    state = det.state
                if live:                                            # drive the arm from muscle signal
                    for name in angles:
                        goal = ctl.CLOSE_ANGLE[name] if state == "closed" else ctl.OPEN_ANGLE[name]
                        angles[name] += float(np.clip(goal - angles[name], -max_step, max_step))
                        servos.set(name, angles[name])
                rows.extend(map(tuple, chunk))
                labels.extend([label] * m)
                trials_col.extend([trial] * m)
                states.extend([state if live else ""] * m)
                done += m
                print(f"\r   {label:10s} {secs - done / FS:4.1f} s left   level {level * 1000:6.2f} mV"
                      + (f"   {state.upper():6s}" if live else "          "), end="", flush=True)
        print("\n\nDone.")
    except (KeyboardInterrupt, EOFError) as ex:
        print(f"\nStopped early ({type(ex).__name__}). Saving what was recorded.")
    finally:
        try:
            for name in angles:
                servos.set(name, ctl.OPEN_ANGLE[name])         # open the hand, give it a moment, then stop the pulses
            time.sleep(0.6)
            servos.release()
        finally:
            src.close()
        if rows:
            elapsed = time.perf_counter() - t_start
            rate = len(rows) / elapsed
            if args.source == "ads1263" and abs(rate - FS) > 0.05 * FS:
                print(f"WARNING: the real sample rate was {rate:.0f} Hz, not {FS}. The analysis assumes {FS}.")
            import pandas as pd
            df = pd.DataFrame(np.array(rows, dtype=float), columns=[f"sig{i + 1}_raw" for i in range(len(rows[0]))])
            df.insert(0, "t_sec", np.arange(len(df)) / FS)
            df["label"], df["trial"], df["arm_state"] = labels, trials_col, states
            df.attrs = {}
            df.to_csv(out, index=False)
            print(f"Saved {len(df)} samples ({len(df) / FS:.0f} s) to {out}")
            print("Sensor columns, in order: " + ", ".join(f"sig{i + 1}_raw = {n}" for i, n in enumerate(NAMES)))
            print("Next: python3 emg_mvc_analyze.py")


if __name__ == "__main__":
    main()