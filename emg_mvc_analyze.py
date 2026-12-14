"""
ENPH 454 - CAPSTONE - TEAM ORANGE

Analysis code for MVC normalization - run on laptop for plots. 


"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

# ---------------- settings ----------------
FILE_PATH = "EMG_MVC_pls.csv"          # put file name here
FS = 1000                              # Hz
BAND = (20, 450)                       # Hz band-pass
MAINS_HZ = 60                          # notch
TRIM_START_S = 1.0                     # ignore the first seconds of each hold 
TRIM_END_S = 0.5                       # and the last moments
ENVELOPE_WINDOW_S = 0.25               # smoothing of the signal curve in the time plot
MVC_REFERENCE = "max"                  # "max" = strongest MVC trial (standard), or "mean" of the MVC trials
SUBTRACT_REST = True                   # remove the resting noise level
SENSORS = ["FDS", "FCU", "FCR", "ED"]  # names of sig1..sig4 (same order as the recorder)
SHOW_PLOT = "--no-show" not in sys.argv     # add --no-show to skip the window
# ------------------------------------------

script_dir = os.path.dirname(os.path.abspath(__file__))


def find_file():
    given = [a for a in sys.argv[1:] if not a.startswith("--")]
    arg = given[0] if given else FILE_PATH
    if arg:
        p = arg if os.path.isabs(arg) else os.path.join(script_dir, arg)
        if not p.lower().endswith(".csv") and os.path.exists(p + ".csv"):
            p += ".csv"
        if not os.path.exists(p):
            sys.exit(f"File not found: {p}")
        return p
    files = glob.glob(os.path.join(script_dir, "EMG_MVC_*.csv"))
    files = [f for f in files if not f.endswith("_pct_mvc.csv")]      # skip this script's own results files
    if not files:
        sys.exit(f"No EMG_MVC_*.csv found in {script_dir}. Record one with emg_mvc_record.py first.")
    return max(files, key=os.path.getmtime)


def clean(x):
    x = x - x.mean(axis=0)
    sos = butter(4, BAND, btype="bandpass", fs=FS, output="sos")
    x = sosfiltfilt(sos, x, axis=0)
    sos = butter(2, (MAINS_HZ - 2, MAINS_HZ + 2), btype="bandstop", fs=FS, output="sos")
    return sosfiltfilt(sos, x, axis=0)


def rms(x):
    return np.sqrt(np.mean(np.square(x), axis=0))


def main():
    path = find_file()
    print(f"Reading {path}")
    df = pd.read_csv(path)
    cols = sorted(c for c in df.columns if c.startswith("sig") and c.endswith("_raw"))
    names = SENSORS[:len(cols)] + [f"sig{i + 1}" for i in range(len(SENSORS), len(cols))]
    x = clean(df[cols].values.astype(float))
    label, trial = df["label"].values, df["trial"].values

    holds = {"mvc": {}, "prosthetic": {}}                 # full hold of each trial, as sample ranges (for the plot)

    def trial_rms(lab):
        out = {}
        for k in sorted(set(trial[label == lab])):
            idx = np.where((label == lab) & (trial == k))[0]
            holds[lab][k] = (idx[0], idx[-1] + 1)
            a, b = int(TRIM_START_S * FS), int(TRIM_END_S * FS)
            seg = x[idx[0] + a: idx[-1] + 1 - b]
            if len(seg) < FS // 2:
                print(f"  skipping {lab} trial {k}: too short ({len(idx) / FS:.1f} s recorded)")
                continue
            out[k] = rms(seg)
        return out

    rest_idx = np.where(label == "rest")[0]
    rest_idx = rest_idx[rest_idx < np.argmax(label != "rest")] if (label != "rest").any() else rest_idx
    rest = rms(x[rest_idx][FS // 2:]) if len(rest_idx) > FS else np.zeros(len(cols))
    mvc, pro = trial_rms("mvc"), trial_rms("prosthetic")
    if not mvc or not pro:
        sys.exit("Need at least one complete MVC trial and one prosthetic trial in the recording.")

    def net(v):
        return np.sqrt(np.maximum(v ** 2 - rest ** 2, 0)) if SUBTRACT_REST else v

    mvc_net = np.array([net(v) for v in mvc.values()])
    ref = mvc_net.max(axis=0) if MVC_REFERENCE == "max" else mvc_net.mean(axis=0)
    pct = np.array([net(v) / ref * 100 for v in pro.values()])          # trials x sensors
    pct_all = pct.mean(axis=1)

    print("\nAmplitudes (mV RMS)")
    print(f"  {'':12s}" + "".join(f"{n:>9s}" for n in names))
    print(f"  {'rest':12s}" + "".join(f"{v * 1000:9.3f}" for v in rest))
    for k, v in mvc.items():
        print(f"  {'MVC ' + str(k):12s}" + "".join(f"{u * 1000:9.3f}" for u in v))
    for k, v in pro.items():
        print(f"  {'prosthetic ' + str(k):12s}" + "".join(f"{u * 1000:9.3f}" for u in v))
    print(f"  {'MVC reference':12s}" + "".join(f"{u * 1000:9.3f}" for u in ref))
    print("\nProsthetic hold as % of MVC")
    print(f"  {'':12s}" + "".join(f"{n:>9s}" for n in names) + f"{'average':>9s}")
    for k, row, a in zip(pro.keys(), pct, pct_all):
        print(f"  {'trial ' + str(k):12s}" + "".join(f"{u:9.0f}" for u in row) + f"{a:9.0f}")
    print(f"  {'mean':12s}" + "".join(f"{u:9.0f}" for u in pct.mean(axis=0)) + f"{pct_all.mean():9.0f}")
    weak = [n for n, r, rr in zip(names, ref, rest) if r < 2 * max(rr, 1e-9) or r == 0]
    if weak:
        print(f"\nWARNING: for {', '.join(weak)} the MVC is barely above the resting noise, so its % is unreliable.")

    res = pd.DataFrame(pct, columns=names, index=[f"trial {k}" for k in pro.keys()])
    res["average"] = pct_all
    out_csv = os.path.splitext(path)[0] + "_pct_mvc.csv"
    res.to_csv(out_csv)

    import matplotlib
    if not SHOW_PLOT:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = os.path.splitext(path)[0]


    # main figure: the muscle signal over time, normalised so that 100 % = maximum squeeze
    win = int(ENVELOPE_WINDOW_S * FS)
    ker = np.ones(win) / win
    env = np.sqrt(np.column_stack([np.convolve(x[:, j] ** 2, ker, mode="same") for j in range(x.shape[1])]))
    env_net = np.sqrt(np.maximum(env ** 2 - rest ** 2, 0)) if SUBTRACT_REST else env
    env_pct = env_net / np.where(ref > 0, ref, np.nan) * 100             # per sensor, % of its own MVC
    avg_pct = np.nanmean(env_pct, axis=1)
    t = np.arange(len(x)) / FS

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [3.2, 1]})
    for j in range(env_pct.shape[1]):
        ax1.plot(t, env_pct[:, j], color="plum", lw=0.8, alpha=0.8, label="each sensor" if j == 0 else None)
    ax1.plot(t, avg_pct, color="darkmagenta", lw=2, label="average of sensors")
    for k, (a0, a1) in holds["mvc"].items():
        ax1.axvspan(a0 / FS, a1 / FS, color="darkorange", alpha=0.18, lw=0, label="contraction, no prosthetic" if k == min(holds["mvc"]) else None)
    for (k, (a0, a1)), p in zip(holds["prosthetic"].items(), pct_all):
        ax1.axvspan(a0 / FS, a1 / FS, color="cornflowerblue", alpha=0.25, lw=0, label="hold with prosthetic" if k == min(holds["prosthetic"]) else None)
        ax1.text((a0 + a1) / 2 / FS, 104, f"{p:.0f}%", ha="center", fontsize=13, fontweight="bold", color="rebeccapurple")
    ax1.axhline(100, color="mediumpurple", ls="--", lw=1)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Muscle signal (% of maximum squeeze)")
    ax1.set_title("Muscle signal over trials (100% = hardest contraction)")
    ax1.set_ylim(0, max(120, np.nanpercentile(avg_pct, 99.8) * 1.15))
    ax1.set_xlim(0, t[-1])
    ax1.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=10)
    ax1.spines[["top", "right"]].set_visible(False)

    mean_pct = pct_all.mean()
    ax2.bar(["Max contraction\n(no prosthetic)", "Contraction with\nthe prosthetic"], [100, mean_pct], color=["orange", "cornflowerblue"], width=0.6)
    ax2.scatter(["Holding with\nthe prosthetic"] * len(pct_all), pct_all, color="rebeccapurple", zorder=3, s=36, label="each trial")
    ax2.text(0, 102, "100%", ha="center", fontsize=13, fontweight="bold")
    ax2.text(1, max(pct_all.max(), mean_pct) + 3, f"{mean_pct:.0f}%", ha="center", fontsize=13, fontweight="bold")
    ax2.set_ylim(0, max(120, pct_all.max() * 1.2))
    ax2.set_ylabel("Muscle effort (% of maximum)")
    ax2.set_title(f"The prosthetic hold used\n{mean_pct:.0f}% of max effort ({100 - mean_pct:.0f}% less)", fontsize=12)
    ax2.legend(frameon=False, loc="upper right", fontsize=10)
    ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_png = base + "_pct_mvc.png"
    fig.savefig(out_png, dpi=200)

    # second figure: the same numbers, one bar per sensor
    labels_x = names + ["average"]
    vals = np.column_stack([pct, pct_all])
    fig2, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(labels_x, vals.mean(axis=0), color=["orange"] * len(names) + ["cornflowerblue"], width=0.6)
    for j in range(vals.shape[1]):
        ax.scatter([j] * len(vals), vals[:, j], color="rebeccapurple", zorder=3, s=36, label="each trial" if j == 0 else None)
        ax.text(j, max(vals[:, j].max(), vals[:, j].mean()) + 3, f"{vals[:, j].mean():.0f}%", ha="center", fontsize=12, fontweight="bold")
    ax.axhline(100, color="plum", ls="--", lw=1)
    ax.text(len(labels_x) - 0.5, 101, "maximum effort (100%)", ha="right", va="bottom", color="darkmagenta", fontsize=10)
    ax.set_ylabel("Muscle effort (% of MVC)")
    ax.set_title("Muscle effort to hold the object with the prosthetic, per sensor")
    ax.set_ylim(0, max(110, vals.max() * 1.15))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig2.tight_layout()
    out_png2 = base + "_pct_mvc_per_sensor.png"
    fig2.savefig(out_png2, dpi=200)
    print(f"\nSaved {out_csv}\nSaved {out_png}  (main figure)\nSaved {out_png2}")
    if SHOW_PLOT:
        plt.show()

if __name__ == "__main__":
    main()