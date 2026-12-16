import glob, os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
for run in [r"logs\rsl_rl\chassis_rl_stand_up\2026-11-19_01-47-44_c1_fixed_term05_noassist",
            r"logs\rsl_rl\chassis_rl_stand_up\2026-12-14_20-44-13_v2_500hz_c1"]:
    files = sorted(glob.glob(os.path.join(run, "events.out.tfevents.*")))
    print("==", run, len(files), "event files")
    tags = {}
    for f in files:
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        for t in ea.Tags().get("scalars", []):
            vals = ea.Scalars(t)
            tags.setdefault(t, []).extend((v.step, v.value) for v in vals)
    for t in ["Train/mean_reward","Train/mean_episode_length","Episode_Reward/upright","Episode_Termination/failed_to_recover","State/pitch_deg","Height/now","Height/target","Episode_Reward/tilt","Episode_Reward/base_height_track"]:
        if t in tags:
            v = sorted(tags[t])
            n = len(v)
            pts = [v[int(i*(n-1)/8)] for i in range(9)] if n>1 else v
            print(f"  {t:42s} " + "  ".join(f"{s}:{val:.4f}" for s,val in pts))
