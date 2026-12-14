# Images on the README

| File | What it shows | Made from |
| --- | --- | --- |
| `hero.gif` | 0:38–0:47 of a trained policy dancing a 75 s web clip | the policy's simulated poses, recorded in Isaac Lab, re-rendered in MuJoCo |
| `dance_poses.jpg` | six moments of the same rollout: 0:01, 0:19, 0:40, 0:41, 1:06, 1:08 | as above |
| `studio_*.png` | the G1 Dance Studio in dark mode: home, robot motion, training, training settings, export | headless Chrome screenshots of the local studio, 2026-12-14 |
| `badges/*.svg` | the badges under the title | drawn locally; nothing is loaded from a badge service |

## Privacy

- The renders show only the robot. No dancer footage or body mesh is used.
- In the screenshots, every view of the dancer is hidden before capture. Thumbnails are blurred (48 px, low
  saturation), and the dancer's half of the side-by-side video is replaced by the frame shrunk to 8×6 pixels and
  stretched back, which leaves only a few averaged colours. Project and run names are replaced (`dance_clip`,
  `dance_B0`), and project notes are hidden.
- The robot still reproduces the dancer's movement, which [data_policy.md](../data_policy.md) treats as personal
  data. The web clip is used with the permission of its dancer and channel; it is not named here.
- Nothing here is made from the Hugging Face adavu clips: their licence (CC BY-NC-ND) does not allow sharing
  derived videos.

## Remaking them

The rollout comes from a trained run and its motion; set `RUN` and `MOTION` to your own.

```bash
RUN=logs/rsl_rl/g1_flat/<date>_<run>          # a trained run folder
MOTION=data/g1_motion/<clip>/motion.npz      # the motion it was trained on
OUT=/tmp/showcase
# 1. record the policy's poses (GPU, about 2 min); the metrics match the run's own evaluation
flock logs/gpu.lock scripts/isaaclab_run.sh scripts/eval_policy.py --task=Tracking-Flat-G1-v0 --headless \
    --num_envs 4 --motion_file $MOTION --checkpoints $RUN/model_9999.pt --out_dir $OUT --save_states
ST=$(ls $OUT/*_states.npz)
G=third_party/ViMoS/retarget/GMR/.venv/bin/python

# 2. the hero clip (still camera, so the GIF stays small) and the GIF
$G scripts/render_showcase.py video --states $ST --start 38 --end 47 --width 1600 --height 800 \
    --distance 4.0 --look_z 0.72 --fixed --out $OUT/hero.mp4
# seamless loop: the last 0.5 s blends into the start
ffmpeg -i $OUT/hero.mp4 -filter_complex "[0:v]trim=start=0.5,setpts=PTS-STARTPTS[a];\
[0:v]trim=end=0.5,setpts=PTS-STARTPTS[b];[a][b]xfade=transition=fade:duration=0.5:offset=8.0,fps=20,\
scale=800:-1:flags=lanczos,split[x][y];[x]palettegen=max_colors=128:stats_mode=full[p];\
[y][p]paletteuse=dither=sierra2_4a" docs/media/hero.gif

# 3. the pose lineup (then resized to 1800 px wide, JPEG quality 90)
$G scripts/render_showcase.py lineup --states $ST --times 1.5 18.6 40.4 41.0 65.6 68.2 \
    --labels "Araimandi|0:01" "Arm sweep|0:19" "Leg lift|0:40" "Side reach|0:41" "Muzhumandi|1:06" "Balance|1:08" \
    --width 2400 --height 780 --look_z 0.62 --band 0.17 --out $OUT/poses.png
```

The studio screenshots were taken from a second studio instance with auto-run off
(`STUDIO_PORT=8766 STUDIO_AUTO=0 scripts/studio.sh`) at 1440 px wide and 2× scale, then cropped and resized to
1400 px (home: 1800 px). The hiding and renaming were applied to the page through the Chrome DevTools protocol
before each capture.
