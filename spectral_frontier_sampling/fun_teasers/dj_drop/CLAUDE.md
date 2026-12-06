# Spectral Tracing: 20-s neon DJ booth clip (dj_drop)

Current script: `render_dj_drop_v1.py`. Never overwrite a version that Brian has seen. A fix round makes `_v2.py`.
No manim. The script draws frames with numpy, PIL and cv2 and pipes them to ffmpeg (`../common.py`, 14 workers).
The script also builds the sound in numpy.

- Render: `export PATH=/home/bchao/miniforge3/envs/anim/bin:$PATH`, then `python render_dj_drop_v1.py l|h`.
  The output is `media/final/ST_dj_drop_v1_<540p30|1080p60>.mp4` and a contact sheet in `scratch/`. The h render takes
  about 45 s. `python render_dj_drop_v1.py still 0 11.2` writes stills to `scratch/`.
- Idea: the spectral frontier works like a low-pass filter that opens. The LED wall lights only the latent, drawn to
  scale with one LED per token. It shows the climber's real noisy state x_t at each step. The LOW-PASS knob shows the
  grid edge n/2 and turns in the 11 real growth notches. The analyzer bars show log10 SNR per ring. A bar glows when its
  ring has emerged (SNR >= 0.01). The dashed white line is the frontier.
- Sound: the track starts as hiss. Its hiss level is the share of grid rings that are still noise. Each layer fades in
  when the frontier crosses its band: kick and sub at rings 1-2, bass at 3-5, chords at 7-13, lead at 18-34, hats at
  54-96. The whole mix goes through an STFT low-pass at the grid edge (ring to Hz on a log scale, 40 Hz to 16 kHz).
  A knob click plays at each growth. A riser starts at step 46, where the grid reaches 256. The drop comes at 14.0 s.
- Timeline: steps 0-49 run from 0.8 s to 13.45 s (0.13, 0.17 and then 0.5 s per step). THE DROP is at 14.0 s,
  "5.3x faster" is at 15.2 s, and the end card is at 17.4 s.
- Numbers (all from `../common.py`): OURS[14] grid sizes, frontier(14), lsnr(14), tokens = (n/2)^2 of 16,384.
  5.3x = 70.5 s / 13.2 s, measured (PROMPTS[14]).
- Known issue: in the last steps, the frontier (from the final spectrum) is ahead of the grid edge. The rings past the
  cutoff are shown dimmed. This is the real data.
