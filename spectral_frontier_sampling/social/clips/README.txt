Spectral Tracing (CVPR 2027 submission): X launch clips
Packed 2026-12-03.

There are two zip files:

  spectral_tracing_x_clips.zip       19 video clips, 80 MB in total
  spectral_tracing_render_data.zip   the data to render the clips again, 1.3 GB (optional)

Each clip is an MP4 file (H.264, 1920x1080, 60 fps, no audio), 12 to 38 seconds long.
The "faststart" flag is set, so a web page can play a clip before it loads fully.
The clips are made with manim. The source code is in the public repository
github.com/bchao1/project_animations, in the folder spectral_frontier_sampling/social.
The running example is the climber image (cinematic prompt 14, paper Fig. 1).


Main thread clips (M series)
----------------------------

  M1_Race.mp4         13 s   Full resolution (left) and ours (right), from noise to the image on one wall clock.
                             The measured times are 70.5 s and 13.2 s (5.3x).
  M1G_Gallery.mp4     20 s   Ours only: six 2K images, then six 4K images. Each latent grows on its own schedule.
  M2_Spectrogram.mp4  21 s   A noisy image becomes its 2D spectrum. The spectrogram then fills step by step,
                             and the spectral frontier is drawn.
  M3_Waste.mp4        15 s   The height of the spectrogram is compute per step. Full resolution spends 83%
                             of its compute on noise.
  M4_Trace.mp4        19 s   At each step, the method tests the spectrum and decides to keep or grow the latent.
  M5_Results.mp4      18 s   Paper Fig. 4: full resolution, TeaCache, Bottleneck Sampling, RALU, SPEED and ours,
                             at 2K and at 4K, with the speedup of each image.
  M7_Stacks.mp4       12 s   Paper Fig. 7: ours added to a distilled 4-step model, to TeaCache and to SpargeAttn.
  M8_Video.mp4        19 s   Video models: Wan2.2-TI2V-5B and Self-Forcing, full resolution against ours.


Explainer clips (E series)
--------------------------

  E1_Views.mp4        38 s   The spectrogram built from slices: the spectrum at each step, and each frequency over time.
  E1_Slices.mp4       18 s   The spectrogram with two linked slices. Both crossings sit on the spectral frontier.
  E1_Surface.mp4      17 s   The spectrogram as a 3D surface. Its cut with the noise-floor plane is the frontier.
  E2_Sweep.mp4        21 s   How one column of the spectrogram comes from the ring averages of a 2D spectrum.
  E4_Power.mp4        20 s   1000 images sorted by band power (smooth to detailed), and the speedup of each tail.
  E7_Heuristic.mp4    15 s   Fixed schedules (SPEED, Bottleneck Sampling, RALU) against our traced schedule.
  E9_Text4K.mp4       22 s   Text in 4K images: full resolution against ours, zoomed onto each sign.
  E10_Schedules.mp4   17 s   Each image traces its own schedule. Smooth images grow late, detailed images grow early.
  E11_Resolution.mp4  24 s   One prompt at 1K, 2K and 4K. The speedup grows with resolution (1.4x, 4.7x, 6.5x).
  E12_Test.mp4        28 s   The keep-or-grow test at every step (a clearer version of M4).
  E13_ComputeAxis.mp4 27 s   Why the frequency axis can be re-spaced so that area is compute.
  E14_Code.mp4        32 s   The keep-or-grow loop as code: 7 lines added to a plain flow-matching sampler.


Render the clips again
----------------------

You need spectral_tracing_render_data.zip only to render the clips again (for example, to change a clip).
Clone github.com/bchao1/project_animations, unpack the zip in the root folder of the clone,
and follow spectral_frontier_sampling/README.md in the repository.


Download
--------

The links in the message that came with this file are valid for 7 days.
With curl, put each link in quotes:

  curl -L -o spectral_tracing_x_clips.zip "<link>"
  python3 -m zipfile -e spectral_tracing_x_clips.zip .

The zip for rendering goes into the root folder of the repository clone:

  cd project_animations
  curl -L -o spectral_tracing_render_data.zip "<link>"
  python3 -m zipfile -e spectral_tracing_render_data.zip .
