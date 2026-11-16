# Open questions for the human

None of these block the work. Each has a documented default in ASSUMPTIONS.md, and the runs can proceed as they are.

1. **K in HOLDOUTTOPK.**
   - Table 19's column is headed "k for HOLDOUTTOPK", but it lists fit/holdout splits (90%/10%, 95%/5%).
   - I read those as the splits and set K = 10 (ASSUMPTIONS #6).
   - If you know the intended K, it is the config key `ino.holdout_topk.K`.
2. **3-step DDIM timesteps.**
   - Not stated in the paper. I inferred [666, 333, 0] from the appearance of the unconditional samples in Fig. 1 (ASSUMPTIONS #1).
3. **Compute budget for seeds.**
   - One seed on the full grid is about 140 GPU-hours on RTX 3090s (about 20 h on 7 GPUs).
   - The default plan is seed 0 on 100 images, plus seeds 1 and 2 on 20 images (about 56 GPU-hours more).
   - Do you want all 3 seeds on 100 images (about 420 GPU-hours)? Set `EXTRA_N_IMAGES=100` in `run_grid.sh`.
   - **Resolved (2026-11-15):** the default plan was run. Seed-to-seed SD of the cell means is 0.01–0.11 dB (`results/seed_variability.md`), so more seeds would add little.
4. **GPU 0 is busy.**
   - It showed 100% utilisation from another process during development, so the commands I suggest use GPUs 1–7.
   - Please confirm which GPUs I may use.
   - **Resolved:** the human ran the grid on GPUs 4–7.
