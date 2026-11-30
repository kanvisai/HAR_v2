# arm_reach_validation_bench

Synthetic validation bench for the arm extend/retract proposal (see ARM_EXTEND_RETRACT_PROPOSAL_CLAUDE.md, section 5).

- `arm_reach_fsm.py`  reference detector (also a CLI: `python arm_reach_fsm.py poses.npy --fps 24 --csv out.csv`)
- `synth.py`          kinematic simulator (8 keypoints, yaw, walking swing, reaches, noise, dropouts, glitches)
- `bench.py`          detectors (proposed, Gemini verbatim, v3-like mask) and metrics
- `gemini_ref.py`     Gemini's code from the attachment, unmodified
- `run_all.py`        main experiments (~8 min on 2 cores)   -> run_all_output.txt
- `run2.py`           threshold sweep, noise/glitch stress, bilateral flag (~6 min) -> run2_output.txt
- `test_arm_reach_fsm.py`  10 unit/regression tests (`python test_arm_reach_fsm.py` or pytest)

Requires only numpy. The simulator shares anthropometric priors with the detector: it is a logic/stress test,
not a substitute for labelled real clips.
