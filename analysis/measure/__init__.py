"""Pre-RL measurements of each arm (brief §7 H3, §8 "After Stage 3"): Lane D.1.

Modules (each docstring holds the exact definition and the JSON keys it writes):

- ``common``        fixed loss sets (seeded ``val_mix`` batches; teacher-forced task
                    solutions), the fp32 loss every measure uses, task prompts, tokenizers;
- ``curvature``     Hutchinson Hessian trace and top Hessian eigenvalue (double-backprop HVPs);
- ``density``       solution density under filter-normalised Gaussian perturbations;
- ``calibration``   next-token entropy and top-1 ECE on held-out task solutions;
- ``interpolation`` loss along the straight line between two arms, plus weight distances;
- ``spectra``       singular values and summary statistics of every 2-D weight matrix;
- ``run``           the command line runner (local, or a Kaggle job via push_job.py).

Every number in these modules' JSON is a measurement of the checkpoints it was given.
Numbers produced by the CPU tests on the ``tiny`` shape test the code only and are
never results.
"""
