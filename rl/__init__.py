"""Stage 4 RL code (brief §6.1, §6.2): GRPO loop, difficulty calibration, monitor, T4 smoke.

- ``rl.grpo``      minimal self-written Dr.-GRPO loop (no TRL), backends hf / vllm
- ``rl.calibrate`` pass@k sweep (unbiased estimator) and the frozen task config
- ``rl.problems``  RL prompts (train split), eval problems (test split), few-shot prefixes
- ``rl.generation`` the one generation interface and its hf / vllm backends
- ``rl.policy``    model loading and per-token log-probabilities for training
- ``rl.monitor_rl`` table + SVG figures from a run's step log
- ``rl.smoke``     the Kaggle / Colab T4 smoke (step-time table per backend)
"""
