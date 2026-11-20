# Targeted literature and novelty boundary

Checked2026-10-12 using primary papers/project sources. This is a focused positioning check,not an exhaustive novelty search or reproduction.

- [VINN / The Surprising Effectiveness of Representation Learning for Visual Imitation](https://www.roboticsproceedings.org/rss18/p010.pdf): nearest-neighbor action imitation in learned visual representation space is established. Our pilot stores residual corrections to a frozen policy and explicitly compares an old-support reversion gate; it must not claim nearest-neighbor visual control as new.
- [Policy Decorator,ICLR2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/45c361d4117d598d4bb6568b407e9ac9-Abstract-Conference.html): residual refinement of pretrained imitation policies already exists. Its online RL/exploration objective is not implemented here; no quantitative performance is imported.
- [Residual Skill Policies,CoRL/PMLR205](https://proceedings.mlr.press/v205/rana23a.html): state-dependent skill selection and residual adaptation are mature concepts. This pilot uses only saved executed recovery labels and an observation-support margin,without RL or skill synthesis.
- [TRANSIC models/project source](https://huggingface.co/transic-robot/models-moved/blob/main/README.md): online correction data have been used to learn residual policies on simulation policies. The current method question is a bounded recovery/retention tradeoff on the same PushT task,not sim-to-real transfer.

Residual learning,policy freezing and retrieval alone cannot support algorithmic novelty. The proposed test can provide new mechanism/behavioral evidence about protecting old skill support during failure correction. Whether this combination warrants a new method claim requires results,closest comparator analysis and fresh-state evaluation. Do not report an independent confirmation,universal preservation guarantee or paper acceptance probability.
