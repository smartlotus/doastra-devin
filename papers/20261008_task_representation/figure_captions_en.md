# Main figure captions

**Figure 1. Knowledge sources and execution.** The task-trained teacher provides frozen visual conditioning. The new MLP uses additional teacher trajectories and predicts six absolute XY controls. Teacher training is an inherited resource; the denoiser is excluded from student residency.

**Figure 2. Fixed common-state task outcomes.** Each bar represents one fixed trained model or control on the shared 100-state set. Whiskers are 95% Wilson intervals conditional on the evaluated models. Exact same-state paired comparisons appear in paired_results.csv. In the prelaunch draft, this figure is a pending-results template.

**Figure 3. Measured deployment cost and task capability.** The horizontal axis is synchronized warm p50 raw-observation-to-action-array time; the vertical axis is fixed-state success. Legend labels include the full encoder-inclusive parameter count. Hardware and precision are common. These values are not robot-loop rates. In the prelaunch draft, this figure is a pending-results template.

**Figure 4. Improved fitting without correction benefit.** Historical correction-label coordinate MAE falls from approximately 3.48 to 1.19 mm while same-round task success changes from 12/20 to 10/20. Equal-budget teacher-only continuation also achieved 10/20. The labels were small and phase-imbalanced. This figure does not establish a causal relationship between action error and success, or general failure of correction methods.
