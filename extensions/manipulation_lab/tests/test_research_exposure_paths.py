"""Research exposure-arm paths: guard contracts only.

The exposure ladder trains the validated M1 recipe (m1_transport_v1 resets,
goal_position_v1 channel) at 1000/3000/5000 updates under research purpose on a
fresh research-grade queue. These tests pin the three guard openings that make
that possible and the refusals that must stay closed. Nothing here collects,
trains or evaluates.
"""
import unittest

from manipulation_lab.learning import TrainSpec
from manipulation_lab.runner import rehearse
from manipulation_lab.specs import TaskSpec


def research_spec(**overrides):
    base = dict(updates=3000, max_seconds=1800, purpose="research",
                resource_scope="shared_project", task_reference="goal_position_v1",
                batch_size=4, chunk_size=16, seed=877101, sampler_seed=877102)
    base.update(overrides)
    return TrainSpec(**base)


class ResearchTaskReferenceTests(unittest.TestCase):
    def test_research_training_accepts_the_validated_goal_channel(self):
        spec = research_spec()
        self.assertEqual(spec.purpose, "research")
        self.assertEqual(spec.task_reference, "goal_position_v1")

    def test_research_training_still_rejects_branch_local_scope(self):
        with self.assertRaisesRegex(ValueError, "Branch-local resource scope is development_only"):
            research_spec(resource_scope="manipulation_lab")

    def test_development_update_cap_is_unchanged(self):
        with self.assertRaisesRegex(ValueError, "Training budget exceeds profile"):
            research_spec(purpose="development_only", updates=3000, max_seconds=600)

    def test_unknown_task_reference_is_still_rejected(self):
        with self.assertRaisesRegex(ValueError, "task_reference"):
            research_spec(task_reference="goal_object_velocity_v1")


class ResearchCollectionProfileTests(unittest.TestCase):
    """Probe with a run path outside every profile root: reaching that error
    proves the earlier purpose/profile guard accepted the request."""

    PROBE = "forbidden/research_profile_probe"

    def test_research_collection_accepts_the_m1_transport_profile(self):
        with self.assertRaisesRegex(ValueError, "outside its profile root"):
            rehearse(self.PROBE, TaskSpec(task="cube_place"), seeds=[877000], max_seconds=120,
                     purpose="research", reset_profile="m1_transport_v1")

    def test_research_collection_still_rejects_the_c3_profile(self):
        with self.assertRaisesRegex(ValueError, "Research collection is restricted to the M1 transport profile"):
            rehearse(self.PROBE, TaskSpec(task="cube_place"), seeds=[877000], max_seconds=120,
                     purpose="research", reset_profile="c3_x_offset_v1")

    def test_research_collection_requires_cube_place(self):
        with self.assertRaisesRegex(ValueError, "requires development CubePlace collection"):
            rehearse(self.PROBE, TaskSpec(task="cube_lift"), seeds=[877000], max_seconds=120,
                     purpose="research", reset_profile="m1_transport_v1")

    def test_development_collection_still_accepts_both_profiles(self):
        for profile in ("c3_x_offset_v1", "m1_transport_v1"):
            with self.subTest(profile=profile):
                with self.assertRaisesRegex(ValueError, "outside its profile root"):
                    rehearse(self.PROBE, TaskSpec(task="cube_place"), seeds=[877000], max_seconds=120,
                             purpose="development_only", reset_profile=profile)

    def test_unknown_profile_is_still_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown expert resource scope/reset profile"):
            rehearse(self.PROBE, TaskSpec(task="cube_place"), seeds=[877000], max_seconds=120,
                     purpose="research", reset_profile="m1_y_offset_v1")


if __name__ == "__main__":
    unittest.main()
