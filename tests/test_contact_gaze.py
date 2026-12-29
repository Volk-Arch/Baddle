from math import sqrt
from unittest import TestCase

from scripts.contact_gaze import summarize


def exposure(tick, *, gaze=0., right=(), left=(), pressed=False):
    # Body yaw +90°, neck 30° right. The right pinch centre lies on the optical axis
    # 70 cm from the neck. The wrist itself is 17.5 cm closer along chassis Z.
    return dict(tick=tick, ticks=6, pose=[2., 0., 1.], yaw_deg=90.,
                neck_deg=[30., 0.], gaze_deg=[gaze, 0.],
                hand=[2. - .35 * sqrt(3) + .175, 1.36, .65],
                left_hand=[1.6, .5, 1.25],
                contacts=dict(touch=dict(onset_ticks=right, held=pressed),
                              left_touch=dict(onset_ticks=left, held=False)))


class ContactGazeTests(TestCase):
    def test_mixed_fields_of_view_clip_the_same_pinch_per_exposure(self):
        pose = dict(pose=[0., 0., 0.], yaw_deg=0., neck_deg=[0., 0.],
                    gaze_deg=[0., -40.7], hand=[0., .93, -.545])
        result = summarize([dict(exposure(6), **pose),
                            dict(exposure(12, right=[10]), fov_deg=120., **pose)])
        self.assertEqual(result["before"], dict(hand_frames=1, palm_below_frame=1,
                                                pinch_in_frame=0, pinch_foveal=0))
        self.assertEqual(result["onset_image"], dict(hand_frames=1, palm_below_frame=0,
                                                     pinch_in_frame=1, pinch_foveal=1))

    def test_onsets_share_one_image_and_release_can_precede_capture(self):
        result = summarize([exposure(6, gaze=-10.), exposure(12, right=[7, 10])])
        self.assertEqual(result["onsets"], 2)
        self.assertEqual(result["max_onset_to_image_ticks"], 5)
        self.assertEqual(result["before"], dict(hand_frames=1, palm_below_frame=0,
                                                pinch_in_frame=1, pinch_foveal=0))
        self.assertEqual(result["onset_image"]["hand_frames"], 1)
        self.assertEqual(result["onset_image"]["pinch_foveal"], 1)
        self.assertEqual(result["onset_median_tilt_deg"]["pinch_from_neck"], 0.)
        self.assertEqual(result["held"]["hand_frames"], 0)

    def test_only_contacting_hand_counts_and_gaps_have_no_before(self):
        result = summarize([exposure(6, pressed=True), exposure(18, left=[17])])
        self.assertEqual(result["before"]["hand_frames"], 0)
        self.assertEqual(result["onset_image"], dict(hand_frames=1, palm_below_frame=1,
                                                     pinch_in_frame=0, pinch_foveal=0))
        self.assertLess(result["onset_median_tilt_deg"]["pinch_from_neck"], -45.)
        self.assertEqual(result["held"]["pinch_foveal"], 1)
        self.assertEqual(result["all"]["hand_frames"], 4)

    def test_single_image_without_contact(self):
        result = summarize([exposure(6)])
        self.assertIsNone(result["max_onset_to_image_ticks"])
        self.assertIsNone(result["onset_median_tilt_deg"])
        self.assertEqual(result["onsets"], 0)
        self.assertEqual(result["before"]["hand_frames"], 0)
