"""Physical transfer and regrasp are observations in the free phase."""
from unittest import TestCase

from scripts.table_return import over_table, transfer_outcome


def frame(t, over, held=False, resting=True):
    return dict(seconds=t, held=held, over=over,
                support=over if resting and not held else None)


def carry(a="a", b="b"):
    return [frame(.1, a), frame(.2, a, True), frame(.4, None, True),
            frame(.7, b, True), frame(.8, b, resting=False), frame(.9, b)]


class TableReuseTests(TestCase):
    def test_overhead_is_not_support(self):
        geom = dict(width=.6, depth=.5, center_a=[-.35, 1., 0.], center_b=[.35, 1., 0.])
        self.assertEqual(over_table([-.2, 2., 0.], geom), "a")
        self.assertEqual(over_table([.2, 2., 0.], geom), "b")
        for point in ([0., 2., 0.], [.2, .9, 0.], [.2, 1.1, .3]):
            self.assertIsNone(over_table(point, geom))

    def test_transfer_then_regrasp_in_either_direction(self):
        for a, b in (("a", "b"), ("b", "a")):
            rows = carry(a, b) + [frame(1.9, b)]
            result = transfer_outcome(rows)
            self.assertTrue(result["transferred"])
            self.assertFalse(result["reused"])
            result = transfer_outcome(rows + [frame(2., b, True)])
            self.assertTrue(result["reused"])
            self.assertEqual(result["transfers"], [dict(source=a, target=b, grasp_s=.2,
                             supported_since_s=.9, confirmed_s=1.9, regrasp_s=2.)])

    def test_intervention_roll_same_side_and_unrelated_grasp_do_not_count(self):
        end = [frame(1.9, "b"), frame(2., "b", True)]
        for rows in ([frame(.1, "b")], [frame(.1, "a"), frame(.4, "b")],
                     carry("b", "b"), carry()[1:], carry()[:2] + carry()[4:],
                     carry()[:2] + [frame(.5, None)] + carry()[3:]):
            result = transfer_outcome(rows + end)
            self.assertFalse(result["transferred"])
            self.assertFalse(result["reused"])

    def test_cannot_credit_time_before_first_sample_or_across_unstable_support(self):
        for middle in ([], [frame(1.89, "b")],
                       [frame(1.1, "b", resting=False), frame(1.95, "b")]):
            result = transfer_outcome(carry() + middle + [frame(2.2, "b", True)])
            self.assertFalse(result["transferred"])
            self.assertFalse(result["reused"])

    def test_regrasp_elsewhere_cannot_reuse_a_completed_transfer(self):
        for middle in ([], [frame(2., "a")]):
            result = transfer_outcome(carry() + [frame(1.9, "b")] + middle + [frame(2.1, "a", True)])
            self.assertTrue(result["transferred"])
            self.assertFalse(result["reused"])

    def test_regrasp_can_begin_another_transfer(self):
        rows = carry() + [frame(1.9, "b"), frame(2., "b", True), frame(2.4, "a", True),
                          frame(2.5, "a"), frame(3.5, "a")]
        result = transfer_outcome(rows)
        self.assertEqual([e["regrasp_s"] for e in result["transfers"]], [2., None])
