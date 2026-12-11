from farm import FarmVision
from farm_board import BoardLayout, unique_surface_displacement


def test_front_consensus_can_eliminate_individually_ambiguous_fits():
    reference = BoardLayout(515, 1142, 90, 42)
    supported = reference.translated(2, 0)
    earlier_other = reference.translated(-18, 0)
    fresh_other = reference.translated(18, 0)
    assert FarmVision.unique_front_pair(
        [reference, earlier_other], [fresh_other, supported]) == supported


def test_front_consensus_refuses_two_plausible_centers_or_no_shared_fit():
    reference = BoardLayout(515, 1142, 90, 42)
    other = reference.translated(18, 0)
    assert FarmVision.unique_front_pair([reference, other], [reference, other]) is None
    assert FarmVision.unique_front_pair([reference], [other]) is None


def test_edge_registration_requires_distinct_patches_and_rejects_conflicting_poses():
    votes = [(-79, -89, 0, .998), (-80, -89, 1, .977), (11, -47, 2, .975)]
    assert unique_surface_displacement(votes) in ((-79, -89), (-80, -89))
    assert unique_surface_displacement([(-80, -89, 0, .998), (-79, -89, 0, .999)]) is None
    assert unique_surface_displacement(votes + [(12, -47, 1, .999)]) is None
