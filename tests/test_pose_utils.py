from spotter_ml.core.pose_detector import Landmark, PoseFrame, is_visible, next_timestamp_ms, normalized_to_pixel


def test_timestamps_increase_even_within_one_millisecond():
    assert next_timestamp_ms(20, 20) == 21
    assert next_timestamp_ms(100, 21) == 100


def test_normalized_coordinates_map_to_image_bounds():
    assert normalized_to_pixel(0, 0, 640, 480) == (0, 0)
    assert normalized_to_pixel(1, 1, 640, 480) == (639, 479)
    assert normalized_to_pixel(0.5, 0.5, 640, 480) == (320, 240)
    assert normalized_to_pixel(-0.1, 0.5, 640, 480) is None
    assert normalized_to_pixel(0.5, 0.5, 0, 480) is None


def test_visibility_and_empty_detection():
    assert is_visible(Landmark(0, 0, 0, 0.5))
    assert not is_visible(Landmark(0, 0, 0, 0.49))
    assert not is_visible(Landmark(0, 0, 0, None))
    assert not PoseFrame(1, (), ()).detected
