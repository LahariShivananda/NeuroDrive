from ml.dataset import generate_front_configurations


def test_generate_front_configurations():
    configurations = generate_front_configurations(
        distances=[5.0, 10.0, 20.0],
        speeds=[5.0, 10.0],
        accelerations=[0.0]
    )

    assert len(configurations) == 6

    assert configurations[0] == (5.0, 5.0, 0.0)
    assert configurations[-1] == (20.0, 10.0, 0.0)