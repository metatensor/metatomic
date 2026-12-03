from metatomic_torch import unit_dimension_for_quantity


def test_unit_dimension_for_quantity():
    assert unit_dimension_for_quantity("energy") == "energy"
    assert unit_dimension_for_quantity("energy_uncertainty") == "energy"
    assert unit_dimension_for_quantity("energy_ensemble") == "energy"
    assert unit_dimension_for_quantity("energy/variant") == "energy"

    assert unit_dimension_for_quantity("heat_flux") == "heat_flux"
    assert unit_dimension_for_quantity("feature") == "none"
    assert unit_dimension_for_quantity("unknown::output") == ""
