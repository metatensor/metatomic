#include <filesystem>

#include <catch.hpp>

#include <metatomic.hpp>

// This needs to be in its own executable, so that no plugin is registered
// before the tests run. `METATOMIC_PYTHON` is set by run-cxx-tests.rs to a
// Python with the metatomic package installed.
TEST_CASE("Automatic plugin loading") {
    auto root = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path().parent_path();
    auto path = root / "python" / "metatomic_core" / "tests-data" / "base-model.py";

    // giving a plugin name never loads plugins automatically
    CHECK_THROWS_WITH(
        metatomic::load_model(path.string(), std::nullopt, "python"),
        "invalid parameter: no plugin named 'python' is registered"
    );

    // without a plugin name, the python plugin is loaded for `.py` files
    auto model = metatomic::load_model(path.string());
    CHECK(model.metadata().name() == "sum of positions");

    // the plugin is now registered
    model = metatomic::load_model(path.string(), std::nullopt, "python");
    CHECK(model.metadata().name() == "sum of positions");
}
