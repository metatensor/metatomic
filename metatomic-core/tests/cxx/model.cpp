#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch.hpp>
#include <metatensor.hpp>

#include "metatomic.hpp"

#include "./helpers.hpp"


class SimpleCppModel final: public metatomic::BaseModel {
public:
    explicit SimpleCppModel(double scale): scale_(scale) {}

    metatomic::ModelCapabilities capabilities() const override {
        return metatomic::ModelCapabilities::builder()
            .atomic_types({1, 4, 7, 10})
            .interaction_range(4.5)
            .length_unit("nm")
            .supported_devices({metatomic::ModelCapabilities::Device::CPU})
            .dtype(metatomic::ModelCapabilities::DType::Float32)
            .add_output(metatomic::Quantity::builder()
                .name("energy")
                .unit("eV")
                .sample_kind(metatomic::SampleKind::System)
                .build())
            .add_output(metatomic::Quantity::builder()
                .name("custom::output")
                .unit("eV")
                .sample_kind(metatomic::SampleKind::Atom)
                .build())
            .build();
    }

    metatomic::ModelMetadata metadata() const override {
        return metatomic::ModelMetadata::builder()
            .name("simple C++ model")
            .description("test model for BaseModel")
            .build();
    }

    std::vector<metatomic::PairListOptions> requested_pair_lists(
        const std::vector<metatomic::Quantity>& requested_outputs
    ) const override {
        (void) requested_outputs;
        return {};
    }

    std::vector<metatomic::Quantity> requested_inputs(
        const std::vector<metatomic::Quantity>& requested_outputs
    ) const override {
        (void) requested_outputs;
        return {};
    }

    std::vector<metatensor::TensorMap> execute_inner(
        const std::vector<metatomic::System>& systems,
        std::optional<metatensor::Labels> selected_atoms,
        const std::vector<metatomic::Quantity>& requested_outputs,
        std::optional<int64_t> stream
    ) override {
        last_stream = stream;

        std::vector<metatensor::TensorMap> outputs;
        outputs.reserve(requested_outputs.size());

        size_t atom_count = 0;
        if (selected_atoms != std::nullopt) {
            atom_count = selected_atoms->count();
        } else {
            for (const auto& system: systems) {
                atom_count += system.size();
            }
        }

        for (const auto& output: requested_outputs) {
            if (output.name() != "energy") {
                throw metatomic::Error("unknown output: " + output.name());
            }

            double energy = scale_ * static_cast<double>(atom_count);
            outputs.push_back(scalar_tensor(energy, output.name()));
        }

        return outputs;
    }

    /// stream given to the last call of `execute_inner`
    std::optional<int64_t> last_stream = std::nullopt;

private:
    double scale_;
};

TEST_CASE("BaseModel") {
    // Any change here means the ABI will break and the new version will need to
    // be a major version bump.
    CHECK(sizeof(metatomic::BaseModel) == 24);
    size_t base_size = sizeof(metatomic::BaseModel)  // base class
                     + sizeof(mta_model_t);          // model_
    CHECK(sizeof(metatomic::ExternalModel) == base_size + 16);

    auto model = std::make_unique<SimpleCppModel>(2.5);

    auto capabilities = model->capabilities();
    CHECK(capabilities.atomic_types().size() == 4);

    const auto& outputs = capabilities.outputs();
    CHECK(outputs.size() == 2);
    CHECK(outputs[0].name() == "energy");
    CHECK(outputs[1].name() == "custom::output");
    CHECK(outputs[1].sample_kind() == metatomic::SampleKind::Atom);

    auto system = test_system(4);
    auto systems = std::vector<metatomic::System>();
    systems.push_back(std::move(system));

    // NOTE: we call execute_inner directly only for testing
    // in practice, the model should be executed through the `mta_execute_model` function
    auto requested_outputs = std::vector<metatomic::Quantity>{outputs[0]};
    auto results = model->execute_inner(systems, std::nullopt, requested_outputs, std::nullopt);

    REQUIRE(results.size() == 1);
    CHECK(results[0].keys().count() == 1);

    auto block = results[0].block_by_id(0);
    auto values = block.values<double>();
    REQUIRE(values.data() != nullptr);
    CHECK(values.data()[0] == Approx(10.0));
}


TEST_CASE("Wrap mta_model_t with ExternalModel") {
    auto raw_model = metatomic::BaseModel::to_mta_model(
        std::make_unique<SimpleCppModel>(3.0)
    );
    auto model = metatomic::ExternalModel(raw_model);

    auto outputs = model.capabilities().outputs();
    CHECK(outputs.size() == 2);
    CHECK(outputs[0].name() == "energy");
    CHECK(outputs[1].name() == "custom::output");

    auto system = test_system(4);
    std::vector<metatomic::System> systems;
    systems.push_back(std::move(system));

    // Request only "energy" output
    // The "custom::output" errors out
    auto out = metatomic::execute_model(
        model, systems, std::nullopt, std::vector<metatomic::Quantity>{outputs[0]}, false
    );
    REQUIRE(out.size() == 1);

    // 4 atoms * scale 3.0 = 12.0
    auto block = out[0].block_by_id(0);
    auto values = block.values<double>();
    REQUIRE(values.data() != nullptr);
    CHECK(values.data()[0] == Approx(12.0));
}


TEST_CASE("ExternalModel move semantics") {
    auto raw = metatomic::BaseModel::to_mta_model(
        std::make_unique<SimpleCppModel>(1.0)
    );
    auto model = metatomic::ExternalModel(raw);
    CHECK(model.as_mta_model_t() != nullptr);

    auto moved = std::move(model);
    CHECK(moved.as_mta_model_t() != nullptr);
    CHECK(moved.capabilities().outputs().size() == 2);
}


TEST_CASE("ExternalModel release transfers ownership") {
    auto raw = metatomic::BaseModel::to_mta_model(
        std::make_unique<SimpleCppModel>(2.0)
    );
    auto model = metatomic::ExternalModel(raw);

    // release the raw model back to the caller; the ExternalModel is empty
    // and will not call unload on destruction
    auto released = model.release();
    CHECK(released.unload != nullptr);

    // re-wrap the released model to verify it is still valid
    auto wrapped = metatomic::ExternalModel(released);

    auto outputs = wrapped.capabilities().outputs();
    CHECK(outputs.size() == 2);
    CHECK(outputs[0].name() == "energy");
    CHECK(outputs[1].name() == "custom::output");

    auto system = test_system(4);
    std::vector<metatomic::System> systems;
    systems.push_back(std::move(system));

    // Request only "energy" output
    // The "custom::output" errors out
    auto out = metatomic::execute_model(
        wrapped, systems, std::nullopt, std::vector<metatomic::Quantity>{outputs[0]}, false
    );
    REQUIRE(out.size() == 1);

    // 4 atoms * scale 2.0 = 8.0
    auto block = out[0].block_by_id(0);
    auto values = block.values<double>();
    REQUIRE(values.data() != nullptr);
    CHECK(values.data()[0] == Approx(8.0));
}


TEST_CASE("to_mta_model for ExternalModel") {
    auto inner_raw = metatomic::BaseModel::to_mta_model(
        std::make_unique<SimpleCppModel>(3.0)
    );
    void* inner_data = inner_raw.data;
    auto external = std::make_unique<metatomic::ExternalModel>(inner_raw);
    auto outer_raw = metatomic::BaseModel::to_mta_model(std::move(external));

    // `to_mta_model` short-circuits for `ExternalModel`
    // The raw model's data pointer should be the same as the inner model's data pointer.
    CHECK(outer_raw.data == inner_data);

    // The raw model's callbacks must all be set by `to_mta_model`.
    CHECK(outer_raw.capabilities != nullptr);
    CHECK(outer_raw.metadata != nullptr);
    CHECK(outer_raw.requested_pair_lists != nullptr);
    CHECK(outer_raw.requested_inputs != nullptr);
    CHECK(outer_raw.execute_inner != nullptr);
    CHECK(outer_raw.unload != nullptr);

    // Wrap the raw model back in an ExternalModel to test through the C++ interface.
    auto model = metatomic::ExternalModel(outer_raw);

    auto capabilities = model.capabilities();
    CHECK(capabilities.length_unit() == "nm");

    auto metadata = model.metadata();
    CHECK(metadata.name() == "simple C++ model");

    const auto& outputs = capabilities.outputs();
    REQUIRE(outputs.size() == 2);
    CHECK(outputs[0].name() == "energy");
    CHECK(outputs[1].name() == "custom::output");
    CHECK(outputs[1].sample_kind() == metatomic::SampleKind::Atom);

    CHECK(model.requested_pair_lists(outputs).empty());
    CHECK(model.requested_inputs(outputs).empty());
}


TEST_CASE("execute_model with a BaseModel") {
    auto model = SimpleCppModel(2.5);

    auto outputs = model.capabilities().outputs();
    auto requested_outputs = std::vector<metatomic::Quantity>{outputs[0]};

    std::vector<metatomic::System> systems;
    systems.push_back(test_system(4));

    auto out = metatomic::execute_model(
        model, systems, std::nullopt, requested_outputs, false
    );
    REQUIRE(out.size() == 1);

    // 4 atoms * scale 2.5 = 10.0
    auto values = out[0].block_by_id(0).values<double>();
    REQUIRE(values.data() != nullptr);
    CHECK(values.data()[0] == Approx(10.0));

    // The `model` should still be valid after execution of `execute_model`
    CHECK(model.capabilities().length_unit() == "nm");

    // executing again should give the same result
    auto again = metatomic::execute_model(
        model, systems, std::nullopt, requested_outputs, false
    );
    REQUIRE(again.size() == 1);

    auto again_values = again[0].block_by_id(0).values<double>();
    REQUIRE(again_values.data() != nullptr);
    CHECK(again_values.data()[0] == Approx(10.0));
}


TEST_CASE("execute_model with an ExternalModel") {
    auto model = metatomic::ExternalModel(metatomic::BaseModel::to_mta_model(
        std::make_unique<SimpleCppModel>(3.0)
    ));

    auto outputs = model.capabilities().outputs();
    auto requested_outputs = std::vector<metatomic::Quantity>{outputs[0]};

    std::vector<metatomic::System> systems;
    systems.push_back(test_system(4));

    // execute model twice to make sure the model remains valid
    for (int i = 0; i < 2; i++) {
        auto out = metatomic::execute_model(
            model, systems, std::nullopt, requested_outputs, false
        );
        REQUIRE(out.size() == 1);

        // 4 atoms * scale 3.0 = 12.0
        auto values = out[0].block_by_id(0).values<double>();
        REQUIRE(values.data() != nullptr);
        CHECK(values.data()[0] == Approx(12.0));
    }

    // mta_model_t is still owned by the ExternalModel
    CHECK(model.as_mta_model_t()->unload != nullptr);
    CHECK(model.metadata().name() == "simple C++ model");
}


TEST_CASE("mta_model_view does not take ownership") {
    auto model = SimpleCppModel(1.0);

    auto model_view = metatomic::BaseModel::mta_model_view(model);
    CHECK(model_view.data == static_cast<void*>(&model));
    CHECK(model_view.unload == nullptr);

    CHECK(model_view.capabilities != nullptr);
    CHECK(model_view.metadata != nullptr);
    CHECK(model_view.requested_pair_lists != nullptr);
    CHECK(model_view.requested_inputs != nullptr);
    CHECK(model_view.execute_inner != nullptr);

    // borrowing an ExternalModel gives back its own callbacks, without `unload`
    auto external = metatomic::ExternalModel(metatomic::BaseModel::to_mta_model(
        std::make_unique<SimpleCppModel>(1.0)
    ));
    auto* raw = external.as_mta_model_t();

    auto model_view_external = metatomic::BaseModel::mta_model_view(external);
    CHECK(model_view_external.data == raw->data);
    CHECK(model_view_external.execute_inner == raw->execute_inner);
    CHECK(model_view_external.unload == nullptr);
    CHECK(raw->unload != nullptr);
}

TEST_CASE("streams are forwarded to execute_inner") {
    auto model = SimpleCppModel(1.0);
    auto outputs = std::vector<metatomic::Quantity>{model.capabilities().outputs()[0]};

    auto systems = std::vector<metatomic::System>();
    systems.push_back(test_system(4));

    // going through the C API with a model view
    auto model_view = metatomic::BaseModel::mta_model_view(model);
    auto external = metatomic::ExternalModel(model_view);

    external.execute_inner(systems, std::nullopt, outputs, 1234);
    CHECK(model.last_stream == 1234);

    external.execute_inner(systems, std::nullopt, outputs, std::nullopt);
    CHECK(model.last_stream == std::nullopt);

    // execute_model forwards the stream after checking it, and streams are
    // not supported for CPU data
    model.last_stream = 42;
    metatomic::execute_model(model, systems, std::nullopt, outputs, false);
    CHECK(model.last_stream == std::nullopt);

    CHECK_THROWS_WITH(
        metatomic::execute_model(model, systems, std::nullopt, outputs, false, 1234),
        "invalid parameter: streams are not supported for data on CPU:0 device, the stream must be NULL"
    );

    // synchronizing without a stream does nothing
    metatomic::stream_synchronize(DLDevice{kDLCPU, 0}, std::nullopt);
}

class ThrowingModel final: public metatomic::BaseModel {
public:
    [[noreturn]] metatomic::ModelCapabilities capabilities() const override {
        throw std::out_of_range("ThrowingCppModel: intentional failure in capabilities");
    }

    metatomic::ModelMetadata metadata() const override {
        return metatomic::ModelMetadata::builder()
            .name("throwing C++ model")
            .build();
    }

    std::vector<metatomic::PairListOptions> requested_pair_lists(
        const std::vector<metatomic::Quantity>& requested_outputs
    ) const override {
        (void) requested_outputs;
        return {};
    }

    std::vector<metatomic::Quantity> requested_inputs(
        const std::vector<metatomic::Quantity>& requested_outputs
    ) const override {
        (void) requested_outputs;
        return {};
    }

    std::vector<metatensor::TensorMap> execute_inner(
        const std::vector<metatomic::System>&,
        std::optional<metatensor::Labels>,
        const std::vector<metatomic::Quantity>&,
        std::optional<int64_t>
    ) override {
        return {};
    }
};


TEST_CASE("C++ exception") {
    auto raw = metatomic::BaseModel::to_mta_model(
        std::make_unique<ThrowingModel>()
    );

    // An exception thrown by a C++ model is reported as `MTA_MODEL_ERROR`
    mta_string_t capabilities_json = nullptr;
    auto status = raw.capabilities(raw.data, &capabilities_json);
    CHECK(status == MTA_MODEL_ERROR);
    CHECK(status != MTA_UNSUPPORTED_MODEL_ERROR);
    CHECK(capabilities_json == nullptr);

    const char* message = nullptr;
    const char* origin = nullptr;
    mta_last_error(&message, &origin, nullptr);
    CHECK(std::string(origin) == "C++ exception");
    CHECK(std::string(message) == "ThrowingCppModel: intentional failure in capabilities");

    // Going back through the C++ API rethrows the original exception
    auto model = metatomic::ExternalModel(raw);
    CHECK_THROWS_AS(model.capabilities(), std::out_of_range);
}
