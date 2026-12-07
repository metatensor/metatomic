#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <catch.hpp>

#include "metatomic.hpp"

using namespace metatomic;

TEST_CASE("Metadata classes size") {
    // Any change here means the ABI will break and the new version will need to
    // be a major version bump.
    //
    // The size of standard library types is not the same with all
    // implementations, so we compute the expected sizes from them.

    size_t base_size = sizeof(double)                   // cutoff_
                     + sizeof(std::vector<std::string>) // requested_by_
                     + sizeof(bool)                     // full_list_
                     + sizeof(bool);                    // strict_
    CHECK(sizeof(PairListOptions) == base_size + 30);

    base_size = sizeof(std::optional<double>)           // cutoff_
              + sizeof(std::vector<std::string>)        // requested_by_
              + sizeof(std::optional<bool>)             // full_list_
              + sizeof(bool);                           // strict_
    CHECK(sizeof(PairListOptions::Builder) == base_size + 29);

    base_size = sizeof(std::vector<std::string>)        // model_
              + sizeof(std::vector<std::string>)        // architecture_
              + sizeof(std::vector<std::string>);       // implementation_
    CHECK(sizeof(ModelMetadata::References) == base_size + 32);
    CHECK(sizeof(ModelMetadata::References::Builder) == base_size + 32);

    base_size = sizeof(std::string)                     // name_
              + sizeof(std::vector<std::string>)        // authors_
              + sizeof(std::string)                     // description_
              + sizeof(ModelMetadata::References)       // references_
              + sizeof(std::map<std::string, std::string>); // extra_
    CHECK(sizeof(ModelMetadata) == base_size + 64);

    base_size = sizeof(std::string)                         // name_
              + sizeof(std::vector<std::string>)            // authors_
              + sizeof(std::string)                         // description_
              + sizeof(ModelMetadata::References::Builder)  // references_builder_
              + sizeof(std::map<std::string, std::string>); // extra_
    CHECK(sizeof(ModelMetadata::Builder) == base_size + 64);

    base_size = sizeof(std::string)                     // name_
              + sizeof(std::string)                     // unit_
              + sizeof(std::vector<Gradients>)          // gradients_
              + sizeof(std::string)                     // description_
              + sizeof(SampleKind);                     // sample_kind_
    CHECK(sizeof(Quantity) == base_size + 28);

    base_size = sizeof(std::optional<std::string>)      // name_
              + sizeof(std::optional<std::string>)      // unit_
              + sizeof(std::optional<SampleKind>)       // sample_kind_
              + sizeof(std::vector<Gradients>)          // gradients_
              + sizeof(std::string);                    // description_
    CHECK(sizeof(Quantity::Builder) == base_size + 32);

    base_size = sizeof(std::vector<Quantity>)                   // outputs_
              + sizeof(std::vector<int32_t>)                    // atomic_types_
              + sizeof(double)                                  // interaction_range_
              + sizeof(std::string)                             // length_unit_
              + sizeof(std::vector<ModelCapabilities::Device>)  // supported_devices_
              + sizeof(ModelCapabilities::DType);               // dtype_
    CHECK(sizeof(ModelCapabilities) == base_size + 60);

    base_size = sizeof(std::vector<Quantity>)                   // outputs_
              + sizeof(std::optional<std::vector<int32_t>>)     // atomic_types_
              + sizeof(std::optional<double>)                   // interaction_range_
              + sizeof(std::optional<std::string>)              // length_unit_
              + sizeof(std::optional<std::vector<ModelCapabilities::Device>>) // supported_devices_
              + sizeof(std::optional<ModelCapabilities::DType>); // dtype_
    CHECK(sizeof(ModelCapabilities::Builder) == base_size + 64);
}

TEST_CASE("JSON serialization C++ API") {
    SECTION("PairListOptions"){
        double cutoff = 3.0;
        std::string cutoff_hex = "0x4008000000000000";

        SECTION("Builder construction") {
            auto p1 = PairListOptions::builder()
                .cutoff(cutoff)
                .full_list(true)
                .strict(false)
                .add_request("model1")
                .add_request("model2")
                .build();

            nlohmann::json j = p1;

            CHECK(j["cutoff"] == cutoff_hex);
            CHECK(j["full_list"] == true);
            CHECK(j["strict"] == false);
            CHECK(j["requested_by"].is_array());
            CHECK(j["requested_by"].size() == 2);
            CHECK(j["requested_by"][0] == "model1");
            CHECK(j["requested_by"][1] == "model2");

            auto p2 = j.get<PairListOptions>();
            CHECK(p2.cutoff() == Approx(cutoff));
            CHECK(p2.full_list() == true);
            CHECK(p2.strict() == false);
            CHECK(p2.requested_by().size() == 2);
            CHECK(p2.requested_by()[0] == "model1");
            CHECK(p2.requested_by()[1] == "model2");
        }

        SECTION("Builder with requested_by set as a list") {
            auto p1 = PairListOptions::builder()
                .cutoff(cutoff)
                .full_list(true)
                .strict(false)
                .requested_by({"model1", "model2"})
                .build();

            nlohmann::json j = p1;

            CHECK(j["cutoff"] == cutoff_hex);
            CHECK(j["full_list"] == true);
            CHECK(j["strict"] == false);
            CHECK(j["requested_by"].is_array());
            CHECK(j["requested_by"].size() == 2);
            CHECK(j["requested_by"][0] == "model1");
            CHECK(j["requested_by"][1] == "model2");

            auto p2 = j.get<PairListOptions>();
            CHECK(p2.cutoff() == Approx(cutoff));
            CHECK(p2.full_list() == true);
            CHECK(p2.strict() == false);
            CHECK(p2.requested_by().size() == 2);
            CHECK(p2.requested_by()[0] == "model1");
            CHECK(p2.requested_by()[1] == "model2");
        }

        SECTION("build() validates completeness") {
            CHECK_THROWS_WITH(
                PairListOptions::builder().build(),
                Catch::Matchers::StartsWith("`cutoff` must be set before building PairListOptions")
            );

            CHECK_THROWS_WITH(
                PairListOptions::builder().full_list(true).build(),
                Catch::Matchers::StartsWith("`cutoff` must be set before building PairListOptions")
            );

            CHECK_THROWS_WITH(
                PairListOptions::builder().cutoff(cutoff).build(),
                Catch::Matchers::StartsWith("`full_list` must be set before building PairListOptions")
            );

            CHECK_THROWS_WITH(
                PairListOptions::builder().cutoff(-1.0),
                Catch::Matchers::StartsWith("`cutoff` must be a finite positive number")
            );
        }

        SECTION("requested_by ignores empty strings and duplicates") {
            auto p1 = PairListOptions::builder()
                .cutoff(cutoff)
                .full_list(true)
                .add_request("model1")
                .add_request("")
                .add_request("model2")
                .add_request("model1")
                .build();

            auto requested_by = p1.requested_by();
            CHECK(requested_by.size() == 2);
            CHECK(requested_by[0] == "model1");
            CHECK(requested_by[1] == "model2");

            nlohmann::json j = p1;
            CHECK(j["requested_by"].size() == 2);
            CHECK(j["requested_by"][0] == "model1");
            CHECK(j["requested_by"][1] == "model2");

            auto p2 = PairListOptions::builder()
                .cutoff(cutoff)
                .full_list(true)
                .requested_by({"model1", "", "model2", "model1"})
                .build();
            CHECK(p2.requested_by() == std::vector<std::string>{"model1", "model2"});

            p2.set_requested_by({"", "model3", "model3", "model1"});
            CHECK(p2.requested_by() == std::vector<std::string>{"model3", "model1"});
        }

        SECTION("setters") {
            auto p1 = PairListOptions::builder()
                .cutoff(cutoff)
                .full_list(true)
                .build();

            p1.set_cutoff(4.5);
            p1.set_full_list(false);
            p1.set_strict(false);
            p1.set_requested_by({"model1", "model2"});

            CHECK(p1.cutoff() == 4.5);
            CHECK(p1.full_list() == false);
            CHECK(p1.strict() == false);
            CHECK(p1.requested_by() == std::vector<std::string>{"model1", "model2"});

            p1.add_request("model3");
            CHECK(p1.requested_by() == std::vector<std::string>{"model1", "model2", "model3"});

            CHECK_THROWS_WITH(
                p1.set_cutoff(-1.0),
                Catch::Matchers::StartsWith("`cutoff` must be a finite positive number")
            );
            CHECK_THROWS_WITH(
                p1.set_cutoff(std::numeric_limits<double>::infinity()),
                Catch::Matchers::StartsWith("`cutoff` must be a finite positive number")
            );
            CHECK(p1.cutoff() == 4.5);
        }

    }

    SECTION("References") {
        SECTION("Builder construction") {
            auto r1 = ModelMetadata::References::builder()
                .model({"model ref 1", "model ref 2"})
                .architecture({"architecture ref 1"})
                .implementation({"implementation ref 1", "implementation ref 2"})
                .build();

            nlohmann::json j = r1;

            CHECK(j["model"].is_array());
            CHECK(j["model"].size() == 2);
            CHECK(j["model"][0] == "model ref 1");
            CHECK(j["model"][1] == "model ref 2");

            CHECK(j["architecture"].is_array());
            CHECK(j["architecture"].size() == 1);
            CHECK(j["architecture"][0] == "architecture ref 1");

            CHECK(j["implementation"].is_array());
            CHECK(j["implementation"].size() == 2);
            CHECK(j["implementation"][0] == "implementation ref 1");
            CHECK(j["implementation"][1] == "implementation ref 2");

            auto r2 = j.get<ModelMetadata::References>();
            CHECK(r2.model()[0] == "model ref 1");
            CHECK(r2.model()[1] == "model ref 2");
            CHECK(r2.architecture().size() == 1);
            CHECK(r2.architecture()[0] == "architecture ref 1");
            CHECK(r2.implementation().size() == 2);
            CHECK(r2.implementation()[0] == "implementation ref 1");
            CHECK(r2.implementation()[1] == "implementation ref 2");
        }

        SECTION("Builder with no setters succeeds") {
            auto r1 = ModelMetadata::References::builder().build();

            CHECK(r1.model().empty());
            CHECK(r1.architecture().empty());
            CHECK(r1.implementation().empty());
        }

        SECTION("Builder accumulates references") {
            auto r1 = ModelMetadata::References::builder()
                .add_model("model ref 1")
                .add_model("model ref 2")
                .add_architecture("architecture ref 1")
                .add_implementation("implementation ref 1")
                .add_implementation("implementation ref 2")
                .build();

            CHECK(r1.model().size() == 2);
            CHECK(r1.model()[0] == "model ref 1");
            CHECK(r1.model()[1] == "model ref 2");
            CHECK(r1.architecture().size() == 1);
            CHECK(r1.architecture()[0] == "architecture ref 1");
            CHECK(r1.implementation().size() == 2);
            CHECK(r1.implementation()[1] == "implementation ref 2");
        }

        SECTION("setters") {
            auto r1 = ModelMetadata::References::builder().build();

            r1.set_model({"model ref 1"});
            r1.set_architecture({"architecture ref 1", "architecture ref 2"});
            r1.set_implementation({"implementation ref 1"});

            CHECK(r1.model() == std::vector<std::string>{"model ref 1"});
            CHECK(r1.architecture() == std::vector<std::string>{"architecture ref 1", "architecture ref 2"});
            CHECK(r1.implementation() == std::vector<std::string>{"implementation ref 1"});

            r1.add_model("model ref 2");
            r1.add_architecture("architecture ref 3");
            r1.add_implementation("implementation ref 2");

            CHECK(r1.model() == std::vector<std::string>{"model ref 1", "model ref 2"});
            CHECK(r1.architecture() == std::vector<std::string>{
                "architecture ref 1", "architecture ref 2", "architecture ref 3"
            });
            CHECK(r1.implementation() == std::vector<std::string>{
                "implementation ref 1", "implementation ref 2"
            });
        }

        SECTION("empty strings are ignored") {
            auto r1 = ModelMetadata::References::builder()
                .model({"", "model ref", ""})
                .add_architecture("")
                .add_implementation("implementation ref")
                .add_implementation("")
                .build();

            CHECK(r1.model() == std::vector<std::string>{"model ref"});
            CHECK(r1.architecture().empty());
            CHECK(r1.implementation() == std::vector<std::string>{"implementation ref"});

            r1.set_model({"", "model ref 2"});
            r1.set_architecture({"architecture ref", ""});
            r1.set_implementation({""});

            CHECK(r1.model() == std::vector<std::string>{"model ref 2"});
            CHECK(r1.architecture() == std::vector<std::string>{"architecture ref"});
            CHECK(r1.implementation().empty());

            r1.add_model("");
            r1.add_architecture("");
            r1.add_implementation("");

            CHECK(r1.model() == std::vector<std::string>{"model ref 2"});
            CHECK(r1.architecture() == std::vector<std::string>{"architecture ref"});
            CHECK(r1.implementation().empty());
        }
    }

    SECTION("ModelMetadata") {
        auto create_example = []() {
            return ModelMetadata::builder()
                .name("test-model")
                .authors({"Alice", "Bob"})
                .description("A test model")
                .references(ModelMetadata::References::builder()
                    .model({"doi:10.1234/test"})
                    .architecture({"doi:10.1234/arch"})
                    .implementation({"https://github.com/test"})
                    .build())
                .extra(std::map<std::string, std::string>{
                    {"key1", "value1"},
                    {"key2", "value2"},
                })
                .build();
        };

        auto create_example_accumulated = []() {
            return ModelMetadata::builder()
                .name("test-model")
                .add_author("Alice")
                .add_author("Bob")
                .description("A test model")
                .add_reference("model", "doi:10.1234/test")
                .add_reference("architecture", "doi:10.1234/arch")
                .add_reference("implementation", "https://github.com/test")
                .add_extra("key1", "value1")
                .add_extra("key2", "value2")
                .build();
        };

        SECTION("JSON roundtrip conversion with builder") {
            auto m1 = create_example();
            nlohmann::json j = m1;

            CHECK(j["type"] == "metatomic_model_metadata");
            CHECK(j["name"] == "test-model");
            CHECK(j["authors"].is_array());
            CHECK(j["authors"].size() == 2);
            CHECK(j["authors"][0] == "Alice");
            CHECK(j["authors"][1] == "Bob");
            CHECK(j["description"] == "A test model");
            CHECK(j["references"]["model"][0] == "doi:10.1234/test");
            CHECK(j["references"]["architecture"][0] == "doi:10.1234/arch");
            CHECK(j["references"]["implementation"][0] == "https://github.com/test");
            CHECK(j["extra"]["key1"] == "value1");
            CHECK(j["extra"]["key2"] == "value2");

            auto m2 = j.get<ModelMetadata>();
            CHECK(m2.name() == m1.name());
            CHECK(m2.authors() == m1.authors());
            CHECK(m2.description() == m1.description());
            CHECK(m2.references().model() == m1.references().model());
            CHECK(m2.references().architecture() == m1.references().architecture());
            CHECK(m2.references().implementation() == m1.references().implementation());
            CHECK(m2.extra() == m1.extra());
        }

        SECTION("JSON roundtrip conversion with builder (accumulated fields)") {
            auto m1 = create_example_accumulated();
            nlohmann::json j = m1;

            CHECK(j["type"] == "metatomic_model_metadata");
            CHECK(j["name"] == "test-model");
            CHECK(j["authors"].is_array());
            CHECK(j["authors"].size() == 2);
            CHECK(j["authors"][0] == "Alice");
            CHECK(j["authors"][1] == "Bob");
            CHECK(j["description"] == "A test model");
            CHECK(j["references"]["model"][0] == "doi:10.1234/test");
            CHECK(j["references"]["architecture"][0] == "doi:10.1234/arch");
            CHECK(j["references"]["implementation"][0] == "https://github.com/test");
            CHECK(j["extra"]["key1"] == "value1");
            CHECK(j["extra"]["key2"] == "value2");

            auto m2 = j.get<ModelMetadata>();
            CHECK(m2.name() == m1.name());
            CHECK(m2.authors() == m1.authors());
            CHECK(m2.description() == m1.description());
            CHECK(m2.references().model() == m1.references().model());
            CHECK(m2.references().architecture() == m1.references().architecture());
            CHECK(m2.references().implementation() == m1.references().implementation());
            CHECK(m2.extra() == m1.extra());
        }

        SECTION("Invalid JSON data") {
            auto m1 = create_example();
            nlohmann::json j = m1;

            CHECK_THROWS_WITH(
                nlohmann::json("not an object").get<ModelMetadata>(),
                Catch::Matchers::StartsWith("invalid JSON data for ModelMetadata, expected an object")
            );

            {
                auto j_copy = j;
                j_copy["type"] = "something-else";
                CHECK_THROWS_WITH(
                    j_copy.get<ModelMetadata>(),
                    Catch::Matchers::StartsWith("'type' in JSON for ModelMetadata must be 'metatomic_model_metadata'")
                );
            }

            {
                auto j_copy = j;
                j_copy.erase("name");
                CHECK_THROWS_WITH(
                    j_copy.get<ModelMetadata>(),
                    Catch::Matchers::StartsWith("'name' in JSON for ModelMetadata must be a string")
                );
            }

            {
                auto j_copy = j;
                j_copy["name"] = 42;
                CHECK_THROWS_WITH(
                    j_copy.get<ModelMetadata>(),
                    Catch::Matchers::StartsWith("'name' in JSON for ModelMetadata must be a string")
                );
            }

            {
                auto j_copy = j;
                j_copy["authors"] = "Alice";
                CHECK_THROWS_WITH(
                    j_copy.get<ModelMetadata>(),
                    Catch::Matchers::StartsWith("'authors' in JSON for ModelMetadata must be an array")
                );
            }

            {
                auto j_copy = j;
                j_copy["authors"] = {"Alice", 42};
                CHECK_THROWS_WITH(
                    j_copy.get<ModelMetadata>(),
                    Catch::Matchers::StartsWith("'authors' in JSON for ModelMetadata must be an array of strings")
                );
            }

            {
                auto j_copy = j;
                j_copy.erase("description");
                CHECK_THROWS_WITH(
                    j_copy.get<ModelMetadata>(),
                    Catch::Matchers::StartsWith("'description' in JSON for ModelMetadata must be a string")
                );
            }

            {
                auto j_copy = j;
                j_copy["extra"] = "not-an-object";
                CHECK_THROWS_WITH(
                    j_copy.get<ModelMetadata>(),
                    Catch::Matchers::StartsWith("'extra' in JSON for ModelMetadata must be an object")
                );
            }

            {
                auto j_copy = j;
                j_copy["extra"] = {{"key", 42}};
                CHECK_THROWS_WITH(
                    j_copy.get<ModelMetadata>(),
                    Catch::Matchers::StartsWith("'extra' in JSON for ModelMetadata must be an object with string values")
                );
            }

            {
                auto j_copy = j;
                j_copy["references"] = "not-an-object";
                CHECK_THROWS_WITH(
                    j_copy.get<ModelMetadata>(),
                    Catch::Matchers::StartsWith("invalid JSON data for references in ModelMetadata, expected an object")
                );
            }
        }

        SECTION("Model metadata formatting") {
            auto m1 = create_example();
            std::string output = m1.print();
            std::string expected =
                "This is the test-model model\n"
                "============================\n"
                "\n"
                "A test model\n"
                "\n"
                "Model authors\n"
                "-------------\n"
                "\n"
                "- Alice\n"
                "- Bob\n"
                "\n"
                "Model references\n"
                "----------------\n"
                "\n"
                "Please cite the following references when using this model:\n"
                "- about this specific model:\n"
                "  * doi:10.1234/test\n"
                "- about the architecture of this model:\n"
                "  * doi:10.1234/arch\n"
                "- about the implementation of this model:\n"
                "  * https://github.com/test\n";

            CHECK(output == expected);
        }

        SECTION("Builder with no setters succeeds") {
            auto m1 = ModelMetadata::builder().build();

            CHECK(m1.name().empty());
            CHECK(m1.authors().empty());
            CHECK(m1.description().empty());
            CHECK(m1.references().model().empty());
            CHECK(m1.references().architecture().empty());
            CHECK(m1.references().implementation().empty());
            CHECK(m1.extra().empty());
        }

        SECTION("add_reference validates section") {
            CHECK_THROWS_WITH(
                ModelMetadata::builder().add_reference("invalid", "ref"),
                Catch::Matchers::StartsWith("reference section must be 'model', 'architecture', or 'implementation', got 'invalid'")
            );
        }

        SECTION("setters") {
            auto m1 = create_example();

            m1.set_name("new-name");
            m1.set_authors({"Charlie"});
            m1.set_description("new description");
            m1.set_references(ModelMetadata::References::builder()
                .add_model("doi:10.1234/new")
                .build());
            m1.set_extra({{"key", "value"}});

            CHECK(m1.name() == "new-name");
            CHECK(m1.authors() == std::vector<std::string>{"Charlie"});
            CHECK(m1.description() == "new description");
            CHECK(m1.references().model() == std::vector<std::string>{"doi:10.1234/new"});
            CHECK(m1.references().architecture().empty());
            CHECK(m1.references().implementation().empty());
            CHECK(m1.extra() == std::map<std::string, std::string>{{"key", "value"}});

            m1.add_author("Dave");
            CHECK(m1.authors() == std::vector<std::string>{"Charlie", "Dave"});
        }

        SECTION("empty authors are ignored") {
            auto m1 = ModelMetadata::builder()
                .authors({"", "Alice"})
                .add_author("")
                .add_author("Bob")
                .build();
            CHECK(m1.authors() == std::vector<std::string>{"Alice", "Bob"});

            m1.add_author("");
            CHECK(m1.authors() == std::vector<std::string>{"Alice", "Bob"});

            m1.set_authors({"", "Alice", ""});
            CHECK(m1.authors() == std::vector<std::string>{"Alice"});

            // empty authors are still an error in JSON
            nlohmann::json j = m1;
            j["authors"] = {"Alice", ""};
            CHECK_THROWS_WITH(
                j.get<ModelMetadata>(),
                "author can not be empty string in ModelMetadata"
            );
        }
    }

    SECTION("DType") {
        SECTION("JSON roundtrip conversion") {
            auto dtype1 = ModelCapabilities::DType::Float32;
            nlohmann::json j = dtype1;
            CHECK(j == "float32");
            auto dtype2 = j.get<ModelCapabilities::DType>();
            CHECK(dtype2 == ModelCapabilities::DType::Float32);

            auto dtype3 = ModelCapabilities::DType::Float64;
            nlohmann::json j2 = dtype3;
            CHECK(j2 == "float64");
            auto dtype4 = j2.get<ModelCapabilities::DType>();
            CHECK(dtype4 == ModelCapabilities::DType::Float64);
        }

        SECTION("Invalid JSON data") {
            CHECK_THROWS_WITH(
                nlohmann::json(42).get<ModelCapabilities::DType>(),
                Catch::Matchers::StartsWith("dtype in JSON for ModelCapabilities must be a string")
            );

            CHECK_THROWS_WITH(
                nlohmann::json("float16").get<ModelCapabilities::DType>(),
                Catch::Matchers::StartsWith("invalid string for dtype in JSON for ModelCapabilities, expected 'float32' or 'float64'")
            );
        }
    }

    SECTION("Quantity") {
        SECTION("JSON roundtrip conversion with description") {
            auto q1 = Quantity::builder()
                .name("energy")
                .unit("eV")
                .sample_kind(SampleKind::System)
                .description("total energy of the system")
                .gradients({Gradients::Positions})
                .build();

            nlohmann::json j = q1;

            CHECK(j["type"] == "metatomic_quantity");
            CHECK(j["name"] == "energy");
            CHECK(j["unit"] == "eV");
            CHECK(j["description"] == "total energy of the system");
            CHECK(j["gradients"].is_array());
            CHECK(j["gradients"].size() == 1);
            CHECK(j["gradients"][0] == "positions");
            CHECK(j["sample_kind"] == "system");

            auto q2 = j.get<Quantity>();
            CHECK(q2.name() == q1.name());
            CHECK(q2.unit() == q1.unit());
            CHECK(q2.description() == q1.description());
            CHECK(q2.gradients() == q1.gradients());
            CHECK(q2.sample_kind() == q1.sample_kind());
        }

        SECTION("JSON roundtrip conversion without description") {
            auto q1 = Quantity::builder()
                .name("charge")
                .unit("e")
                .sample_kind(SampleKind::Atom)
                .build();

            nlohmann::json j = q1;

            CHECK(j["type"] == "metatomic_quantity");
            CHECK(j["name"] == "charge");
            CHECK(j["unit"] == "e");
            CHECK(!j.contains("description"));
            CHECK(j["gradients"].is_array());
            CHECK(j["gradients"].empty());
            CHECK(j["sample_kind"] == "atom");

            auto q2 = j.get<Quantity>();
            CHECK(q2.name() == q1.name());
            CHECK(q2.unit() == q1.unit());
            CHECK(q2.description().empty());
            CHECK(q2.gradients().empty());
            CHECK(q2.sample_kind() == q1.sample_kind());
        }

        SECTION("build() validates completeness") {
            CHECK_THROWS_WITH(
                Quantity::builder().build(),
                Catch::Matchers::StartsWith("`name` must be set before building Quantity")
            );

            CHECK_THROWS_WITH(
                Quantity::builder().name("energy").build(),
                Catch::Matchers::StartsWith("`unit` must be set before building Quantity")
            );

            CHECK_THROWS_WITH(
                Quantity::builder().name("energy").unit("eV").build(),
                Catch::Matchers::StartsWith("`sample_kind` must be set before building Quantity")
            );
        }

        SECTION("add gradients") {
            auto q1 = Quantity::builder()
                .name("energy")
                .unit("eV")
                .sample_kind(SampleKind::System)
                .add_gradient(Gradients::Positions)
                .add_gradient(Gradients::Strain)
                .build();

            CHECK(q1.gradients().size() == 2);
            CHECK(q1.gradients()[0] == Gradients::Positions);
            CHECK(q1.gradients()[1] == Gradients::Strain);

            nlohmann::json j = q1;
            CHECK(j["gradients"].size() == 2);
            CHECK(j["gradients"][0] == "positions");
            CHECK(j["gradients"][1] == "strain");
        }

        SECTION("setters") {
            auto q1 = Quantity::builder()
                .name("energy")
                .unit("eV")
                .sample_kind(SampleKind::System)
                .build();

            q1.set_name("charge");
            q1.set_unit("e");
            q1.set_description("atomic charges");
            q1.set_gradients({Gradients::Positions});
            q1.set_sample_kind(SampleKind::Atom);

            CHECK(q1.name() == "charge");
            CHECK(q1.unit() == "e");
            CHECK(q1.description() == "atomic charges");
            CHECK(q1.gradients() == std::vector<Gradients>{Gradients::Positions});
            CHECK(q1.sample_kind() == SampleKind::Atom);

            q1.add_gradient(Gradients::Strain);
            CHECK(q1.gradients() == std::vector<Gradients>{
                Gradients::Positions, Gradients::Strain
            });
        }

        SECTION("duplicated gradients are ignored") {
            auto q1 = Quantity::builder()
                .name("energy")
                .unit("eV")
                .sample_kind(SampleKind::System)
                .gradients({Gradients::Positions, Gradients::Positions})
                .add_gradient(Gradients::Positions)
                .build();
            CHECK(q1.gradients() == std::vector<Gradients>{Gradients::Positions});

            q1.add_gradient(Gradients::Strain);
            q1.add_gradient(Gradients::Positions);
            CHECK(q1.gradients() == std::vector<Gradients>{
                Gradients::Positions, Gradients::Strain
            });

            q1.set_gradients({
                Gradients::Strain,
                Gradients::Strain,
                Gradients::Positions,
            });
            CHECK(q1.gradients() == std::vector<Gradients>{
                Gradients::Strain, Gradients::Positions
            });

            nlohmann::json j = q1;
            j["gradients"] = {"strain", "positions", "strain"};
            CHECK(j.get<Quantity>().gradients() == std::vector<Gradients>{
                Gradients::Strain, Gradients::Positions
            });
        }

        SECTION("equality") {
            auto builder = [] {
                auto builder = Quantity::builder();
                builder.name("energy")
                    .unit("eV")
                    .sample_kind(SampleKind::System)
                    .gradients({Gradients::Positions})
                    .description("total energy");
                return builder;
            };

            auto reference = builder().build();
            CHECK(reference == builder().build());
            CHECK_FALSE(reference != builder().build());

            CHECK(reference != builder().name("mtt::energy").build());
            CHECK(reference != builder().unit("kcal/mol").build());
            CHECK(reference != builder().sample_kind(SampleKind::Atom).build());
            CHECK(reference != builder().add_gradient(Gradients::Strain).build());
            CHECK(reference != builder().description("").build());
        }

        SECTION("Empty description is treated as no description") {
            nlohmann::json j = {
                {"type", "metatomic_quantity"},
                {"name", "charge"},
                {"unit", "e"},
                {"description", ""},
                {"gradients", nlohmann::json::array()},
                {"sample_kind", "atom"},
            };

            auto q = j.get<Quantity>();
            CHECK(q.name() == "charge");
            CHECK(q.unit() == "e");
            CHECK(q.description().empty());
            CHECK(q.gradients().empty());
            CHECK(q.sample_kind() == SampleKind::Atom);
        }

        SECTION("Invalid JSON data") {
            CHECK_THROWS_WITH(
                nlohmann::json("not an object").get<Quantity>(),
                Catch::Matchers::StartsWith("invalid JSON data for Quantity, expected an object")
            );

            {
                nlohmann::json j = {{"type", "wrong-type"}};
                CHECK_THROWS_WITH(
                    j.get<Quantity>(),
                    Catch::Matchers::StartsWith("'type' in JSON for Quantity must be 'metatomic_quantity'")
                );
            }

            {
                nlohmann::json j = {
                    {"type", "metatomic_quantity"},
                    {"name", 42},
                };
                CHECK_THROWS_WITH(
                    j.get<Quantity>(),
                    Catch::Matchers::StartsWith("'name' in JSON for Quantity must be a string")
                );
            }

            {
                nlohmann::json j = {
                    {"type", "metatomic_quantity"},
                    {"name", "energy"},
                    {"unit", "eV"},
                    {"gradients", "positions"},
                };
                CHECK_THROWS_WITH(
                    j.get<Quantity>(),
                    Catch::Matchers::StartsWith("'gradients' in JSON for Quantity must be an array")
                );
            }

            {
                nlohmann::json j = {
                    {"type", "metatomic_quantity"},
                    {"name", "energy"},
                    {"unit", "eV"},
                    {"gradients", {"positions"}},
                    {"sample_kind", "unknown"},
                };
                CHECK_THROWS_WITH(
                    j.get<Quantity>(),
                    Catch::Matchers::StartsWith("'sample_kind' in JSON for Quantity must be 'atom', 'system' or 'atom_pair', got 'unknown'")
                );
            }
        }
    }

    SECTION("ModelCapabilities") {
        auto create_example = []() {
            std::vector<Quantity> outputs = {
                Quantity::builder()
                    .name("energy")
                    .unit("eV")
                    .sample_kind(SampleKind::System)
                    .description("total energy")
                    .add_gradient(Gradients::Positions)
                    .build(),
                Quantity::builder()
                    .name("charge")
                    .unit("e")
                    .sample_kind(SampleKind::Atom)
                    .build(),
            };

            return ModelCapabilities::builder()
                .atomic_types({1, 6, 8})
                .interaction_range(5.0)
                .length_unit("Angstrom")
                .supported_devices({
                    ModelCapabilities::Device::CPU,
                    ModelCapabilities::Device::CUDA,
                })
                .dtype(ModelCapabilities::DType::Float32)
                .outputs(std::move(outputs))
                .build();
        };

        auto create_example_accumulated = []() {
            return ModelCapabilities::builder()
                .add_atomic_type(1)
                .add_atomic_type(6)
                .add_atomic_type(8)
                .interaction_range(5.0)
                .length_unit("Angstrom")
                .add_supported_device(ModelCapabilities::Device::CPU)
                .add_supported_device(ModelCapabilities::Device::CUDA)
                .dtype(ModelCapabilities::DType::Float32)
                .add_output(Quantity::builder()
                    .name("energy")
                    .unit("eV")
                    .sample_kind(SampleKind::System)
                    .description("total energy")
                    .add_gradient(Gradients::Positions)
                    .build())
                .add_output(Quantity::builder()
                    .name("charge")
                    .unit("e")
                    .sample_kind(SampleKind::Atom)
                    .build())
                .build();
        };

        SECTION("JSON roundtrip conversion with builder") {
            auto c1 = create_example();
            nlohmann::json j = c1;

            CHECK(j["type"] == "metatomic_model_capabilities");
            CHECK(j["outputs"].is_array());
            CHECK(j["outputs"].size() == 2);
            CHECK(j["outputs"][0]["name"] == "energy");
            CHECK(j["outputs"][1]["name"] == "charge");
            CHECK(j["atomic_types"].is_array());
            CHECK(j["atomic_types"].size() == 3);
            CHECK(j["atomic_types"][0] == 1);
            CHECK(j["atomic_types"][1] == 6);
            CHECK(j["atomic_types"][2] == 8);
            CHECK(j["interaction_range"] == "0x4014000000000000");
            CHECK(j["length_unit"] == "Angstrom");
            CHECK(j["supported_devices"].is_array());
            CHECK(j["supported_devices"].size() == 2);
            CHECK(j["supported_devices"][0] == "cpu");
            CHECK(j["supported_devices"][1] == "cuda");
            CHECK(j["dtype"] == "float32");

            auto c2 = j.get<ModelCapabilities>();
            CHECK(c2.outputs().size() == c1.outputs().size());
            CHECK(c2.outputs()[0].name() == c1.outputs()[0].name());
            CHECK(c2.outputs()[1].name() == c1.outputs()[1].name());
            CHECK(c2.atomic_types() == c1.atomic_types());
            CHECK(c2.interaction_range() == c1.interaction_range());
            CHECK(c2.length_unit() == c1.length_unit());
            CHECK(c2.supported_devices() == c1.supported_devices());
            CHECK(c2.dtype() == c1.dtype());
        }

        SECTION("JSON roundtrip conversion with builder (accumulated fields)") {
            auto c1 = create_example_accumulated();
            nlohmann::json j = c1;

            CHECK(j["type"] == "metatomic_model_capabilities");
            CHECK(j["outputs"].is_array());
            CHECK(j["outputs"].size() == 2);
            CHECK(j["outputs"][0]["name"] == "energy");
            CHECK(j["outputs"][1]["name"] == "charge");
            CHECK(j["atomic_types"].is_array());
            CHECK(j["atomic_types"].size() == 3);
            CHECK(j["atomic_types"][0] == 1);
            CHECK(j["atomic_types"][1] == 6);
            CHECK(j["atomic_types"][2] == 8);
            CHECK(j["interaction_range"] == "0x4014000000000000");
            CHECK(j["length_unit"] == "Angstrom");
            CHECK(j["supported_devices"].is_array());
            CHECK(j["supported_devices"].size() == 2);
            CHECK(j["supported_devices"][0] == "cpu");
            CHECK(j["supported_devices"][1] == "cuda");
            CHECK(j["dtype"] == "float32");

            auto c2 = j.get<ModelCapabilities>();
            CHECK(c2.outputs().size() == c1.outputs().size());
            CHECK(c2.outputs()[0].name() == c1.outputs()[0].name());
            CHECK(c2.outputs()[1].name() == c1.outputs()[1].name());
            CHECK(c2.atomic_types() == c1.atomic_types());
            CHECK(c2.interaction_range() == c1.interaction_range());
            CHECK(c2.length_unit() == c1.length_unit());
            CHECK(c2.supported_devices() == c1.supported_devices());
            CHECK(c2.dtype() == c1.dtype());
        }

        SECTION("equality") {
            auto reference = create_example();
            CHECK(reference == create_example());
            CHECK(reference == create_example_accumulated());
            CHECK_FALSE(reference != create_example());

            auto builder = [&] {
                auto builder = ModelCapabilities::builder();
                builder.atomic_types(reference.atomic_types())
                    .interaction_range(reference.interaction_range())
                    .length_unit(reference.length_unit())
                    .supported_devices(reference.supported_devices())
                    .dtype(reference.dtype())
                    .outputs(reference.outputs());
                return builder;
            };

            CHECK(reference == builder().build());
            CHECK(reference != builder().outputs({}).build());
            CHECK(reference != builder().add_atomic_type(16).build());
            CHECK(reference != builder().interaction_range(6.0).build());
            CHECK(reference != builder().length_unit("nm").build());
            CHECK(reference != builder().add_supported_device(ModelCapabilities::Device::Metal).build());
            CHECK(reference != builder().dtype(ModelCapabilities::DType::Float64).build());
        }

        SECTION("JSON roundtrip conversion with infinite interaction_range") {
            auto c1 = ModelCapabilities::builder()
                .atomic_types({1})
                .interaction_range(std::numeric_limits<double>::infinity())
                .length_unit("Angstrom")
                .supported_devices({ModelCapabilities::Device::CPU})
                .dtype(ModelCapabilities::DType::Float64)
                .build();

            nlohmann::json j = c1;
            CHECK(j["interaction_range"] == "0x7ff0000000000000");

            auto c2 = j.get<ModelCapabilities>();
            CHECK(std::isinf(c2.interaction_range()));
        }

        SECTION("build() validates completeness") {
            CHECK_THROWS_WITH(
                ModelCapabilities::builder().build(),
                Catch::Matchers::StartsWith("`atomic_types` must be set before building ModelCapabilities")
            );

            CHECK_THROWS_WITH(
                ModelCapabilities::builder().atomic_types({1}).build(),
                Catch::Matchers::StartsWith("`interaction_range` must be set before building ModelCapabilities")
            );

            CHECK_THROWS_WITH(
                ModelCapabilities::builder()
                    .atomic_types({1}).interaction_range(5.0).build(),
                Catch::Matchers::StartsWith("`length_unit` must be set before building ModelCapabilities")
            );

            CHECK_THROWS_WITH(
                ModelCapabilities::builder()
                    .atomic_types({1}).interaction_range(5.0).length_unit("Angstrom").build(),
                Catch::Matchers::StartsWith("`supported_devices` must be set before building ModelCapabilities")
            );

            CHECK_THROWS_WITH(
                ModelCapabilities::builder()
                    .atomic_types({1}).interaction_range(5.0).length_unit("Angstrom")
                    .supported_devices({ModelCapabilities::Device::CPU}).build(),
                Catch::Matchers::StartsWith("`dtype` must be set before building ModelCapabilities")
            );

            CHECK_THROWS_WITH(
                ModelCapabilities::builder().interaction_range(-1.0),
                Catch::Matchers::StartsWith("`interaction_range` must be non-negative")
            );

            CHECK_THROWS_WITH(
                ModelCapabilities::builder().interaction_range(std::nan("")),
                Catch::Matchers::StartsWith("`interaction_range` must be non-negative")
            );
        }

        SECTION("setters") {
            using Device = ModelCapabilities::Device;
            using DType = ModelCapabilities::DType;

            auto c1 = create_example();

            auto energy = Quantity::builder()
                .name("energy")
                .unit("eV")
                .sample_kind(SampleKind::System)
                .build();
            c1.set_outputs({energy});
            c1.set_atomic_types({6, 8});
            c1.set_interaction_range(std::numeric_limits<double>::infinity());
            c1.set_length_unit("nm");
            c1.set_supported_devices({Device::Metal});
            c1.set_dtype(DType::Float64);

            CHECK(c1.outputs() == std::vector<Quantity>{energy});
            CHECK(c1.atomic_types() == std::vector<int32_t>{6, 8});
            CHECK(std::isinf(c1.interaction_range()));
            CHECK(c1.length_unit() == "nm");
            CHECK(c1.supported_devices() == std::vector<Device>{Device::Metal});
            CHECK(c1.dtype() == DType::Float64);

            auto charge = Quantity::builder()
                .name("charge")
                .unit("e")
                .sample_kind(SampleKind::Atom)
                .build();
            c1.add_output(charge);
            CHECK(c1.outputs() == std::vector<Quantity>{energy, charge});

            c1.add_supported_device(Device::CPU);
            CHECK(c1.supported_devices() == std::vector<Device>{Device::Metal, Device::CPU});

            CHECK_THROWS_WITH(
                c1.set_interaction_range(-1.0),
                Catch::Matchers::StartsWith("`interaction_range` must be non-negative")
            );
            CHECK_THROWS_WITH(
                c1.set_interaction_range(std::nan("")),
                Catch::Matchers::StartsWith("`interaction_range` must be non-negative")
            );
            CHECK(std::isinf(c1.interaction_range()));
        }

        SECTION("duplicated supported devices are ignored") {
            using Device = ModelCapabilities::Device;

            auto c1 = ModelCapabilities::builder()
                .atomic_types({1})
                .interaction_range(5.0)
                .length_unit("Angstrom")
                .supported_devices({Device::CUDA, Device::CUDA})
                .add_supported_device(Device::CPU)
                .add_supported_device(Device::CUDA)
                .dtype(ModelCapabilities::DType::Float32)
                .build();
            CHECK(c1.supported_devices() == std::vector<Device>{Device::CUDA, Device::CPU});

            c1.add_supported_device(Device::CPU);
            CHECK(c1.supported_devices() == std::vector<Device>{Device::CUDA, Device::CPU});

            c1.set_supported_devices({Device::CPU, Device::Metal, Device::CPU});
            CHECK(c1.supported_devices() == std::vector<Device>{Device::CPU, Device::Metal});

            nlohmann::json j = c1;
            j["supported_devices"] = {"cpu", "cpu", "metal"};
            CHECK(j.get<ModelCapabilities>().supported_devices() == std::vector<Device>{Device::CPU, Device::Metal});
        }

        SECTION("Invalid JSON data") {
            auto c1 = create_example();
            nlohmann::json j = c1;

            CHECK_THROWS_WITH(
                nlohmann::json("not an object").get<ModelCapabilities>(),
                Catch::Matchers::StartsWith("invalid JSON data for ModelCapabilities, expected an object")
            );

            {
                auto j_copy = j;
                j_copy["type"] = "something-else";
                CHECK_THROWS_WITH(
                    j_copy.get<ModelCapabilities>(),
                    Catch::Matchers::StartsWith("'type' in JSON for ModelCapabilities must be 'metatomic_model_capabilities'")
                );
            }

            {
                auto j_copy = j;
                j_copy["outputs"] = "energy";
                CHECK_THROWS_WITH(
                    j_copy.get<ModelCapabilities>(),
                    Catch::Matchers::StartsWith("'outputs' in JSON for ModelCapabilities must be an array")
                );
            }

            {
                auto j_copy = j;
                j_copy["atomic_types"] = "1";
                CHECK_THROWS_WITH(
                    j_copy.get<ModelCapabilities>(),
                    Catch::Matchers::StartsWith("'atomic_types' in JSON for ModelCapabilities must be an array")
                );
            }

            {
                auto j_copy = j;
                j_copy["atomic_types"] = {1, "x"};
                CHECK_THROWS_WITH(
                    j_copy.get<ModelCapabilities>(),
                    Catch::Matchers::StartsWith("'atomic_types' in JSON for ModelCapabilities must be an array of 32-bit integers")
                );
            }

            // atomic types must fit in a 32-bit integer. Parsing JSON stores
            // positive integers as unsigned and negative integers as signed,
            // so check both.
            for (const auto* atomic_types: {"[4294967297]", "[2147483648]", "[-2147483649]"}) {
                auto j_copy = j;
                j_copy["atomic_types"] = nlohmann::json::parse(atomic_types);
                CHECK_THROWS_WITH(
                    j_copy.get<ModelCapabilities>(),
                    Catch::Matchers::StartsWith("'atomic_types' in JSON for ModelCapabilities must be an array of 32-bit integers")
                );
            }

            {
                auto j_copy = j;
                j_copy["atomic_types"] = nlohmann::json::parse("[2147483647, -2147483648]");
                auto c2 = j_copy.get<ModelCapabilities>();
                CHECK(c2.atomic_types() == std::vector<int32_t>{
                    std::numeric_limits<int32_t>::max(),
                    std::numeric_limits<int32_t>::min(),
                });
            }

            {
                auto j_copy = j;
                j_copy.erase("interaction_range");
                CHECK_THROWS_WITH(
                    j_copy.get<ModelCapabilities>(),
                    Catch::Matchers::StartsWith("'interaction_range' in JSON for ModelCapabilities must be a hex-encoded string")
                );
            }

            {
                auto j_copy = j;
                j_copy["interaction_range"] = 5.0;
                CHECK_THROWS_WITH(
                    j_copy.get<ModelCapabilities>(),
                    Catch::Matchers::StartsWith("'interaction_range' in JSON for ModelCapabilities must be a hex-encoded string")
                );
            }

            {
                auto j_copy = j;
                j_copy["interaction_range"] = "not-hex";
                CHECK_THROWS_WITH(
                    j_copy.get<ModelCapabilities>(),
                    Catch::Matchers::StartsWith("'interaction_range' in JSON for ModelCapabilities must be a hex-encoded string")
                );
            }

            {
                auto j_copy = j;
                // -1.0
                j_copy["interaction_range"] = "0xbff0000000000000";
                CHECK_THROWS_WITH(
                    j_copy.get<ModelCapabilities>(),
                    Catch::Matchers::StartsWith("'interaction_range' in JSON for ModelCapabilities must be non-negative")
                );
            }

            {
                auto j_copy = j;
                // NaN
                j_copy["interaction_range"] = "0x7ff8000000000000";
                CHECK_THROWS_WITH(
                    j_copy.get<ModelCapabilities>(),
                    Catch::Matchers::StartsWith("'interaction_range' in JSON for ModelCapabilities must be non-negative")
                );
            }

            {
                auto j_copy = j;
                j_copy["supported_devices"] = "cpu";
                CHECK_THROWS_WITH(
                    j_copy.get<ModelCapabilities>(),
                    Catch::Matchers::StartsWith("'supported_devices' in JSON for ModelCapabilities must be an array")
                );
            }

            {
                auto j_copy = j;
                j_copy["supported_devices"] = {"cpu", "wat"};
                CHECK_THROWS_WITH(
                    j_copy.get<ModelCapabilities>(),
                    Catch::Matchers::StartsWith("invalid string for device in JSON for ModelCapabilities, expected 'cpu', 'cuda', or 'metal'")
                );
            }

            {
                auto j_copy = j;
                j_copy["dtype"] = "float16";
                CHECK_THROWS_WITH(
                    j_copy.get<ModelCapabilities>(),
                    Catch::Matchers::StartsWith("invalid string for dtype in JSON for ModelCapabilities, expected 'float32' or 'float64'")
                );
            }
        }
    }
}
