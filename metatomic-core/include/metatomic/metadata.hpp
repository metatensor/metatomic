#pragma once

#include <cmath>
#include <cstring>
#include <cstdint>
#include <cctype>

#include <limits>
#include <vector>
#include <sstream>
#include <map>
#include <string>
#include <type_traits>
#include <optional>
#include <algorithm>
#include <utility>

#include <metatomic/errors.hpp>
#include <nlohmann/json.hpp>

namespace metatomic {
namespace details {

inline std::vector<std::string> read_string_array(
    const nlohmann::json& j, const std::string& key, const char* context
) {
    if (!j.contains(key) || !j[key].is_array()) {
        throw metatomic::Error("'" + key + "' in " + context + " must be an array");
    }

    std::vector<std::string> result;
    for (const auto& item : j[key]) {
        if (!item.is_string()) {
            throw metatomic::Error("'" + key + "' in " + context + " must be an array of strings");
        }
        result.push_back(item.get<std::string>());
    }
    return result;
}

/// Get a string containing the hexadecimal representation of the bit pattern
/// of `value`. This makes the JSON round-trip exact, and allows to store
/// non-finite values that can not be represented as JSON numbers.
inline std::string f64_to_hex(double value) {
    uint64_t bits;
    std::memcpy(&bits, &value, sizeof(double));
    std::ostringstream oss;
    oss << "0x" << std::hex << bits;
    return oss.str();
}

/// Inverse of `f64_to_hex`, reading a `double` from the hexadecimal
/// representation of its bit pattern stored in `j`.
///
/// @throw metatomic::Error if `j` is not a hex-encoded string, using `context`
///     to build the error message
inline double f64_from_hex(const nlohmann::json& j, const std::string& context) {
    auto error = metatomic::Error(context + " must be a hex-encoded string");
    if (!j.is_string()) {
        throw error;
    }
    std::string string = j.get<std::string>();

    // Strip "0x" prefix if present
    if (string.size() >= 2 && string[0] == '0' && string[1] == 'x') {
        string = string.substr(2);
    }

    // std::isxdigit checks for hex digits
    if (string.empty() || !std::all_of(string.begin(), string.end(), [](unsigned char c) { return std::isxdigit(c); })) {
        throw error;
    }

    uint64_t bits;
    try {
        std::size_t pos = 0;
        bits = std::stoull(string, &pos, 16);
        if (pos != string.size()) {
            throw error;
        }
    } catch (...) {
        throw error;
    }

    double value;
    std::memcpy(&value, &bits, sizeof(double));
    return value;
}

/// Remove all empty strings from `strings`, keeping the order of the
/// remaining ones.
inline std::vector<std::string> remove_empty(std::vector<std::string> strings) {
    strings.erase(
        std::remove(strings.begin(), strings.end(), std::string()),
        strings.end()
    );
    return strings;
}

/// Remove duplicated entries from `values`, keeping the first occurrence of
/// each value.
template <typename T>
std::vector<T> remove_duplicates(std::vector<T> values) {
    // move unique values to the front of the vector, then remove the rest
    auto unique_end = values.begin();
    for (auto it = values.begin(); it != values.end(); ++it) {
        if (std::find(values.begin(), unique_end, *it) == unique_end) {
            if (it != unique_end) {
                *unique_end = std::move(*it);
            }
            ++unique_end;
        }
    }
    values.erase(unique_end, values.end());
    return values;
}

} // namespace details


/// Options for the calculation of a pair list (neighbor list)
class PairListOptions final {
private:
    /// Cutoff radius for this pair list in the length unit of the model
    double cutoff_;
    /// List of strings describing who requested this pair list
    std::vector<std::string> requested_by_;
    /// Whether the list is a full list (contains both the pair `i -> j` and `j -> i`)
    /// or a half list (contains only `i -> j`)
    bool full_list_;
    /// Whether the list guarantees that only atoms within the cutoff are
    /// included (strict) or may also include pairs slightly beyond the cutoff
    /// (non-strict)
    bool strict_ = true;

    /// reserved space for future expansion of the class without breaking
    /// ABI compatibility
    uint8_t reserved_[30] = {};

    PairListOptions(
        double cutoff,
        bool full_list,
        bool strict,
        std::vector<std::string> requested_by
    ):
        cutoff_(cutoff),
        requested_by_(std::move(requested_by)),
        full_list_(full_list),
        strict_(strict)
    {
        (void)reserved_;
    }

public:
    /// Get the cutoff radius for this pair list.
    double cutoff() const {
        return cutoff_;
    }

    /// Get whether this pair list is a full list.
    bool full_list() const {
        return full_list_;
    }

    /// Get whether this pair list is strict.
    bool strict() const {
        return strict_;
    }

    /// Get the list of strings describing who requested this pair list.
    const std::vector<std::string>& requested_by() const {
        return requested_by_;
    }

    /// Set the cutoff radius for this pair list.
    ///
    /// @throw metatomic::Error if the value is not a finite positive number.
    void set_cutoff(double value) {
        Builder::validate_cutoff(value);
        cutoff_ = value;
    }

    /// Set whether this pair list is a full list.
    void set_full_list(bool value) {
        full_list_ = value;
    }

    /// Set whether this pair list is strict.
    void set_strict(bool value) {
        strict_ = value;
    }

    /// Set the list of strings describing who requested this pair list.
    ///
    /// Empty strings and duplicates are ignored, keeping first-seen order.
    void set_requested_by(std::vector<std::string> value) {
        requested_by_.clear();
        for (auto& request: value) {
            Builder::add_request_to(requested_by_, std::move(request));
        }
    }

    /// Register a new request for these `PairListOptions`, adding `request`
    /// to `requested_by()`. Empty strings and duplicates are ignored.
    void add_request(std::string request) {
        Builder::add_request_to(requested_by_, std::move(request));
    }

    /// Check if two `PairListOptions` are equal.
    ///
    /// The `requested_by` list is ignored when checking for equality.
    bool operator==(const PairListOptions& other) const {
        return cutoff_ == other.cutoff_ &&
                full_list_ == other.full_list_ &&
                strict_ == other.strict_;
    }

    /// Check if two `PairListOptions` are different.
    ///
    /// The `requested_by` list is ignored when checking for equality.
    bool operator!=(const PairListOptions& other) const {
        return !(*this == other);
    }

    /// Builder for `PairListOptions`.
    ///
    /// Use `PairListOptions::builder()` to create a new builder, set the
    /// required fields via the setters, and call `build()` to obtain
    /// a fully-initialized `PairListOptions`.
    class Builder {
    private:
        std::optional<double> cutoff_;
        std::vector<std::string> requested_by_;
        std::optional<bool> full_list_;
        bool strict_ = true;

        /// reserved space for future expansion of the class without breaking
        /// ABI compatibility
        uint8_t reserved_[29] = {};

        /// Validate that `value` is a finite positive number
        ///
        /// @throw metatomic::Error if `value` is not a finite positive number
        static void validate_cutoff(double value) {
            if (!std::isfinite(value) || value <= 0.0) {
                throw metatomic::Error("`cutoff` must be a finite positive number");
            }
        }

        /// Add `request` to `requested_by`, ignoring empty strings and
        /// duplicates, keeping first-seen order.
        ///
        /// @param requested_by the list of requests to add to
        /// @param request the request to add
        static void add_request_to(std::vector<std::string>& requested_by, std::string request) {
            if (!request.empty() && std::find(requested_by.begin(), requested_by.end(), request) == requested_by.end()) {
                requested_by.emplace_back(std::move(request));
            }
        }

        friend class PairListOptions;

    public:
        /// Create a new, empty `Builder`
        Builder() {
            (void)reserved_;
        }

        /// Set the cutoff radius for this pair list.
        ///
        /// @throw metatomic::Error if the value is not a finite positive number.
        Builder& cutoff(double value) {
            validate_cutoff(value);
            cutoff_ = value;
            return *this;
        }

        /// Set whether this pair list is a full list.
        Builder& full_list(bool value) {
            full_list_ = value;
            return *this;
        }

        /// Set whether this pair list is strict. Defaults to `true`.
        Builder& strict(bool value) {
            strict_ = value;
            return *this;
        }

        /// Set the list of strings describing who requested this pair list.
        ///
        /// Empty strings and duplicates are ignored, keeping first-seen order.
        Builder& requested_by(std::vector<std::string> value) {
            requested_by_.clear();
            for (auto& request: value) {
                add_request_to(requested_by_, std::move(request));
            }
            return *this;
        }

        /// Add a request to the `requested_by` list.
        ///
        /// Empty strings and duplicates are ignored, keeping first-seen order.
        Builder& add_request(std::string request) {
            add_request_to(requested_by_, std::move(request));
            return *this;
        }

        /// Build a fully-initialized `PairListOptions`.
        ///
        /// @throw metatomic::Error if `cutoff` or `full_list` has not been set.
        ///
        /// This moves the builder's fields; calling `build()` a second time
        /// produces an object with moved-from values. Builders are intended
        /// as one-shot temporaries.
        [[nodiscard]] PairListOptions build() {
            if (!cutoff_.has_value()) {
                throw metatomic::Error("`cutoff` must be set before building PairListOptions");
            }
            if (!full_list_.has_value()) {
                throw metatomic::Error("`full_list` must be set before building PairListOptions");
            }
            return PairListOptions(
                cutoff_.value(),
                full_list_.value(),
                strict_,
                std::move(requested_by_)
            );
        }
    };

    /// Create a new `Builder` for `PairListOptions`.
    [[nodiscard]] static Builder builder() {
        return Builder{};
    }
};

static_assert(std::is_nothrow_move_constructible_v<PairListOptions>, "PairListOptions must be nothrow move-constructible");
static_assert(std::is_nothrow_move_assignable_v<PairListOptions>, "PairListOptions must be nothrow move-assignable");

inline void to_json(nlohmann::json& j, const PairListOptions& p){
    j = nlohmann::json{
        {"type", "metatomic_pair_list_options"},
        // Store cutoff as hex-encoded bit pattern, so the round-trip is exact
        {"cutoff", details::f64_to_hex(p.cutoff())},
        {"full_list", p.full_list()},
        {"strict", p.strict()},
        {"requested_by", p.requested_by()},
    };
}

inline PairListOptions from_json(
    const nlohmann::json& j, nlohmann::detail::identity_tag<PairListOptions>
) {
    if (!j.is_object()) {
        throw metatomic::Error("invalid JSON data for PairListOptions, expected an object");
    }

    if (!j.contains("type") || !j["type"].is_string() || j["type"].get<std::string>() != "metatomic_pair_list_options") {
        throw metatomic::Error("'type' in JSON for PairListOptions must be 'metatomic_pair_list_options'");
    }

    if (!j.contains("cutoff")) {
        throw metatomic::Error("'cutoff' in JSON for PairListOptions must be a hex-encoded string");
    }
    double cutoff = details::f64_from_hex(j["cutoff"], "'cutoff' in JSON for PairListOptions");

    if (!std::isfinite(cutoff) || cutoff <= 0.0) {
        throw metatomic::Error("'cutoff' in JSON for PairListOptions must be a finite positive number");
    }

    if (!j.contains("full_list") || !j["full_list"].is_boolean()) {
        throw metatomic::Error("'full_list' in JSON for PairListOptions must be a boolean");
    }
    bool full_list = j["full_list"].get<bool>();

    if (!j.contains("strict") || !j["strict"].is_boolean()) {
        throw metatomic::Error("'strict' in JSON for PairListOptions must be a boolean");
    }
    bool strict = j["strict"].get<bool>();

    auto p = PairListOptions::builder()
        .cutoff(cutoff)
        .full_list(full_list)
        .strict(strict);

    if (j.contains("requested_by")) {
        if (!j["requested_by"].is_array()) {
            throw metatomic::Error("'requested_by' in JSON for PairListOptions must be an array");
        }

        for (const auto& request : j["requested_by"]) {
            if (!request.is_string()) {
                throw metatomic::Error("'requested_by' in JSON for PairListOptions must be an array of strings");
            }
            p.add_request(request.get<std::string>());
        }
    }

    return p.build();
}

// Forward declarations
// The ModelMetadata::print function uses to_json
class ModelMetadata;
void to_json(nlohmann::json&, const ModelMetadata&);


/// Metadata about a model: who created it, what it does, and which references
/// should be cited when using it.
class ModelMetadata final {
public:
    /// References for a model, divided into three categories: references about
    /// the model as a whole, references about the architecture of the model,
    /// and references about the implementation of the model.
    class References final {
    private:
        /// The references about the model as a whole, e.g. a paper describing the
        /// model or a website presenting it.
        std::vector<std::string> model_;
        /// The references about the architecture of the model, e.g. papers
        /// describing the mathematical form of the model.
        std::vector<std::string> architecture_;
        /// The references about the implementation of the model, e.g. a link to
        /// the source code repository or a paper describing the software.
        std::vector<std::string> implementation_;

        /// reserved space for future expansion of the class without breaking
        /// ABI compatibility
        uint8_t reserved_[32] = {};

        // Private constructor
        References(
            std::vector<std::string> model,
            std::vector<std::string> architecture,
            std::vector<std::string> implementation
        ) : model_(details::remove_empty(std::move(model))),
            architecture_(details::remove_empty(std::move(architecture))),
            implementation_(details::remove_empty(std::move(implementation)))
        {
            (void)reserved_;
        }

        friend class ModelMetadata;
    public:
        /// Get the references about the model as a whole.
        const std::vector<std::string>& model() const {
            return model_;
        }

        /// Get the references about the architecture of the model.
        const std::vector<std::string>& architecture() const {
            return architecture_;
        }

        /// Get the references about the implementation of the model.
        const std::vector<std::string>& implementation() const {
            return implementation_;
        }

        /// Set the references about the model as a whole. Empty strings are
        /// ignored.
        void set_model(std::vector<std::string> value) {
            model_ = details::remove_empty(std::move(value));
        }

        /// Set the references about the architecture of the model. Empty
        /// strings are ignored.
        void set_architecture(std::vector<std::string> value) {
            architecture_ = details::remove_empty(std::move(value));
        }

        /// Set the references about the implementation of the model. Empty
        /// strings are ignored.
        void set_implementation(std::vector<std::string> value) {
            implementation_ = details::remove_empty(std::move(value));
        }

        /// Add a reference about the model as a whole. Empty strings are
        /// ignored.
        void add_model(std::string reference) {
            if (!reference.empty()) {
                model_.emplace_back(std::move(reference));
            }
        }

        /// Add a reference about the architecture of the model. Empty strings
        /// are ignored.
        void add_architecture(std::string reference) {
            if (!reference.empty()) {
                architecture_.emplace_back(std::move(reference));
            }
        }

        /// Add a reference about the implementation of the model. Empty
        /// strings are ignored.
        void add_implementation(std::string reference) {
            if (!reference.empty()) {
                implementation_.emplace_back(std::move(reference));
            }
        }

        /// Builder for `References`.
        ///
        /// Use `References::builder()` to create a new builder, set the
        /// fields via the setters, and call `build()` to obtain a
        /// fully-initialized `References`. All fields default to empty
        /// lists, so `build()` always succeeds. Empty strings are removed
        /// from all fields when building.
        class Builder {
        private:
            std::vector<std::string> model_;
            std::vector<std::string> architecture_;
            std::vector<std::string> implementation_;

            /// reserved space for future expansion of the class without
            /// breaking ABI compatibility
            uint8_t reserved_[32] = {};

        public:
            /// Create a new, empty `Builder`
            Builder() {
                (void)reserved_;
            }

            /// Set the references about the model as a whole.
            Builder& model(std::vector<std::string> value) {
                model_ = std::move(value);
                return *this;
            }

            /// Add a reference about the model as a whole.
            Builder& add_model(const std::string& reference) {
                model_.push_back(reference);
                return *this;
            }

            /// Set the references about the architecture of the model.
            Builder& architecture(std::vector<std::string> value) {
                architecture_ = std::move(value);
                return *this;
            }

            /// Add a reference about the architecture of the model.
            Builder& add_architecture(const std::string& reference) {
                architecture_.push_back(reference);
                return *this;
            }

            /// Set the references about the implementation of the model.
            Builder& implementation(std::vector<std::string> value) {
                implementation_ = std::move(value);
                return *this;
            }

            /// Add a reference about the implementation of the model.
            Builder& add_implementation(const std::string& reference) {
                implementation_.push_back(reference);
                return *this;
            }

            /// Build a fully-initialized `References`.
            ///
            /// This moves the builder's fields; calling `build()` a second
            /// time produces an object with moved-from values. Builders are
            /// intended as one-shot temporaries.
            [[nodiscard]] References build() {
                return References(
                    std::move(model_),
                    std::move(architecture_),
                    std::move(implementation_)
                );
            }
        };

        /// Create a new `Builder` for `References`.
        [[nodiscard]] static Builder builder() {
            return Builder{};
        }
    };

private:
    std::string name_;
    std::vector<std::string> authors_;
    std::string description_;
    References references_;
    // BTreeMap in Rust is an ordered map
    std::map<std::string, std::string> extra_;

    /// reserved space for future expansion of the class without breaking
    /// ABI compatibility
    uint8_t reserved_[64] = {};

    /// Private constructor
    ModelMetadata(
        std::string name,
        std::vector<std::string> authors,
        std::string description,
        References references,
        std::map<std::string, std::string> extra
    ) : name_(std::move(name)),
        authors_(details::remove_empty(std::move(authors))),
        description_(std::move(description)),
        references_(std::move(references)),
        extra_(std::move(extra))
    {
        (void)reserved_;
    }

public:
    /// Get the name of the model.
    const std::string& name() const {
        return name_;
    }

    /// Get the list of authors of the model.
    const std::vector<std::string>& authors() const {
        return authors_;
    }

    /// Get the description of the model.
    const std::string& description() const {
        return description_;
    }

    /// Get the references for the model.
    const References& references() const {
        return references_;
    }

    /// Get the extra metadata for the model.
    const std::map<std::string, std::string>& extra() const {
        return extra_;
    }

    /// Set the name of the model.
    void set_name(std::string value) {
        name_ = std::move(value);
    }

    /// Set the list of authors of the model. Empty strings are ignored.
    void set_authors(std::vector<std::string> value) {
        authors_ = details::remove_empty(std::move(value));
    }

    /// Add an author to the list of authors of the model. Empty strings are
    /// ignored.
    void add_author(std::string author) {
        if (!author.empty()) {
            authors_.emplace_back(std::move(author));
        }
    }

    /// Set the description of the model.
    void set_description(std::string value) {
        description_ = std::move(value);
    }

    /// Set the references for the model.
    void set_references(References value) {
        references_ = std::move(value);
    }

    /// Set the extra metadata for the model.
    void set_extra(std::map<std::string, std::string> value) {
        extra_ = std::move(value);
    }

    /// Builder for `ModelMetadata`.
    ///
    /// Use `ModelMetadata::builder()` to create a new builder, set the
    /// fields via the setters, and call `build()` to obtain a
    /// fully-initialized `ModelMetadata`. All fields have defaults, so
    /// `build()` always succeeds. Empty strings are removed from the authors
    /// and references when building.
    class Builder {
    private:
        std::string name_;
        std::vector<std::string> authors_;
        std::string description_;
        References::Builder references_builder_;
        std::map<std::string, std::string> extra_;

        /// reserved space for future expansion of the class without breaking
        /// ABI compatibility
        uint8_t reserved_[64] = {};

    public:
        /// Create a new, empty `Builder`
        Builder() {
            (void)reserved_;
        }

        /// Set the name of the model.
        Builder& name(std::string value) {
            name_ = std::move(value);
            return *this;
        }

        /// Set the list of authors of the model.
        Builder& authors(std::vector<std::string> value) {
            authors_ = std::move(value);
            return *this;
        }

        /// Add an author to the list of authors.
        Builder& add_author(const std::string& author) {
            authors_.push_back(author);
            return *this;
        }

        /// Set the description of the model.
        Builder& description(std::string value) {
            description_ = std::move(value);
            return *this;
        }

        /// Set the references for the model.
        Builder& references(References value) {
            references_builder_
                .model(std::move(value.model_))
                .architecture(std::move(value.architecture_))
                .implementation(std::move(value.implementation_));
            return *this;
        }

        /// Add a reference to the given section.
        ///
        /// @param section reference section, one of "model", "architecture", or
        ///     "implementation"
        /// @param reference the reference to add
        /// @throw metatomic::Error if `section` is not one of the allowed values
        Builder& add_reference(const std::string& section, const std::string& reference) {
            if (section == "model") {
                references_builder_.add_model(reference);
            } else if (section == "architecture") {
                references_builder_.add_architecture(reference);
            } else if (section == "implementation") {
                references_builder_.add_implementation(reference);
            } else {
                throw metatomic::Error(
                    "reference section must be 'model', 'architecture', or 'implementation', got '" + section + "'"
                );
            }
            return *this;
        }

        /// Set the extra metadata for the model.
        Builder& extra(std::map<std::string, std::string> value) {
            extra_ = std::move(value);
            return *this;
        }

        /// Add a key/value pair to the extra metadata.
        ///
        /// If the key already exists, its value is overwritten.
        ///
        /// @param key key for the extra metadata entry
        /// @param value value for the extra metadata entry
        Builder& add_extra(const std::string& key, const std::string& value) {
            extra_[key] = value;
            return *this;
        }

        /// Build a fully-initialized `ModelMetadata`.
        ///
        /// This moves the builder's fields; calling `build()` a second
        /// time produces an object with moved-from values. Builders are
        /// intended as one-shot temporaries.
        [[nodiscard]] ModelMetadata build() {
            return ModelMetadata(
                std::move(name_),
                std::move(authors_),
                std::move(description_),
                references_builder_.build(),
                std::move(extra_)
            );
        }
    };

    /// Create a new `Builder` for `ModelMetadata`.
    [[nodiscard]] static Builder builder() {
        return Builder{};
    }

    /// Print the metadata as a human-readable string.
    std::string print() const {
        // Re-use C API to avoid re-implementing 'normalize_withespace' and 'wrap_80_chars'
        mta_string_t mta_string;
        nlohmann::json j;

        to_json(j, *this);
        auto status = mta_format_metadata(j.dump().c_str(), &mta_string);
        details::check_status(status);

        std::string output = mta_string_view(mta_string);
        mta_string_free(mta_string);

        return output;
    }
};

// On MSVC, moving a `std::map` allocates a new sentinel node and can throw
#ifndef _MSC_VER
static_assert(std::is_nothrow_move_constructible_v<ModelMetadata::References>, "ModelMetadata::References must be nothrow move-constructible");
static_assert(std::is_nothrow_move_assignable_v<ModelMetadata::References>, "ModelMetadata::References must be nothrow move-assignable");

static_assert(std::is_nothrow_move_constructible_v<ModelMetadata>, "ModelMetadata must be nothrow move-constructible");
static_assert(std::is_nothrow_move_assignable_v<ModelMetadata>, "ModelMetadata must be nothrow move-assignable");
#endif

inline void to_json(nlohmann::json& j, const ModelMetadata::References& r) {
    j = nlohmann::json{
        {"model", r.model()},
        {"architecture", r.architecture()},
        {"implementation", r.implementation()},
    };
}

inline ModelMetadata::References from_json(
    const nlohmann::json& j, nlohmann::detail::identity_tag<ModelMetadata::References>
) {
    if (!j.is_object()) {
        throw metatomic::Error("invalid JSON data for references in ModelMetadata, expected an object");
    }

    auto builder = ModelMetadata::References::builder();
    for (const auto* section: {"model", "architecture", "implementation"}) {
        auto references = details::read_string_array(j, section, "references of ModelMetadata");
        // Empty references would be silently removed by the builder, but
        // they are invalid in JSON
        for (const auto& ref : references) {
            if (ref.empty()) {
                throw metatomic::Error(
                    std::string("reference can not be empty string (in '") + section + "' section)"
                );
            }
        }

        if (std::strcmp(section, "model") == 0) {
            builder.model(std::move(references));
        } else if (std::strcmp(section, "architecture") == 0) {
            builder.architecture(std::move(references));
        } else {
            builder.implementation(std::move(references));
        }
    }

    return builder.build();
}

inline void to_json(nlohmann::json& j, const ModelMetadata& m) {
    j = nlohmann::json{
        {"type", "metatomic_model_metadata"},
        {"name", m.name()},
        {"authors", m.authors()},
        {"description", m.description()},
        {"references", m.references()},
        {"extra", m.extra()},
    };
}

inline ModelMetadata from_json(
    const nlohmann::json& j, nlohmann::detail::identity_tag<ModelMetadata>
) {
    if (!j.is_object()) {
        throw metatomic::Error("invalid JSON data for ModelMetadata, expected an object");
    }

    if (!j.contains("type") || !j["type"].is_string() || j["type"].get<std::string>() != "metatomic_model_metadata") {
        throw metatomic::Error("'type' in JSON for ModelMetadata must be 'metatomic_model_metadata'");
    }

    if (!j.contains("name") || !j["name"].is_string()) {
        throw metatomic::Error("'name' in JSON for ModelMetadata must be a string");
    }
    std::string name = j["name"].get<std::string>();

    auto authors = metatomic::details::read_string_array(j, "authors", "JSON for ModelMetadata");

    if (!j.contains("description") || !j["description"].is_string()) {
        throw metatomic::Error("'description' in JSON for ModelMetadata must be a string");
    }
    std::string description = j["description"].get<std::string>();

    if (!j.contains("references") || !j["references"].is_object()) {
        throw metatomic::Error("invalid JSON data for references in ModelMetadata, expected an object");
    }
    auto references = j["references"].get<ModelMetadata::References>();

    if (!j.contains("extra") || !j["extra"].is_object()) {
        throw metatomic::Error("'extra' in JSON for ModelMetadata must be an object");
    }
    std::map<std::string, std::string> extra;
    for (const auto& item : j["extra"].items()) {
        if (!item.value().is_string()) {
            throw metatomic::Error("'extra' in JSON for ModelMetadata must be an object with string values");
        }
        extra[item.key()] = item.value().get<std::string>();
    }

    // Validate authors content
    for (const auto& author : authors) {
        if (author.empty()) {
            throw metatomic::Error("author can not be empty string in ModelMetadata");
        }
    }

    return ModelMetadata::builder()
        .name(std::move(name))
        .authors(std::move(authors))
        .description(std::move(description))
        .references(std::move(references))
        .extra(std::move(extra))
        .build();
}


/// The kind of samples a quantity can be associated with
enum class SampleKind {
    /// The quantity is defined for each atom (e.g. atomic energy, charge, ...)
    Atom,
    /// The quantity is defined for the whole system (e.g. total energy, ...)
    System,
    /// The quantity is defined for each pair of atoms (e.g. hamiltonian elements, ...)
    AtomPair,
};


/// The gradients a quantity can have
enum class Gradients {
    /// Gradients with respect to atomic positions
    Positions,
    /// Gradients with respect to the strain (typically used for stress)
    Strain,
};


/// A quantity that a model can use as input or output
class Quantity final {
private:
    /// Name of the quantity, this can be a standard name from
    /// https://docs.metatensor.org/metatomic/latest/quantities/index.html, or
    /// a custom name of the form `<namespace>::<name>[/<variant>]`
    std::string name_;
    /// Unit of the quantity
    std::string unit_;
    /// List of gradients for this quantity
    std::vector<Gradients> gradients_;
    /// Description of the quantity, used to provide more details about the
    /// quantity, especially when a model defines multiple variants of the same
    /// quantity. An empty string is treated as no description.
    std::string description_;
    /// The kind of samples this quantity is associated with
    SampleKind sample_kind_;

    /// reserved space for future expansion of the class without breaking
    /// ABI compatibility
    uint8_t reserved_[28] = {};

    // Private constructor
    Quantity(
        std::string name,
        std::string unit,
        SampleKind sample_kind,
        std::vector<Gradients> gradients,
        std::string description
    ) : name_(std::move(name)),
        unit_(std::move(unit)),
        gradients_(details::remove_duplicates(std::move(gradients))),
        description_(std::move(description)),
        sample_kind_(sample_kind)
    {
        (void)reserved_;
    }

public:
    /// Get the name of this quantity.
    const std::string& name() const {
        return name_;
    }

    /// Get the unit of this quantity.
    const std::string& unit() const {
        return unit_;
    }

    /// Get the description of this quantity.
    const std::string& description() const {
        return description_;
    }

    /// Get the list of explicit gradients for this quantity.
    const std::vector<Gradients>& gradients() const {
        return gradients_;
    }

    /// Get the kind of samples this quantity is associated with.
    SampleKind sample_kind() const {
        return sample_kind_;
    }

    /// Set the name of this quantity.
    void set_name(std::string value) {
        name_ = std::move(value);
    }

    /// Set the unit of this quantity.
    void set_unit(std::string value) {
        unit_ = std::move(value);
    }

    /// Set the description of this quantity.
    void set_description(std::string value) {
        description_ = std::move(value);
    }

    /// Set the list of explicit gradients for this quantity. Duplicated
    /// gradients are ignored.
    void set_gradients(std::vector<Gradients> value) {
        gradients_ = details::remove_duplicates(std::move(value));
    }

    /// Add an explicit gradient to this quantity. If the gradient is already
    /// in the list, this does nothing.
    void add_gradient(Gradients gradient) {
        if (std::find(gradients_.begin(), gradients_.end(), gradient) == gradients_.end()) {
            gradients_.push_back(gradient);
        }
    }

    /// Set the kind of samples this quantity is associated with.
    void set_sample_kind(SampleKind value) {
        sample_kind_ = value;
    }

    /// Check if two `Quantity` are equal.
    bool operator==(const Quantity& other) const {
        return name_ == other.name_ &&
               unit_ == other.unit_ &&
               sample_kind_ == other.sample_kind_ &&
               gradients_ == other.gradients_ &&
               description_ == other.description_;
    }

    /// Check if two `Quantity` are different.
    bool operator!=(const Quantity& other) const {
        return !(*this == other);
    }

    /// Builder for `Quantity`.
    ///
    /// Use `Quantity::builder()` to create a new builder, set the required
    /// fields via the setters, and call `build()` to obtain a fully
    /// initialized `Quantity`.
    ///
    /// `name`, `unit`, and `sample_kind` are required and must be set before
    /// calling `build()`, otherwise `build()` throws `metatomic::Error`.
    /// `description` defaults to an empty string and `gradients` defaults to
    /// an empty list. Duplicated entries in `gradients` are removed when
    /// building.
    class Builder {
    private:
        std::optional<std::string> name_;
        std::optional<std::string> unit_;
        std::optional<SampleKind> sample_kind_;
        std::vector<Gradients> gradients_;
        std::string description_;

        /// reserved space for future expansion of the class without breaking
        /// ABI compatibility
        uint8_t reserved_[32] = {};

    public:
        /// Create a new, empty `Builder`
        Builder() {
            (void)reserved_;
        }

        /// Set the name of this quantity.
        Builder& name(std::string value) {
            name_ = std::move(value);
            return *this;
        }

        /// Set the unit of this quantity.
        Builder& unit(std::string value) {
            unit_ = std::move(value);
            return *this;
        }

        /// Set the description of this quantity.
        Builder& description(std::string value) {
            description_ = std::move(value);
            return *this;
        }

        /// Set the list of explicit gradients for this quantity.
        Builder& gradients(std::vector<Gradients> value) {
            gradients_ = std::move(value);
            return *this;
        }

        /// Add an explicit gradient to this quantity.
        Builder& add_gradient(Gradients gradient) {
            gradients_.push_back(gradient);
            return *this;
        }

        /// Set the kind of samples this quantity is associated with.
        Builder& sample_kind(SampleKind value) {
            sample_kind_ = value;
            return *this;
        }

        /// Build a fully-initialized `Quantity`.
        ///
        /// @throw metatomic::Error if `name`, `unit`, or `sample_kind` has
        ///     not been set.
        ///
        /// This moves the builder's fields; calling `build()` a second time
        /// produces an object with moved-from values. Builders are intended
        /// as one-shot temporaries.
        [[nodiscard]] Quantity build() {
            if (!name_.has_value()) {
                throw metatomic::Error("`name` must be set before building Quantity");
            }
            if (!unit_.has_value()) {
                throw metatomic::Error("`unit` must be set before building Quantity");
            }
            if (!sample_kind_.has_value()) {
                throw metatomic::Error("`sample_kind` must be set before building Quantity");
            }
            return Quantity(
                std::move(name_).value(),
                std::move(unit_).value(),
                sample_kind_.value(),
                std::move(gradients_),
                std::move(description_)
            );
        }
    };

    /// Create a new `Builder` for `Quantity`.
    [[nodiscard]] static Builder builder() {
        return Builder{};
    }
};

static_assert(std::is_nothrow_move_constructible_v<Quantity>, "Quantity must be nothrow move-constructible");
static_assert(std::is_nothrow_move_assignable_v<Quantity>, "Quantity must be nothrow move-assignable");


/// Capabilities of a model: which outputs it provides, which atoms it
/// supports, etc.
class ModelCapabilities final {
public:
    /// The data type of a model, used for all inputs and outputs.
    enum class DType {
        /// 32-bit floating point, following the IEEE 754 standard
        Float32,
        /// 64-bit floating point, following the IEEE 754 standard
        Float64,
    };

    /// A device on which a model can run.
    enum class Device {
        CPU,
        CUDA,
        Metal,
    };

private:
    /// The outputs this model can provide
    std::vector<Quantity> outputs_;
    /// The atomic types this model supports. The meaning of the integers in
    /// this list is up to the model, and is not required to be the atomic
    /// numbers.
    std::vector<int32_t> atomic_types_;
    /// The interaction range of the model (in the length unit of the model),
    /// i.e. the maximum distance between two atoms for which the model's output
    /// can depend on their relative position.
    double interaction_range_;
    /// The length unit of the model, e.g. "angstrom" or "nanometer". This is
    /// used to interpret the `interaction_range` and convert the inputs.
    std::string length_unit_;
    /// The devices on which the model can run, e.g. `["cpu", "cuda"]`.
    std::vector<Device> supported_devices_;
    /// The data type of the model, used for all inputs and outputs.
    DType dtype_;

    /// reserved space for future expansion of the class without breaking
    /// ABI compatibility
    uint8_t reserved_[60] = {};

    /// Validate that `value` is non-negative (and not NaN), throwing
    /// `metatomic::Error` otherwise. Used by both the class setters and the
    /// `Builder` setters so validation lives in a single place.
    static void validate_interaction_range(double value) {
        if (std::isnan(value) || value < 0.0) {
            throw metatomic::Error("`interaction_range` must be non-negative");
        }
    }

    /// Private constructor
    ModelCapabilities(
        std::vector<int32_t> atomic_types,
        double interaction_range,
        std::string length_unit,
        std::vector<Device> supported_devices,
        DType dtype,
        std::vector<Quantity> outputs
    ) : outputs_(std::move(outputs)),
        atomic_types_(std::move(atomic_types)),
        interaction_range_(interaction_range),
        length_unit_(std::move(length_unit)),
        supported_devices_(details::remove_duplicates(std::move(supported_devices))),
        dtype_(dtype)
    {
        (void)reserved_;
    }

public:
    /// Get the list of outputs this model can provide.
    const std::vector<Quantity>& outputs() const {
        return outputs_;
    }

    /// Get the atomic types this model supports.
    const std::vector<int32_t>& atomic_types() const {
        return atomic_types_;
    }

    /// Get the interaction range of the model.
    double interaction_range() const {
        return interaction_range_;
    }

    /// Get the length unit of the model.
    const std::string& length_unit() const {
        return length_unit_;
    }

    /// Get the devices on which this model can run.
    const std::vector<Device>& supported_devices() const {
        return supported_devices_;
    }

    /// Get the data type of the model.
    DType dtype() const {
        return dtype_;
    }

    /// Set the list of outputs this model can provide.
    void set_outputs(std::vector<Quantity> value) {
        outputs_ = std::move(value);
    }

    /// Add an output to the list of outputs this model can provide.
    void add_output(Quantity output) {
        outputs_.emplace_back(std::move(output));
    }

    /// Set the atomic types this model supports.
    void set_atomic_types(std::vector<int32_t> value) {
        atomic_types_ = std::move(value);
    }

    /// Set the interaction range of the model.
    ///
    /// @throw metatomic::Error if the value is negative.
    void set_interaction_range(double value) {
        validate_interaction_range(value);
        interaction_range_ = value;
    }

    /// Set the length unit of the model.
    void set_length_unit(std::string value) {
        length_unit_ = std::move(value);
    }

    /// Set the devices on which this model can run. Duplicated devices are
    /// ignored.
    void set_supported_devices(std::vector<Device> value) {
        supported_devices_ = details::remove_duplicates(std::move(value));
    }

    /// Add a device to the list of devices on which this model can run. If the
    /// device is already in the list, this does nothing.
    void add_supported_device(Device device) {
        if (std::find(supported_devices_.begin(), supported_devices_.end(), device) == supported_devices_.end()) {
            supported_devices_.push_back(device);
        }
    }

    /// Set the data type of the model.
    void set_dtype(DType value) {
        dtype_ = value;
    }

    /// Check if two `ModelCapabilities` are equal.
    bool operator==(const ModelCapabilities& other) const {
        return outputs_ == other.outputs_ &&
               atomic_types_ == other.atomic_types_ &&
               interaction_range_ == other.interaction_range_ &&
               length_unit_ == other.length_unit_ &&
               supported_devices_ == other.supported_devices_ &&
               dtype_ == other.dtype_;
    }

    /// Check if two `ModelCapabilities` are different.
    bool operator!=(const ModelCapabilities& other) const {
        return !(*this == other);
    }

    /// Builder for `ModelCapabilities`.
    ///
    /// Use `ModelCapabilities::builder()` to create a new builder, set the
    /// required fields via the fluent setters, and call `build()` to obtain
    /// a fully-initialized `ModelCapabilities`.
    ///
    /// `atomic_types`, `interaction_range`, `length_unit`,
    /// `supported_devices`, and `dtype` are required and must be set before
    /// calling `build()`, otherwise `build()` throws `metatomic::Error`.
    /// `outputs` defaults to an empty list. Duplicated entries in
    /// `supported_devices` are removed when building.
    class Builder {
    private:
        std::vector<Quantity> outputs_;
        std::optional<std::vector<int32_t>> atomic_types_;
        std::optional<double> interaction_range_;
        std::optional<std::string> length_unit_;
        std::optional<std::vector<Device>> supported_devices_;
        std::optional<DType> dtype_;

        /// reserved space for future expansion of the class without breaking
        /// ABI compatibility
        uint8_t reserved_[64] = {};

    public:
        /// Create a new, empty `Builder`
        Builder() {
            (void)reserved_;
        }

        /// Set the list of outputs this model can provide.
        Builder& outputs(std::vector<Quantity> value) {
            outputs_ = std::move(value);
            return *this;
        }

        /// Add an output to the list of outputs this model can provide.
        Builder& add_output(const Quantity& output) {
            outputs_.push_back(output);
            return *this;
        }

        /// Set the atomic types this model supports.
        Builder& atomic_types(std::vector<int32_t> value) {
            atomic_types_ = std::move(value);
            return *this;
        }

        /// Add an atomic type to the list of atomic types this model supports.
        Builder& add_atomic_type(int32_t atomic_type) {
            if (!atomic_types_.has_value()) {
                atomic_types_ = std::vector<int32_t>();
            }
            atomic_types_->push_back(atomic_type);
            return *this;
        }

        /// Set the interaction range of the model.
        ///
        /// @throw metatomic::Error if the value is negative.
        Builder& interaction_range(double value) {
            ModelCapabilities::validate_interaction_range(value);
            interaction_range_ = value;
            return *this;
        }

        /// Set the length unit of the model.
        Builder& length_unit(std::string value) {
            length_unit_ = std::move(value);
            return *this;
        }

        /// Set the devices on which this model can run.
        Builder& supported_devices(std::vector<Device> value) {
            supported_devices_ = std::move(value);
            return *this;
        }

        /// Add a device to the list of devices on which this model can run.
        Builder& add_supported_device(Device device) {
            if (!supported_devices_.has_value()) {
                supported_devices_ = std::vector<Device>();
            }
            supported_devices_->push_back(device);
            return *this;
        }

        /// Set the data type of the model.
        Builder& dtype(DType value) {
            dtype_ = value;
            return *this;
        }

        /// Build a fully-initialized `ModelCapabilities`.
        ///
        /// @throw metatomic::Error if `atomic_types`, `interaction_range`,
        ///     `length_unit`, `supported_devices`, or `dtype` has not been
        ///     set.
        ///
        /// This moves the builder's fields; calling `build()` a second time
        /// produces an object with moved-from values. Builders are intended
        /// as one-shot temporaries.
        [[nodiscard]] ModelCapabilities build() {
            if (!atomic_types_.has_value()) {
                throw metatomic::Error("`atomic_types` must be set before building ModelCapabilities");
            }
            if (!interaction_range_.has_value()) {
                throw metatomic::Error("`interaction_range` must be set before building ModelCapabilities");
            }
            if (!length_unit_.has_value()) {
                throw metatomic::Error("`length_unit` must be set before building ModelCapabilities");
            }
            if (!supported_devices_.has_value()) {
                throw metatomic::Error("`supported_devices` must be set before building ModelCapabilities");
            }
            if (!dtype_.has_value()) {
                throw metatomic::Error("`dtype` must be set before building ModelCapabilities");
            }
            return ModelCapabilities(
                std::move(atomic_types_).value(),
                interaction_range_.value(),
                std::move(length_unit_).value(),
                std::move(supported_devices_).value(),
                dtype_.value(),
                std::move(outputs_)
            );
        }
    };

    /// Create a new `Builder` for `ModelCapabilities`.
    [[nodiscard]] static Builder builder() {
        return Builder{};
    }
};

static_assert(std::is_nothrow_move_constructible_v<ModelCapabilities>, "ModelCapabilities must be nothrow move-constructible");
static_assert(std::is_nothrow_move_assignable_v<ModelCapabilities>, "ModelCapabilities must be nothrow move-assignable");

inline void to_json(nlohmann::json& j, const ModelCapabilities::DType& dtype) {
    switch (dtype) {
        case ModelCapabilities::DType::Float32:
            j = "float32";
            break;
        case ModelCapabilities::DType::Float64:
            j = "float64";
            break;
        default:
            throw metatomic::Error("invalid dtype in ModelCapabilities");
    }
}

inline void from_json(const nlohmann::json& j, ModelCapabilities::DType& dtype) {
    if (!j.is_string()) {
        throw metatomic::Error("dtype in JSON for ModelCapabilities must be a string");
    }

    std::string s = j.get<std::string>();
    if (s == "float32") {
        dtype = ModelCapabilities::DType::Float32;
    } else if (s == "float64") {
        dtype = ModelCapabilities::DType::Float64;
    } else {
        throw metatomic::Error(
            "invalid string for dtype in JSON for ModelCapabilities, expected 'float32' or 'float64'"
        );
    }
}

inline void to_json(nlohmann::json& j, const ModelCapabilities::Device& device) {
    switch (device) {
        case ModelCapabilities::Device::CPU:
            j = "cpu";
            break;
        case ModelCapabilities::Device::CUDA:
            j = "cuda";
            break;
        case ModelCapabilities::Device::Metal:
            j = "metal";
            break;
        default:
            throw metatomic::Error("invalid device in ModelCapabilities");
    }
}

inline void from_json(const nlohmann::json& j, ModelCapabilities::Device& device) {
    if (!j.is_string()) {
        throw metatomic::Error("device in JSON for ModelCapabilities must be a string");
    }

    std::string s = j.get<std::string>();
    if (s == "cpu") {
        device = ModelCapabilities::Device::CPU;
    } else if (s == "cuda") {
        device = ModelCapabilities::Device::CUDA;
    } else if (s == "metal") {
        device = ModelCapabilities::Device::Metal;
    } else {
        throw metatomic::Error(
            "invalid string for device in JSON for ModelCapabilities, expected 'cpu', 'cuda', or 'metal'"
        );
    }
}

inline void to_json(nlohmann::json& j, const SampleKind& kind) {
    switch (kind) {
        case SampleKind::Atom:
            j = "atom";
            break;
        case SampleKind::System:
            j = "system";
            break;
        case SampleKind::AtomPair:
            j = "atom_pair";
            break;
        default:
            throw metatomic::Error("invalid sample_kind in Quantity");
    }
}

inline void from_json(const nlohmann::json& j, SampleKind& kind) {
    if (!j.is_string()) {
        throw metatomic::Error("'sample_kind' in JSON for Quantity must be a string");
    }

    std::string s = j.get<std::string>();
    if (s == "atom") {
        kind = SampleKind::Atom;
    } else if (s == "system") {
        kind = SampleKind::System;
    } else if (s == "atom_pair") {
        kind = SampleKind::AtomPair;
    } else {
        throw metatomic::Error(
            "'sample_kind' in JSON for Quantity must be 'atom', 'system' or 'atom_pair', got '" + s + "'"
        );
    }
}

inline void to_json(nlohmann::json& j, const Gradients& gradients) {
    switch (gradients) {
        case Gradients::Positions:
            j = "positions";
            break;
        case Gradients::Strain:
            j = "strain";
            break;
        default:
            throw metatomic::Error("invalid gradients in Quantity");
    }
}

inline void from_json(const nlohmann::json& j, Gradients& gradients) {
    if (!j.is_string()) {
        throw metatomic::Error("'gradients' in JSON for Quantity must be a string");
    }

    std::string s = j.get<std::string>();
    if (s == "positions") {
        gradients = Gradients::Positions;
    } else if (s == "strain") {
        gradients = Gradients::Strain;
    } else {
        throw metatomic::Error(
            "'gradients' in JSON for Quantity must be 'positions' or 'strain', got '" + s + "'"
        );
    }
}

inline void to_json(nlohmann::json& j, const Quantity& q) {
    j = nlohmann::json{
        {"type", "metatomic_quantity"},
        {"name", q.name()},
        {"unit", q.unit()},
        {"gradients", q.gradients()},
        {"sample_kind", q.sample_kind()},
    };

    if (!q.description().empty()) {
        j["description"] = q.description();
    }
}

inline Quantity from_json(
    const nlohmann::json& j, nlohmann::detail::identity_tag<Quantity>
) {
    if (!j.is_object()) {
        throw metatomic::Error("invalid JSON data for Quantity, expected an object");
    }

    if (!j.contains("type") || !j["type"].is_string() || j["type"].get<std::string>() != "metatomic_quantity") {
        throw metatomic::Error("'type' in JSON for Quantity must be 'metatomic_quantity'");
    }

    if (!j.contains("name") || !j["name"].is_string()) {
        throw metatomic::Error("'name' in JSON for Quantity must be a string");
    }
    std::string name = j["name"].get<std::string>();

    if (!j.contains("unit") || !j["unit"].is_string()) {
        throw metatomic::Error("'unit' in JSON for Quantity must be a string");
    }
    std::string unit = j["unit"].get<std::string>();

    std::string description;
    if (j.contains("description")) {
        if (!j["description"].is_string()) {
            throw metatomic::Error("'description' in JSON for Quantity must be a string");
        }
        description = j["description"].get<std::string>();
    }

    if (!j.contains("gradients") || !j["gradients"].is_array()) {
        throw metatomic::Error("'gradients' in JSON for Quantity must be an array");
    }
    std::vector<Gradients> gradients;
    for (const auto& gradient : j["gradients"]) {
        gradients.push_back(gradient.get<Gradients>());
    }

    if (!j.contains("sample_kind") || !j["sample_kind"].is_string()) {
        throw metatomic::Error("'sample_kind' in JSON for Quantity must be a string");
    }
    auto sample_kind = j["sample_kind"].get<SampleKind>();

    return Quantity::builder()
        .name(std::move(name))
        .unit(std::move(unit))
        .sample_kind(sample_kind)
        .description(std::move(description))
        .gradients(std::move(gradients))
        .build();
}

inline void to_json(nlohmann::json& j, const ModelCapabilities& c) {
    j = nlohmann::json{
        {"type", "metatomic_model_capabilities"},
        {"outputs", c.outputs()},
        {"atomic_types", c.atomic_types()},
        // Store interaction_range as hex-encoded bit pattern, so the round-trip
        // is exact and infinite values can be represented
        {"interaction_range", details::f64_to_hex(c.interaction_range())},
        {"length_unit", c.length_unit()},
        {"supported_devices", c.supported_devices()},
        {"dtype", c.dtype()},
    };
}

inline ModelCapabilities from_json(
    const nlohmann::json& j, nlohmann::detail::identity_tag<ModelCapabilities>
) {
    if (!j.is_object()) {
        throw metatomic::Error("invalid JSON data for ModelCapabilities, expected an object");
    }

    if (!j.contains("type") || !j["type"].is_string() || j["type"].get<std::string>() != "metatomic_model_capabilities") {
        throw metatomic::Error("'type' in JSON for ModelCapabilities must be 'metatomic_model_capabilities'");
    }

    if (!j.contains("outputs") || !j["outputs"].is_array()) {
        throw metatomic::Error("'outputs' in JSON for ModelCapabilities must be an array");
    }
    std::vector<Quantity> outputs;
    for (const auto& output : j["outputs"]) {
        outputs.push_back(output.get<Quantity>());
    }

    if (!j.contains("atomic_types") || !j["atomic_types"].is_array()) {
        throw metatomic::Error("'atomic_types' in JSON for ModelCapabilities must be an array");
    }
    std::vector<int32_t> atomic_types;
    for (const auto& atomic_type : j["atomic_types"]) {
        auto error = metatomic::Error("'atomic_types' in JSON for ModelCapabilities must be an array of 32-bit integers");
        if (!atomic_type.is_number_integer()) {
            throw error;
        }

        // `get<int32_t>()` does not check the range of the value, so we need to
        // do it manually. nlohmann::json stores positive integers as unsigned
        // and negative ones as signed.
        if (atomic_type.is_number_unsigned()) {
            if (atomic_type.get<uint64_t>() > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
                throw error;
            }
        } else {
            auto value = atomic_type.get<int64_t>();
            if (value < std::numeric_limits<int32_t>::min() || value > std::numeric_limits<int32_t>::max()) {
                throw error;
            }
        }

        atomic_types.push_back(atomic_type.get<int32_t>());
    }

    if (!j.contains("interaction_range")) {
        throw metatomic::Error("'interaction_range' in JSON for ModelCapabilities must be a hex-encoded string");
    }
    double interaction_range = details::f64_from_hex(
        j["interaction_range"], "'interaction_range' in JSON for ModelCapabilities"
    );
    if (std::isnan(interaction_range) || interaction_range < 0.0) {
        throw metatomic::Error("'interaction_range' in JSON for ModelCapabilities must be non-negative");
    }

    if (!j.contains("length_unit") || !j["length_unit"].is_string()) {
        throw metatomic::Error("'length_unit' in JSON for ModelCapabilities must be a string");
    }
    std::string length_unit = j["length_unit"].get<std::string>();

    if (!j.contains("supported_devices") || !j["supported_devices"].is_array()) {
        throw metatomic::Error("'supported_devices' in JSON for ModelCapabilities must be an array");
    }
    std::vector<ModelCapabilities::Device> supported_devices;
    for (const auto& device : j["supported_devices"]) {
        supported_devices.push_back(device.get<ModelCapabilities::Device>());
    }

    if (!j.contains("dtype") || !j["dtype"].is_string()) {
        throw metatomic::Error("dtype in JSON for ModelCapabilities must be a string");
    }
    auto dtype = j["dtype"].get<ModelCapabilities::DType>();

    return ModelCapabilities::builder()
        .atomic_types(std::move(atomic_types))
        .interaction_range(interaction_range)
        .length_unit(std::move(length_unit))
        .supported_devices(std::move(supported_devices))
        .dtype(dtype)
        .outputs(std::move(outputs))
        .build();
}

} // namespace metatomic
