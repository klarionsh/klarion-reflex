#pragma once

#include "klarion_reflex.h"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace klarion {

enum class TrafficClass : uint8_t {
    Human = KLARION_TRAFFIC_HUMAN,
    BenignBot = KLARION_TRAFFIC_BENIGN_BOT,
    AiAgent = KLARION_TRAFFIC_AI_AGENT,
    CredentialStuffer = KLARION_TRAFFIC_CREDENTIAL_STUFFER,
    ExploitProbe = KLARION_TRAFFIC_EXPLOIT_PROBE,
};

enum class Action : uint8_t {
    Allow = KLARION_ACTION_ALLOW,
    Challenge = KLARION_ACTION_CHALLENGE,
    Honeypot = KLARION_ACTION_HONEYPOT,
    Block = KLARION_ACTION_BLOCK,
};

struct Request {
    std::string_view method = "GET";
    std::string_view path = "/";
    std::string_view query = "";
    uint8_t http_version = 20;
    bool has_verified_identity = false;
    uint32_t recent_burst_rpm = 0;
    std::vector<KlarionHeader> headers;
    std::string_view body = "";

    Request &header(std::string_view name, std::string_view value) {
        headers.push_back(KlarionHeader{
            name.data(), name.size(), value.data(), value.size()});
        return *this;
    }
};

class ReflexGuard {
public:
    ReflexGuard() : handle_(klarion_reflex_new_default()) {
        if (!handle_) {
            throw std::runtime_error("failed to initialize Klarion Reflex engine");
        }
    }

    explicit ReflexGuard(const uint8_t *kref_bytes, size_t len)
        : handle_(klarion_reflex_from_kref(kref_bytes, len)) {
        if (!handle_) {
            throw std::runtime_error("failed to load .kref bundle");
        }
    }

    ~ReflexGuard() { klarion_reflex_free(handle_); }

    ReflexGuard(const ReflexGuard &) = delete;
    ReflexGuard &operator=(const ReflexGuard &) = delete;

    ReflexGuard(ReflexGuard &&other) noexcept : handle_(other.handle_) {
        other.handle_ = nullptr;
    }

    ReflexGuard &operator=(ReflexGuard &&other) noexcept {
        if (this != &other) {
            klarion_reflex_free(handle_);
            handle_ = other.handle_;
            other.handle_ = nullptr;
        }
        return *this;
    }

    int32_t try_classify(const Request &req, KlarionWebVerdictC &out) const noexcept {
        KlarionRequestC c_req{};
        c_req.method = req.method.empty() ? nullptr : req.method.data();
        c_req.method_len = req.method.size();
        c_req.path = req.path.empty() ? nullptr : req.path.data();
        c_req.path_len = req.path.size();
        c_req.query = req.query.empty() ? nullptr : req.query.data();
        c_req.query_len = req.query.size();
        c_req.http_version = req.http_version;
        c_req.has_verified_identity = req.has_verified_identity ? 1 : 0;
        c_req.recent_burst_rpm = req.recent_burst_rpm;
        c_req.headers = req.headers.empty() ? nullptr : req.headers.data();
        c_req.headers_len = req.headers.size();
        c_req.body = req.body.empty()
            ? nullptr
            : reinterpret_cast<const uint8_t *>(req.body.data());
        c_req.body_len = req.body.size();
        return klarion_reflex_classify_web(handle_, &c_req, &out);
    }

    KlarionWebVerdictC classify(const Request &req) const noexcept {
        KlarionWebVerdictC out{};
        if (try_classify(req, out) != 0) {
            out.action = KLARION_ACTION_CHALLENGE;
            out.needs_escalation = 1;
        }
        return out;
    }

    int32_t try_classify_features(
        const std::array<float, 128> &features,
        KlarionWebVerdictC &out) const noexcept {
        return klarion_reflex_classify_features(handle_, features.data(), &out);
    }

    KlarionWebVerdictC classify_features(
        const std::array<float, 128> &features) const noexcept {
        KlarionWebVerdictC out{};
        if (try_classify_features(features, out) != 0) {
            out.action = KLARION_ACTION_CHALLENGE;
            out.needs_escalation = 1;
        }
        return out;
    }

    static std::string_view simd_backend() noexcept {
        return klarion_reflex_simd_backend();
    }

private:
    KlarionReflexHandle *handle_;
};

} // namespace klarion
