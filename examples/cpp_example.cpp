#include "../include/klarion_reflex.hpp"

#include <chrono>
#include <iostream>

int main() {
    klarion::ReflexGuard guard;
    std::cout << "SIMD backend: " << klarion::ReflexGuard::simd_backend() << "\n";

    klarion::Request probe;
    probe.method = "POST";
    probe.path = "/api/v1/users";
    probe.query = "id=1%20UNION%20SELECT%20password%20FROM%20users--";
    probe.http_version = 11;
    probe.recent_burst_rpm = 180;
    probe.header("User-Agent", "sqlmap/1.8.4")
         .header("Accept", "*/*")
         .header("X-HTTP-Method-Override", "DELETE");
    probe.body = R"({"__proto__":{"isAdmin":true}})";

    auto verdict = guard.classify(probe);
    std::cout << "traffic_class=" << static_cast<int>(verdict.traffic_class)
              << " action=" << static_cast<int>(verdict.action)
              << " threat=" << verdict.threat_expected
              << " canary=" << verdict.canary_prob
              << " tier=" << static_cast<int>(verdict.tier) << "\n";

    // Quick microbenchmark from C++
    constexpr int kIters = 200000;
    auto t0 = std::chrono::steady_clock::now();
    volatile uint8_t sink = 0;
    for (int i = 0; i < kIters; ++i) {
        auto v = guard.classify(probe);
        sink = v.action;
    }
    auto t1 = std::chrono::steady_clock::now();
    double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / kIters;
    std::cout << "C++ FFI end-to-end: " << ns << " ns/req\n";
    return 0;
}
