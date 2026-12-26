// tests/models/hy4flash/places_test.cpp - the places an adapter may change in a Hy4-flash model: each writer's output at the
// index the engine looks it up by, under the names a GGUF calls it by.  With a file as argument, the engine's own reader
// takes it against the released model's places and its steps are listed.  No device.
#include "models/hy4flash/places.hpp"

#include <cstdio>
#include <set>
#include <string>

using namespace basalt::models::hy4flash;

int main(int argc, char** argv) {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
        failures += ok ? 0 : 1;
    };
    const basalt::adapter::Places p = adapter_places(42, 1, 3072);
    check((int) p.list.size() == place_of(42, At::Attn), "42 layers");
    const auto at = [&](int l, At a) -> const basalt::adapter::Place& { return p.list[(size_t) place_of(l, a)]; };
    std::multiset<std::string> names;
    for (const auto& q : p.list)
        for (const auto& s : q.gguf) names.insert(s.name);
    check((int) names.size() == 42 + 42 + 41 && std::set<std::string>(names.begin(), names.end()).size() == names.size(),
          "every writer once");
    check(at(0, At::Down).gguf[0].name == "blk.0.ffn_down.output" && at(0, At::Routed).gguf.empty(), "the dense layer");
    check(at(7, At::Attn).gguf[0].name == "blk.7.attn_output.output" && at(7, At::Down).gguf[0].name == "blk.7.ffn_down_shexp.output" &&
              at(7, At::Routed).gguf[0].name == "blk.7.ffn_routed_up.output" && at(7, At::Routed).layer == 7 && at(7, At::Routed).out == 3072,
          "a layer with experts");
    if (argc > 1) {
        std::vector<basalt::adapter::Named> named;
        basalt::adapter::Adapter a;
        std::string err;
        const bool ok = basalt::adapter::parse(argv[1], named, err) &&
                        basalt::adapter::read(named[0].files, p, 1ull << 30, a, err);
        check(ok, ok ? "the file is taken" : err.c_str());
        if (ok) {
            for (const auto& f : a.at) std::printf("  layer %d place %d rank %d\n", at(0, At::Attn).layer + f.place / 3, f.place % 3, f.rank);
            std::printf("%zu steps, %llu bytes\n", a.at.size(), (unsigned long long) a.bytes());
        }
    }
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
