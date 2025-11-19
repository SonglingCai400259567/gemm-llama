#pragma once
#include "schedule.h"
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>  // 你可以用单头 nlohmann/json.hpp

namespace swiftware::hpp {

inline bool LoadScheduleFromJSON(ScheduleParams &sp, const std::string &path) {
    std::ifstream fin(path);
    if (!fin.is_open()) {
        std::cerr << "[WARN] Cannot open schedule file: " << path << std::endl;
        return false;
    }

    nlohmann::json j;
    try {
        fin >> j;
    } catch (...) {
        std::cerr << "[WARN] JSON parse failed, using defaults." << std::endl;
        return false;
    }

    auto seti = [&](const char *k, int &v) {
        if (j.contains(k)) v = j[k].get<int>();
    };
    auto setb = [&](const char *k, bool &v) {
        if (j.contains(k)) v = j[k].get<bool>();
    };

    seti("MB", sp.MB);
    seti("NB", sp.NB);
    seti("KB", sp.KB);
    seti("MR", sp.MR);
    seti("NR", sp.NR);
    seti("UNROLL_K", sp.UNROLL_K);
    seti("VEC_WIDTH", sp.VEC_WIDTH);
    setb("USE_AVX2", sp.USE_AVX2);
    seti("NUM_THREADS", sp.NUM_THREADS);
    setb("OMP_COLLAPSE_IJ", sp.OMP_COLLAPSE_IJ);
    setb("PACK_B", sp.PACK_B);
    seti("ALIGN_BYTES", sp.ALIGN_BYTES);
    seti("PREFETCH_DIST", sp.PREFETCH_DIST);
    setb("HANDLE_TAILS", sp.HANDLE_TAILS);

    return true;
}

} // namespace swftware::hpp
