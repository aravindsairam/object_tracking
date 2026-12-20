#pragma once

#include <opencv2/core.hpp>

#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>

namespace ot {

// --lock-at FRAME:X,Y: a scripted lock, so a run can be reproduced without a
// mouse (and recorded headless). FRAME is the source frame index (as in the HUD),
// X,Y a point in working-resolution pixels, used exactly like a click there.
struct LockAt {
    int64_t     frame = -1;   // -1 = not set
    cv::Point2f px;
};

// Strict parse of "FRAME:X,Y": FRAME a non-negative integer, X and Y finite
// numbers, nothing else (no spaces, no trailing junk). Returns false and leaves
// `out` untouched on anything else.
inline bool parse_lock_at(const std::string& s, LockAt& out) {
    const std::size_t colon = s.find(':');
    if (colon == std::string::npos || colon == 0) return false;
    const std::size_t comma = s.find(',', colon + 1);
    if (comma == std::string::npos) return false;

    const std::string f = s.substr(0, colon);
    for (char ch : f)
        if (ch < '0' || ch > '9') return false;   // also rejects a sign
    errno = 0;
    char* end = nullptr;
    const long long frame = std::strtoll(f.c_str(), &end, 10);
    if (errno != 0 || *end != '\0') return false;

    // strtod alone accepts leading spaces, "nan", "inf" and hex; the checks
    // around it keep the format strict.
    const auto number = [](const std::string& t, float& v) {
        if (t.empty() || std::isspace(static_cast<unsigned char>(t[0]))) return false;
        errno = 0;
        char* e = nullptr;
        const double d = std::strtod(t.c_str(), &e);
        if (errno != 0 || *e != '\0' || !std::isfinite(d)) return false;
        v = static_cast<float>(d);
        return std::isfinite(v);
    };
    float x = 0.0f, y = 0.0f;
    if (!number(s.substr(colon + 1, comma - colon - 1), x)) return false;
    if (!number(s.substr(comma + 1), y)) return false;   // "1,2,3" -> "2,3" fails here

    out.frame = frame;
    out.px = {x, y};
    return true;
}

}  // namespace ot
