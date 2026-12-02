#include "swipe_decoder/unicode_case.hpp"

#include <algorithm>
#include <vector>

namespace swipe_decoder {
namespace {

// Construct-on-first-use - callers (including static-init fixtures in the
// test suite) can install a mapping before this TU's dynamic initialization
// runs without tripping the static-init-order fiasco.
std::vector<int>& from_vec() { static std::vector<int> v; return v; }
std::vector<int>& to_vec()   { static std::vector<int> v; return v; }

}  // namespace

void set_case_mapping(const int* from, const int* to, std::size_t n) {
    auto& f = from_vec();
    auto& t = to_vec();
    if (from == nullptr || to == nullptr || n == 0) {
        f.clear();
        t.clear();
        return;
    }
    f.assign(from, from + n);
    t.assign(to, to + n);
}

// FIX(german-swipe): built-in simple lowercase for Latin-1 Supplement and
// Latin Extended-A (U+00C0..U+017F). SwipeDecoder.installCaseMappingFor() is
// never called by the keyboard, so on device the installed table is empty and
// utf8_tolower() used to be ASCII-only ('Österreich' stayed 'Österreich').
// The values equal java.lang.Character.toLowerCase(int) for every codepoint in
// U+0080..U+017F (checked on host), so an installed table and this fallback
// never disagree; the installed table still takes precedence.
int builtin_latin_lower(int cp) {
    if (cp < 0x00C0 || cp > 0x017F) return cp;
    if (cp <= 0x00DE) return cp == 0x00D7 ? cp : cp + 0x20;   // À..Þ except ×
    if (cp < 0x0100) return cp;                                // ß..ÿ already lower
    if (cp == 0x0130) return 0x0069;                           // İ -> i
    if (cp == 0x0178) return 0x00FF;                           // Ÿ -> ÿ
    if ((cp <= 0x012F) || (cp >= 0x0132 && cp <= 0x0137) ||
        (cp >= 0x014A && cp <= 0x0177)) {
        return (cp & 1) == 0 ? cp + 1 : cp;                    // even = upper
    }
    if ((cp >= 0x0139 && cp <= 0x0148) || (cp >= 0x0179 && cp <= 0x017E)) {
        return (cp & 1) == 1 ? cp + 1 : cp;                    // odd = upper
    }
    return cp;                                                 // ı ĸ ŉ ſ
}

int case_lookup_lower(int cp) {
    const auto& f = from_vec();
    if (!f.empty()) {
        auto it = std::lower_bound(f.begin(), f.end(), cp);
        if (it != f.end() && *it == cp)
            return to_vec()[static_cast<std::size_t>(it - f.begin())];
    }
    return builtin_latin_lower(cp);
}

}  // namespace swipe_decoder
