// Host test for the built-in Latin-1 / Latin Extended-A lowercase fallback
// (FIX(german-swipe)). On device SwipeDecoder.installCaseMappingFor() is
// never called, so these must work with NO installed case table.
#include "swipe_decoder/layout.hpp"
#include "swipe_decoder/unicode_case.hpp"

#include <cstdio>
#include <string>

using namespace swipe_decoder;

static int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); ++g_fail; } } while (0)

// Reference generated with java.lang.Character.toLowerCase(int), the same
// function installCaseMappingFor() uses on device (javacase/Gen.java).
// 93 pairs: java.lang.Character.toLowerCase(int) != cp for U+0080..U+017F (JDK 17.0.19)
static const int kJavaLower[][2] = {
    {0x00C0,0x00E0},{0x00C1,0x00E1},{0x00C2,0x00E2},{0x00C3,0x00E3},{0x00C4,0x00E4},{0x00C5,0x00E5},
    {0x00C6,0x00E6},{0x00C7,0x00E7},{0x00C8,0x00E8},{0x00C9,0x00E9},{0x00CA,0x00EA},{0x00CB,0x00EB},
    {0x00CC,0x00EC},{0x00CD,0x00ED},{0x00CE,0x00EE},{0x00CF,0x00EF},{0x00D0,0x00F0},{0x00D1,0x00F1},
    {0x00D2,0x00F2},{0x00D3,0x00F3},{0x00D4,0x00F4},{0x00D5,0x00F5},{0x00D6,0x00F6},{0x00D8,0x00F8},
    {0x00D9,0x00F9},{0x00DA,0x00FA},{0x00DB,0x00FB},{0x00DC,0x00FC},{0x00DD,0x00FD},{0x00DE,0x00FE},
    {0x0100,0x0101},{0x0102,0x0103},{0x0104,0x0105},{0x0106,0x0107},{0x0108,0x0109},{0x010A,0x010B},
    {0x010C,0x010D},{0x010E,0x010F},{0x0110,0x0111},{0x0112,0x0113},{0x0114,0x0115},{0x0116,0x0117},
    {0x0118,0x0119},{0x011A,0x011B},{0x011C,0x011D},{0x011E,0x011F},{0x0120,0x0121},{0x0122,0x0123},
    {0x0124,0x0125},{0x0126,0x0127},{0x0128,0x0129},{0x012A,0x012B},{0x012C,0x012D},{0x012E,0x012F},
    {0x0130,0x0069},{0x0132,0x0133},{0x0134,0x0135},{0x0136,0x0137},{0x0139,0x013A},{0x013B,0x013C},
    {0x013D,0x013E},{0x013F,0x0140},{0x0141,0x0142},{0x0143,0x0144},{0x0145,0x0146},{0x0147,0x0148},
    {0x014A,0x014B},{0x014C,0x014D},{0x014E,0x014F},{0x0150,0x0151},{0x0152,0x0153},{0x0154,0x0155},
    {0x0156,0x0157},{0x0158,0x0159},{0x015A,0x015B},{0x015C,0x015D},{0x015E,0x015F},{0x0160,0x0161},
    {0x0162,0x0163},{0x0164,0x0165},{0x0166,0x0167},{0x0168,0x0169},{0x016A,0x016B},{0x016C,0x016D},
    {0x016E,0x016F},{0x0170,0x0171},{0x0172,0x0173},{0x0174,0x0175},{0x0176,0x0177},{0x0178,0x00FF},
    {0x0179,0x017A},{0x017B,0x017C},{0x017D,0x017E},
};

static int java_lower(int cp) {
    for (const auto& p : kJavaLower) if (p[0] == cp) return p[1];
    return cp;
}

int main() {
    set_case_mapping(nullptr, nullptr, 0);  // device state: nothing installed

    // 1. Every codepoint U+0000..U+024F matches Java (identity above U+017F).
    for (int cp = 0; cp <= 0x024F; ++cp) {
        int expect = (cp < 0x80) ? ((cp >= 'A' && cp <= 'Z') ? cp + 32 : cp)
                   : (cp <= 0x017F ? java_lower(cp) : cp);
        if (unicode_tolower(cp) != expect) {
            std::fprintf(stderr, "FAIL U+%04X -> U+%04X, want U+%04X\n", cp, unicode_tolower(cp), expect);
            ++g_fail;
        }
    }

    // 2. German strings.
    CHECK(utf8_tolower("Österreich") == "österreich");
    CHECK(utf8_tolower("ÄRGER") == "ärger");
    CHECK(utf8_tolower("Übersicht") == "übersicht");
    CHECK(utf8_tolower("Straße") == "straße");       // ß has no simple lowercase change
    CHECK(utf8_tolower("GRÖẞE") == "gröẞe");         // U+1E9E outside range: unchanged
    CHECK(utf8_tolower("Haus") == "haus");
    CHECK(utf8_tolower("der") == "der");
    CHECK(utf8_tolower("Łódź Žižkov") == "łódź žižkov");
    CHECK(utf8_tolower("×µ") == "×µ");

    // 3. An installed table still takes precedence and extends coverage.
    static const int from[] = {0x00C4, 0x0414};    // Ä -> 'x' (deliberately odd), Д -> д
    static const int to[]   = {'x',    0x0434};
    set_case_mapping(from, to, 2);
    CHECK(unicode_tolower(0x00C4) == 'x');
    CHECK(unicode_tolower(0x0414) == 0x0434);
    CHECK(unicode_tolower(0x00D6) == 0x00F6);        // not in table -> built-in
    set_case_mapping(nullptr, nullptr, 0);
    CHECK(unicode_tolower(0x0414) == 0x0414);        // Cyrillic needs a table
    CHECK(unicode_tolower(0x00C4) == 0x00E4);

    if (g_fail) { std::fprintf(stderr, "test_unicode_case: %d failure(s)\n", g_fail); return 1; }
    std::printf("test_unicode_case: all checks passed\n");
    return 0;
}
