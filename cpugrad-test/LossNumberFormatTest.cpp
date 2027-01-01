// SPDX-FileCopyrightText: 2027 DLC86 contributors
// SPDX-License-Identifier: MIT

#include "LossNumberFormat.h"
#include <bit>
#include <cmath>
#include <clocale>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <random>

#define CHECK(x) do { if (!(x)) { std::cerr << "Failed at line " << __LINE__ << ": " #x "\n"; return 1; } } while (0)

struct CommaDecimal : std::numpunct<char> {
    char do_decimal_point() const override { return ','; }
};

int main()
{
    using cpugrad::LossSpecDetail::FormatNumber;
    std::setlocale(LC_NUMERIC, "C");
    std::locale::global(std::locale(std::locale::classic(), new CommaDecimal));
    CHECK(FormatNumber(0.0005) == "0.0005");
    CHECK(FormatNumber(-90) == "-90");
    CHECK(FormatNumber(1) == "1");
    CHECK(FormatNumber(0) == "0");
    CHECK(FormatNumber(-0.0) == "-0");
    CHECK(FormatNumber(0.5) == "0.5");
    std::mt19937_64 random(938);
    auto roundTrip = [](double value) {
        auto str = FormatNumber(value);
        char* end = nullptr;
        double restored = std::strtod(str.c_str(), &end);
        return end == str.c_str() + str.size() && std::bit_cast<uint64_t>(restored) == std::bit_cast<uint64_t>(value);
    };
    for (double value : {std::numeric_limits<double>::min(), std::numeric_limits<double>::max(),
                         std::numeric_limits<double>::denorm_min(), std::nextafter(1., 2.), -0.})
        CHECK(roundTrip(value));
    for (int i = 0; i < 1000; ++i) {
        double value = std::bit_cast<double>(random());
        if (std::isfinite(value))
            CHECK(roundTrip(value));
    }
}
