// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-FileCopyrightText: 2027 DLC86 contributors
// SPDX-License-Identifier: MIT

#pragma once

#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <string>

namespace cpugrad::LossSpecDetail
{
    // Short %g-style form that reads back to the same double. Classic locale
    // keeps the decimal separator independent of the user's locale; loss
    // specifications use commas to separate terms. No std::format dependency:
    // older Apple deployment targets and Linux C++20 libraries lack it.
    inline std::string FormatNumber(double value)
    {
        constexpr int maxPrecision = std::numeric_limits<double>::max_digits10;
        for (int precision = 6; precision <= maxPrecision; ++precision)
        {
            std::ostringstream output;
            output.imbue(std::locale::classic());
            output << std::defaultfloat << std::setprecision(precision) << value;
            std::string str = output.str();
            if (precision == maxPrecision)
                return str;
            std::istringstream input(str);
            input.imbue(std::locale::classic());
            double decoded = 0;
            if ((input >> decoded) && decoded == value)
                return str;
        }
        return {}; // maxPrecision is at least 6 for double
    }
}
