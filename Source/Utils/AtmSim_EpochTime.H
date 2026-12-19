#ifndef ATMSIM_EPOCH_TIME_H_
#define ATMSIM_EPOCH_TIME_H_

#include <string>
#include <sstream>
#include <iomanip>
#include <ctime>
#include <cctype>
#include <cmath>
#include <cstdio>

#ifdef _WIN32
#define timegm win_utc_to_epoch
#endif

AMREX_GPU_HOST AMREX_FORCE_INLINE
bool
parse_fixed_width_int (const char*& dt, int width, int& value)
{
    value = 0;

    for (int idx = 0; idx < width; ++idx) {
        unsigned char ch = static_cast<unsigned char>(dt[idx]);
        if (ch == '\0' || !std::isdigit(ch)) {
            return false;
        }
        value = 10 * value + (dt[idx] - '0');
    }

    dt += width;
    return true;
}

AMREX_GPU_HOST AMREX_FORCE_INLINE
std::time_t
epochOfDatetime (const std::string& stampText, const std::string& stampFormat)
{
    std::tm parsedTm{};
    const char* dt  = stampText.c_str();
    const char* fmt = stampFormat.c_str();

    while (*fmt && *dt) {
        if (*fmt == '%') {
            ++fmt;
            int field_value = 0;
            switch (*fmt) {
            case 'Y':
                if (!parse_fixed_width_int(dt, 4, field_value)) return -1;
                parsedTm.tm_year = field_value;
                parsedTm.tm_year -= 1900;
                break;
            case 'm':
                if (!parse_fixed_width_int(dt, 2, field_value)) return -1;
                parsedTm.tm_mon = field_value;
                parsedTm.tm_mon -= 1;
                break;
            case 'd':
                if (!parse_fixed_width_int(dt, 2, field_value)) return -1;
                parsedTm.tm_mday = field_value;
                break;
            case 'H':
                if (!parse_fixed_width_int(dt, 2, field_value)) return -1;
                parsedTm.tm_hour = field_value;
                break;
            case 'M':
                if (!parse_fixed_width_int(dt, 2, field_value)) return -1;
                parsedTm.tm_min = field_value;
                break;
            case 'S':
                if (!parse_fixed_width_int(dt, 2, field_value)) return -1;
                parsedTm.tm_sec = field_value;
                break;
            default:
                return -1;
            }
        } else {
            if (*fmt != *dt) {
                return -1;
            }
            ++dt;
        }
        ++fmt;
    }

    if (*fmt != '\0' || *dt != '\0') {
        return -1;
    }

    if (parsedTm.tm_mon < 0 || parsedTm.tm_mon > 11 ||
        parsedTm.tm_mday < 1 || parsedTm.tm_mday > 31 ||
        parsedTm.tm_hour < 0 || parsedTm.tm_hour > 23 ||
        parsedTm.tm_min < 0 || parsedTm.tm_min > 59 ||
        parsedTm.tm_sec < 0 || parsedTm.tm_sec > 60) {
        return -1;
    }

    return timegm(&parsedTm);
}

AMREX_FORCE_INLINE
std::string
formatStamp (const double epoch_seconds, const std::string& timestamp_pattern, bool append_microseconds=true)
{
    std::time_t epoch_whole_sec;
    long long   fraction_micros = 0;

    if (!std::isfinite(epoch_seconds) || std::abs(epoch_seconds) > 1.0e15) { return std::string(); }

    if (append_microseconds) {
        constexpr long long micros_per_sec = 1000000;
        const long long total_micros = std::llround(epoch_seconds * 1.e6);
        long long floor_seconds = total_micros / micros_per_sec;
        fraction_micros           = total_micros % micros_per_sec;
        if (fraction_micros < 0) { floor_seconds -= 1; fraction_micros += micros_per_sec; }
        epoch_whole_sec = static_cast<std::time_t>(floor_seconds);
    } else {
        epoch_whole_sec = static_cast<std::time_t>(epoch_seconds);
    }

    std::tm *broken_time = std::gmtime(&epoch_whole_sec);
    if (broken_time == nullptr) { return std::string(); }

    char buffer[80];
    std::strftime(buffer, sizeof(buffer), timestamp_pattern.c_str(), broken_time);
    std::string whole_sec_text(buffer);

    if (append_microseconds) {
        snprintf(buffer, 80, ".%06lld", fraction_micros);
        return whole_sec_text + std::string(buffer);
    } else {
        return whole_sec_text;
    }
}


#endif
