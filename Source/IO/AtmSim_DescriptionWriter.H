#ifndef ATMSIM_DESCRIPTION_WRITER_H_
#define ATMSIM_DESCRIPTION_WRITER_H_

#include <AMReX_BLassert.H>

#include <cstddef>
#include <ostream>
#include <string>
#include <vector>

namespace atmsim_description {

enum class Format { JSON, INDENTED };

class SchemaWriter
{
public:
    SchemaWriter (std::ostream& output, Format format) : os(output), yaml_output(format == Format::INDENTED)
    {
        if (!yaml_output) os << '{';
    }

    void open_group (const char* name)
    {
        key(name, true);
        os << (yaml_output ? '\n' : '{');
        first.push_back(true);
    }

    void close_group ()
    {
        AMREX_ASSERT(first.size() > 1);
        first.pop_back();
        if (!yaml_output) os << '}';
    }

    void finish (bool newline = true)
    {
        AMREX_ASSERT(first.size() == 1);
        if (!yaml_output) { os << '}'; if (newline) os << '\n'; }
    }

    void value (const char* name, std::nullptr_t)
    {
        key(name); os << "null"; finish_entry();
    }

    void value (const char* name, bool v)
    {
        key(name); os << (v ? "true" : "false"); finish_entry();
    }

    void value (const char* name, int v)
    {
        key(name); os << std::to_string(v); finish_entry();
    }

    void value (const char* name, const char* v)
    {
        key(name);
        if (v == nullptr) os << "null";
        else quoted(v);
        finish_entry();
    }

    void put_string_or_null (const char* name, const char* v)
    {
        value(name, v != nullptr && *v != '\0' ? v : nullptr);
    }

    void strings (const char* name, const std::vector<std::string>& values)
    {
        key(name);
        os << '[';
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (i) os << ", ";
            quoted(values[i].c_str());
        }
        os << ']';
        finish_entry();
    }

    template <class T, class ItemEmitter>
    void objects (const char* name, const std::vector<T>& values, ItemEmitter emit)
    {
        key(name);
        os << '[';
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (i) os << ", ";
            SchemaWriter item(os, Format::JSON);
            emit(item, values[i]);
            item.finish(false);
        }
        os << ']';
        finish_entry();
    }

private:
    std::ostream& os;
    bool yaml_output;
    std::vector<bool> first{true};

    void key (const char* name, bool object = false)
    {
        if (yaml_output) {
            os << std::string((first.size() - 1) * 2, ' ');
            quoted(name);
            os << ':';
            if (!object) os << ' ';
        } else {
            if (!first.back()) os << ',';
            quoted(name);
            os << ':';
        }
        first.back() = false;
    }

    void finish_entry () { if (yaml_output) os << '\n'; }

    void quoted (const char* value)
    {
        constexpr char hex[] = "0123456789abcdef";
        os << '"';
        for (const auto* c = reinterpret_cast<const unsigned char*>(value); *c; ++c) {
            if (*c == '"' || *c == '\\') {
                os << '\\' << static_cast<char>(*c);
            } else if (*c < 0x20 || *c == 0x7f) {
                os << "\\u00" << hex[*c >> 4] << hex[*c & 15];
            } else if (*c == 0xc2 && c[1] >= 0x80 && c[1] <= 0x9f) {
                ++c;
                os << "\\u00" << hex[*c >> 4] << hex[*c & 15];
            } else if (*c == 0xe2 && c[1] == 0x80 && (c[2] == 0xa8 || c[2] == 0xa9)) {
                os << "\\u202" << (c[2] == 0xa8 ? '8' : '9');
                c += 2;
            } else {
                os << static_cast<char>(*c);
            }
        }
        os << '"';
    }
};

}
#endif
