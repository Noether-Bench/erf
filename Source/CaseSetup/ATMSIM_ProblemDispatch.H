#ifndef ATMSIM_PROBLEM_DISPATCH_H_
#define ATMSIM_PROBLEM_DISPATCH_H_

#include <string>

namespace atmsim_problem_dispatch {

enum class VelocityInitKind : unsigned char {
    None,
    MoistChamber,
    UserProvided
};

inline VelocityInitKind
velocity_init_kind (const std::string& case_title) noexcept
{
    if (case_title == "condensevapor chamber" || case_title == "cloudchamber") {
        return VelocityInitKind::MoistChamber;
    }
    if (case_title == "userdefined") {
        return VelocityInitKind::UserProvided;
    }
    return VelocityInitKind::None;
}

}

#endif
