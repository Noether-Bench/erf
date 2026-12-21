#ifndef ATMSIM_BOUNDARY_SCALAR_H_
#define ATMSIM_BOUNDARY_SCALAR_H_

#include <AMReX_REAL.H>
#include <AMReX_ParmParse.H>
#include "AtmSim_IndexMap.H"

#include <string>

namespace atmsim_boundary_scalar {

enum class ScalarCondIntent : unsigned char {
    Unspecified,
    FixedConservedState,
    FixedPrimitiveValue,
    Neumann
};

inline int
intent_to_logical_bc (ScalarCondIntent intent) noexcept
{
    switch (intent) {
    case ScalarCondIntent::FixedConservedState:
        return AtmSimBCType::ext_dir;
    case ScalarCondIntent::FixedPrimitiveValue:
        return AtmSimBCType::ext_dir_primitive;
    case ScalarCondIntent::Neumann:
        return AtmSimBCType::neumann;
    case ScalarCondIntent::Unspecified:
    default:
        return AtmSimBCType::foextrap;
    }
}

enum class FaceBoundaryKind : unsigned char {
    Sticky,
    Frictionless
};

struct ParsedScalarCondition {
    ScalarCondIntent intent = ScalarCondIntent::Unspecified;
    amrex::Real stored_scalar = amrex::Real(0.0);
};

struct ParsedFaceScalars {
    ParsedScalarCondition density;
    ParsedScalarCondition pottemp;
    ParsedScalarCondition qv;
};

struct FaceParseOutcome {
    ParsedFaceScalars scalars;
    std::string error;

    [[nodiscard]] bool ok () const noexcept { return error.empty(); }
};

inline ParsedScalarCondition
resolve_scalar_value (amrex::Real primitive_amount,
                           bool density_given_on_face,
                           amrex::Real density_ref)
{
    if (density_given_on_face) {
        return {ScalarCondIntent::FixedConservedState,
                density_ref * primitive_amount};
    }

    return {ScalarCondIntent::FixedPrimitiveValue, primitive_amount};
}

inline ParsedScalarCondition
resolve_scalar_gradient (amrex::Real gradient)
{
    return {ScalarCondIntent::Neumann, gradient};
}

inline bool
scalar_value_gradient_conflict (bool value_given,
                                     bool gradient_given)
{
    return value_given && gradient_given;
}

inline std::string
scalar_value_gradient_message (const std::string& face,
                                  const std::string& variable)
{
    return face + "." + variable + " and " + face + "." + variable
        + "_grad are mutually exclusive";
}

inline std::string
anelastic_face_density_error (const std::string& face,
                              bool density_given,
                              bool density_gradient_given)
{
    if (!density_given && !density_gradient_given) {
        return {};
    }

    std::string message = face + ": density and density_gradient_value must be omitted "
        "on solid walls in basedensityweighted mode (density is fixed by the base state) and in "
        "pseudo-incompressible mode (not yet supported there)";
    if (density_given && density_gradient_given) {
        message += "; both keywords were supplied";
    } else if (density_given) {
        message += "; " + face + ".density was supplied";
    } else {
        message += "; " + face + ".density_gradient_value was supplied";
    }
    return message;
}

inline std::string
sticky_density_gradient_error (const std::string& face)
{
    return face + ".density_gradient_value is not supported for NoSlipWall; use "
        + face + ".density for a fixed compressible wall density or omit "
        "wall density in basedensityweighted mode";
}

inline FaceParseOutcome
parse_face_scalars (amrex::ParmParse& pp,
                         const std::string& face,
                         FaceBoundaryKind boundary_kind,
                         bool basedensityweighted)
{
    amrex::Real density = amrex::Real(-1.0);
    pp.queryAdd("density", density);
    const bool density_given = (density > amrex::Real(0.0));
    if (!density_given) { density = amrex::Real(0.0); }

    amrex::Real density_gradient_value = amrex::Real(0.0);
    const bool density_gradient_given = pp.query("density_gradient_value", density_gradient_value);

    amrex::Real pottemp = amrex::Real(-1.0);
    pp.queryAdd("pottemp", pottemp);
    const bool theta_given = (pottemp > amrex::Real(0.0));
    if (!theta_given) { pottemp = amrex::Real(0.0); }

    amrex::Real theta_gradient_value = amrex::Real(0.0);
    const bool theta_gradient_given = pp.query("theta_gradient_value", theta_gradient_value);

    amrex::Real qv = amrex::Real(-1.0);
    if (boundary_kind == FaceBoundaryKind::Sticky) { pp.queryAdd("qv", qv); }
    const bool vapor_given = (boundary_kind == FaceBoundaryKind::Sticky) &&
                              (qv >= amrex::Real(0.0));
    if (!vapor_given) { qv = amrex::Real(0.0); }

    FaceParseOutcome result;
    if (basedensityweighted && (density_given || density_gradient_given)) {
        result.error = anelastic_face_density_error(
            face, density_given, density_gradient_given);
        return result;
    }

    if (boundary_kind == FaceBoundaryKind::Sticky && density_gradient_given) {
        result.error = sticky_density_gradient_error(face);
        return result;
    }

    if (boundary_kind == FaceBoundaryKind::Frictionless &&
        scalar_value_gradient_conflict(density_given,
                                            density_gradient_given)) {
        result.error = scalar_value_gradient_message(face, "density");
        return result;
    }

    if (scalar_value_gradient_conflict(theta_given,
                                            theta_gradient_given)) {
        result.error = scalar_value_gradient_message(face, "pottemp");
        return result;
    }

    if (density_given) {
        result.scalars.density = {
            ScalarCondIntent::FixedConservedState, density};
    }
    if (theta_given) {
        result.scalars.pottemp = resolve_scalar_value(
            pottemp, density_given, density);
    }
    if (theta_gradient_given) {
        result.scalars.pottemp = resolve_scalar_gradient(theta_gradient_value);
    }

    if (boundary_kind == FaceBoundaryKind::Frictionless && density_gradient_given) {
        result.scalars.density = resolve_scalar_gradient(density_gradient_value);
    }

    if (vapor_given) {
        result.scalars.qv = resolve_scalar_value(
            qv, density_given, density);
    }

    return result;
}

}

#endif
