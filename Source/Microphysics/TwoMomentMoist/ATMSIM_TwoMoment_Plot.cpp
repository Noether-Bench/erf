
#include "ATMSIM_TwoMomentScheme.H"

using namespace amrex;

namespace {

struct PlotFieldRecord {
    const char* name;
    int index;
};

constexpr PlotFieldRecord plot_field_table[] = {
    {"micro_rho",    MicVar_TwoMoment::rho},
    {"micro_theta",  MicVar_TwoMoment::pottemp},
    {"micro_temp",   MicVar_TwoMoment::tabs},
    {"micro_pres",   MicVar_TwoMoment::pres},
    {"micro_qv",     MicVar_TwoMoment::qv},
    {"micro_qc",     MicVar_TwoMoment::qcl},
    {"micro_qi",     MicVar_TwoMoment::qci},
    {"micro_qn",     MicVar_TwoMoment::qn},
    {"micro_qt",     MicVar_TwoMoment::qt},
    {"micro_qp",     MicVar_TwoMoment::qp},
    {"micro_qrain",  MicVar_TwoMoment::qpr},
    {"micro_qsnow",  MicVar_TwoMoment::qps},
    {"micro_qgraup", MicVar_TwoMoment::qpg},
    {"micro_nc",     MicVar_TwoMoment::nc},
    {"micro_ni",     MicVar_TwoMoment::ni},
    {"micro_nr",     MicVar_TwoMoment::nr},
    {"micro_ns",     MicVar_TwoMoment::ns},
    {"micro_ng",     MicVar_TwoMoment::ng},
    {"micro_omega",  MicVar_TwoMoment::omega}
};

}

void
TwoMomentMoist::ListPlotVarNames (Vector<std::string>& a_name_list) const
{
    a_name_list.clear();
    a_name_list.reserve(sizeof(plot_field_table) / sizeof(plot_field_table[0]));
    for (const auto& entry : plot_field_table) {
        a_name_list.emplace_back(entry.name);
    }
}

void
TwoMomentMoist::FillPlotVar (const std::string& a_name,
                      MultiFab& a_mf) const
{
    const MultiFab* src = nullptr;

    for (const auto& entry : plot_field_table) {
        if (a_name == entry.name) {
            src = mic_field_ptrs[entry.index].get();
            break;
        }
    }

    if (src == nullptr) {
        amrex::Abort("TwoMomentMoist::FillPlotVar: unknown plot variable " + a_name);
    }

    MultiFab::Copy(a_mf, *src, 0, 0, 1, 0);
}
