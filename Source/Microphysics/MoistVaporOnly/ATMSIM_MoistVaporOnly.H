#ifndef ATMSIM_MOIST_VAPOR_ONLY_H_
#define ATMSIM_MOIST_VAPOR_ONLY_H_


#include "ATMSIM_NoMoistModel.H"

class MoistVaporOnly : public NoMoistModel {

public:
    MoistVaporOnly () {}

    virtual ~MoistVaporOnly () = default;

    int
    StateVar_Moist_Size () override { return MoistVaporOnly::n_wet_slots; }

    int
    StateVar_Moist_NumConc_Size () override { return MoistVaporOnly::n_moist_numconc_comps; }

private:

    int n_wet_slots = 2;

    int n_moist_numconc_comps = 0;
};
#endif
