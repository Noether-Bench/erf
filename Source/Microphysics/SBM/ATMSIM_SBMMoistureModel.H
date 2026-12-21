#ifndef ATMSIM_SBM_MOISTURE_MODEL_H_
#define ATMSIM_SBM_MOISTURE_MODEL_H_

#include "ATMSIM_NoMoistModel.H"

class SBMMoistureModel final : public NoMoistModel {
public:
    int StateVar_Moist_Size () override { return 3; }
    int StateVar_Moist_NumConc_Size () override { return 0; }
};

#endif
