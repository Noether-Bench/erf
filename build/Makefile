# Compile check for the module sources, with the flags of the real build.
# Each source is compiled for 3-D. Nothing is linked or run.
#
#   make -C build            every dimension
#   make -C build DIM=2      one dimension
#   make -C build clean

ROOT := ..
DIM ?= 3

CXX := g++

CXXFLAGS_3 := -Werror=return-type -g1 -O3 -fno-math-errno -finline-limit=43210 -std=c++20 -pthread -DAMREX_TESTING -DBL_NO_FORT -DAMREX_GPU_MAX_THREADS=0 -DBL_SPACEDIM=3 -DAMREX_SPACEDIM=3 -DBL_FORT_USE_UNDERSCORE -DAMREX_FORT_USE_UNDERSCORE -DBL_Linux -DAMREX_Linux -DBL_USE_ASSERTION -DAMREX_USE_ASSERTION -DAMREX_PARTICLES -DAMREX_USE_EB
INCLUDES_3 := -Iinclude -I$(ROOT)/Source -I$(ROOT)/Source/EdgeConditions -I$(ROOT)/Source/Advection -I$(ROOT)/Source/Diffusion -I$(ROOT)/Source/PBL/TkeClosure -I$(ROOT)/Source/PBL/TWOHALF_EDMF -I$(ROOT)/Source/PBL -I$(ROOT)/Source/Initialization -I$(ROOT)/Source/ImmersedBoundaryEbal -I$(ROOT)/Source/ObsRelax -I$(ROOT)/Source/ConfigRecords -I$(ROOT)/Source/Refinement -I$(ROOT)/Source/Utils -I$(ROOT)/Source/AncillaryState -I$(ROOT)/Source/Particles -I$(ROOT)/Source/EB -I$(ROOT)/Source/ForcingTerms -I$(ROOT)/Source/TimeIntegration -I$(ROOT)/Source/IO -I$(ROOT)/Source/Microphysics -I$(ROOT)/Source/Microphysics/SBM -I$(ROOT)/Source/Microphysics/Null -I$(ROOT)/Source/Microphysics/SAM -I$(ROOT)/Source/Microphysics/WarmRain -I$(ROOT)/Source/Microphysics/TwoMomentMoist -I$(ROOT)/Source/Microphysics/SNGLMOM6 -I$(ROOT)/Source/Microphysics/DBLMOM6 -I$(ROOT)/Source/Microphysics/SaturationAdjust -I$(ROOT)/Source/Microphysics/MoistVaporOnly -I$(ROOT)/Source/Microphysics/DropletMoist -I$(ROOT)/Source/TurbineArrayParametrization -I$(ROOT)/Source/TurbineArrayParametrization/Null -I$(ROOT)/Source/TurbineArrayParametrization/DiskAreaTke -I$(ROOT)/Source/TurbineArrayParametrization/EWP -I$(ROOT)/Source/TurbineArrayParametrization/UniformThrustDisk -I$(ROOT)/Source/TurbineArrayParametrization/BladeElementDisk -I$(ROOT)/Source/LandSurfaceUnit -I$(ROOT)/Source/LandSurfaceUnit/Null -I$(ROOT)/Source/LandSurfaceUnit/SLM -I$(ROOT)/Source/LandSurfaceUnit/SoilRelax -I$(ROOT)/Source/CityCanopyModel -I$(ROOT)/Source/CityCanopyModel/Null -I$(ROOT)/Source/SubstanceMaterial -I$(ROOT)/Source/RadiativeTransfer -I$(ROOT)/Source/RadiativeTransfer/Simple -I$(ROOT)/Source/RadiativeTransfer/BiStream -I$(ROOT)/Submodules/AMReX/Src/Base -I$(ROOT)/Submodules/AMReX/Src/Base/Parser -I$(ROOT)/Submodules/AMReX/Src/Boundary -I$(ROOT)/Submodules/AMReX/Src/AmrCore -I$(ROOT)/Submodules/AMReX/Src/Particle -I$(ROOT)/Submodules/AMReX/Src/EB -I$(ROOT)/Submodules/AMReX/Src/LinearSolvers -I$(ROOT)/Submodules/AMReX/Src/LinearSolvers/OpenBC -I$(ROOT)/Submodules/AMReX/Src/LinearSolvers/MLMG

OBJECTS_3 := obj/3d/ATMSIM_KProfileClosure.o obj/3d/ATMSIM_LocalTkeClosure.o obj/3d/ATMSIM_StabilityFnClosure.o obj/3d/ATMSIM_NonlocalMixing.o obj/3d/ATMSIM_PblEddyMfCoupling.o obj/3d/AtmSim_ClosureCoupling.o obj/3d/AtmSim_ClosureDiagnostics.o obj/3d/ATMSIM_ShocDriver.o obj/3d/ATMSIM_ShocEnergyBalancer.o obj/3d/ATMSIM_ShocDiffusionSolver.o obj/3d/ATMSIM_ShocMomentStats.o obj/3d/ATMSIM_ShocDistrib.o obj/3d/ATMSIM_ShocColumnFiller.o obj/3d/ATMSIM_ShocLayerMetrics.o obj/3d/ATMSIM_ShocTurbEnergy.o

all: $(foreach d,$(DIM),$(OBJECTS_$(d)))

obj/3d/ATMSIM_KProfileClosure.o: $(ROOT)/Source/PBL/ATMSIM_KProfileClosure.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_LocalTkeClosure.o: $(ROOT)/Source/PBL/ATMSIM_LocalTkeClosure.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_StabilityFnClosure.o: $(ROOT)/Source/PBL/ATMSIM_StabilityFnClosure.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_NonlocalMixing.o: $(ROOT)/Source/PBL/ATMSIM_NonlocalMixing.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_PblEddyMfCoupling.o: $(ROOT)/Source/PBL/TWOHALF_EDMF/ATMSIM_PblEddyMfCoupling.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/AtmSim_ClosureCoupling.o: $(ROOT)/Source/PBL/TkeClosure/AtmSim_ClosureCoupling.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/AtmSim_ClosureDiagnostics.o: $(ROOT)/Source/PBL/TkeClosure/AtmSim_ClosureDiagnostics.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_ShocDriver.o: $(ROOT)/Source/PBL/TkeClosure/ATMSIM_ShocDriver.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_ShocEnergyBalancer.o: $(ROOT)/Source/PBL/TkeClosure/ATMSIM_ShocEnergyBalancer.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_ShocDiffusionSolver.o: $(ROOT)/Source/PBL/TkeClosure/ATMSIM_ShocDiffusionSolver.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_ShocMomentStats.o: $(ROOT)/Source/PBL/TkeClosure/ATMSIM_ShocMomentStats.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_ShocDistrib.o: $(ROOT)/Source/PBL/TkeClosure/ATMSIM_ShocDistrib.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_ShocColumnFiller.o: $(ROOT)/Source/PBL/TkeClosure/ATMSIM_ShocColumnFiller.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_ShocLayerMetrics.o: $(ROOT)/Source/PBL/TkeClosure/ATMSIM_ShocLayerMetrics.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_ShocTurbEnergy.o: $(ROOT)/Source/PBL/TkeClosure/ATMSIM_ShocTurbEnergy.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

clean:
	rm -rf obj

.PHONY: all clean

-include $(wildcard obj/*/*.d)
