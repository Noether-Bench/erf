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

OBJECTS_3 := obj/3d/ATMSIM_ColumnGatherer.o obj/3d/ATMSIM_InitWarmRain.o obj/3d/ATMSIM_WarmRain.o obj/3d/ATMSIM_UpdateWarmRain.o obj/3d/ATMSIM_AdvanceMorrison.o obj/3d/ATMSIM_TwoMomentInit.o obj/3d/ATMSIM_TwoMoment_Plot.o obj/3d/ATMSIM_TwoMomentUpdate.o obj/3d/ATMSIM_CondenseVapor.o obj/3d/ATMSIM_IceSettle.o obj/3d/ATMSIM_InitMicro.o obj/3d/ATMSIM_Hydrometeor.o obj/3d/ATMSIM_Sediment.o obj/3d/ATMSIM_MicroToStateCopy.o obj/3d/ATMSIM_InitSaturationAdjust.o obj/3d/ATMSIM_SaturationAdjust.o obj/3d/ATMSIM_UpdateSaturationAdjust.o obj/3d/ATMSIM_StepWDM6.o obj/3d/ATMSIM_SixClassInit.o obj/3d/ATMSIM_SixClassUpdate.o obj/3d/ATMSIM_AdvanceWSM6.o obj/3d/ATMSIM_InitSingleMoment6.o obj/3d/ATMSIM_UpdateSingleMoment6.o

all: $(foreach d,$(DIM),$(OBJECTS_$(d)))

obj/3d/ATMSIM_ColumnGatherer.o: $(ROOT)/Source/Microphysics/ATMSIM_ColumnGatherer.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_InitWarmRain.o: $(ROOT)/Source/Microphysics/WarmRain/ATMSIM_InitWarmRain.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_WarmRain.o: $(ROOT)/Source/Microphysics/WarmRain/ATMSIM_WarmRain.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_UpdateWarmRain.o: $(ROOT)/Source/Microphysics/WarmRain/ATMSIM_UpdateWarmRain.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_AdvanceMorrison.o: $(ROOT)/Source/Microphysics/TwoMomentMoist/ATMSIM_AdvanceMorrison.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_TwoMomentInit.o: $(ROOT)/Source/Microphysics/TwoMomentMoist/ATMSIM_TwoMomentInit.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_TwoMoment_Plot.o: $(ROOT)/Source/Microphysics/TwoMomentMoist/ATMSIM_TwoMoment_Plot.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_TwoMomentUpdate.o: $(ROOT)/Source/Microphysics/TwoMomentMoist/ATMSIM_TwoMomentUpdate.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_CondenseVapor.o: $(ROOT)/Source/Microphysics/SAM/ATMSIM_CondenseVapor.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_IceSettle.o: $(ROOT)/Source/Microphysics/SAM/ATMSIM_IceSettle.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_InitMicro.o: $(ROOT)/Source/Microphysics/SAM/ATMSIM_InitMicro.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_Hydrometeor.o: $(ROOT)/Source/Microphysics/SAM/ATMSIM_Hydrometeor.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_Sediment.o: $(ROOT)/Source/Microphysics/SAM/ATMSIM_Sediment.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_MicroToStateCopy.o: $(ROOT)/Source/Microphysics/SAM/ATMSIM_MicroToStateCopy.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_InitSaturationAdjust.o: $(ROOT)/Source/Microphysics/SaturationAdjust/ATMSIM_InitSaturationAdjust.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_SaturationAdjust.o: $(ROOT)/Source/Microphysics/SaturationAdjust/ATMSIM_SaturationAdjust.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_UpdateSaturationAdjust.o: $(ROOT)/Source/Microphysics/SaturationAdjust/ATMSIM_UpdateSaturationAdjust.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_StepWDM6.o: $(ROOT)/Source/Microphysics/DBLMOM6/ATMSIM_StepWDM6.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_SixClassInit.o: $(ROOT)/Source/Microphysics/DBLMOM6/ATMSIM_SixClassInit.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_SixClassUpdate.o: $(ROOT)/Source/Microphysics/DBLMOM6/ATMSIM_SixClassUpdate.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_AdvanceWSM6.o: $(ROOT)/Source/Microphysics/SNGLMOM6/ATMSIM_AdvanceWSM6.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_InitSingleMoment6.o: $(ROOT)/Source/Microphysics/SNGLMOM6/ATMSIM_InitSingleMoment6.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_UpdateSingleMoment6.o: $(ROOT)/Source/Microphysics/SNGLMOM6/ATMSIM_UpdateSingleMoment6.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

clean:
	rm -rf obj

.PHONY: all clean

-include $(wildcard obj/*/*.d)
