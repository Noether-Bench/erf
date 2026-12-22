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

OBJECTS_3 := obj/3d/ATMSIM_DropletMoistAdvance.o obj/3d/ATMSIM_DropletMoistInit.o obj/3d/ATMSIM_SuperDropletsMoistPhaseChange.o obj/3d/ATMSIM_SuperDropletsMoistProbes.o obj/3d/ATMSIM_SuperDropletsMoistUtils.o obj/3d/AtmSimPCEvolve.o obj/3d/AtmSimPCInitializations.o obj/3d/AtmSimPCUtils.o obj/3d/AtmSimTracers.o obj/3d/ATMSIM_DropInitialization.o obj/3d/ATMSIM_SuperDropletPCAddParticles.o obj/3d/ATMSIM_SuperDropletPCAdvection.o obj/3d/ATMSIM_SuperDropletPCBoundaries.o obj/3d/ATMSIM_DropCoalescenceKernels.o obj/3d/ATMSIM_DropPCDiagnostics.o obj/3d/ATMSIM_SuperDropletSetup.o obj/3d/ATMSIM_SuperDropletPhaseExchange.o obj/3d/AtmSim_SuperDropletPCReplenish.o obj/3d/ATMSIM_SuperDropletPCUtils.o

all: $(foreach d,$(DIM),$(OBJECTS_$(d)))

obj/3d/ATMSIM_DropletMoistAdvance.o: $(ROOT)/Source/Microphysics/DropletMoist/ATMSIM_DropletMoistAdvance.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_DropletMoistInit.o: $(ROOT)/Source/Microphysics/DropletMoist/ATMSIM_DropletMoistInit.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_SuperDropletsMoistPhaseChange.o: $(ROOT)/Source/Microphysics/DropletMoist/ATMSIM_SuperDropletsMoistPhaseChange.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_SuperDropletsMoistProbes.o: $(ROOT)/Source/Microphysics/DropletMoist/ATMSIM_SuperDropletsMoistProbes.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_SuperDropletsMoistUtils.o: $(ROOT)/Source/Microphysics/DropletMoist/ATMSIM_SuperDropletsMoistUtils.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/AtmSimPCEvolve.o: $(ROOT)/Source/Particles/AtmSimPCEvolve.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/AtmSimPCInitializations.o: $(ROOT)/Source/Particles/AtmSimPCInitializations.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/AtmSimPCUtils.o: $(ROOT)/Source/Particles/AtmSimPCUtils.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/AtmSimTracers.o: $(ROOT)/Source/Particles/AtmSimTracers.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_DropInitialization.o: $(ROOT)/Source/Particles/ATMSIM_DropInitialization.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_SuperDropletPCAddParticles.o: $(ROOT)/Source/Particles/ATMSIM_SuperDropletPCAddParticles.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_SuperDropletPCAdvection.o: $(ROOT)/Source/Particles/ATMSIM_SuperDropletPCAdvection.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_SuperDropletPCBoundaries.o: $(ROOT)/Source/Particles/ATMSIM_SuperDropletPCBoundaries.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_DropCoalescenceKernels.o: $(ROOT)/Source/Particles/ATMSIM_DropCoalescenceKernels.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_DropPCDiagnostics.o: $(ROOT)/Source/Particles/ATMSIM_DropPCDiagnostics.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_SuperDropletSetup.o: $(ROOT)/Source/Particles/ATMSIM_SuperDropletSetup.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_SuperDropletPhaseExchange.o: $(ROOT)/Source/Particles/ATMSIM_SuperDropletPhaseExchange.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/AtmSim_SuperDropletPCReplenish.o: $(ROOT)/Source/Particles/AtmSim_SuperDropletPCReplenish.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_SuperDropletPCUtils.o: $(ROOT)/Source/Particles/ATMSIM_SuperDropletPCUtils.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

clean:
	rm -rf obj

.PHONY: all clean

-include $(wildcard obj/*/*.d)
