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
INCLUDES_3 := -Iinclude -I$(ROOT)/Source -I$(ROOT)/Source/EdgeConditions -I$(ROOT)/Source/Diffusion -I$(ROOT)/Source/PBL -I$(ROOT)/Source/ConfigRecords -I$(ROOT)/Source/Utils -I$(ROOT)/Source/EB -I$(ROOT)/Source/ForcingTerms -I$(ROOT)/Source/Microphysics -I$(ROOT)/Source/LandSurfaceUnit -I$(ROOT)/Source/LandSurfaceUnit/SoilRelax -I$(ROOT)/Submodules/AMReX/Src/Base -I$(ROOT)/Submodules/AMReX/Src/Base/Parser -I$(ROOT)/Submodules/AMReX/Src/Boundary -I$(ROOT)/Submodules/AMReX/Src/AmrCore -I$(ROOT)/Submodules/AMReX/Src/Particle -I$(ROOT)/Submodules/AMReX/Src/EB -I$(ROOT)/Submodules/AMReX/Src/LinearSolvers -I$(ROOT)/Submodules/AMReX/Src/LinearSolvers/OpenBC -I$(ROOT)/Submodules/AMReX/Src/LinearSolvers/MLMG

OBJECTS_3 := obj/3d/ATMSIM_EBDeformationStress.o obj/3d/ATMSIM_DeformationStressFlat.o obj/3d/ATMSIM_DeformationStressTerrain.o obj/3d/ATMSIM_EddyCoefficients.o obj/3d/ATMSIM_MomentumViscousTendency.o obj/3d/ATMSIM_EBDiffusionTendency.o obj/3d/ATMSIM_ScalarDiffusionTendency.o obj/3d/ATMSIM_ImplicitColumnDiffusion.o

all: $(foreach d,$(DIM),$(OBJECTS_$(d)))

obj/3d/ATMSIM_EBDeformationStress.o: $(ROOT)/Source/EB/ATMSIM_EBDeformationStress.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_DeformationStressFlat.o: $(ROOT)/Source/Diffusion/ATMSIM_DeformationStressFlat.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_DeformationStressTerrain.o: $(ROOT)/Source/Diffusion/ATMSIM_DeformationStressTerrain.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_EddyCoefficients.o: $(ROOT)/Source/Diffusion/ATMSIM_EddyCoefficients.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_MomentumViscousTendency.o: $(ROOT)/Source/Diffusion/ATMSIM_MomentumViscousTendency.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_EBDiffusionTendency.o: $(ROOT)/Source/EB/ATMSIM_EBDiffusionTendency.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_ScalarDiffusionTendency.o: $(ROOT)/Source/Diffusion/ATMSIM_ScalarDiffusionTendency.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

obj/3d/ATMSIM_ImplicitColumnDiffusion.o: $(ROOT)/Source/Diffusion/ATMSIM_ImplicitColumnDiffusion.cpp
	@mkdir -p $(@D)
	$(CXX) $(CXXFLAGS_3) -MMD -MP $(INCLUDES_3) -c $< -o $@

clean:
	rm -rf obj

.PHONY: all clean

-include $(wildcard obj/*/*.d)
