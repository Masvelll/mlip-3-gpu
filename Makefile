#
# mlp: generates
#   $(BIN_DIR)/mlp
#
# MORE
#   $(LIB_DIR)/lib_mlip_interface.a
#   $(LIB_DIR)/lib_mlip_cblas.a

.SUFFIXES:
.DEFAULT_GOAL := mlp

CPPFLAGS += -MMD

# configuration makefile
-include make/config.mk

ifeq (1, $(USE_EMBEDDED_BLAS))
  CPPFLAGS += -DMLIP_EMBEDDED_BLAS
endif

PREFIX  ?= .
BIN_DIR ?= $(PREFIX)/bin
OBJ_DIR ?= $(PREFIX)/obj
LIB_DIR ?= $(PREFIX)/lib

# source-file directories
SRC_DIR = src
SRC_DEV_DIR = dev_src

# source files, all that can be included in all targets
SRC := $(wildcard $(SRC_DIR)/common/*.cpp) 
SRC += $(wildcard $(SRC_DIR)/drivers/*.cpp)
SRC += $(wildcard $(SRC_DIR)/test_suite/*.cpp)
SRC += $(wildcard $(SRC_DIR)/*.cpp) 
SRC += $(wildcard $(SRC_DIR)/mlp/*.cpp) 

#SRC += $(wildcard $(SRC_DEV_DIR)/*.cpp $(SRC_DEV_DIR)/mlp/*.cpp) 

#SRC := $(filter-out $(SRC_DIR)/mlp/mlp.cpp $(SRC_DEV_DIR)/mlp/mlp.cpp, $(SRC))
SRC := $(filter-out $(SRC_DIR)/mlp/mlp.cpp, $(SRC))

OBJ_MPI += $(SRC)
OBJ_MPI := $(OBJ_MPI:$(SRC_DIR)/%=$(OBJ_DIR)/mpi/$(SRC_DIR)/%.o)
#OBJ_MPI := $(OBJ_MPI:$(SRC_DEV_DIR)/%=$(OBJ_DIR)/mpi/$(SRC_DEV_DIR)/%.o)

OBJ_SERIAL += $(SRC)
OBJ_SERIAL := $(OBJ_SERIAL:$(SRC_DIR)/%=$(OBJ_DIR)/serial/$(SRC_DIR)/%.o)
#OBJ_SERIAL := $(OBJ_SERIAL:$(SRC_DEV_DIR)/%=$(OBJ_DIR)/serial/$(SRC_DEV_DIR)/%.o)

SRC_BLAS := $(wildcard blas/*.f)
SRC_BLAS += $(wildcard blas/cblas/*.c)
SRC_BLAS += $(wildcard blas/cblas/*.f)

OBJ_BLAS_SERIAL += $(SRC_BLAS)
OBJ_BLAS_SERIAL := $(OBJ_BLAS_SERIAL:blas/%=$(OBJ_DIR)/serial/blas/%.o)
OBJ_BLAS_MPI += $(SRC_BLAS)
OBJ_BLAS_MPI := $(OBJ_BLAS_MPI:blas/%=$(OBJ_DIR)/mpi/blas/%.o)

ifdef CPU_MODELS
ifneq (,$(filter-out clean clean-cfg clean-test distclean help has-feature cblas,$(or $(MAKECMDGOALS),$(.DEFAULT_GOAL))))
include src/cpu/rules.mk
endif
endif

# GPU (CUDA) objects. Only pulled in when configured with ./configure --gpu (CUDA=1).
# The .cu compiles via nvcc (no MPI dependence); the host-side GPU MLMTPR (.cpp)
# compiles via the serial or MPI C++ rule. Both are appended to the serial and MPI
# object sets so the interface library / mlp link them. src/gpu/ is intentionally
# outside the SRC wildcards so the non-CUDA build never touches it.
ifdef CUDA
GPU_CU_OBJ  := $(OBJ_DIR)/gpu/mtpr_cuda.o $(OBJ_DIR)/gpu/mtpr_cuda_train.o
GPU_CPP     := $(SRC_DIR)/gpu/mtpr_cuda_pot.cpp $(SRC_DIR)/gpu/mtpr_cuda_loss.cpp
OBJ_SERIAL += $(GPU_CPP:%=$(OBJ_DIR)/serial/%.o) $(GPU_CU_OBJ)
OBJ_MPI    += $(GPU_CPP:%=$(OBJ_DIR)/mpi/%.o) $(GPU_CU_OBJ)

$(OBJ_DIR)/gpu/mtpr_cuda.o: $(SRC_DIR)/gpu/mtpr_cuda.cu $(SRC_DIR)/gpu/basic_moments.cuh $(SRC_DIR)/gpu/mtpr_graph_dispatch.h $(SRC_DIR)/gpu/mtpr_cuda.h $(SRC_DIR)/gpu/mtpr_grade.cuh $(SRC_DIR)/gpu/mtpr_chain.h $(SRC_DIR)/gpu/mtpr_bins.h \
                           $(SRC_DIR)/gpu/mtpr_warp.h $(SRC_DIR)/gpu/mtpr_horner.h \
                           $(SRC_DIR)/mtpr_flat_core.h $(SRC_DIR)/mtpr_flat_core_prec.h make/config.mk
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@
$(OBJ_DIR)/gpu/mtpr_cuda_train.o: $(SRC_DIR)/gpu/mtpr_cuda_train.cu $(SRC_DIR)/gpu/mtpr_cuda_train.h \
                                 $(SRC_DIR)/gpu/mtpr_cuda_jac.cuh $(SRC_DIR)/gpu/mtpr_jac_plan.h $(SRC_DIR)/gpu/mtpr_warp.h \
                                 $(SRC_DIR)/gpu/mtpr_horner.h $(SRC_DIR)/mtpr_flat_core.h make/config.mk
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@
endif

# Objects depend on make/config.mk so that a reconfigure (--avx, --gpu, --enable-debug, ...)
# recompiles them with the new flags.
$(OBJ_DIR)/mpi/%.cpp.o: %.cpp make/config.mk
	@mkdir -p $(dir $@)
	$(CXX_MPI) $(CPPFLAGS) $(CPPFLAGS_MPI) $(CXXFLAGS) -c $< -o $@
$(OBJ_DIR)/mpi/%.c.o: %.c make/config.mk
	@mkdir -p $(dir $@)
	$(CC_MPI) $(CPPFLAGS_MPI) $(CCFLAGS) -c $< -o $@
$(OBJ_DIR)/mpi/%.f90.o: %.f90 make/config.mk
	@mkdir -p $(dir $@)
	$(FC_MPI) $(FFLAGS) -c $< -o $@
$(OBJ_DIR)/mpi/%.f.o: %.f make/config.mk
	@mkdir -p $(dir $@)
	$(FC_MPI) $(FFLAGS) -c $< -o $@
$(OBJ_DIR)/serial/%.cpp.o: %.cpp make/config.mk
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
$(OBJ_DIR)/serial/%.c.o: %.c make/config.mk
	@mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CCFLAGS) -c $< -o $@
$(OBJ_DIR)/serial/%.f90.o: %.f90 make/config.mk
	@mkdir -p $(dir $@)
	$(FC) $(FFLAGS) -c $< -o $@
$(OBJ_DIR)/serial/%.f.o: %.f make/config.mk
	@mkdir -p $(dir $@)
	$(FC) $(FFLAGS) -c $< -o $@

# -----------------   BEGIN mlp   -----------------
.PHONY: mlp 
mlp: $(BIN_DIR)/mlp

#ifneq ($(USE_MLIP_PUBLIC), 1)
#    MLP_DIR = $(SRC_DEV_DIR)
#else
    MLP_DIR = $(SRC_DIR)
#endif

ifeq ($(USE_MPI), 1)

$(BIN_DIR)/mlp: $(OBJ_DIR)/mpi/$(MLP_DIR)/mlp/mlp.cpp.o $(OBJ_MPI) $(PREREQ)
	@mkdir -p $(dir $@)
	$(CXX_MPI) $^ $(LDFLAGS) $(LDLIBS) -o $@

else

$(BIN_DIR)/mlp: $(OBJ_DIR)/serial/$(MLP_DIR)/mlp/mlp.cpp.o $(OBJ_SERIAL) $(PREREQ)
	@mkdir -p $(dir $@)
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@

endif
# -----------------   END mlp   -----------------
	
# Include bundled BLAS objects in lib_mlip_interface.a only when using embedded BLAS.
# Falls back to checking CXXFLAGS/CPPFLAGS for config.mk files without USE_EMBEDDED_BLAS.
ifndef USE_EMBEDDED_BLAS
  ifeq (0, $(words $(filter -DMLIP_INTEL_MKL -DMLIP_NOBLAS, $(CXXFLAGS) $(CPPFLAGS))))
    USE_EMBEDDED_BLAS := 1
  endif
endif

ifneq (1, $(USE_MPI))
# -----------------   BEGIN libinterface   -----------------
.PHONY: libinterface
libinterface: $(LIB_DIR)/lib_mlip_interface.a

OBJ_INTERFACE += $(OBJ_DIR)/serial/$(SRC_DIR)/external/interface.cpp.o
ifeq (1, $(USE_EMBEDDED_BLAS))
  OBJ_INTERFACE += $(OBJ_BLAS_SERIAL)
endif

# depends on make/config.mk: serial and MPI builds write the same archive, so a
# reconfigure must rebuild it even if the other mode's objects are older
$(LIB_DIR)/lib_mlip_interface.a: $(OBJ_SERIAL) $(OBJ_INTERFACE) make/config.mk
	@mkdir -p $(dir $@)
	$(RM) $@
	$(AR) -rs $@ $(filter-out make/config.mk, $^)
else
.PHONY: libinterface
libinterface: $(LIB_DIR)/lib_mlip_interface.a

OBJ_INTERFACE += $(OBJ_DIR)/mpi/$(SRC_DIR)/external/interface.cpp.o
ifeq (1, $(USE_EMBEDDED_BLAS))
  OBJ_INTERFACE += $(OBJ_BLAS_MPI)
endif

$(LIB_DIR)/lib_mlip_interface.a: $(OBJ_MPI) $(OBJ_INTERFACE) make/config.mk
	@mkdir -p $(dir $@)
	$(RM) $@
	$(AR) -rs $@ $(filter-out make/config.mk, $^)
endif

# GPU interface library: same archive, but requires a CUDA-configured build. The GPU
# objects are already in $(OBJ_SERIAL)/$(OBJ_MPI) when CUDA=1, so this guards + aliases.
.PHONY: libinterface-gpu
ifdef CUDA
libinterface-gpu: $(LIB_DIR)/lib_mlip_interface.a
else
libinterface-gpu:
	$(error libinterface-gpu requires GPU support: re-run ./configure --gpu=sm_XX)
endif
# -----------------   END libinterface   -----------------

# -----------------   BEGIN cblas   -----------------
.PHONY: cblas
cblas: $(LIB_DIR)/lib_mlip_cblas.a
OBJ_BLAS := $(SRC_BLAS:blas/%=$(OBJ_DIR)/serial/blas/%.o)

$(LIB_DIR)/lib_mlip_cblas.a: $(OBJ_BLAS) make/config.mk
	@mkdir -p $(dir $@)
	$(RM) $@
	$(AR) -rs $@ $(filter-out make/config.mk, $^)

# -----------------   END cblas   -----------------

# ----------------   BEGIN libmlip ----------------
.PHONY: libmlip
libmlip: $(LIB_DIR)/lib_mlip.a

ifeq ($(USE_MPI), 1)
$(LIB_DIR)/lib_mlip.a: $(OBJ_MPI) make/config.mk
	@mkdir -p $(dir $@)
	$(RM) $@
	$(AR) -rs $@ $(filter-out make/config.mk, $^)
else
$(LIB_DIR)/lib_mlip.a: $(OBJ_SERIAL) make/config.mk
	@mkdir -p $(dir $@)
	$(RM) $@
	$(AR) -rs $@ $(filter-out make/config.mk, $^)
endif
# -----------------   END libmlip   -----------------

NODEPS += clean clean-cfg clean-test distclean help has-feature

.PHONY: clean
clean:
	@$(RM) -f "$(BIN_DIR)/mlp"
	@if [ -d "$(BIN_DIR)" ]; then rmdir "$(BIN_DIR)" 2>/dev/null || true; fi
	@$(RM) -rf "$(OBJ_DIR)/serial" "$(OBJ_DIR)/mpi" "$(OBJ_DIR)/gpu" "$(OBJ_DIR)/cpu"
	@if [ -d "$(OBJ_DIR)" ]; then rmdir "$(OBJ_DIR)" 2>/dev/null || true; fi
	@$(RM) -f "$(LIB_DIR)/lib_mlip_interface.a" "$(LIB_DIR)/lib_mlip_cblas.a" "$(LIB_DIR)/lib_mlip.a"
	@if [ -d "$(LIB_DIR)" ]; then rmdir "$(LIB_DIR)" 2>/dev/null || true; fi

.PHONY: clean-cfg
clean-cfg:
	@ $(RM) -f make/config.mk

.PHONY: test
test:
	@ $(MAKE) --no-print-directory -C ./test

.PHONY: clean-test
clean-test:
	@ $(MAKE) --no-print-directory -C ./test clean

.PHONY: distclean
distclean: clean clean-test clean-cfg

# including dependencies in one go
ifneq (,$(filter-out $(NODEPS),$(or $(MAKECMDGOALS),$(.DEFAULT_GOAL))))
-include $(if $(wildcard $(OBJ_DIR)),$(shell find "$(OBJ_DIR)" -name "*.d" 2>/dev/null))
endif

# this is needed for ./configure to check what features does make have
.PHONY: has-feature
has-feature:
	@echo $(findstring $(WHAT), $(.FEATURES))
