# Run from the repository root. Reuse the library's compiler and CUDA flags.
TEST_DIR := test/gpu/dispatch
OUT := build/dispatch-tests
.PHONY: policy check
policy:
	@mkdir -p $(OUT)
	$(CXX) -std=c++11 -O2 -Wall -Wextra -Werror -pedantic -pthread $(TEST_DIR)/policy.cpp -o $(OUT)/policy
	$(OUT)/policy

ifneq (,$(filter check,$(MAKECMDGOALS)))
include Makefile
ifneq (1,$(CUDA))
$(error Run ./configure --gpu before the CUDA checks)
endif
ifeq (1,$(USE_MPI))
PARITY_CXX := $(CXX_MPI)
PARITY_SRC := $(TEST_DIR)/parity_mpi.cpp
PARITY_FLAGS := $(CPPFLAGS_MPI) -DMPICH_SKIP_MPICXX -DOMPI_SKIP_MPICXX=1
PARITY_ARGS := --mpi
else
PARITY_CXX := $(CXX)
PARITY_SRC := src/gpu/parity_test_gpu.cpp
endif
check: libinterface-gpu $(PREREQ)
	@mkdir -p $(OUT)
	$(PARITY_CXX) $(CPPFLAGS) $(CXXFLAGS) $(PARITY_FLAGS) -std=c++14 -Isrc $(PARITY_SRC) \
	    $(LIB_DIR)/lib_mlip_interface.a $(LDFLAGS) $(LDLIBS) -o $(OUT)/parity
	python3 -B $(TEST_DIR)/check.py $(OUT)/parity $(PARITY_ARGS) $(CHECK_ARGS)
endif
