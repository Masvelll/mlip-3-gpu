# MLIP is released under the BSD 2-Clause License, see the LICENSE file.
# The registry is portable. Only its separately compiled kernels require AVX2.
CPU_DIR := $(OBJ_DIR)/cpu
$(CPU_DIR)/registry.mk: $(CPU_MODELS) make/config.mk src/cpu/registry.py src/cpu/generate.py src/cpu/kernel.cpp src/cpu/kernel.rt \
                         src/cpu/rows.inc src/cpu/grouped.py src/cpu/grouped.cpp
	python3 -B src/cpu/registry.py "$(CPU_MODELS)" "$(CPU_DIR)" "$(CPU_RATTLE)"

include $(CPU_DIR)/registry.mk
CPU_KERNELS := $(addsuffix .o,$(addprefix $(CPU_DIR)/,$(CPU_GRAPHS)))
$(CPU_KERNELS): $(CPU_DIR)/%.o: $(CPU_DIR)/registry.mk
	$(CXX) $(CXXFLAGS) -std=c++17 -mavx2 -ffp-contract=off -c $(CPU_DIR)/$*/batch.cpp -o $@

ifdef CPU_RATTLE
CPU_MODULES := $(addsuffix /libmtp_rattle.so,$(addprefix $(CPU_DIR)/,$(CPU_GRAPHS)))
$(CPU_MODULES): $(CPU_DIR)/%/libmtp_rattle.so: $(CPU_DIR)/registry.mk src/cpu/build_rattle.sh
	RATTLE_HOME="$(CPU_RATTLE)" CC="$(CC)" bash src/cpu/build_rattle.sh "$(@D)" "$(@D)/batch.rt"
endif

$(CPU_DIR)/registry.o: $(CPU_DIR)/registry.mk $(CPU_MODULES) src/cpu/registry.h
	$(CXX) $(CXXFLAGS) -Isrc/cpu -c $(@D)/registry.cpp -o $@

OBJ_SERIAL += $(OBJ_DIR)/serial/src/cpu/dispatch.cpp.o $(CPU_DIR)/registry.o $(CPU_KERNELS)
OBJ_MPI += $(OBJ_DIR)/mpi/src/cpu/dispatch.cpp.o $(CPU_DIR)/registry.o $(CPU_KERNELS)
