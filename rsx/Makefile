# PlayStation 3 RSX Graphics Synthesizer Backend (libgs_rsx.a)

TOOLCHAIN_DIR := $(abspath $(CURDIR)/../toolchain)
export PS3DEV ?= $(TOOLCHAIN_DIR)/ps3dev
export PSL1GHT ?= $(PS3DEV)

BIN_DIR     := $(PS3DEV)/bin
PPU_BIN_DIR := $(PS3DEV)/ppu/bin

CC     := $(PPU_BIN_DIR)/ppu-gcc
CXX    := $(PPU_BIN_DIR)/ppu-g++
AS     := $(PPU_BIN_DIR)/ppu-as
AR     := $(PPU_BIN_DIR)/ppu-ar
CGCOMP := $(BIN_DIR)/cgcomp
BIN2S  := $(BIN_DIR)/bin2s

GH_INC      := $(abspath $(CURDIR)/../upstream/godhand-recomp/runtime/ps2xRuntime/include)
RUNTIME_INC := $(abspath $(CURDIR)/../runtime)
BUILD_DIR   := build
TARGET_LIB  := $(BUILD_DIR)/libgs_rsx.a

COMMON_FLAGS := -O2 -Wall -Wextra -D__PS3__ \
                -mcpu=cell -maltivec -mabi=altivec -mhard-float \
                -ffunction-sections -fdata-sections \
                -I$(PSL1GHT)/ppu/include \
                -I$(CURDIR) \
                -isystem $(GH_INC) \
                -I$(RUNTIME_INC)

CFLAGS   := -std=gnu99 $(COMMON_FLAGS)
CXXFLAGS := -std=gnu++20 -D_GLIBCXX11_USE_C99_STDIO $(COMMON_FLAGS)

SHADER_OBJS := \
	$(BUILD_DIR)/gs_main_vpo.o \
	$(BUILD_DIR)/gs_untex_fpo.o \
	$(BUILD_DIR)/gs_tex_fpo.o \
	$(BUILD_DIR)/gs_blit_vpo.o \
	$(BUILD_DIR)/gs_blit_fpo.o

CODE_OBJS := \
	$(BUILD_DIR)/rsx_helpers.o \
	$(BUILD_DIR)/gs_rsx_backend.o

ALL_OBJS := $(CODE_OBJS) $(SHADER_OBJS)

.PHONY: all shaders clean

all: $(TARGET_LIB)

shaders: $(SHADER_OBJS)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

# Vertex shaders
$(BUILD_DIR)/gs_main.vpo: shaders/gs_main.vcg | $(BUILD_DIR)
	$(CGCOMP) -v -d $< $@

$(BUILD_DIR)/gs_blit.vpo: shaders/gs_blit.vcg | $(BUILD_DIR)
	$(CGCOMP) -v -d $< $@

# Fragment shaders (-Wcg,-nofastprecision prevents fp16 coord/alpha precision loss)
$(BUILD_DIR)/gs_untex.fpo: shaders/gs_untex.fcg | $(BUILD_DIR)
	$(CGCOMP) -f -d -Wcg,-nofastprecision $< $@

$(BUILD_DIR)/gs_tex.fpo: shaders/gs_tex.fcg | $(BUILD_DIR)
	$(CGCOMP) -f -d -Wcg,-nofastprecision $< $@

$(BUILD_DIR)/gs_blit.fpo: shaders/gs_blit.fcg | $(BUILD_DIR)
	$(CGCOMP) -f -d $< $@

# Embed compiled NV40 ucode via bin2s + ppu-as
$(BUILD_DIR)/%_vpo.o: $(BUILD_DIR)/%.vpo
	$(BIN2S) -a 64 $< | $(AS) -o $@

$(BUILD_DIR)/%_fpo.o: $(BUILD_DIR)/%.fpo
	$(BIN2S) -a 64 $< | $(AS) -o $@

# C / C++ objects
$(BUILD_DIR)/rsx_helpers.o: rsx_helpers.c rsx_helpers.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/gs_rsx_backend.o: gs_rsx_backend.cpp gs_rsx_backend.h rsx_helpers.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TARGET_LIB): $(ALL_OBJS)
	$(AR) rcs $@ $(ALL_OBJS)

clean:
	rm -rf $(BUILD_DIR)
