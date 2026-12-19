# Standalone PS3 RSX GS Backend Verification Test (RPCS3 Headless)

TOOLCHAIN_DIR := $(abspath $(CURDIR)/../../toolchain)
export PS3DEV ?= $(TOOLCHAIN_DIR)/ps3dev
export PSL1GHT ?= $(PS3DEV)

BIN_DIR     := $(PS3DEV)/bin
PPU_BIN_DIR := $(PS3DEV)/ppu/bin

CXX        := $(PPU_BIN_DIR)/ppu-g++
STRIP      := $(PPU_BIN_DIR)/ppu-strip
SPRXLINKER := $(BIN_DIR)/sprxlinker
MAKE_SELF  := $(BIN_DIR)/make_self
FSELF      := $(BIN_DIR)/fself

RSX_DIR     := $(abspath $(CURDIR)/../../rsx)
RSX_LIB     := $(RSX_DIR)/build/libgs_rsx.a
GH_INC      := $(abspath $(CURDIR)/../../upstream/godhand-recomp/runtime/ps2xRuntime/include)
RUNTIME_INC := $(abspath $(CURDIR)/../../runtime)

TARGET    := rsx_gs_test
BUILD_DIR := build

CXXFLAGS := -std=gnu++20 -D_GLIBCXX11_USE_C99_STDIO -D__PS3__ \
            -O2 -Wall -Wextra \
            -mcpu=cell -maltivec -mabi=altivec -mhard-float \
            -ffunction-sections -fdata-sections \
            -I$(PSL1GHT)/ppu/include \
            -I$(RSX_DIR) \
            -isystem $(GH_INC) \
            -I$(RUNTIME_INC)

LDFLAGS := -Wl,--gc-sections -L$(PSL1GHT)/ppu/lib
LIBS    := $(RSX_LIB) -lrsx -lgcm_sys -lsysutil -lsysmodule -lrt -llv2

.PHONY: all rsx_lib clean

all: $(TARGET).self $(TARGET).fake.self

rsx_lib:
	$(MAKE) -C $(RSX_DIR) all

$(RSX_LIB): rsx_lib

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/main.o: main.cpp $(RSX_DIR)/gs_rsx_backend.h $(RSX_DIR)/rsx_helpers.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TARGET).elf: $(BUILD_DIR)/main.o $(RSX_LIB)
	$(CXX) $(BUILD_DIR)/main.o $(LDFLAGS) $(LIBS) -o $@
	$(SPRXLINKER) $@

$(TARGET).self: $(TARGET).elf
	$(STRIP) $< -o $(BUILD_DIR)/$(TARGET).stripped.elf
	$(SPRXLINKER) $(BUILD_DIR)/$(TARGET).stripped.elf
	$(MAKE_SELF) $(BUILD_DIR)/$(TARGET).stripped.elf $@

$(TARGET).fake.self: $(TARGET).self
	$(FSELF) $(BUILD_DIR)/$(TARGET).stripped.elf $@

clean:
	rm -rf $(BUILD_DIR) $(TARGET).elf $(TARGET).self $(TARGET).fake.self
