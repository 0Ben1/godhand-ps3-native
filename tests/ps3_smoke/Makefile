# Minimal PSL1GHT C++20 + AltiVec + RSX/Cg Smoke Test

TOOLCHAIN_DIR := $(abspath $(CURDIR)/../../toolchain)
export PS3DEV ?= $(TOOLCHAIN_DIR)/ps3dev
export PSL1GHT ?= $(PS3DEV)

BIN_DIR     := $(PS3DEV)/bin
PPU_BIN_DIR := $(PS3DEV)/ppu/bin

CXX        := $(PPU_BIN_DIR)/ppu-g++
AS         := $(PPU_BIN_DIR)/ppu-as
STRIP      := $(PPU_BIN_DIR)/ppu-strip
CGCOMP     := $(BIN_DIR)/cgcomp
BIN2S      := $(BIN_DIR)/bin2s
SPRXLINKER := $(BIN_DIR)/sprxlinker
MAKE_SELF  := $(BIN_DIR)/make_self
FSELF      := $(BIN_DIR)/fself

TARGET    := ps3_smoke
BUILD_DIR := build

CXXFLAGS := -std=gnu++20 -O2 -Wall -Wextra \
            -mcpu=cell -maltivec -mabi=altivec -mhard-float \
            -ffunction-sections -fdata-sections \
            -D_GLIBCXX11_USE_C99_STDIO \
            -I$(PSL1GHT)/ppu/include \
            -I$(BUILD_DIR)

LDFLAGS := -Wl,--gc-sections -L$(PSL1GHT)/ppu/lib
LIBS    := -lrsx -lgcm_sys -lsysutil -lsysmodule -lrt -llv2

SHADERS_O := $(BUILD_DIR)/smoke_vpo.o $(BUILD_DIR)/smoke_fpo.o
SHADERS_H := $(BUILD_DIR)/smoke_vpo.h $(BUILD_DIR)/smoke_fpo.h
OBJS      := $(BUILD_DIR)/main.o $(SHADERS_O)

.PHONY: all clean

all: $(TARGET).self $(TARGET).fake.self

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/smoke.vpo: shaders/smoke.vcg | $(BUILD_DIR)
	$(CGCOMP) -v $< $@

$(BUILD_DIR)/smoke.fpo: shaders/smoke.fcg | $(BUILD_DIR)
	$(CGCOMP) -f $< $@

$(BUILD_DIR)/smoke_vpo.o $(BUILD_DIR)/smoke_vpo.h: $(BUILD_DIR)/smoke.vpo
	$(BIN2S) -a 64 $< | $(AS) -o $(BUILD_DIR)/smoke_vpo.o
	@printf 'extern const u8 smoke_vpo_end[];\nextern const u8 smoke_vpo[];\nextern const u32 smoke_vpo_size;\n' > $(BUILD_DIR)/smoke_vpo.h

$(BUILD_DIR)/smoke_fpo.o $(BUILD_DIR)/smoke_fpo.h: $(BUILD_DIR)/smoke.fpo
	$(BIN2S) -a 64 $< | $(AS) -o $(BUILD_DIR)/smoke_fpo.o
	@printf 'extern const u8 smoke_fpo_end[];\nextern const u8 smoke_fpo[];\nextern const u32 smoke_fpo_size;\n' > $(BUILD_DIR)/smoke_fpo.h

$(BUILD_DIR)/main.o: source/main.cpp $(SHADERS_H) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(TARGET).elf: $(OBJS)
	$(CXX) $(OBJS) $(LDFLAGS) $(LIBS) -o $@
	$(SPRXLINKER) $@

$(TARGET).self: $(TARGET).elf
	$(STRIP) $< -o $(BUILD_DIR)/$(TARGET).stripped.elf
	$(SPRXLINKER) $(BUILD_DIR)/$(TARGET).stripped.elf
	$(MAKE_SELF) $(BUILD_DIR)/$(TARGET).stripped.elf $@

$(TARGET).fake.self: $(TARGET).self
	$(FSELF) $(BUILD_DIR)/$(TARGET).stripped.elf $@

clean:
	rm -rf $(BUILD_DIR) $(TARGET).elf $(TARGET).self $(TARGET).fake.self
