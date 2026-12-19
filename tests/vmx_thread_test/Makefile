# PS3 Cell PPU Endian + SSE2VMX + std::thread/mutex/cv Verification Test

TOOLCHAIN_DIR := $(abspath $(CURDIR)/../../toolchain)
RUNTIME_DIR   := $(abspath $(CURDIR)/../../runtime)
export PS3DEV ?= $(TOOLCHAIN_DIR)/ps3dev
export PSL1GHT ?= $(PS3DEV)

BIN_DIR     := $(PS3DEV)/bin
PPU_BIN_DIR := $(PS3DEV)/ppu/bin

CXX        := $(PPU_BIN_DIR)/ppu-g++
STRIP      := $(PPU_BIN_DIR)/ppu-strip
SPRXLINKER := $(BIN_DIR)/sprxlinker
MAKE_SELF  := $(BIN_DIR)/make_self
FSELF      := $(BIN_DIR)/fself

TARGET    := vmx_thread_test
BUILD_DIR := build

CXXFLAGS := -std=gnu++20 -O2 -Wall -Wextra \
            -mcpu=cell -maltivec -mabi=altivec -mhard-float \
            -ffunction-sections -fdata-sections \
            -D_GLIBCXX11_USE_C99_STDIO -D__PS3__ \
            -I$(PSL1GHT)/ppu/include \
            -I$(RUNTIME_DIR) \
            -include $(RUNTIME_DIR)/ps3_std_thread_shim.h

LDFLAGS := -Wl,--gc-sections -L$(PSL1GHT)/ppu/lib
LIBS    := -lrt -llv2

OBJS := $(BUILD_DIR)/main.o

.PHONY: all clean

all: $(TARGET).self $(TARGET).fake.self

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/main.o: main.cpp $(RUNTIME_DIR)/ps3_endian.h $(RUNTIME_DIR)/sse2vmx.h $(RUNTIME_DIR)/ps3_std_thread_shim.h | $(BUILD_DIR)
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
