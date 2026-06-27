NVCC = nvcc
CC = gcc

CFLAGS ?= -O3 -march=native -g
NVCCFLAGS ?= -O3 -arch=sm_89

LEVELS := 128 192 256
C_SOURCES := aes_ni.c encode.c random.c fips202.c sample.c pke.c matrix.c util.c kem.c
CUDA_SOURCES := matrix_cuda.cu
HEADERS := aes.h encode.h random.h fips202.h sample.h pke.h matrix.h util.h kem.h ds_benchmark.h config.h matrix_cuda.h param.h
BUILD_DIR := build

ifeq ($(OS),Windows_NT)
	EXE_EXT := .exe
	MKDIR_P := cmd /C mkdir
	RM := cmd /C del /Q
	RMDIR := cmd /C rmdir /S /Q
	SYS_LIBS := -ladvapi32
else
	EXE_EXT :=
	MKDIR_P := mkdir -p
	RM := rm -f
	RMDIR := rm -rf
	SYS_LIBS :=
endif

LDFLAGS = -lm -lcudart $(SYS_LIBS)

TARGETS := $(foreach level,$(LEVELS),scloudplus$(level)_aes_gpu$(EXE_EXT))
COMPARE_TARGETS := $(foreach level,$(LEVELS),scloudplus$(level)_compare$(EXE_EXT))

.PHONY: all scloudplus compare clean

all: scloudplus compare

scloudplus: $(TARGETS)

compare: $(COMPARE_TARGETS)

define MAKE_LEVEL_RULES
OBJECTS_$(1) := $$(addprefix $$(BUILD_DIR)_$(1)/,$$(C_SOURCES:.c=.o))
CUDA_OBJECTS_$(1) := $$(addprefix $$(BUILD_DIR)_$(1)/,$$(CUDA_SOURCES:.cu=.o))

$$(BUILD_DIR)_$(1):
	$$(MKDIR_P) $$@

$$(BUILD_DIR)_$(1)/%.o: %.c $$(HEADERS) | $$(BUILD_DIR)_$(1)
	$$(CC) $$(CFLAGS) -Dscloudplus_l=$(1) -c $$< -o $$@

$$(BUILD_DIR)_$(1)/%.o: %.cu $$(HEADERS) | $$(BUILD_DIR)_$(1)
	$$(NVCC) $$(NVCCFLAGS) -Dscloudplus_l=$(1) -c $$< -o $$@

scloudplus$(1)_aes_gpu$$(EXE_EXT): test.c $$(OBJECTS_$(1)) $$(CUDA_OBJECTS_$(1))
	$$(NVCC) $$(NVCCFLAGS) -Dscloudplus_l=$(1) test.c $$(OBJECTS_$(1)) $$(CUDA_OBJECTS_$(1)) -o $$@ $$(LDFLAGS)

scloudplus$(1)_compare$$(EXE_EXT): compare_core.cu param.h
	$$(NVCC) $$(NVCCFLAGS) -Dscloudplus_l=$(1) compare_core.cu -o $$@ -lcudart
endef

$(foreach level,$(LEVELS),$(eval $(call MAKE_LEVEL_RULES,$(level))))

clean:
	-$(RMDIR) $(BUILD_DIR)_128
	-$(RMDIR) $(BUILD_DIR)_192
	-$(RMDIR) $(BUILD_DIR)_256
	-$(RM) $(TARGETS)
	-$(RM) $(COMPARE_TARGETS)
