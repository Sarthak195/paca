CC        ?= clang
UNAME_S   := $(shell uname -s)
UNAME_M   := $(shell uname -m)
TARGET_ARCH ?= $(UNAME_M)

# Detect if user passed -arch x86_64 in CPU_FLAGS
ifneq (,$(findstring x86_64,$(CPU_FLAGS)))
  TARGET_ARCH := x86_64
endif

IS_ARM64 := 0
ifeq ($(TARGET_ARCH),arm64)
  IS_ARM64 := 1
endif
ifeq ($(TARGET_ARCH),aarch64)
  IS_ARM64 := 1
endif

ifeq ($(PORTABLE),1)
  CPU_FLAGS ?= -DPACA_PORTABLE_C=1
  USE_ARM64_ASM := 0
  USE_ARM64_JIT := 0
else ifeq ($(IS_ARM64),1)
  ifeq ($(UNAME_S),Darwin)
    CPU_FLAGS ?= -mcpu=native -mno-outline
  else
    CPU_FLAGS ?= -mcpu=native
  endif
  USE_ARM64_ASM := 1
  USE_ARM64_JIT := 1
else
  ifeq ($(UNAME_S),Darwin)
    CPU_FLAGS ?= -arch x86_64 -msse4.2
  else
    CPU_FLAGS ?= -march=native
  endif
  USE_ARM64_ASM := 0
  USE_ARM64_JIT := 0
endif

ifeq ($(UNAME_S),Darwin)
  SHLIB       := libpaca.dylib
  SHLIB_FLAGS := -dynamiclib -install_name @rpath/libpaca.dylib
else
  SHLIB       := libpaca.so
  SHLIB_FLAGS := -shared
endif

CFLAGS    := -O3 $(CPU_FLAGS) -std=c11 -Wall -Wextra -Wshadow -fPIC -I../compiler

CORE_SRCS := paca_tans.c paca_transforms.c paca_tensor.c paca_columnar.c paca_img2d.c paca_struct.c \
             paca_mf.c paca_lz.c paca_turbo.c paca_fast_jit.c paca_fast_mf.c paca_fast_lz.c \
             paca_ultra_bwt.c paca_ultra_lz.c paca_codec.c
CORE_OBJS := $(CORE_SRCS:.c=.o)

ifeq ($(USE_ARM64_ASM),1)
  ASM_OBJS := paca_turbo_arm64.o
else
  ASM_OBJS :=
endif

ifeq ($(USE_ARM64_JIT),1)
  JIT_LIB := ../compiler/libpaca_jit.a
else
  JIT_LIB :=
endif

LDFLAGS   := $(JIT_LIB) -lm

.PHONY: all clean

all: paca $(SHLIB)

%.o: %.c paca.h paca_internal.h paca_fast.h
	$(CC) $(CFLAGS) -c $< -o $@

paca_turbo_arm64.o: paca_turbo_arm64.S
	$(CC) $(CFLAGS) -c $< -o $@

$(SHLIB): $(CORE_OBJS) $(ASM_OBJS) $(JIT_LIB)
	$(CC) $(CPU_FLAGS) $(SHLIB_FLAGS) $(CORE_OBJS) $(ASM_OBJS) $(LDFLAGS) -o $@

paca: $(CORE_OBJS) $(ASM_OBJS) paca_cli.o $(JIT_LIB)
	$(CC) $(CPU_FLAGS) $(CORE_OBJS) $(ASM_OBJS) paca_cli.o $(LDFLAGS) -o $@

clean:
	rm -f $(CORE_OBJS) paca_turbo_arm64.o paca_cli.o paca_rans.o paca libpaca.dylib libpaca.so
