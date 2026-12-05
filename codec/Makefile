CC        ?= clang
UNAME_S   := $(shell uname -s)
UNAME_M   := $(shell uname -m)

ifeq ($(PORTABLE),1)
  CPU_FLAGS ?= -DPACA_PORTABLE_C=1
else ifeq ($(UNAME_M),arm64)
  CPU_FLAGS ?= -mcpu=native
else ifeq ($(UNAME_M),aarch64)
  CPU_FLAGS ?= -mcpu=native
else
  CPU_FLAGS ?= -march=native
endif

ifeq ($(UNAME_S),Darwin)
  SHLIB       := libpaca.dylib
  SHLIB_FLAGS := -dynamiclib -install_name @rpath/libpaca.dylib
else
  SHLIB       := libpaca.so
  SHLIB_FLAGS := -shared
endif

CFLAGS    := -O3 $(CPU_FLAGS) -std=c11 -Wall -Wextra -Wshadow -fPIC -I../compiler
JIT_LIB   := ../compiler/libpaca_jit.a
LDFLAGS   := $(JIT_LIB) -lm

CORE_SRCS := paca_tans.c paca_transforms.c paca_tensor.c paca_columnar.c paca_img2d.c paca_struct.c paca_mf.c paca_lz.c paca_codec.c
CORE_OBJS := $(CORE_SRCS:.c=.o)

.PHONY: all clean

all: paca $(SHLIB)

%.o: %.c paca.h paca_internal.h
	$(CC) $(CFLAGS) -c $< -o $@

$(SHLIB): $(CORE_OBJS) $(JIT_LIB)
	$(CC) $(SHLIB_FLAGS) $(CORE_OBJS) $(LDFLAGS) -o $@

paca: $(CORE_OBJS) paca_cli.o $(JIT_LIB)
	$(CC) $(CORE_OBJS) paca_cli.o $(LDFLAGS) -o $@

clean:
	rm -f $(CORE_OBJS) paca_cli.o paca_rans.o paca libpaca.dylib libpaca.so
