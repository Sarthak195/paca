CC        ?= clang
CPU_FLAGS ?= -mcpu=native
CFLAGS    := -O3 $(CPU_FLAGS) -std=c11 -Wall -Wextra -Wshadow -fPIC -I../codec -I../compiler

JIT_LIB   := ../compiler/libpaca_jit.a
EXT_OBJS  := ext_tans.o ext_transforms.o ext_tensor.o ext_columnar.o ext_img2d.o ext_struct.o

FAST_SRCS := paca_fast_jit.c paca_fast_mf.c paca_fast_lz.c paca_fast_codec.c
FAST_OBJS := $(FAST_SRCS:.c=.o)

.PHONY: all clean

all: libpaca_fast.dylib paca_fast

%.o: %.c paca_fast.h ../codec/paca.h ../codec/paca_internal.h
	$(CC) $(CFLAGS) -c $< -o $@

ext_%.o: ../codec/paca_%.c ../codec/paca.h ../codec/paca_internal.h
	$(CC) $(CFLAGS) -c $< -o $@

libpaca_fast.dylib: $(FAST_OBJS) $(EXT_OBJS) $(JIT_LIB)
	$(CC) -dynamiclib -install_name @rpath/libpaca_fast.dylib $(FAST_OBJS) $(EXT_OBJS) $(JIT_LIB) -lm -o $@

paca_fast: $(FAST_OBJS) paca_fast_cli.o $(EXT_OBJS) $(JIT_LIB)
	$(CC) $(FAST_OBJS) paca_fast_cli.o $(EXT_OBJS) $(JIT_LIB) -lm -o $@

clean:
	rm -f $(FAST_OBJS) $(EXT_OBJS) paca_fast_cli.o libpaca_fast.dylib paca_fast
