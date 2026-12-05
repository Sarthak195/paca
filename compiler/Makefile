CC        ?= clang
AR        ?= ar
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

CFLAGS    := -O3 $(CPU_FLAGS) -std=c11 -Wall -Wextra -Wno-unused-function -fPIC
LDFLAGS   := -lm

LIB_SRCS := paca_ir.c arm64_emit.c jit_compiler.c
LIB_OBJS := $(LIB_SRCS:.c=.o)
LIB      := libpaca_jit.a
BENCH    := bench_jit

.PHONY: all lib bench inspect clean

all: $(LIB) $(BENCH)

lib: $(LIB)

$(LIB): $(LIB_OBJS)
	$(AR) rcs $@ $^

%.o: %.c paca_ir.h arm64_emit.h jit_compiler.h
	$(CC) $(CFLAGS) -c $< -o $@

$(BENCH): bench_jit.c $(LIB)
	$(CC) $(CFLAGS) $< $(LIB) -o $@ $(LDFLAGS)

bench: $(BENCH)
	./$(BENCH) --dump /tmp/paca_jit_dumps

inspect: $(BENCH)
	mkdir -p /tmp/paca_jit_dumps
	./$(BENCH) --dump /tmp/paca_jit_dumps --quick
	python3 inspect_asm.py /tmp/paca_jit_dumps

clean:
	rm -f $(LIB_OBJS) $(LIB) $(BENCH)
