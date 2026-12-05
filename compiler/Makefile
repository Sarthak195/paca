CC        ?= clang
AR        ?= ar
CPU_FLAGS ?= -mcpu=native
CFLAGS    := -O3 $(CPU_FLAGS) -std=c11 -Wall -Wextra -Wno-unused-function -fPIC
LDFLAGS   :=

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
