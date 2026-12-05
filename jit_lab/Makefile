CC        ?= clang
CPU_FLAGS ?= -mcpu=native
CFLAGS    := -O3 $(CPU_FLAGS) -Wall -Wextra -Wpedantic -std=c11
LDFLAGS   :=

.PHONY: all test bench clean

all: microjit_test rans_bench

microjit_test: microjit_test.c microjit.c microjit.h
	$(CC) $(CFLAGS) -o $@ microjit_test.c microjit.c $(LDFLAGS)

rans_bench: rans_bench.c microjit.c microjit.h
	$(CC) $(CFLAGS) -o $@ rans_bench.c microjit.c $(LDFLAGS)

test: microjit_test
	./microjit_test

bench: rans_bench
	./rans_bench

clean:
	rm -f microjit_test rans_bench
