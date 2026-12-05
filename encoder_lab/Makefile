CC        ?= clang
CPU_FLAGS ?= -mcpu=native
CFLAGS    := -O3 $(CPU_FLAGS) -std=c11 -Wall -Wextra -Wshadow
LDFLAGS   := -lm

.PHONY: all clean run

all: bench_mf paca_mf.o

paca_mf.o: paca_mf.c paca_mf.h
	$(CC) $(CFLAGS) -fPIC -c paca_mf.c -o paca_mf.o

bench_mf: bench_mf.c paca_mf.o
	$(CC) $(CFLAGS) bench_mf.c paca_mf.o $(LDFLAGS) -o bench_mf

run: bench_mf
	./bench_mf

clean:
	rm -f paca_mf.o bench_mf
