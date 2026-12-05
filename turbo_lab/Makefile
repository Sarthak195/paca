CC      := clang
CFLAGS  := -O3 -mcpu=apple-m4 -mno-outline -std=c11 -Wall -Wextra -Werror -fPIC
LDFLAGS :=

.PHONY: all clean

all: libpaca_turbo.dylib paca_turbo

paca_turbo.o: paca_turbo.c paca_turbo.h
	$(CC) $(CFLAGS) -c paca_turbo.c -o paca_turbo.o

turbo_dec_arm64.o: turbo_dec_arm64.S
	$(CC) $(CFLAGS) -c turbo_dec_arm64.S -o turbo_dec_arm64.o

libpaca_turbo.dylib: paca_turbo.o turbo_dec_arm64.o
	$(CC) -dynamiclib paca_turbo.o turbo_dec_arm64.o -o libpaca_turbo.dylib $(LDFLAGS)

paca_turbo: paca_turbo.o turbo_dec_arm64.o paca_turbo_cli.c paca_turbo.h
	$(CC) $(CFLAGS) paca_turbo_cli.c paca_turbo.o turbo_dec_arm64.o -o paca_turbo $(LDFLAGS)

clean:
	rm -f *.o libpaca_turbo.dylib paca_turbo
