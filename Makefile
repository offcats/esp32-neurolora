CC ?= cc
CFLAGS ?= -O3 -std=c99 -Wall -Wextra -Wpedantic -Iinclude -Isrc
LDFLAGS ?= -lm

.PHONY: all test bench clean

all: tests/test_neurolora

tests/test_neurolora: src/neurolora.c src/neurolora_weights.h include/neurolora.h tests/test_neurolora.c tests/real_rf_vectors.h
	$(CC) $(CFLAGS) src/neurolora.c tests/test_neurolora.c -o $@ $(LDFLAGS)

test: tests/test_neurolora
	./tests/test_neurolora

bench: test

clean:
	rm -f tests/test_neurolora
