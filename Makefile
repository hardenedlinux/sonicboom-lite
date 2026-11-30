# SPDX-License-Identifier: GPL-2.0-or-later
# sonicboom-lite build. The library itself is freestanding; tests use libc.

CC ?= cc
LIB_CFLAGS = -std=c11 -O2 -Wall -Wextra -Werror -Wconversion -Wno-sign-conversion \
             -ffreestanding -fno-builtin -fno-strict-overflow -fno-strict-aliasing \
             -fno-common -Iinclude
# Monocypher is vendored as-is; it is not -Wconversion clean.
MC_CFLAGS = -std=c11 -O2 -ffreestanding -fno-builtin -fno-strict-aliasing

SRC = src/sbl.c src/plan.c src/kern_scalar.c src/blake2s.c src/learn.c
MC = third_party/monocypher/monocypher.c third_party/monocypher/monocypher-ed25519.c

BUILD = build
OBJ = $(SRC:%.c=$(BUILD)/%.o) $(MC:%.c=$(BUILD)/%.o)

TEST_CFLAGS = -std=gnu11 -O1 -g -Wall -Wextra -Iinclude \
              -fsanitize=address,undefined -fno-sanitize-recover=all \
              -fno-strict-overflow -fno-strict-aliasing

# Shared library for user-space callers (Guile FFI, daemons).
shared: $(BUILD)/libsbl.so
$(BUILD)/libsbl.so: $(SRC) $(MC)
	@mkdir -p $(BUILD)
	$(CC) $(MC_CFLAGS) -fPIC -shared -Iinclude $(SRC) $(MC) -o $@

.PHONY: all shared test check-freestanding check-license clean
all: $(BUILD)/libsbl.a

$(BUILD)/src/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(LIB_CFLAGS) -c $< -o $@

$(BUILD)/third_party/%.o: third_party/%.c
	@mkdir -p $(dir $@)
	$(CC) $(MC_CFLAGS) -c $< -o $@

$(BUILD)/libsbl.a: $(OBJ)
	ar rcs $@ $^

# No floating point, no libc: build with the general-register-only ABI and
# link with nothing but the library's own objects plus a stub entry point.
check-freestanding:
	@mkdir -p $(BUILD)/fs
	for f in $(SRC); do \
	  $(CC) $(LIB_CFLAGS) -mgeneral-regs-only -c $$f -o $(BUILD)/fs/$$(basename $$f .c).o || exit 1; \
	done
	for f in $(MC); do \
	  $(CC) $(MC_CFLAGS) -mgeneral-regs-only -c $$f -o $(BUILD)/fs/$$(basename $$f .c).o || exit 1; \
	done
	printf 'void _start(void){for(;;);}\n' > $(BUILD)/fs/start.c
	$(CC) -ffreestanding -mgeneral-regs-only -c $(BUILD)/fs/start.c -o $(BUILD)/fs/start.o
	$(CC) -nostdlib -static -o $(BUILD)/fs/linkcheck $(BUILD)/fs/*.o -lgcc
	@echo "freestanding: OK (no FP registers, no libc symbols)"

check-license:
	sh scripts/check-license.sh

TEST_LIB_SRC = $(SRC) $(MC)

$(BUILD)/test_unit: tests/test_unit.c src/blake2s.c src/int.h
	@mkdir -p $(BUILD)
	$(CC) $(TEST_CFLAGS) tests/test_unit.c src/blake2s.c -o $@

$(BUILD)/test_e2e: tests/test_e2e.c $(TEST_LIB_SRC)
	@mkdir -p $(BUILD)
	$(CC) $(TEST_CFLAGS) tests/test_e2e.c $(TEST_LIB_SRC) -o $@

$(BUILD)/test_learn: tests/test_learn.c src/learn.c src/blake2s.c
	@mkdir -p $(BUILD)
	$(CC) $(TEST_CFLAGS) tests/test_learn.c src/learn.c src/blake2s.c -o $@

$(BUILD)/fuzz_verify: tests/fuzz_verify.c src/plan.c src/kern_scalar.c
	@mkdir -p $(BUILD)
	$(CC) $(TEST_CFLAGS) tests/fuzz_verify.c src/plan.c src/kern_scalar.c -o $@

tests/data/manifest.txt: tests/gen.py tools/sblfmt.py tools/sblref.py
	python3 tests/gen.py tests/data

test: all shared check-freestanding check-license tests/data/manifest.txt \
      $(BUILD)/test_unit $(BUILD)/test_e2e $(BUILD)/test_learn $(BUILD)/fuzz_verify
	$(BUILD)/test_unit tests/data
	$(BUILD)/test_e2e tests/data
	$(BUILD)/test_learn
	$(BUILD)/fuzz_verify tests/data/a.sblk 200000
	$(BUILD)/fuzz_verify tests/data/b.sblk 200000

clean:
	rm -rf $(BUILD) tests/data
