# SPDX-License-Identifier: GPL-2.0-or-later
# sonicboom-lite build. The library itself is freestanding; tests use libc.

CC ?= cc
LIB_CFLAGS = -std=c11 -O2 -Wall -Wextra -Werror -Wconversion -Wno-sign-conversion \
             -ffreestanding -fno-builtin -fno-strict-overflow -fno-strict-aliasing \
             -fno-common -Iinclude

SRC = src/sbl.c src/plan.c src/kern_scalar.c src/blake2s.c src/spx_b2s.c src/learn.c src/tok.c

BUILD = build
OBJ = $(SRC:%.c=$(BUILD)/%.o)

TEST_CFLAGS = -std=c11 -D_POSIX_C_SOURCE=200809L -O1 -g -Wall -Wextra -Iinclude \
              -fsanitize=address,undefined -fno-sanitize-recover=all \
              -fno-strict-overflow -fno-strict-aliasing

# Shared library for user-space callers (Guile FFI, daemons).
shared: $(BUILD)/libsbl.so
$(BUILD)/libsbl.so: $(SRC)
	@mkdir -p $(BUILD)
	$(CC) -std=c11 -O2 -ffreestanding -fno-builtin -fno-strict-aliasing -fPIC -shared -Iinclude $(SRC) -o $@

$(BUILD)/sbl-sign: tools/sbl-sign.c src/blake2s.c src/spx_b2s.c
	@mkdir -p $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -Iinclude -Isrc $^ -o $@

.PHONY: all shared sbl-bench test check-freestanding check-license clean
all: $(BUILD)/libsbl.a $(BUILD)/sbl-sign

sbl-bench: $(BUILD)/sbl-bench
$(BUILD)/sbl-bench: tools/sbl-bench.c $(SRC) src/kern_x86.c
	@mkdir -p $(BUILD)
	$(CC) -std=c11 -D_POSIX_C_SOURCE=200809L -O3 -Wall -Wextra -Werror -Iinclude \
	  -DSBL_ENABLE_X86_SIMD -fno-strict-overflow -fno-strict-aliasing $^ -o $@

$(BUILD)/src/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(LIB_CFLAGS) -c $< -o $@

$(BUILD)/libsbl.a: $(OBJ)
	ar rcs $@ $^

# No floating point, no libc: build with the general-register-only ABI and
# link with nothing but the library's own objects plus a stub entry point.
check-freestanding:
	@mkdir -p $(BUILD)/fs
	for f in $(SRC); do \
	  $(CC) $(LIB_CFLAGS) -mgeneral-regs-only -c $$f -o $(BUILD)/fs/$$(basename $$f .c).o || exit 1; \
	done
	printf 'void _start(void){for(;;);}\n' > $(BUILD)/fs/start.c
	$(CC) -ffreestanding -mgeneral-regs-only -c $(BUILD)/fs/start.c -o $(BUILD)/fs/start.o
	$(CC) -nostdlib -static -o $(BUILD)/fs/linkcheck $(BUILD)/fs/*.o -lgcc
	@echo "freestanding: OK (no FP registers, no libc symbols)"

check-license:
	sh scripts/check-license.sh

TEST_LIB_SRC = $(SRC)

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

$(BUILD)/test_v2: tests/test_v2.c $(TEST_LIB_SRC) src/kern_x86.c
	@mkdir -p $(BUILD)
	$(CC) $(TEST_CFLAGS) -DSBL_ENABLE_X86_SIMD tests/test_v2.c $(TEST_LIB_SRC) src/kern_x86.c -o $@

$(BUILD)/bench_v2: tests/test_v2.c $(TEST_LIB_SRC) src/kern_x86.c
	@mkdir -p $(BUILD)
	$(CC) -std=c11 -D_POSIX_C_SOURCE=200809L -O3 -Wall -Wextra -Iinclude -DSBL_ENABLE_X86_SIMD \
	  -fno-strict-overflow -fno-strict-aliasing tests/test_v2.c $(TEST_LIB_SRC) src/kern_x86.c -o $@

$(BUILD)/test_tok: tests/test_tok.c $(TEST_LIB_SRC)
	@mkdir -p $(BUILD)
	$(CC) $(TEST_CFLAGS) tests/test_tok.c $(TEST_LIB_SRC) -o $@

$(BUILD)/tok_cli: tests/tok_cli.c $(TEST_LIB_SRC)
	@mkdir -p $(BUILD)
	$(CC) $(TEST_CFLAGS) tests/tok_cli.c $(TEST_LIB_SRC) -o $@

tests/data/manifest.txt: $(BUILD)/sbl-sign tests/gen.py tools/sblfmt.py tools/sblref.py
	python3 tests/gen.py tests/data $(BUILD)/sbl-sign

tests/data/tok/tok_info.json: $(BUILD)/sbl-sign tests/gen_tok.py tools/sblfmt.py
	python3 tests/gen_tok.py tests/data/tok $(BUILD)/sbl-sign

test: all shared check-freestanding check-license tests/data/manifest.txt \
      tests/data/tok/tok_info.json $(BUILD)/test_unit $(BUILD)/test_e2e \
      $(BUILD)/test_learn $(BUILD)/test_v2 $(BUILD)/fuzz_verify \
      $(BUILD)/test_tok $(BUILD)/tok_cli
	$(BUILD)/test_unit tests/data
	$(BUILD)/test_e2e tests/data
	$(BUILD)/test_learn
	$(BUILD)/test_v2
	$(BUILD)/test_tok tests/data/tok tests/data
	python3 tests/test_tok_parity.py
	python3 tests/test_qwen2_fidelity.py
	$(BUILD)/fuzz_verify tests/data/a.sblk 200000
	$(BUILD)/fuzz_verify tests/data/b.sblk 200000

clean:
	rm -rf $(BUILD) tests/data
