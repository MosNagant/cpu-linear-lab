CXX ?= c++
CXXFLAGS ?= -O2 -Wall -Wextra -Wpedantic
PYTHON ?= python3
TORCH_RUN = OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TORCH_EXTENSIONS_DIR="$(CURDIR)/build/torch-extensions" $(PYTHON)

.PHONY: test test-int8 test-packed demo-int8 check-torch check-int8 check-model check-all bench bench-cpp bench-packed demo-model

test: build/test_linear build/test_int8_linear build/test_packed_int8
	./build/test_linear
	./build/test_int8_linear
	./build/test_packed_int8

build/test_linear: src/linear.cpp tests/test_linear.cpp include/cpu_linear_lab/linear.h
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -Iinclude src/linear.cpp tests/test_linear.cpp $(LDFLAGS) -o $@

test-int8: build/test_int8_linear
	./build/test_int8_linear

build/test_int8_linear: src/linear.cpp src/int8_linear.cpp tests/test_int8_linear.cpp include/cpu_linear_lab/linear.h include/cpu_linear_lab/int8_linear.h
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -Iinclude src/linear.cpp src/int8_linear.cpp tests/test_int8_linear.cpp $(LDFLAGS) -o $@

demo-int8: build/int8_demo
	./build/int8_demo

build/int8_demo: src/linear.cpp src/int8_linear.cpp practice/int8_demo.cpp include/cpu_linear_lab/linear.h include/cpu_linear_lab/int8_linear.h
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -Iinclude src/linear.cpp src/int8_linear.cpp practice/int8_demo.cpp $(LDFLAGS) -o $@

test-packed: build/test_packed_int8
	./build/test_packed_int8

build/test_packed_int8: src/int8_linear.cpp src/packed_int8.cpp tests/test_packed_int8.cpp include/cpu_linear_lab/int8_linear.h include/cpu_linear_lab/packed_int8.h
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -Iinclude src/int8_linear.cpp src/packed_int8.cpp tests/test_packed_int8.cpp $(LDFLAGS) -o $@

bench-packed: build/packed_bench
	./build/packed_bench

build/packed_bench: src/int8_linear.cpp src/packed_int8.cpp benchmarks/packed_bench.cpp include/cpu_linear_lab/int8_linear.h include/cpu_linear_lab/packed_int8.h
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -Iinclude src/int8_linear.cpp src/packed_int8.cpp benchmarks/packed_bench.cpp $(LDFLAGS) -o $@

bench-cpp: build/linear_bench
	./build/linear_bench

build/linear_bench: src/linear.cpp benchmarks/linear_bench.cpp include/cpu_linear_lab/linear.h
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -Iinclude src/linear.cpp benchmarks/linear_bench.cpp $(LDFLAGS) -o $@

check-torch:
	$(TORCH_RUN) pytorch/check_linear.py

check-int8:
	$(TORCH_RUN) pytorch/check_int8.py

check-model:
	$(TORCH_RUN) examples/transformer_demo.py --check

check-all: test
	$(MAKE) check-torch
	$(MAKE) check-int8
	$(MAKE) check-model

demo-model:
	$(TORCH_RUN) examples/transformer_demo.py $(MODEL_ARGS)

bench:
	$(TORCH_RUN) pytorch/bench_linear.py
