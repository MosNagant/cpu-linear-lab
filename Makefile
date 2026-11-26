CXX ?= c++
CXXFLAGS ?= -O2 -Wall -Wextra -Wpedantic
PYTHON ?= python3

.PHONY: test check-torch

test: build/test_linear
	./build/test_linear

build/test_linear: src/linear.cpp tests/test_linear.cpp include/cpu_linear_lab/linear.h
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 -Iinclude src/linear.cpp tests/test_linear.cpp $(LDFLAGS) -o $@

check-torch:
	TORCH_EXTENSIONS_DIR="$(CURDIR)/build/torch-extensions" $(PYTHON) pytorch/check_linear.py
