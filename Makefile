CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pthread
PYTHON   ?= python3

ifeq ($(OS),Windows_NT)
  EXT      := .exe
  LDLIBS   := -lpsapi
  RM       := del /Q
else
  EXT      :=
  LDLIBS   :=
  RM       := rm -f
endif

BINS := rll_streaming_engine$(EXT) coupled_sparse_solver$(EXT)

.PHONY: all verify assets clean

all: $(BINS)

rll_streaming_engine$(EXT): rll_streaming_engine.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDLIBS)

coupled_sparse_solver$(EXT): coupled_sparse_solver.cpp
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDLIBS)

verify: all
	$(PYTHON) quick_verify.py

assets:
	$(PYTHON) paper_assets/build_paper_assets.py

clean:
	$(RM) rll_streaming_engine$(EXT) coupled_sparse_solver$(EXT) 2>nul || true
