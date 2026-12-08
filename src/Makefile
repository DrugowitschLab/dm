# Builds and runs the test program of the diffusion model library.
#
# The compiler and flags can be overridden on the command line, e.g.
#   make CXX=clang++ CXXFLAGS="-std=c++17 -O3"
# The C++ standard and warning flags below are always used, and given before
# CXXFLAGS, such that CXXFLAGS can override them (e.g. by a later -std=...).

CXXFLAGS ?= -O2
ALL_CXXFLAGS = -std=c++11 -Wall -Wextra $(CXXFLAGS)

TEST = test_ddm_fpt_lib
OBJS = test_ddm_fpt_lib.o ddm_fpt_lib.o

.PHONY: all test clean

all: $(TEST)

test: $(TEST)
	./$(TEST)

$(TEST): $(OBJS)
	$(CXX) $(ALL_CXXFLAGS) $(LDFLAGS) $(OBJS) $(LDLIBS) -o $@

test_ddm_fpt_lib.o: test_ddm_fpt_lib.cpp ddm_fpt_lib.h Makefile
	$(CXX) $(CPPFLAGS) $(ALL_CXXFLAGS) -c test_ddm_fpt_lib.cpp -o $@

ddm_fpt_lib.o: ddm_fpt_lib.cpp ddm_fpt_lib.h Makefile
	$(CXX) $(CPPFLAGS) $(ALL_CXXFLAGS) -c ddm_fpt_lib.cpp -o $@

clean:
	rm -f $(OBJS) $(TEST)
