# Builds and runs the test program of the diffusion model library.
#
# The compiler and flags can be overridden on the command line, e.g.
#   make CXX=clang++ CXXFLAGS="-std=c++17 -O3"

CXXFLAGS ?= -std=c++11 -O2 -Wall -Wextra

TEST = test_ddm_fpt_lib
OBJS = test_ddm_fpt_lib.o ddm_fpt_lib.o

.PHONY: all test clean

all: $(TEST)

test: $(TEST)
	./$(TEST)

$(TEST): $(OBJS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(OBJS) -o $@

%.o: %.cpp ddm_fpt_lib.h
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJS) $(TEST)
